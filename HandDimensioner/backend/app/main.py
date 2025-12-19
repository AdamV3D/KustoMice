"""
FastAPI application entry point
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from app.models import AnalysisResponse
from app.services.paper_detector import PaperDetector
from app.services.hand_detector import HandDetector
from app.services.measurement_calculator import MeasurementCalculator
from app.services.visualizer import Visualizer
from app.services.perspective_corrector import PerspectiveCorrector
from app.utils.image_utils import load_image_from_upload
import numpy as np
import cv2
import base64
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Hand Dimensioner API", version="1.0.0")

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
paper_detector = PaperDetector()
hand_detector = HandDetector()
measurement_calculator = MeasurementCalculator()
visualizer = Visualizer()
perspective_corrector = PerspectiveCorrector()


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Hand Dimensioner API is running"}


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_hand_image(file: UploadFile = File(...)):
    """
    Analyze uploaded hand image and extract measurements
    
    Args:
        file: Uploaded image file
        
    Returns:
        AnalysisResponse with measurements or error message
    """
    try:
        # Load and validate image
        image = await load_image_from_upload(file)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        logger.info(f"Processing image: {file.filename}")
        
        # Step 1: Detect paper and calculate scale
        paper_result = paper_detector.detect_paper(image)
        if not paper_result["success"]:
            return AnalysisResponse(
                success=False,
                error=f"Could not detect paper: {paper_result.get('error', 'Unknown error')}",
                debug_images=paper_result.get("debug_images")
            )
        
        scale_factor = paper_result["scale_factor_mm_per_pixel"]
        detection_method = paper_result["method"]
        paper_corners = paper_result.get("paper_corners")
        
        # Log detailed paper detection info
        paper_width_px = paper_result.get("paper_width_px", "unknown")
        paper_height_px = paper_result.get("paper_height_px", "unknown")
        logger.info(f"Paper detected using {detection_method}")
        logger.info(f"  Paper size: {paper_width_px:.1f} x {paper_height_px:.1f} pixels")
        logger.info(f"  Scale factor: {scale_factor:.6f} mm/pixel")
        if "aspect_ratio" in paper_result:
            logger.info(f"  Aspect ratio: {paper_result['aspect_ratio']:.3f} (A4 expected: 1.414)")
        
        # Step 1.5: Deskew image using detected A4 paper corners (scanner-style)
        # We do this BEFORE hand detection so MediaPipe sees a rectified image.
        corrected_image = image
        transform_matrix = None
        apply_perspective_correction = False
        paper_quad_corrected = None
        paper_mm_per_pixel = None
        deskew_sanity = None
        deskew_applied_flag = False
        
        if paper_corners is not None and len(paper_corners) == 4:
            try:
                deskew_result = perspective_corrector.deskew_to_a4(image=image, paper_corners=paper_corners)
                if deskew_result.get("applied", True):
                    corrected_image = deskew_result["corrected_image"]
                    transform_matrix = deskew_result["transform_matrix"]
                    paper_quad_corrected = deskew_result["paper_quad"]
                    paper_mm_per_pixel = deskew_result["mm_per_pixel"]
                    apply_perspective_correction = True
                    deskew_applied_flag = True
                    deskew_sanity = deskew_result.get("sanity")
                    logger.info(
                        "Deskew applied (A4 rectified). "
                        f"mm/px={paper_mm_per_pixel:.6f}, "
                        f"paper_px={deskew_result['paper_size_px']}"
                    )
                else:
                    logger.warning(
                        "Deskew rejected by sanity checks; using original image. "
                        f"reasons={deskew_result.get('sanity', {}).get('reasons', [])}"
                    )
                    corrected_image = image
                    transform_matrix = None
                    paper_quad_corrected = None
                    paper_mm_per_pixel = None
                    apply_perspective_correction = False
                    deskew_applied_flag = False
                    deskew_sanity = deskew_result.get("sanity")
            except Exception as e:
                logger.warning(f"Deskew failed: {str(e)}; using original image")
                corrected_image = image
                transform_matrix = None
                paper_quad_corrected = None
                paper_mm_per_pixel = None
                deskew_applied_flag = False
                deskew_sanity = None
        
        # Step 2: Detect hand landmarks on corrected image
        hand_result = hand_detector.detect_hand(corrected_image)
        
        # If detection fails on corrected image and we applied perspective correction,
        # try detecting on the original image and transform landmarks
        if not hand_result["success"] and apply_perspective_correction and transform_matrix is not None:
            logger.info("Hand detection failed on corrected image, trying original image...")
            hand_result_original = hand_detector.detect_hand(image)
            if hand_result_original["success"]:
                # Transform landmarks from original to corrected image space
                landmarks_original = hand_result_original["landmarks"]
                landmarks_corrected = perspective_corrector.transform_landmarks(
                    landmarks_original, transform_matrix
                )
                hand_result = {
                    "success": True,
                    "landmarks": landmarks_corrected,
                    "orientation": hand_result_original["orientation"],
                    "landmark_count": len(landmarks_corrected)
                }
                logger.info("Hand detected on original image, landmarks transformed to corrected space")
        
        if not hand_result["success"]:
            return AnalysisResponse(
                success=False,
                error=f"Could not detect hand: {hand_result.get('error', 'Unknown error')}"
            )
        
        landmarks = hand_result["landmarks"]
        hand_orientation = hand_result["orientation"]
        
        logger.info(f"Hand detected: {hand_orientation} hand with {len(landmarks)} landmarks")
        
        # After deskew, always use the mm/px derived from rectified A4 (not the full canvas size).
        if apply_perspective_correction and paper_mm_per_pixel is not None:
            scale_factor = float(paper_mm_per_pixel)
        
        # Step 3: Calculate measurements
        measurements = measurement_calculator.calculate_measurements(
            landmarks=landmarks,
            scale_factor=scale_factor,
            hand_orientation=hand_orientation
        )
        
        if not measurements:
            return AnalysisResponse(
                success=False,
                error="Failed to calculate measurements"
            )
        
        # Create visualization with overlays (use corrected image if available)
        vis_image = corrected_image if transform_matrix is not None else image
        paper_contour = paper_result.get("paper_contour")
        paper_box = paper_result.get("paper_box")
        
        # If deskewed, draw the detected A4 quad in corrected space (not full canvas borders)
        if apply_perspective_correction and paper_quad_corrected is not None:
            paper_box = np.array(paper_quad_corrected, dtype=np.int32)
            paper_contour = None
        
        visualization_image = visualizer.create_visualization(
            image=vis_image,
            landmarks=landmarks,
            paper_contour=paper_contour,
            paper_box=paper_box,
            perspective_corrected=apply_perspective_correction and transform_matrix is not None
        )
        
        # Prepare debug info (convert numpy types to Python native types)
        paper_width = paper_result.get("paper_width_px")
        paper_height = paper_result.get("paper_height_px")
        aspect_ratio = paper_result.get("aspect_ratio")
        
        debug_info = {
            "paper_width_px": float(paper_width) if paper_width is not None else None,
            "paper_height_px": float(paper_height) if paper_height is not None else None,
            "aspect_ratio": float(aspect_ratio) if aspect_ratio is not None else None,
            "image_width_px": int(image.shape[1]),
            "image_height_px": int(image.shape[0]),
            "deskew_applied": bool(deskew_applied_flag),
            "deskew_sanity": deskew_sanity,
        }
        
        # Merge debug images from paper detection with an extra stage showing the deskewed output
        debug_images = paper_result.get("debug_images") or {}
        if apply_perspective_correction and transform_matrix is not None:
            try:
                # downscale to keep response size reasonable
                img = corrected_image.copy()
                h, w = img.shape[:2]
                max_dim = 1400
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    img = cv2.resize(img, (int(w * scale), int(h * scale)))
                _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                debug_images["deskewed_a4"] = base64.b64encode(buf).decode("utf-8")
            except Exception:
                pass

        return AnalysisResponse(
            success=True,
            measurements=measurements,
            paper_detection_method=detection_method,
            scale_factor_mm_per_pixel=float(scale_factor),  # Ensure Python float, not numpy
            debug_info=debug_info,
            visualization_image=visualization_image,
            debug_images=debug_images
        )
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        return AnalysisResponse(
            success=False,
            error=f"Internal server error: {str(e)}"
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)


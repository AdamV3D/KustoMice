"""
Paper detection service for ArUco marker and edge detection
"""
import cv2
import numpy as np
import base64
from typing import Dict, Optional, Tuple
from itertools import combinations
from app.services.third_party_scanner import detect_paper_corners

# A4 paper dimensions in mm
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


class PaperDetector:
    """Detects paper in image using ArUco markers or edge detection"""
    
    def __init__(self):
        # Initialize ArUco detector
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self.aruco_params = cv2.aruco.DetectorParameters()
        
    def detect_paper(self, image: np.ndarray) -> Dict:
        """
        Detect paper in image and calculate scale factor
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dictionary with success status, scale factor, and detection method
        """
        # Try ArUco marker detection first
        aruco_result = self._detect_aruco_marker(image)
        if aruco_result["success"]:
            return aruco_result

        # Use the vendored third-party document scanner (opencv-document-scanner fork) next.
        # This is the primary path when no ArUco marker is present.
        scanner_result = detect_paper_corners(image)
        tp_debug_images = scanner_result.get("debug_images") or {}
        if scanner_result.get("success"):
            corners = scanner_result["corners"]
            # Normalize/validate/order like the rest of the system expects
            corners = self._order_points(corners)

            # Compute paper dimensions + A4-based scale factor (mm/px) from corners
            width_top = np.linalg.norm(corners[1] - corners[0])
            width_bottom = np.linalg.norm(corners[2] - corners[3])
            height_left = np.linalg.norm(corners[3] - corners[0])
            height_right = np.linalg.norm(corners[2] - corners[1])

            width_px = (width_top + width_bottom) / 2.0
            height_px = (height_left + height_right) / 2.0
            if width_px <= 0 or height_px <= 0:
                return {"success": False, "error": "Scanner pipeline produced invalid paper dimensions"}

            aspect_ratio = max(width_px, height_px) / max(min(width_px, height_px), 1e-6)
            a4_aspect_ratio = A4_HEIGHT_MM / A4_WIDTH_MM

            # Scale factor (mm/px): average width/height-derived estimates
            scale_factor_width = A4_WIDTH_MM / width_px
            scale_factor_height = A4_HEIGHT_MM / height_px
            # If the paper is landscape, swap which mm dimension corresponds to which px dimension
            if width_px > height_px:
                scale_factor_width = A4_HEIGHT_MM / width_px
                scale_factor_height = A4_WIDTH_MM / height_px
            scale_factor = float((scale_factor_width + scale_factor_height) / 2.0)

            debug_images = tp_debug_images
            # Keep our own debug images too (they help when scanner fails), but when scanner succeeds
            # we prioritize showing its stages.

            paper_contour_vis = corners.reshape(-1, 1, 2).astype(np.int32)

            return {
                "success": True,
                "scale_factor_mm_per_pixel": float(scale_factor),
                "method": "opencv_document_scanner_fork",
                "paper_width_px": float(width_px),
                "paper_height_px": float(height_px),
                "aspect_ratio": float(aspect_ratio),
                "paper_contour": paper_contour_vis,
                "paper_corners": corners,
                "paper_box": corners.astype(np.int32),
                "debug_images": debug_images,
            }
        
        # Fallback to edge detection (legacy). Kept as a safety net.
        edge_result = self._detect_paper_edges(image)
        # Always include third-party debug output (and error) so the frontend can verify
        # whether the third-party scanner ran and what it produced.
        try:
            edge_debug = edge_result.get("debug_images") or {}
            merged = dict(edge_debug)
            for k, v in (tp_debug_images or {}).items():
                merged.setdefault(k, v)
            # If the third-party scanner failed, surface the reason in a lightweight debug image.
            if not scanner_result.get("success") and scanner_result.get("error"):
                msg = f"TP scanner failed: {scanner_result.get('error')}"
                canvas = np.ones((180, 1200, 3), dtype=np.uint8) * 255
                cv2.putText(canvas, msg[:110], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(canvas, "Fell back to legacy edge detection.", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
                merged.setdefault("tp_scanner_error", base64.b64encode(buf).decode("utf-8"))
            edge_result["debug_images"] = merged
            edge_result["tp_scanner_success"] = bool(scanner_result.get("success"))
            if scanner_result.get("error"):
                edge_result["tp_scanner_error"] = scanner_result.get("error")
        except Exception:
            pass
        return edge_result
    
    def _detect_aruco_marker(self, image: np.ndarray) -> Dict:
        """
        Detect ArUco marker in image
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dictionary with detection results
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect ArUco markers
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, 
                self.aruco_dict, 
                parameters=self.aruco_params
            )
            
            if ids is None or len(ids) == 0:
                return {"success": False, "error": "No ArUco markers detected"}
            
            # Use the first detected marker
            marker_corners = corners[0][0]
            
            # Calculate marker size in pixels
            # ArUco markers are square, so we can use average of width and height
            marker_width_px = np.linalg.norm(marker_corners[0] - marker_corners[1])
            marker_height_px = np.linalg.norm(marker_corners[1] - marker_corners[2])
            marker_size_px = (marker_width_px + marker_height_px) / 2
            
            # Standard ArUco marker size (can be adjusted based on printed size)
            # Assuming 50mm marker (adjustable)
            marker_size_mm = 50.0
            
            # Calculate scale factor
            scale_factor = marker_size_mm / marker_size_px
            
            # Estimate paper dimensions from marker position
            # This is approximate - ideally marker should be in corner
            paper_width_px = image.shape[1]
            paper_height_px = image.shape[0]
            
            # Refine scale using paper dimensions if we can detect full paper
            # For now, use marker-based scale
            return {
                "success": True,
                "scale_factor_mm_per_pixel": scale_factor,
                "method": "aruco",
                "marker_size_px": marker_size_px
            }
            
        except Exception as e:
            return {"success": False, "error": f"ArUco detection failed: {str(e)}"}
    
    def _detect_paper_edges(self, image: np.ndarray) -> Dict:
        """
        Detect paper edges using proven scanner app pipeline:
        1. Convert to grayscale
        2. Gaussian blur
        3. Canny edge detection
        4. Find contours
        5. Select largest 4-point contour
        6. Approximate to quadrilateral
        
        Args:
            image: Input image in BGR format
            
        Returns:
            Dictionary with detection results
        """
        try:
            image_height, image_width = image.shape[:2]
            image_area = image_width * image_height
            
            # Step 1: Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Best-practice for document scanning: normalize illumination/contrast before edges.
            # This improves edge detection under shadows and uneven lighting.
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            
            # Additional best-practice: build a "white paper" mask to down-weight non-paper edges.
            # IMPORTANT: use *adaptive* thresholds (percentiles) so bright/shadowed corners aren't dropped.
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            s = hsv[:, :, 1].astype(np.float32) / 255.0
            v = hsv[:, :, 2].astype(np.float32) / 255.0

            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l = lab[:, :, 0].astype(np.float32) / 255.0
            a = lab[:, :, 1].astype(np.float32)
            b = lab[:, :, 2].astype(np.float32)
            chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2) / 128.0  # 0..~1+

            # Whiteness score: bright + low chroma + low saturation
            white_score = (1.2 * l) + (0.8 * v) - (1.2 * chroma) - (0.6 * s)
            # Robust threshold: take top ~15% as "white candidates", but never below a floor
            t = float(np.percentile(white_score, 85))
            t = max(t, 0.15)
            white_mask = (white_score >= t).astype(np.uint8) * 255

            # Cleanup
            white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
            white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

            # Keep only the largest connected component as the most likely paper region
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
            paper_mask = None
            if num_labels > 1:
                # ignore background label 0
                areas = stats[1:, cv2.CC_STAT_AREA]
                best_idx = int(np.argmax(areas)) + 1
                if int(stats[best_idx, cv2.CC_STAT_AREA]) >= int(image_area * 0.03):
                    paper_mask = (labels == best_idx).astype(np.uint8) * 255
                    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
            if paper_mask is None:
                paper_mask = white_mask.copy()

            # Step 2: Gaussian blur to reduce noise
            # Blur should be visible but not smear edges; for high-res photos, a slightly stronger blur helps.
            blurred = cv2.GaussianBlur(gray, (11, 11), sigmaX=3.0, sigmaY=3.0)
            
            # Try adaptive thresholding as alternative preprocessing
            # This can help with varying lighting conditions
            adaptive_thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Step 3: Canny edge detection
            # Try multiple threshold combinations for robustness
            edges = None
            best_edge_count = 0
            
            # Try regular Canny first
            for low_thresh in [50, 30, 20, 10]:
                for high_thresh in [150, 100, 80, 60]:
                    test_edges = cv2.Canny(blurred, low_thresh, high_thresh)
                    edge_pixels = np.sum(test_edges > 0)
                    if edge_pixels > best_edge_count:
                        edges = test_edges
                        best_edge_count = edge_pixels
                    if edge_pixels > image_area * 0.01:  # At least 1% of image
                        break
                if edges is not None and np.sum(edges > 0) > image_area * 0.01:
                    break
            
            # Also try Canny on adaptive threshold result
            if edges is None or best_edge_count < image_area * 0.005:
                for low_thresh in [30, 20, 10]:
                    for high_thresh in [100, 80, 60]:
                        test_edges = cv2.Canny(adaptive_thresh, low_thresh, high_thresh)
                        edge_pixels = np.sum(test_edges > 0)
                        if edge_pixels > best_edge_count:
                            edges = test_edges
                            best_edge_count = edge_pixels
            
            if edges is None:
                edges = cv2.Canny(blurred, 50, 150)
            
            # Dilate edges to connect broken lines (more aggressive)
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=2)  # Increased from 1 to 2
            # Stronger closing helps bridge gaps in paper edges
            close_kernel = np.ones((5, 5), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
            
            # Step 4: Find contours
            # RETR_LIST is common in document scanners: it keeps nested contours too,
            # and we select the best candidate via scoring.
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return {"success": False, "error": "No contours found"}
            
            # Step 5: Select largest 4-point contour
            # Use scanner app approach: sort by area, try multiple approximation methods, score candidates
            candidates = []
            a4_aspect = A4_HEIGHT_MM / A4_WIDTH_MM  # ≈ 1.414
            
            # Sort contours by area (largest first) - paper is usually one of the largest
            sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            # Check top 20 largest contours (paper should be in there)
            for contour in sorted_contours[:20]:
                area = cv2.contourArea(contour)
                
                # Basic area filter - paper should be significant portion of image
                if area < image_area * 0.02:  # At least 2% of image
                    continue
                if area > image_area * 0.98:  # Exclude image border
                    continue
                
                # Try multiple methods to get 4 corners
                corners = None
                approx = None
                method_used = None
                
                # Method 1: approxPolyDP with various epsilon values
                peri = cv2.arcLength(contour, True)
                for epsilon_factor in [0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.1, 0.15, 0.2]:
                    epsilon = epsilon_factor * peri
                    test_approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(test_approx) == 4:
                        approx = test_approx
                        corners = test_approx.reshape(4, 2).astype(np.float32)
                        method_used = 'approxPolyDP'
                        break
                
                # Method 2: If approxPolyDP didn't work, try convex hull then approximate
                if corners is None:
                    hull = cv2.convexHull(contour)
                    if len(hull) >= 4:
                        hull_peri = cv2.arcLength(hull, True)
                        for epsilon_factor in [0.05, 0.1, 0.15, 0.2]:
                            epsilon = epsilon_factor * hull_peri
                            test_approx = cv2.approxPolyDP(hull, epsilon, True)
                            if len(test_approx) == 4:
                                approx = test_approx
                                corners = test_approx.reshape(4, 2).astype(np.float32)
                                method_used = 'convexHull+approxPolyDP'
                                break
                
                # Method 3: Use minAreaRect to get rotated rectangle, then extract 4 corners
                if corners is None:
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    # Approximate the box to 4 points
                    box_contour = box.reshape(-1, 1, 2).astype(np.int32)
                    box_peri = cv2.arcLength(box_contour, True)
                    for epsilon_factor in [0.01, 0.02, 0.05]:
                        epsilon = epsilon_factor * box_peri
                        test_approx = cv2.approxPolyDP(box_contour, epsilon, True)
                        if len(test_approx) == 4:
                            approx = test_approx
                            corners = test_approx.reshape(4, 2).astype(np.float32)
                            method_used = 'minAreaRect'
                            break
                    # If approximation didn't work, use the box points directly
                    if corners is None:
                        corners = box.astype(np.float32)
                        approx = box.reshape(-1, 1, 2).astype(np.int32)
                        method_used = 'minAreaRect_direct'
                
                # If we have 4 corners, calculate properties and score
                if corners is not None and len(corners) == 4:
                    # Calculate dimensions
                    width_top = np.linalg.norm(corners[1] - corners[0])
                    width_bottom = np.linalg.norm(corners[2] - corners[3])
                    height_left = np.linalg.norm(corners[3] - corners[0])
                    height_right = np.linalg.norm(corners[2] - corners[1])
                    
                    avg_width = (width_top + width_bottom) / 2
                    avg_height = (height_left + height_right) / 2
                    
                    if avg_width > 0 and avg_height > 0:
                        aspect_ratio = max(avg_width, avg_height) / min(avg_width, avg_height)
                        
                        # Calculate rectangularity metrics
                        x, y, w, h = cv2.boundingRect(contour)
                        rect_area = w * h
                        extent = area / rect_area if rect_area > 0 else 0
                        
                        # Check if the approximated quad is convex (paper should be convex).
                        # The raw contour is often non-convex due to noise/hand overlap.
                        is_convex = cv2.isContourConvex(approx) if approx is not None else False
                        
                        # Calculate score based on multiple factors
                        score = 0.0
                        
                        # Area score (larger is better, but not too large)
                        if 0.1 <= area / image_area <= 0.8:
                            score += 30.0
                        elif 0.05 <= area / image_area <= 0.9:
                            score += 20.0
                        elif 0.02 <= area / image_area <= 0.95:
                            score += 10.0
                        
                        # Aspect ratio score (A4 is ~1.414)
                        if 1.2 <= aspect_ratio <= 1.6:
                            score += 30.0
                        elif 1.0 <= aspect_ratio <= 2.0:
                            score += 20.0
                        elif 0.8 <= aspect_ratio <= 2.5:
                            score += 10.0
                        
                        # Extent score (rectangularity)
                        if extent > 0.8:
                            score += 20.0
                        elif extent > 0.6:
                            score += 15.0
                        elif extent > 0.4:
                            score += 10.0
                        
                        # Convexity bonus
                        if is_convex:
                            score += 10.0
                        
                        # Border position score (prefer contours not at edges)
                        margin = min(image_width, image_height) * 0.05
                        if (x >= margin and y >= margin and 
                            x + w <= image_width - margin and 
                            y + h <= image_height - margin):
                            score += 10.0
                        elif (x >= margin/2 and y >= margin/2 and 
                              x + w <= image_width - margin/2 and 
                              y + h <= image_height - margin/2):
                            score += 5.0

                        # "Whiteness" score: paper should be predominantly white inside the contour.
                        # This remains robust to partial occlusion (hand on top).
                        contour_mask = np.zeros((image_height, image_width), dtype=np.uint8)
                        # Use the contour fill as a generous region; we compare against paper_mask (largest white component)
                        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
                        contour_area_px = int(np.sum(contour_mask > 0))
                        if contour_area_px > 0:
                            white_inside = int(np.sum((paper_mask > 0) & (contour_mask > 0)))
                            white_ratio = white_inside / float(contour_area_px)
                        else:
                            white_ratio = 0.0

                        if white_ratio >= 0.85:
                            score += 30.0
                        elif white_ratio >= 0.70:
                            score += 20.0
                        elif white_ratio >= 0.55:
                            score += 10.0
                        elif white_ratio < 0.35:
                            score -= 20.0
                        
                        # Only add if score is above threshold
                        if score >= 30.0:  # Minimum score threshold
                            candidates.append({
                                'contour': contour,
                                'approx': approx,
                                'area': area,
                                'extent': extent,
                                'aspect_ratio': aspect_ratio,
                                'corners': corners,
                                'score': score,
                                'method': method_used,
                                'is_convex': is_convex,
                                'white_ratio': float(white_ratio)
                            })
            
            # Sort candidates by score (highest first)
            valid_contours = sorted(candidates, key=lambda c: c['score'], reverse=True)
            
            # If no candidates found with scoring, use fallback: take largest contours and force 4-point approximation
            if not valid_contours:
                for contour in sorted_contours[:10]:  # Check top 10 largest
                    area = cv2.contourArea(contour)
                    if area < image_area * 0.01:  # At least 1% of image
                        continue
                    
                    # Try very aggressive approximation to force 4 points
                    peri = cv2.arcLength(contour, True)
                    for epsilon_factor in [0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
                        epsilon = epsilon_factor * peri
                        approx = cv2.approxPolyDP(contour, epsilon, True)
                        if len(approx) == 4:
                            corners = approx.reshape(4, 2).astype(np.float32)
                            x, y, w, h = cv2.boundingRect(contour)
                            rect_area = w * h
                            extent = area / rect_area if rect_area > 0 else 0
                            
                            # Calculate aspect ratio
                            width_top = np.linalg.norm(corners[1] - corners[0])
                            width_bottom = np.linalg.norm(corners[2] - corners[3])
                            height_left = np.linalg.norm(corners[3] - corners[0])
                            height_right = np.linalg.norm(corners[2] - corners[1])
                            avg_width = (width_top + width_bottom) / 2
                            avg_height = (height_left + height_right) / 2
                            
                            if avg_width > 0 and avg_height > 0 and w > 50 and h > 50:
                                aspect_ratio = max(avg_width, avg_height) / min(avg_width, avg_height)
                                # Accept if reasonable
                                if 0.5 <= aspect_ratio <= 3.0 and extent > 0.3:
                                    valid_contours.append({
                                        'contour': contour,
                                        'approx': approx,
                                        'area': area,
                                        'extent': extent,
                                        'aspect_ratio': aspect_ratio,
                                        'corners': corners,
                                        'score': 20.0,  # Lower score for fallback
                                        'method': 'fallback_approxPolyDP',
                                        'is_convex': cv2.isContourConvex(approx) if approx is not None else False
                                    })
                                break
                    
                    # Also try minAreaRect as fallback
                    if not valid_contours or len(valid_contours) == 0:
                        rect = cv2.minAreaRect(contour)
                        box = cv2.boxPoints(rect)
                        corners = box.astype(np.float32)
                        approx = box.reshape(-1, 1, 2).astype(np.int32)
                        x, y, w, h = cv2.boundingRect(contour)
                        rect_area = w * h
                        extent = area / rect_area if rect_area > 0 else 0
                        
                        if extent > 0.3 and w > 50 and h > 50:
                            width_top = np.linalg.norm(corners[1] - corners[0])
                            width_bottom = np.linalg.norm(corners[2] - corners[3])
                            height_left = np.linalg.norm(corners[3] - corners[0])
                            height_right = np.linalg.norm(corners[2] - corners[1])
                            avg_width = (width_top + width_bottom) / 2
                            avg_height = (height_left + height_right) / 2
                            
                            if avg_width > 0 and avg_height > 0:
                                aspect_ratio = max(avg_width, avg_height) / min(avg_width, avg_height)
                                if 0.5 <= aspect_ratio <= 3.0:
                                    valid_contours.append({
                                        'contour': contour,
                                        'approx': approx,
                                        'area': area,
                                        'extent': extent,
                                        'aspect_ratio': aspect_ratio,
                                        'corners': corners,
                                        'score': 15.0,  # Lower score for fallback
                                        'method': 'fallback_minAreaRect',
                                        'is_convex': cv2.isContourConvex(approx) if approx is not None else False
                                    })
                                break
                    if valid_contours:
                        break
            
            if not valid_contours:
                # Create debug images for troubleshooting (before returning error)
                debug_images = self._create_debug_images(
                    image, gray, blurred, edges, contours, valid_contours, None
                )
                return {
                    "success": False, 
                    "error": "No valid paper contours found. Try improving lighting or ensuring the paper edges are clearly visible.",
                    "debug_images": debug_images
                }
            
            # Select the best contour by score (highest score wins)
            best_contour_data = valid_contours[0]  # Already sorted by score
            
            paper_corners = best_contour_data['corners']
            paper_contour = best_contour_data['contour']
            
            # Order corners: top-left, top-right, bottom-right, bottom-left
            paper_corners = self._order_points(paper_corners)
            
            # Validate corners - check that they form a reasonable quadrilateral
            if len(paper_corners) != 4:
                return {"success": False, "error": f"Expected 4 corners but got {len(paper_corners)}"}
            
            # Check for duplicate or very close corners
            min_corner_distance = min(image_width, image_height) * 0.05  # At least 5% of image dimension
            for i in range(4):
                for j in range(i + 1, 4):
                    dist = np.linalg.norm(paper_corners[i] - paper_corners[j])
                    if dist < min_corner_distance:
                        return {
                            "success": False,
                            "error": f"Corners too close together (distance: {dist:.1f}px). Paper detection may have failed."
                        }
            
            # Validate ordered corners
            if np.any(np.isnan(paper_corners)) or np.any(np.isinf(paper_corners)):
                return {"success": False, "error": "Invalid corner coordinates (NaN or Inf). Paper detection may have failed."}
            
            # Create a contour from the 4 corners for visualization
            paper_contour_vis = paper_corners.reshape(-1, 1, 2).astype(np.int32)
            
            # Calculate dimensions from the corners (accounting for perspective)
            # Use average of opposite sides for width and height
            width_top = np.linalg.norm(paper_corners[1] - paper_corners[0])
            width_bottom = np.linalg.norm(paper_corners[2] - paper_corners[3])
            height_left = np.linalg.norm(paper_corners[3] - paper_corners[0])
            height_right = np.linalg.norm(paper_corners[2] - paper_corners[1])
            
            # Validate side lengths
            if width_top < 1.0 or width_bottom < 1.0 or height_left < 1.0 or height_right < 1.0:
                return {
                    "success": False,
                    "error": f"Invalid side lengths detected. Paper detection may have failed."
                }
            
            # Average dimensions
            width_px = (width_top + width_bottom) / 2
            height_px = (height_left + height_right) / 2
            
            # Validate dimensions - they must be positive and reasonable
            min_dimension = min(image_width, image_height) * 0.1  # At least 10% of image
            if width_px < min_dimension or height_px < min_dimension:
                return {
                    "success": False,
                    "error": f"Detected paper dimensions too small: {width_px:.1f} x {height_px:.1f} pixels. Paper detection may have failed."
                }
            
            # Check for degenerate cases (zero or near-zero dimensions)
            if width_px < 1.0 or height_px < 1.0 or np.isnan(width_px) or np.isnan(height_px) or np.isinf(width_px) or np.isinf(height_px):
                return {
                    "success": False,
                    "error": f"Invalid paper dimensions detected: {width_px:.1f} x {height_px:.1f} pixels. Paper detection may have failed."
                }
            
            # Determine orientation based on detected dimensions
            # Don't swap - preserve the actual orientation in the image
            if width_px > height_px:
                # Landscape orientation
                aspect_ratio = width_px / height_px if height_px > 0 else 0
            else:
                # Portrait orientation
                aspect_ratio = height_px / width_px if width_px > 0 else 0
            
            if aspect_ratio == 0 or np.isnan(aspect_ratio) or np.isinf(aspect_ratio):
                return {
                    "success": False,
                    "error": f"Invalid aspect ratio calculated: {aspect_ratio:.3f}. Paper detection may have failed."
                }
            
            a4_aspect_ratio = A4_HEIGHT_MM / A4_WIDTH_MM  # ≈ 1.414
            
            # Determine scale factor based on aspect ratio match
            if abs(aspect_ratio - a4_aspect_ratio) < 0.3 or abs(aspect_ratio - 1/a4_aspect_ratio) < 0.3:
                # Aspect ratio matches A4, use detected dimensions
                if width_px > height_px:
                    # Landscape
                    scale_factor_width = A4_WIDTH_MM / width_px if width_px > 0 else float('inf')
                    scale_factor_height = A4_HEIGHT_MM / height_px if height_px > 0 else float('inf')
                else:
                    # Portrait
                    scale_factor_width = A4_WIDTH_MM / width_px if width_px > 0 else float('inf')
                    scale_factor_height = A4_HEIGHT_MM / height_px if height_px > 0 else float('inf')
                
                # Check for invalid scale factors before averaging
                if np.isinf(scale_factor_width) or np.isinf(scale_factor_height) or np.isnan(scale_factor_width) or np.isnan(scale_factor_height):
                    return {
                        "success": False,
                        "error": f"Invalid scale factor calculated (division by zero). Paper dimensions: {width_px:.1f} x {height_px:.1f} pixels."
                    }
                
                # Use average for robustness
                scale_factor = (scale_factor_width + scale_factor_height) / 2
            else:
                # Aspect ratio doesn't match - use the dimension that's closer to expected A4 ratio
                if width_px > height_px:
                    # Landscape
                    expected_width_px = height_px * a4_aspect_ratio
                    if abs(width_px - expected_width_px) < abs(width_px - height_px / a4_aspect_ratio):
                        scale_factor = A4_WIDTH_MM / expected_width_px if expected_width_px > 0 else float('inf')
                    else:
                        scale_factor = A4_HEIGHT_MM / height_px if height_px > 0 else float('inf')
                else:
                    # Portrait
                    expected_height_px = width_px * a4_aspect_ratio
                    if abs(height_px - expected_height_px) < abs(height_px - width_px / a4_aspect_ratio):
                        scale_factor = A4_HEIGHT_MM / expected_height_px if expected_height_px > 0 else float('inf')
                    else:
                        scale_factor = A4_WIDTH_MM / width_px if width_px > 0 else float('inf')
            
            # Check for invalid scale factor before final validation
            if np.isinf(scale_factor) or np.isnan(scale_factor):
                return {
                    "success": False,
                    "error": f"Invalid scale factor calculated (inf or nan). Paper dimensions: {width_px:.1f} x {height_px:.1f} pixels."
                }
            
            # Sanity check: scale factor should be reasonable (between 0.01 and 1.0 mm/pixel)
            # Typical phone photos: 0.05-0.3 mm/pixel
            if scale_factor < 0.01 or scale_factor > 1.0:
                return {
                    "success": False,
                    "error": f"Calculated scale factor seems incorrect: {scale_factor:.6f} mm/pixel. Paper detection may have failed."
                }
            
            # Create debug images for troubleshooting
            debug_images = self._create_debug_images(
                image, gray, blurred, edges, contours, valid_contours, best_contour_data, white_mask=white_mask, paper_mask=paper_mask
            )
            
            return {
                "success": True,
                "scale_factor_mm_per_pixel": float(scale_factor),
                "method": "edge_detection",
                "paper_width_px": float(width_px),
                "paper_height_px": float(height_px),
                "aspect_ratio": float(aspect_ratio),
                "paper_contour": paper_contour_vis,  # For visualization (4 corners)
                "paper_corners": paper_corners,  # 4 corners for perspective transform
                "paper_box": paper_corners.astype(np.int32),  # For visualization
                "debug_images": debug_images
            }
            
        except Exception as e:
            # Try to create debug images even on error
            debug_images = {}
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                gray = clahe.apply(gray)
                blurred = cv2.GaussianBlur(gray, (11, 11), sigmaX=3.0, sigmaY=3.0)
                edges = cv2.Canny(blurred, 50, 150)
                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                debug_images = self._create_debug_images(
                    image, gray, blurred, edges, contours, [], None
                )
            except:
                pass
            return {
                "success": False, 
                "error": f"Edge detection failed: {str(e)}",
                "debug_images": debug_images
            }
    
    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """
        Order points in order: top-left, top-right, bottom-right, bottom-left
        
        Args:
            pts: Array of 4 points
            
        Returns:
            Ordered array of points
        """
        # Use the standard sum/diff heuristic (most robust for document corners).
        pts = np.array(pts, dtype=np.float32).reshape(4, 2)
        rect = np.zeros((4, 2), dtype=np.float32)

        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(-1)

        rect[0] = pts[np.argmin(s)]      # top-left
        rect[2] = pts[np.argmax(s)]      # bottom-right
        rect[1] = pts[np.argmin(diff)]   # top-right
        rect[3] = pts[np.argmax(diff)]   # bottom-left
        return rect
    
    def _create_debug_images(
        self,
        original: np.ndarray,
        gray: np.ndarray,
        blurred: np.ndarray,
        edges: np.ndarray,
        contours: list,
        valid_contours: list,
        best_contour: Optional[dict] = None,
        white_mask: Optional[np.ndarray] = None,
        paper_mask: Optional[np.ndarray] = None
    ) -> dict:
        """
        Create debug images showing each stage of paper detection
        
        Returns:
            Dictionary with base64 encoded debug images
        """
        debug_images = {}
        
        def image_to_base64(img: np.ndarray) -> str:
            """Convert numpy image to base64 string"""
            # Convert grayscale to BGR if needed
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return base64.b64encode(buffer).decode('utf-8')
        
        # 1. Original image
        debug_images['original'] = image_to_base64(original)
        
        # 2. Grayscale
        debug_images['grayscale'] = image_to_base64(gray)
        
        # 3. Blurred
        debug_images['blurred'] = image_to_base64(blurred)
        
        # 4. Edge detection
        debug_images['edges'] = image_to_base64(edges)

        # 4b. White mask (if available)
        if white_mask is not None:
            debug_images['white_mask'] = image_to_base64(white_mask)
        if paper_mask is not None:
            debug_images['paper_mask'] = image_to_base64(paper_mask)
        
        # 5. All contours (draw all contours found)
        contours_img = original.copy()
        cv2.drawContours(contours_img, contours, -1, (0, 255, 0), 2)
        # Add text showing count
        cv2.putText(contours_img, f"Found {len(contours)} contours", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        debug_images['all_contours'] = image_to_base64(contours_img)
        
        # 6. Valid contours (draw top 3 highest-scored candidates)
        valid_img = original.copy()
        if valid_contours:
            # Show top 3 candidates
            top_candidates = valid_contours[:3]
            colors = [(0, 255, 0), (255, 255, 0), (255, 165, 0)]  # Green, Yellow, Orange
            
            for i, vc in enumerate(top_candidates):
                color = colors[i] if i < len(colors) else (255, 255, 255)
                thickness = 4 if i == 0 else 3  # Thicker line for best candidate
                # Draw the approximated quad (less noisy than drawing the full contour)
                corners = vc['approx'].reshape(-1, 2).astype(np.float32)
                if corners.shape == (4, 2):
                    corners = self._order_points(corners)
                corners = corners.astype(np.int32)
                cv2.polylines(valid_img, [corners], isClosed=True, color=color, thickness=thickness)
                for j, corner in enumerate(corners):
                    cv2.circle(valid_img, tuple(corner), 10 if i == 0 else 8, color, -1)
                    cv2.putText(valid_img, str(j), (corner[0] + 12, corner[1]), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                # Add info text with score
                score = vc.get('score', 0)
                method = vc.get('method', 'unknown')
                is_convex = vc.get('is_convex', False)
                convex_text = " (convex)" if is_convex else ""
                white_ratio = vc.get('white_ratio', None)
                white_text = f", White={white_ratio:.2f}" if isinstance(white_ratio, (float, int)) else ""
                info = f"#{i+1}: Score={score:.1f}, Area={vc['area']:.0f}, Extent={vc['extent']:.2f}, AR={vc['aspect_ratio']:.2f}{white_text}{convex_text}"
                method_text = f"Method: {method}"
                cv2.putText(valid_img, info, (10, 30 + i * 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(valid_img, method_text, (10, 30 + i * 50 + 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Summary text
            summary_y = 30 + len(top_candidates) * 50 + 30
            cv2.putText(valid_img, f"Top {len(top_candidates)} of {len(valid_contours)} candidates (sorted by score)", 
                       (10, summary_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(valid_img, "Green = Best candidate, Yellow = 2nd, Orange = 3rd", 
                       (10, summary_y + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            cv2.putText(valid_img, "No valid contours found", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(valid_img, "Check: approxPolyDP, convexHull, minAreaRect methods", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        debug_images['valid_contours'] = image_to_base64(valid_img)
        
        # 7. Final detected paper (if found)
        if best_contour:
            final_img = original.copy()
            corners = best_contour['approx'].reshape(-1, 2).astype(np.float32)
            if corners.shape == (4, 2):
                corners = self._order_points(corners)
            corners = corners.astype(np.int32)
            cv2.polylines(final_img, [corners], isClosed=True, color=(0, 0, 255), thickness=5)
            for i, corner in enumerate(corners):
                cv2.circle(final_img, tuple(corner), 10, (0, 255, 255), -1)
                cv2.putText(final_img, str(i), (corner[0] + 15, corner[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            debug_images['detected_paper'] = image_to_base64(final_img)
        
        return debug_images


"""
Perspective correction service for dewarping images
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Dict


class PerspectiveCorrector:
    """Corrects perspective distortion in images"""
    
    def __init__(self):
        # A4 paper dimensions in mm
        self.A4_WIDTH_MM = 210.0
        self.A4_HEIGHT_MM = 297.0

    def _order_points_tl_tr_br_bl(self, pts: np.ndarray) -> np.ndarray:
        """
        Order 4 points as: top-left, top-right, bottom-right, bottom-left.
        Uses the standard sum/diff heuristic (robust for document corners).
        """
        pts = np.array(pts, dtype=np.float32).reshape(4, 2)
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(-1)

        rect[0] = pts[np.argmin(s)]      # top-left
        rect[2] = pts[np.argmax(s)]      # bottom-right
        rect[1] = pts[np.argmin(diff)]   # top-right
        rect[3] = pts[np.argmax(diff)]   # bottom-left
        return rect

    def _paper_area_ratio(self, ordered_pts: np.ndarray, image_shape: Tuple[int, int, int]) -> float:
        h, w = image_shape[:2]
        img_area = float(max(w * h, 1))
        poly = ordered_pts.reshape(-1, 1, 2).astype(np.float32)
        area = float(abs(cv2.contourArea(poly)))
        return area / img_area

    def _is_sane_deskew(
        self,
        image: np.ndarray,
        ordered_corners: np.ndarray,
        width_px_est: float,
        height_px_est: float,
        out_w_raw: int,
        out_h_raw: int,
        expected_aspect: float,
    ) -> Tuple[bool, Dict]:
        """
        Decide whether the computed deskew is sane.

        We reject cases where:
        - the detected quad is tiny or nearly the whole image (likely wrong)
        - the observed aspect ratio is wildly different from A4
        - the warped full-image bounding box explodes in size (extreme homography)
        """
        h, w = image.shape[:2]
        img_area = float(max(w * h, 1))
        out_area = float(max(out_w_raw * out_h_raw, 1))

        obs_ar = float(width_px_est / max(height_px_est, 1e-6))
        ar_ratio = float(max(obs_ar / expected_aspect, expected_aspect / max(obs_ar, 1e-6)))

        paper_area_ratio = float(self._paper_area_ratio(ordered_corners, image.shape))
        out_area_ratio = float(out_area / img_area)
        out_w_ratio = float(out_w_raw / max(w, 1))
        out_h_ratio = float(out_h_raw / max(h, 1))

        # Thresholds tuned to avoid "crazy" deskews while still allowing real perspective.
        # If you want stricter behavior, reduce these.
        limits = {
            "min_paper_area_ratio": 0.10,   # paper should occupy at least 10% of image
            "max_paper_area_ratio": 0.98,   # and not basically the whole image
            "max_aspect_ratio_multiplier": 1.9,  # how far from A4 aspect we allow (multiplicative)
            "max_out_area_ratio": 8.0,      # canvas should not blow up >8x
            "max_out_dim_ratio": 3.5,       # per-dimension blow-up limit
        }

        sane = True
        reasons = []

        if paper_area_ratio < limits["min_paper_area_ratio"]:
            sane = False
            reasons.append("paper_quad_too_small")
        if paper_area_ratio > limits["max_paper_area_ratio"]:
            sane = False
            reasons.append("paper_quad_too_large")
        if ar_ratio > limits["max_aspect_ratio_multiplier"]:
            sane = False
            reasons.append("paper_aspect_not_a4_like")
        if out_area_ratio > limits["max_out_area_ratio"]:
            sane = False
            reasons.append("warp_canvas_area_exploded")
        if max(out_w_ratio, out_h_ratio) > limits["max_out_dim_ratio"]:
            sane = False
            reasons.append("warp_canvas_dimension_exploded")

        metrics = {
            "paper_area_ratio": paper_area_ratio,
            "observed_aspect_ratio": obs_ar,
            "expected_aspect_ratio": float(expected_aspect),
            "aspect_ratio_multiplier": ar_ratio,
            "warp_out_w_raw": int(out_w_raw),
            "warp_out_h_raw": int(out_h_raw),
            "warp_out_area_ratio": out_area_ratio,
            "warp_out_w_ratio": out_w_ratio,
            "warp_out_h_ratio": out_h_ratio,
            "limits": limits,
            "reasons": reasons,
        }

        return sane, metrics

    def deskew_to_a4(
        self,
        image: np.ndarray,
        paper_corners: np.ndarray,
        max_dimension: int = 4000,
        padding: int = 10
    ) -> Dict:
        """
        Deskew image using detected paper corners and warp paper to true A4 aspect ratio.

        Key properties:
        - Produces a **metric-corrected** image: the paper becomes a true A4 rectangle in pixels.
        - Returns **mm_per_pixel** derived from the chosen A4 pixel size.
        - Warps the full image onto a padded canvas to avoid cropping.

        Returns:
            {
              "corrected_image": np.ndarray,
              "transform_matrix": np.ndarray,
              "paper_quad": np.ndarray,  # 4 points in corrected image space
              "paper_size_px": {"width": int, "height": int},
              "paper_size_mm": {"width": float, "height": float},
              "mm_per_pixel": float,
            }
        """
        if len(paper_corners) != 4:
            raise ValueError("paper_corners must have exactly 4 points")

        ordered = self._order_points_tl_tr_br_bl(paper_corners)

        # Estimate observed paper dimensions in the original image (pixels)
        width_px_est = float(max(
            np.linalg.norm(ordered[1] - ordered[0]),
            np.linalg.norm(ordered[2] - ordered[3]),
        ))
        height_px_est = float(max(
            np.linalg.norm(ordered[3] - ordered[0]),
            np.linalg.norm(ordered[2] - ordered[1]),
        ))

        if width_px_est <= 1.0 or height_px_est <= 1.0:
            raise ValueError("Degenerate paper dimensions detected; cannot deskew")

        # Decide portrait vs landscape by which A4 orientation best matches the observed aspect ratio
        obs_ar = width_px_est / height_px_est
        ar_portrait = self.A4_WIDTH_MM / self.A4_HEIGHT_MM
        ar_landscape = self.A4_HEIGHT_MM / self.A4_WIDTH_MM

        if abs(obs_ar - ar_landscape) < abs(obs_ar - ar_portrait):
            paper_w_mm = self.A4_HEIGHT_MM  # 297
            paper_h_mm = self.A4_WIDTH_MM   # 210
        else:
            paper_w_mm = self.A4_WIDTH_MM   # 210
            paper_h_mm = self.A4_HEIGHT_MM  # 297

        # Compute pixels-per-mm from both dimensions and average (robust)
        px_per_mm_w = width_px_est / paper_w_mm
        px_per_mm_h = height_px_est / paper_h_mm
        px_per_mm = float((px_per_mm_w + px_per_mm_h) / 2.0)
        if px_per_mm <= 0:
            raise ValueError("Invalid px_per_mm computed; cannot deskew")

        paper_w_px = int(round(paper_w_mm * px_per_mm))
        paper_h_px = int(round(paper_h_mm * px_per_mm))
        paper_w_px = max(paper_w_px, 100)
        paper_h_px = max(paper_h_px, 100)

        mm_per_pixel = float(paper_w_mm / paper_w_px)

        dst = np.array([
            [0, 0],
            [paper_w_px, 0],
            [paper_w_px, paper_h_px],
            [0, paper_h_px],
        ], dtype=np.float32)

        base_transform = cv2.getPerspectiveTransform(ordered, dst)

        # Warp full image onto a padded canvas (no cropping)
        h, w = image.shape[:2]
        img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32).reshape(-1, 1, 2)
        warped_img_corners = cv2.perspectiveTransform(img_corners, base_transform).reshape(-1, 2)

        min_x = float(np.floor(warped_img_corners[:, 0].min()))
        max_x = float(np.ceil(warped_img_corners[:, 0].max()))
        min_y = float(np.floor(warped_img_corners[:, 1].min()))
        max_y = float(np.ceil(warped_img_corners[:, 1].max()))

        out_w_raw = int(max_x - min_x + 2 * padding)
        out_h_raw = int(max_y - min_y + 2 * padding)
        out_w = out_w_raw
        out_h = out_h_raw
        out_w = max(out_w, 100)
        out_h = max(out_h, 100)

        translate = np.array([
            [1, 0, -min_x + padding],
            [0, 1, -min_y + padding],
            [0, 0, 1],
        ], dtype=np.float32)

        full_transform = translate @ base_transform

        # Sanity-check the warp before doing it. This prevents extreme deskew when corners are wrong.
        expected_aspect = float(paper_w_mm / paper_h_mm)
        sane, sanity_metrics = self._is_sane_deskew(
            image=image,
            ordered_corners=ordered,
            width_px_est=width_px_est,
            height_px_est=height_px_est,
            out_w_raw=out_w_raw,
            out_h_raw=out_h_raw,
            expected_aspect=expected_aspect,
        )
        if not sane:
            # Fall back: do not deskew. Return identity transform and the original image.
            identity = np.eye(3, dtype=np.float32)
            return {
                "corrected_image": image,
                "transform_matrix": identity,
                "paper_quad": ordered.astype(np.float32),
                "paper_size_px": {"width": int(round(width_px_est)), "height": int(round(height_px_est))},
                "paper_size_mm": {"width": float(paper_w_mm), "height": float(paper_h_mm)},
                "mm_per_pixel": float((paper_w_mm / width_px_est + paper_h_mm / height_px_est) / 2.0),
                "applied": False,
                "sanity": sanity_metrics,
            }

        # Limit maximum size to prevent memory issues
        if out_w > max_dimension or out_h > max_dimension:
            scale = float(max_dimension / max(out_w, out_h))
            out_w = int(out_w * scale)
            out_h = int(out_h * scale)
            scale_m = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], dtype=np.float32)
            full_transform = scale_m @ full_transform

            # Also scale the paper destination size consistently
            paper_w_px = int(paper_w_px * scale)
            paper_h_px = int(paper_h_px * scale)
            paper_w_px = max(paper_w_px, 50)
            paper_h_px = max(paper_h_px, 50)
            mm_per_pixel = float(paper_w_mm / paper_w_px)

        corrected = cv2.warpPerspective(
            image,
            full_transform,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        # Paper quad in corrected space
        paper_quad = cv2.perspectiveTransform(ordered.reshape(-1, 1, 2), full_transform).reshape(-1, 2)

        return {
            "corrected_image": corrected,
            "transform_matrix": full_transform,
            "paper_quad": paper_quad,
            "paper_size_px": {"width": int(paper_w_px), "height": int(paper_h_px)},
            "paper_size_mm": {"width": float(paper_w_mm), "height": float(paper_h_mm)},
            "mm_per_pixel": float(mm_per_pixel),
            "applied": True,
            "sanity": sanity_metrics,
        }
    
    def correct_perspective(
        self,
        image: np.ndarray,
        paper_corners: np.ndarray,
        target_dpi: int = 300
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Correct perspective distortion by warping paper to rectangle
        
        Args:
            image: Input image in BGR format
            paper_corners: 4 corners of paper (will be reordered based on actual orientation)
            target_dpi: Target resolution for output (affects output size)
            
        Returns:
            Tuple of (corrected_image, transform_matrix)
        """
        # Ensure paper_corners is properly shaped
        if len(paper_corners) != 4:
            raise ValueError("paper_corners must have exactly 4 points")
        
        paper_corners = np.array(paper_corners, dtype=np.float32).reshape(4, 2)
        
        # Detect actual orientation of paper in the image
        # First, find the actual corners based on image coordinates
        y_coords = paper_corners[:, 1]
        x_coords = paper_corners[:, 0]
        
        # Find corners by position in image
        # Top-left: smallest y, then smallest x among top points
        top_points = paper_corners[y_coords < np.median(y_coords)]
        if len(top_points) > 0:
            top_left = top_points[np.argmin(top_points[:, 0])]
        else:
            top_left = paper_corners[np.argmin(y_coords)]
        
        # Top-right: smallest y, then largest x among top points
        if len(top_points) > 0:
            top_right = top_points[np.argmax(top_points[:, 0])]
        else:
            # Find point with smallest y but largest x
            top_y = np.min(y_coords)
            top_candidates = paper_corners[np.abs(y_coords - top_y) < 5]
            top_right = top_candidates[np.argmax(top_candidates[:, 0])]
        
        # Bottom points
        bottom_points = paper_corners[y_coords > np.median(y_coords)]
        if len(bottom_points) > 0:
            bottom_left = bottom_points[np.argmin(bottom_points[:, 0])]
            bottom_right = bottom_points[np.argmax(bottom_points[:, 0])]
        else:
            # Find point with largest y
            bottom_y = np.max(y_coords)
            bottom_candidates = paper_corners[np.abs(y_coords - bottom_y) < 5]
            bottom_left = bottom_candidates[np.argmin(bottom_candidates[:, 0])]
            bottom_right = bottom_candidates[np.argmax(bottom_candidates[:, 0])]
        
        # Reconstruct ordered corners: top-left, top-right, bottom-right, bottom-left
        ordered_corners = np.array([
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ], dtype=np.float32)
        
        # Calculate dimensions from properly ordered corners
        width_top = np.linalg.norm(ordered_corners[1] - ordered_corners[0])
        width_bottom = np.linalg.norm(ordered_corners[2] - ordered_corners[3])
        height_left = np.linalg.norm(ordered_corners[3] - ordered_corners[0])
        height_right = np.linalg.norm(ordered_corners[2] - ordered_corners[1])
        
        avg_width = (width_top + width_bottom) / 2
        avg_height = (height_left + height_right) / 2
        
        # Use the actual detected dimensions to preserve the aspect ratio
        # Don't force A4 aspect ratio - just dewarp to a rectangle with the same proportions
        # The A4 dimensions are only used for scale factor calculation, not output size
        paper_width = int(avg_width)
        paper_height = int(avg_height)
        
        # Define destination points for the paper (centered in output)
        # Order: top-left, top-right, bottom-right, bottom-left
        # We'll place the paper in the center and calculate full image bounds
        paper_dst_points = np.array([
            [0, 0],  # Top-left
            [paper_width, 0],  # Top-right
            [paper_width, paper_height],  # Bottom-right
            [0, paper_height]  # Bottom-left
        ], dtype=np.float32)
        
        # Calculate perspective transform matrix
        transform_matrix = cv2.getPerspectiveTransform(ordered_corners, paper_dst_points)
        
        # Transform all 4 corners of the original image to determine output bounds
        image_height, image_width = image.shape[:2]
        image_corners = np.array([
            [0, 0],  # Top-left
            [image_width, 0],  # Top-right
            [image_width, image_height],  # Bottom-right
            [0, image_height]  # Bottom-left
        ], dtype=np.float32).reshape(-1, 1, 2)
        
        # Transform image corners
        transformed_corners = cv2.perspectiveTransform(image_corners, transform_matrix)
        transformed_corners = transformed_corners.reshape(-1, 2)
        
        # Calculate bounding box of transformed image
        min_x = int(np.floor(transformed_corners[:, 0].min()))
        max_x = int(np.ceil(transformed_corners[:, 0].max()))
        min_y = int(np.floor(transformed_corners[:, 1].min()))
        max_y = int(np.ceil(transformed_corners[:, 1].max()))
        
        # Calculate output dimensions (add padding to ensure nothing is cropped)
        output_width = max_x - min_x
        output_height = max_y - min_y
        
        # Add small padding to ensure nothing is cut off
        padding = 10
        output_width += padding * 2
        output_height += padding * 2
        
        # Adjust transform matrix to account for offset (translate to positive coordinates)
        translation_matrix = np.array([
            [1, 0, -min_x + padding],
            [0, 1, -min_y + padding],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Combine translation with perspective transform
        full_transform_matrix = translation_matrix @ transform_matrix
        
        # Ensure minimum size and reasonable maximum
        output_width = max(output_width, 100)
        output_height = max(output_height, 100)
        
        # Limit maximum size to prevent memory issues (e.g., 4K)
        max_dimension = 4000
        if output_width > max_dimension or output_height > max_dimension:
            scale = max_dimension / max(output_width, output_height)
            output_width = int(output_width * scale)
            output_height = int(output_height * scale)
            # Scale the transform matrix
            scale_matrix = np.array([
                [scale, 0, 0],
                [0, scale, 0],
                [0, 0, 1]
            ], dtype=np.float32)
            full_transform_matrix = scale_matrix @ full_transform_matrix
        
        # Apply perspective transform to entire image
        corrected_image = cv2.warpPerspective(
            image, 
            full_transform_matrix, 
            (output_width, output_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)  # White background
        )
        
        return corrected_image, full_transform_matrix
    
    def transform_landmarks(
        self,
        landmarks: list,
        transform_matrix: np.ndarray
    ) -> list:
        """
        Transform hand landmarks using perspective correction matrix
        
        Args:
            landmarks: List of landmark dictionaries with x, y coordinates
            transform_matrix: Perspective transform matrix
            
        Returns:
            List of transformed landmark dictionaries
        """
        transformed_landmarks = []
        
        for landmark in landmarks:
            # Create point in homogeneous coordinates
            point = np.array([[landmark["x"], landmark["y"]]], dtype=np.float32)
            point = np.array([point])
            
            # Apply perspective transform
            transformed_point = cv2.perspectiveTransform(point, transform_matrix)[0][0]
            
            transformed_landmarks.append({
                "x": float(transformed_point[0]),
                "y": float(transformed_point[1]),
                "z": landmark.get("z", 0.0),  # Keep z coordinate
                "normalized_x": landmark.get("normalized_x", 0.0),
                "normalized_y": landmark.get("normalized_y", 0.0),
                "normalized_z": landmark.get("normalized_z", 0.0)
            })
        
        return transformed_landmarks


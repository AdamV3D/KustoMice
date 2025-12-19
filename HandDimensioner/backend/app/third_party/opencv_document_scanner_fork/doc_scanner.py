"""
Vendored + adapted from: https://github.com/andrewdcampbell/OpenCV-Document-Scanner

We keep only the automatic detection pieces and avoid interactive matplotlib UI.
The core detection uses LSD line segment detection + quad heuristics.
"""

from __future__ import annotations

import itertools
import math
from typing import List, Tuple

import cv2
import numpy as np
from pylsd.lsd import lsd
from scipy.spatial import distance as dist

from .pyimagesearch import transform


class DocScanner:
    """Automatic document quad detector (no interactive mode)."""

    def __init__(self, min_quad_area_ratio: float = 0.25, max_quad_angle_range: float = 40.0):
        self.MIN_QUAD_AREA_RATIO = float(min_quad_area_ratio)
        self.MAX_QUAD_ANGLE_RANGE = float(max_quad_angle_range)

    def filter_corners(self, corners: List[Tuple[int, int]], min_dist: float = 20.0):
        """Filters corners that are within min_dist of others."""

        def predicate(representatives, corner):
            return all(dist.euclidean(representative, corner) >= min_dist for representative in representatives)

        filtered_corners = []
        for c in corners:
            if predicate(filtered_corners, c):
                filtered_corners.append(c)
        return filtered_corners

    def angle_between_vectors_degrees(self, u, v):
        """Returns the angle between two vectors in degrees."""
        return np.degrees(math.acos(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)))

    def get_angle(self, p1, p2, p3):
        """Angle between the segment p2->p1 and p2->p3 in degrees."""
        a = np.radians(np.array(p1))
        b = np.radians(np.array(p2))
        c = np.radians(np.array(p3))
        avec = a - b
        cvec = c - b
        return self.angle_between_vectors_degrees(avec, cvec)

    def angle_range(self, quad):
        """
        Range between max and min interior angles of quadrilateral.
        Input must be a numpy array with vertices ordered clockwise starting at top-left.
        """
        tl, tr, br, bl = quad
        ura = self.get_angle(tl[0], tr[0], br[0])
        ula = self.get_angle(bl[0], tl[0], tr[0])
        lra = self.get_angle(tr[0], br[0], bl[0])
        lla = self.get_angle(br[0], bl[0], tl[0])
        angles = [ura, ula, lra, lla]
        return float(np.ptp(angles))

    def get_corners(self, img_edges: np.ndarray):
        """
        Returns corners (x,y tuples) found in the input edge image.
        Input is expected to be Canny-filtered before calling.
        """
        lines = lsd(img_edges)
        corners = []

        if lines is not None:
            lines = lines.squeeze().astype(np.int32).tolist()
            horizontal_lines_canvas = np.zeros(img_edges.shape, dtype=np.uint8)
            vertical_lines_canvas = np.zeros(img_edges.shape, dtype=np.uint8)

            for line in lines:
                x1, y1, x2, y2, _ = line
                if abs(x2 - x1) > abs(y2 - y1):
                    (x1, y1), (x2, y2) = sorted(((x1, y1), (x2, y2)), key=lambda pt: pt[0])
                    cv2.line(
                        horizontal_lines_canvas,
                        (max(x1 - 5, 0), y1),
                        (min(x2 + 5, img_edges.shape[1] - 1), y2),
                        255,
                        2,
                    )
                else:
                    (x1, y1), (x2, y2) = sorted(((x1, y1), (x2, y2)), key=lambda pt: pt[1])
                    cv2.line(
                        vertical_lines_canvas,
                        (x1, max(y1 - 5, 0)),
                        (x2, min(y2 + 5, img_edges.shape[0] - 1)),
                        255,
                        2,
                    )

            # Horizontal: connected components -> bounding boxes -> final lines -> endpoints as corners
            contours, _ = cv2.findContours(horizontal_lines_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = sorted(contours, key=lambda c: cv2.arcLength(c, True), reverse=True)[:2]
            horizontal_lines_canvas = np.zeros(img_edges.shape, dtype=np.uint8)
            for contour in contours:
                contour = contour.reshape((contour.shape[0], contour.shape[2]))
                min_x = int(np.amin(contour[:, 0], axis=0) + 2)
                max_x = int(np.amax(contour[:, 0], axis=0) - 2)
                left_y = int(np.average(contour[contour[:, 0] == min_x][:, 1]))
                right_y = int(np.average(contour[contour[:, 0] == max_x][:, 1]))
                cv2.line(horizontal_lines_canvas, (min_x, left_y), (max_x, right_y), 1, 1)
                corners.append((min_x, left_y))
                corners.append((max_x, right_y))

            # Vertical: connected components -> bounding boxes -> final lines -> endpoints as corners
            contours, _ = cv2.findContours(vertical_lines_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = sorted(contours, key=lambda c: cv2.arcLength(c, True), reverse=True)[:2]
            vertical_lines_canvas = np.zeros(img_edges.shape, dtype=np.uint8)
            for contour in contours:
                contour = contour.reshape((contour.shape[0], contour.shape[2]))
                min_y = int(np.amin(contour[:, 1], axis=0) + 2)
                max_y = int(np.amax(contour[:, 1], axis=0) - 2)
                top_x = int(np.average(contour[contour[:, 1] == min_y][:, 0]))
                bottom_x = int(np.average(contour[contour[:, 1] == max_y][:, 0]))
                cv2.line(vertical_lines_canvas, (top_x, min_y), (bottom_x, max_y), 1, 1)
                corners.append((top_x, min_y))
                corners.append((bottom_x, max_y))

            # Where horizontal and vertical overlap are also corners
            corners_y, corners_x = np.where(horizontal_lines_canvas + vertical_lines_canvas == 2)
            corners += list(zip(corners_x.tolist(), corners_y.tolist()))

        corners = self.filter_corners(corners)
        return corners

    def is_valid_contour(self, cnt, im_w: int, im_h: int):
        return (
            len(cnt) == 4
            and cv2.contourArea(cnt) > im_w * im_h * self.MIN_QUAD_AREA_RATIO
            and self.angle_range(cnt) < self.MAX_QUAD_ANGLE_RANGE
        )

    def get_contour(self, rescaled_image_bgr: np.ndarray) -> np.ndarray:
        """
        Returns (4,2) float32 corners in rescaled image coordinates.
        """
        MORPH = 9
        CANNY = 84

        im_h, im_w, _ = rescaled_image_bgr.shape

        gray = cv2.cvtColor(rescaled_image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH, MORPH))
        dilated = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

        edged = cv2.Canny(dilated, 0, CANNY)
        test_corners = self.get_corners(edged)

        approx_contours = []

        if len(test_corners) >= 4:
            quads = []
            for quad in itertools.combinations(test_corners, 4):
                points = np.array(quad, dtype=np.float32)
                points = transform.order_points(points)
                points = np.array([[p] for p in points], dtype="int32")
                quads.append(points)

            quads = sorted(quads, key=cv2.contourArea, reverse=True)[:5]
            quads = sorted(quads, key=self.angle_range)

            approx = quads[0]
            if self.is_valid_contour(approx, im_w, im_h):
                approx_contours.append(approx)

        # Fallback: contour-based on the edged image
        cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
        for c in cnts:
            approx = cv2.approxPolyDP(c, 80, True)
            if self.is_valid_contour(approx, im_w, im_h):
                approx_contours.append(approx)
                break

        if not approx_contours:
            # whole image fallback
            screen_cnt = np.array([[[im_w, 0]], [[im_w, im_h]], [[0, im_h]], [[0, 0]]], dtype=np.float32)
        else:
            screen_cnt = max(approx_contours, key=cv2.contourArea).astype(np.float32)

        return screen_cnt.reshape(4, 2).astype(np.float32)



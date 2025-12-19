"""
Third-party document scanner integration.

We vendor a maintained OpenCV "document scanner" implementation (scanner-style pipeline)
and use it as our primary paper corner detector.
"""

from __future__ import annotations

from typing import Dict
import base64

import cv2
import numpy as np

from app.third_party.opencv_document_scanner_fork.doc_scanner import DocScanner
from app.third_party.opencv_document_scanner_fork.pyimagesearch import imutils, transform


def _img_to_b64(img: np.ndarray, quality: int = 85) -> str:
    if img is None:
        return ""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")


def detect_paper_corners(image_bgr: np.ndarray, rescaled_height: int = 500) -> Dict:
    """
    Detect paper corners using the vendored third-party doc-scanner implementation.

    Returns:
      {
        "success": bool,
        "corners": np.ndarray(4,2) float32 in original image coords,
        "debug_images": {...}
      }
    """
    debug: Dict[str, str] = {}
    try:
        if image_bgr is None or image_bgr.size == 0:
            return {"success": False, "error": "Empty image", "debug_images": debug}

        orig = image_bgr.copy()
        ratio = orig.shape[0] / float(rescaled_height)
        rescaled = imutils.resize(orig, height=int(rescaled_height))

        scanner = DocScanner()  # automatic only
        quad_small = scanner.get_contour(rescaled)  # (4,2) in rescaled coords

        # order points (upstream helper)
        quad_small = transform.order_points(np.array(quad_small, dtype=np.float32))
        quad_orig = (quad_small * float(ratio)).astype(np.float32)

        # Debug views
        vis = rescaled.copy()
        cv2.polylines(vis, [quad_small.astype(np.int32)], True, (0, 0, 255), 5)
        debug["tp_scanner_detected_quad"] = _img_to_b64(vis)

        try:
            warped = transform.four_point_transform(orig, quad_orig)
            debug["tp_scanner_warped"] = _img_to_b64(warped)
        except Exception:
            pass

        return {"success": True, "corners": quad_orig, "debug_images": debug}
    except Exception as e:
        return {"success": False, "error": str(e), "debug_images": debug}



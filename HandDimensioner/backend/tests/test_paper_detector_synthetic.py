import unittest
import numpy as np
import cv2

from app.services.paper_detector import PaperDetector


class TestPaperDetectorSynthetic(unittest.TestCase):
    def test_detect_paper_on_simple_white_rectangle(self):
        # Create a synthetic image with a white rectangle on dark background
        img_h, img_w = 900, 1200
        image = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        image[:] = (25, 25, 25)

        # White "paper" rectangle (slight rotation by perspective-ish quad via polygon)
        quad = np.array([
            [150, 120],
            [1050, 160],
            [1000, 780],
            [120, 740],
        ], dtype=np.int32)
        cv2.fillConvexPoly(image, quad, (245, 245, 245))

        # Add a "hand-like" blob to add clutter
        cv2.ellipse(image, (650, 450), (220, 140), 10, 0, 360, (80, 80, 80), -1)

        detector = PaperDetector()
        result = detector.detect_paper(image)

        self.assertTrue(result.get("success"), msg=f"Detection failed: {result.get('error')}")
        self.assertIn("paper_corners", result)
        corners = np.array(result["paper_corners"], dtype=np.float32).reshape(4, 2)
        self.assertEqual(corners.shape, (4, 2))

        # Scale factor should be in a reasonable range for this synthetic image
        mm_per_px = float(result["scale_factor_mm_per_pixel"])
        self.assertGreater(mm_per_px, 0.001)
        self.assertLess(mm_per_px, 5.0)


if __name__ == "__main__":
    unittest.main()





import unittest
import numpy as np
import cv2

from app.services.perspective_corrector import PerspectiveCorrector


class TestPerspectiveCorrector(unittest.TestCase):
    def test_deskew_to_a4_returns_mm_per_pixel_and_paper_quad(self):
        # Create a synthetic image with a "paper" quadrilateral
        img_h, img_w = 800, 1200
        image = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        image[:] = (30, 30, 30)

        # Simulated paper corners (rough perspective)
        paper_corners = np.array([
            [150, 180],   # tl
            [1050, 140],  # tr
            [1100, 650],  # br
            [120, 700],   # bl
        ], dtype=np.float32)

        # Draw paper for visual sanity (not used by the algorithm here)
        cv2.fillConvexPoly(image, paper_corners.astype(np.int32), (245, 245, 245))

        corrector = PerspectiveCorrector()
        result = corrector.deskew_to_a4(image=image, paper_corners=paper_corners)

        self.assertIn("corrected_image", result)
        self.assertIn("transform_matrix", result)
        self.assertIn("paper_quad", result)
        self.assertIn("mm_per_pixel", result)

        corrected = result["corrected_image"]
        self.assertIsInstance(corrected, np.ndarray)
        self.assertGreater(corrected.shape[0], 50)
        self.assertGreater(corrected.shape[1], 50)

        paper_quad = result["paper_quad"]
        self.assertEqual(paper_quad.shape, (4, 2))

        mm_per_pixel = float(result["mm_per_pixel"])
        self.assertGreater(mm_per_pixel, 0.0)
        self.assertLess(mm_per_pixel, 5.0)  # sanity upper bound

        # mm_per_pixel should match mm/px computed from returned paper size
        paper_size_px = result["paper_size_px"]
        paper_size_mm = result["paper_size_mm"]
        self.assertIn("width", paper_size_px)
        self.assertIn("width", paper_size_mm)

        expected_mm_per_pixel = float(paper_size_mm["width"]) / float(paper_size_px["width"])
        self.assertAlmostEqual(mm_per_pixel, expected_mm_per_pixel, places=6)

    def test_deskew_to_a4_rejects_extreme_warp(self):
        img_h, img_w = 800, 1200
        image = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        image[:] = (30, 30, 30)

        # Intentionally wrong / extreme quad (nearly collinear + spans beyond plausible paper)
        paper_corners = np.array([
            [50, 50],
            [1150, 20],
            [2000, 780],   # outside image to force extreme transform
            [20, 760],
        ], dtype=np.float32)

        corrector = PerspectiveCorrector()
        result = corrector.deskew_to_a4(image=image, paper_corners=paper_corners)

        self.assertIn("applied", result)
        self.assertFalse(bool(result["applied"]))
        self.assertIn("sanity", result)
        self.assertIsInstance(result["sanity"], dict)
        self.assertIn("reasons", result["sanity"])

        # When rejected, corrected_image is the original image
        corrected = result["corrected_image"]
        self.assertEqual(corrected.shape, image.shape)


if __name__ == "__main__":
    unittest.main()





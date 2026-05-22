import cv2
import numpy as np

from birds_eye import (
    warp_to_birds_eye, warp_back, get_default_warp_points
)
from roi_mask import detect_edges
from polynomial_lanes import (
    find_lane_pixels, fit_polynomials, is_reasonable_fit, draw_lane_area, 
    PolynomialSmoother
)

class LaneDetector:
    """
    Each call to detect() returns polynomial coefficients
    for left and right lanes
    and a function to draw the overlay on a frame
    """

    def __init__(self, alpha=0.2):
        self.smoother = PolynomialSmoother(alpha=alpha)

    def detect(self, frame):
        height, width = frame.shape[:2]
        src, dst = get_default_warp_points(width, height)

        edges = detect_edges(frame)
        warped_edges, _ = warp_to_birds_eye(edges, src, dst)
        leftx, lefty, rightx, righty = find_lane_pixels(warped_edges)
        left_fit, right_fit = fit_polynomials(leftx, lefty, rightx, righty)

        if not is_reasonable_fit(left_fit):
            left_fit = None
        if not is_reasonable_fit(right_fit):
            right_fit = None

        left_fit, right_fit = self.smoother.update(left_fit, right_fit)

        return LaneResult(
            left_fit=left_fit,
            right_fit=right_fit,
            warped_shape=warped_edges.shape,
            src=src,
            dst=dst,
        )
    
class LaneResult:
    """Single detection call output."""

    def __init__(self, left_fit, right_fit, warped_shape, src, dst):
        self.left_fit = left_fit
        self.right_fit = right_fit
        self.warped_shape = warped_shape
        self.src = src
        self.dst = dst

    @property
    def has_both_lanes(self):
        return self.left_fit is not None and self.right_fit is not None
    
    def lane_x_at(self, side, y):
        """Compute Lane X pos at a given y"""

        fit = self.left_fit if side == "left" else self.right_fit
        if fit is None:
            return None
        
        a, b, c = fit
        return a * y * y + b * y + c

    def draw_on(self, frame, alpha=0.5):
        """Draw the lane area overlay"""

        warped_overlay = draw_lane_area(
            self.warped_shape,
            self.left_fit, self.right_fit
        )

        overlay, _ = warp_back(warped_overlay, self.src, self.dst)
        return cv2.addWeighted(frame, 1.0, overlay, alpha, 0)
    
    
import cv2
import numpy as np
from birds_eye import warp_to_birds_eye, warp_back, get_default_warp_points
from roi_mask import detect_edges

class PolynomialSmoother:
    """Exponential moving average smoother for polynomial coefficients."""

    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.left = None
        self.right = None

    def update(self, left_fit, right_fit):
        if left_fit is not None:
            self.left = (
                left_fit if self.left is None
                else self.alpha * left_fit + (1 - self.alpha) * self.left
            )
        if right_fit is not None:
            self.right = (
                right_fit if self.right is None
                else self.alpha * right_fit + (1 - self.alpha) * self.right
            )
        return self.left, self.right

def find_lane_pixels(warp_edges, n_windows=9, margin=80, min_pixels=50):
    """Use sliding windows to find lane pixels in  a warped binary image."""
    height, width = warp_edges.shape

    bottom_half = warp_edges[height // 2:, :]
    histogram = np.sum(bottom_half, axis=0)

    midpoint = width // 2
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    window_height = height // n_windows


    #find all  nonzero pixels
    nonzero = warp_edges.nonzero()
    nonzero_y = np.array(nonzero[0])
    nonzero_x = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base

    left_lane_inds = []
    right_lane_inds = []

    for window in range(n_windows):
        #window boundaries (y: bottom -> up)
        win_y_low = height - (window + 1) * window_height
        win_y_high = height - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left = (
            (nonzero_y >= win_y_low) & (nonzero_y < win_y_high) &
            (nonzero_x >= win_xleft_low) & (nonzero_x < win_xleft_high)
        ).nonzero()[0]

        good_right = (
            (nonzero_y >= win_y_low) & (nonzero_y < win_y_high) &
            (nonzero_x >= win_xright_low) & (nonzero_x < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left)
        right_lane_inds.append(good_right)

        if len(good_left) > min_pixels:
            leftx_current = int(np.mean(nonzero_x[good_left]))
            
        if len(good_right) > min_pixels:
                rightx_current = int(np.mean(nonzero_x[good_right]))
    
    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    leftx = nonzero_x[left_lane_inds]
    lefty = nonzero_y[left_lane_inds]
    rightx = nonzero_x[right_lane_inds]
    righty = nonzero_y[right_lane_inds]

    return leftx, lefty, rightx, righty


def fit_polynomials(leftx, lefty, rightx, righty):
    """Fit a 2nd-degree polynomial to each lane: x = a*y² + b*y + c."""
    left_fit = None
    right_fit = None

    if len(leftx) > 0:
        left_fit = np.polyfit(lefty, leftx, 2)
    if len(rightx) > 0:
        right_fit = np.polyfit(righty, rightx, 2)

    return left_fit, right_fit

def is_reasonable_fit(fit):
    """Reject fits with extreme curvature (likely garbage)."""
    if fit is None:
        return False
    a, b, c = fit
    if abs(a) > 0.005:
        return False
    return True

def draw_lane_area(warped_shape, left_fit, right_fit):
    """Draw a filled lane area on a blank warped-shaped image."""
    height, width = warped_shape
    overlay = np.zeros((height, width, 3), dtype=np.uint8)

    if left_fit is None or right_fit is None:
        return overlay
    
    plot_y = np.linspace(0, height - 1, height)
    left_x = left_fit[0] * plot_y ** 2 + left_fit[1] * plot_y + left_fit[2]
    right_x = right_fit[0] * plot_y ** 2 + right_fit[1] * plot_y + right_fit[2]

    #Build a polygon from the two curves
    pts_left = np.array([np.transpose(np.vstack([left_x, plot_y]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_x, plot_y])))])
    pts = np.hstack((pts_left, pts_right)).astype(np.int32)

    cv2.fillPoly(overlay, pts, (0,255,0))

    #also draw the curves themselves more boldly
    for i in range(len(plot_y) - 1):
        cv2.line(overlay,
                 (int(left_x[i]), int(plot_y[i])),
                 (int(left_x[i + 1]), int(plot_y[i + 1])),
                 (255, 0, 0), 8)
        
        cv2.line(overlay,
                 (int(right_x[i]), int(plot_y[i])),
                 (int(right_x[i + 1]), int(plot_y[i + 1])),
                 (0, 0, 255), 8)
    return overlay      


def detect_curved_lanes(frame, smoother=None):
    """Full curve-aware pipeline: returns frame with lane area drawn."""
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

    if smoother is not None:
        left_fit, right_fit = smoother.update(left_fit, right_fit)
    
    warped_overlay = draw_lane_area(warped_edges.shape, left_fit, right_fit)
    overlay, _ = warp_back(warped_overlay, src, dst)

    result = cv2.addWeighted(frame, 0.8, overlay, 0.5, 0)
    return result

if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    result = detect_curved_lanes(image)
    cv2.imshow("Curved lanes", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

import cv2
import numpy as np
from roi_mask import detect_edges, get_roi_vertices, region_of_interest
from hough_lines import detect_line_segments
from sklearn.linear_model import RANSACRegressor

def separate_lane_segments(lines):
    """Seperate lines per side by looking its slope"""
    left_segments = []
    right_segments = []

    if lines is None:
        return left_segments, right_segments

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if x2 - x1 == 0: #skip vertical lines
            continue
        
        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.2: #skip near-horizontal segments
            continue
        if slope < 0.5:
            left_segments.append((slope, x1, y1, x2, y2))
        else:
            right_segments.append((slope, x1, y1, x2, y2))

    return left_segments, right_segments

def average_segments_to_line(segments, use_ransac=True):
    """Fit a single line through all segments endpoints"""
    if len(segments) == 0:
        return None

    xs = []
    ys = []
    for slope, x1 ,y1, x2, y2 in segments:
        xs.extend([x1, x2])
        ys.extend([y1, y2])

    xs = np.array(xs)
    ys = np.array(ys)

    if use_ransac and len(xs) >= 4:
        try:
            ransac = RANSACRegressor(
                min_samples=2,
                residual_threshold=10, #pixel tolerance
                max_trials=100,
                random_state=42
            )
            ransac.fit(xs.reshape(-1, 1), ys)
            slope = ransac.estimator_.coef_[0]
            intercept = ransac.estimator_.intercept_
            return slope, intercept
        except Exception:
            #RANSAC can fail if no consensus is found, fall back to polyfit
            pass


    #fallback: simple least squares
    slope, intercept = np.polyfit(xs, ys, 1)
    return slope, intercept


def line_from_equation(slope, intercept, y_bottom, y_top):
    if slope is None or abs(slope) < 1e-3:
        return None
    
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    
    return x_bottom, y_bottom, x_top, y_top

def get_lane_lines(image, hough_lines):
    """Compute the two lane lines"""
    height = image.shape[0]
    y_bottom = height
    y_top = int(height * 0.6)  # roughly where the road meets the horizon

    left_segments, right_segments = separate_lane_segments(hough_lines)

    lane_lines = []

    left_fit = average_segments_to_line(left_segments)
    if left_fit is not None:
        slope, intercept = left_fit
        line = line_from_equation(slope, intercept, y_bottom, y_top)
        if line is not None:
            lane_lines.append(line)

    right_fit = average_segments_to_line(right_segments)
    if right_fit is not None:
        slope, intercept = right_fit
        line = line_from_equation(slope, intercept, y_bottom, y_top)
        if line is not None:
            lane_lines.append(line)

    return lane_lines


def draw_lane_lines(image, lane_lines, color=(0, 255, 0), thickness=10):
    """Draw lane lines"""
    overlay = np.zeros_like(image)
    for x1, y1, x2, y2 in lane_lines:
        cv2.line(overlay, (x1, y1), (x2, y2), color, thickness)
    return overlay


if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    edges = detect_edges(image)
    vertices = get_roi_vertices(image)
    masked_edges = region_of_interest(edges, vertices)
    hough_lines = detect_line_segments(masked_edges)

    lane_lines = get_lane_lines(image, hough_lines)
    overlay = draw_lane_lines(image, lane_lines)
    result = cv2.addWeighted(image, 0.8, overlay, 1.0, 0)

    cv2.imshow("Lane lines", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
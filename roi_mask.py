import cv2
import numpy as np

def region_of_interest (image, vertices):
    """Apply mask, keep ROI."""
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(image, mask)

def detect_edges(image, use_color_filter=True):
    """Run -> grayscale -> blur -> Canny edge detection."""
    if use_color_filter:
        from color_filter import filter_lane_colors
        image = filter_lane_colors(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    return edges

def get_roi_vertices(image):
    """Returns the polygon for the given image."""
    height, width = image.shape[:2]
    return np.array([[(50,height),
    (width // 2 - 70, height // 2 + 70),
    (width // 2 + 70, height // 2 + 70),
    (width - 50 , height)]
    ], dtype = np.int32)

if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    edges = detect_edges(image)
    vertices = get_roi_vertices(image)
    masked_edges = region_of_interest(edges, vertices)

    cv2.imshow("Masked Edges", masked_edges)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
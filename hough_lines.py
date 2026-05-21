import cv2
import numpy as np
from roi_mask import detect_edges, get_roi_vertices, region_of_interest

def detect_line_segments(masked_edges):
    """Run Probabilistic Hough Transform"""
    lines = cv2.HoughLinesP(
        masked_edges,
        rho = 1, # distance resolution
        theta = np.pi / 180, # angle resolution in radians (1 degree)
        threshold = 30, # minimum votes to be a line
        minLineLength = 20, #min line length
        maxLineGap = 20 #max gap between segments to link
    )
    return lines

def draw_lines(image, lines, color=(0, 255, 0), thickness=5):
    """Draw line segments"""
    overlay = np.zeros_like(image) #black canvas same size as image
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(overlay, (x1, y1), (x2, y2), color, thickness)
    return overlay

if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    edges = detect_edges(image)
    vertices = get_roi_vertices(image)
    masked_edges = region_of_interest(edges, vertices)
    lines = detect_line_segments(masked_edges)
    line_overlay = draw_lines(image, lines)

    blended = cv2.addWeighted(image, 0.8, line_overlay, 1.0, 0)

    cv2.imshow("Lane line segments", blended)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
import cv2
import numpy as np

def filter_lane_colors(image):
    """Keep only white and yellow pixels; else becomes black."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    white_lower = np.array([0, 0, 200])
    white_upper = np.array([179, 30, 255])
    white_mask = cv2.inRange(hsv, white_lower, white_upper)

    yellow_lower = np.array([15, 80, 100])
    yellow_upper = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

    # Combine two masks
    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)

    filtered = cv2.bitwise_and(image, image, mask=combined_mask)

    return filtered

if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    filtered = filter_lane_colors(image)

    combined = np.hstack((image, filtered))
    combined = cv2.resize(combined, None, fx=0.6, fy=0.6)
    cv2.imshow("Original | Color filtered", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
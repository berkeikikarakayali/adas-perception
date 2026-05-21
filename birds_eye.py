import cv2
import numpy as np
from roi_mask import detect_edges

def get_default_warp_points(width, height):
    """Return reasonable (src, dst) for the given resolution."""
    if (width, height) == (960, 540):
        src = np.float32([[200, 540], [760, 540], [560, 350], [400, 350]])
        dst = np.float32([[200, 540], [760, 540], [760, 0], [200, 0]])
    elif (width, height) == (1280, 720):
        src = np.float32([[260, 680], [1050, 680], [740, 460], [550, 460]])
        dst = np.float32([[320, 720], [960, 720], [960, 0], [320, 0]])
    else:
        # Fallback: scale the 960x540 points proportionally
        sx, sy = width / 960, height / 540
        src = np.float32([[200*sx, 540*sy], [760*sx, 540*sy],
                          [560*sx, 350*sy], [400*sx, 350*sy]])
        dst = np.float32([[200*sx, 540*sy], [760*sx, 540*sy],
                          [760*sx, 0],     [200*sx, 0]])
    return src, dst

def warp_to_birds_eye(image, src, dst):
    """Warp: camera view to top-down view"""
    height, width = image.shape[:2]
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, M, (width, height), flags=cv2.INTER_LINEAR)
    return warped, M

def warp_back(image, src, dst):
    """Inverse warp: from top-down to camera view"""
    height, width = image.shape[:2]
    M_inv = cv2.getPerspectiveTransform(dst, src)  # swapped: dst→src
    unwarped = cv2.warpPerspective(image, M_inv, (width, height), flags=cv2.INTER_LINEAR)
    return unwarped, M_inv

if __name__ == "__main__":
    image = cv2.imread("test_frame.jpg")
    height, width = image.shape[:2]
    src, dst = get_default_warp_points(width, height)

    edges = detect_edges(image)  # color-filtered, blurred, Canny
    warped_edges, _ = warp_to_birds_eye(edges, src, dst)

    edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    warped_3ch = cv2.cvtColor(warped_edges, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((edges_3ch, warped_3ch))
    combined = cv2.resize(combined, None, fx=0.6, fy=0.6)
    cv2.imshow("Edges | Warped edges", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

"""Quick sanity check that the imported lane module works."""

import cv2
from lane_detector import LaneDetector


cap = cv2.VideoCapture("test_videos/challenge.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read frame")
else:
    lane = LaneDetector(frame)
    result = lane.detect(frame)
    print(f"Left fit:  {result.left_fit}")
    print(f"Right fit: {result.right_fit}")
    print(f"Both lanes detected: {result.has_both_lanes}")

    if result.has_both_lanes:
        # Where is the left lane at the bottom of the image?
        bottom_y = frame.shape[0] - 1
        print(f"At y={bottom_y}: "
              f"left x={result.lane_x_at('left', bottom_y):.0f}, "
              f"right x={result.lane_x_at('right', bottom_y):.0f}")

    annotated = result.draw_on(frame)
    cv2.imwrite("lane_test_output.jpg", annotated)
    print("Saved lane_test_output.jpg")
"""Quick sanity check that the imported lane module works."""

import cv2
from polynomial_lanes import detect_curved_lanes, PolynomialSmoother


cap = cv2.VideoCapture("test_videos/third_video.mp4")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read frame")
else:
    print(f"Frame shape: {frame.shape}")
    smoother = PolynomialSmoother()
    result = detect_curved_lanes(frame, smoother=smoother)
    cv2.imwrite("lane_test_output.jpg", result)
    print("Saved lane_test_output.jpg — open to verify lane detection ran")
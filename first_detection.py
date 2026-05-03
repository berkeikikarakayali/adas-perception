from ultralytics import YOLO
import time

print("Loading model....")
model = YOLO("yolov8m.pt")
print("Model loaded.")


import urllib.request
url = "https://ultralytics.com/images/bus.jpg"
urllib.request.urlretrieve(url, "test_image.jpg")


print("Warming up GPU...")
_ = model("test_image.jpg", verbose=False)

print("Running real inference...")
start = time.time()
results = model("test_image.jpg", verbose=False)
elapsed = time.time() - start
print(f"Inference time: {elapsed * 1000:.1f} ms")
print(f"Theoretical max FPS: {1 / elapsed:.1f}")


result = results[0]
print(f"\nDetected {len(result.boxes)} objects:")
for box in result.boxes:
    cls_id = int(box.cls[0])
    cls_name = model.names[cls_id]
    confidence = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f" {cls_name}: {confidence:.2%} at ({x1:.0f},{y1:.0f}) to ({x2:.0f},{y2:.0f})")

annotated = result.plot() 
import cv2
cv2.imwrite("test_image_annotated.jpg", annotated)
print("\nSaved annotated image to test_image_annotated.jpg")
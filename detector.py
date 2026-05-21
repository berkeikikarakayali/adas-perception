from ultralytics import YOLO

# class ids
DRIVING_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}

class Detector:
    def __init__(self, model_name="yolov8l.pt", conf_threshold=0.4):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.classes = list(DRIVING_CLASSES.keys())

    def detect(self, frame):
        """Run detection on a single BGR frame."""

        results = self.model(
            frame,
            classes= self.classes,
            conf = self.conf_threshold,
            verbose = False,
        )

        detectors = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            detectors.append({
                "cls_id": cls_id,
                "cls_name": DRIVING_CLASSES.get(cls_id, "unknown"),
                "conf": float(box.conf[0]),
                "xyxy": tuple(int(v) for v in box.xyxy[0].tolist()),
            })
        return detectors
    
    def warmup(self, frame):
        _ = self.model(frame, verbose=False)

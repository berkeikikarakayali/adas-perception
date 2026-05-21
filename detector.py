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
    def __init__(self, model_name="yolov8l.pt", conf_threshold=0.4, use_tracking=True):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.classes = list(DRIVING_CLASSES.keys())
        self.use_tracking = use_tracking

    def detect(self, frame):
        """Run detection on a single BGR frame."""

        if self.use_tracking:
            results = self.model.track(
                frame,
                classes=self.classes,
                conf=self.conf_threshold,
                tracker="bytetrack.yaml",
                persist=True,  # keep tracker state across calls
                verbose=False,
            )
        else:
            results = self.model(
                frame,
                classes=self.classes,
                conf=self.conf_threshold,
                verbose=False,
            )

        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            det = {
                "cls_id": cls_id,
                "cls_name": DRIVING_CLASSES.get(cls_id, "unknown"),
                "conf": float(box.conf[0]),
                "xyxy": tuple(int(v) for v in box.xyxy[0].tolist()),
            }
            # Add track_id when tracking is on
            if self.use_tracking and box.id is not None:
                det["track_id"] = int(box.id[0])
            else:
                det["track_id"] = None
            detections.append(det)
        return detections
    
    def warmup(self, frame):
        if self.use_tracking:
            _ = self.model.track(frame, persist=True, verbose=False)
        else:
            _ = self.model(frame, verbose=False)

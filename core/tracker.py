from ultralytics import YOLO

class VehicleTracker:
    def __init__(self, model_version="yolov8s.pt", tracker_config="bytetrack.yaml"):
        self.model = YOLO(model_version)
        self.tracker_config = tracker_config
        # 2:car, 3:motorcycle, 5:bus, 7:truck
        self.classes = [2, 3, 5, 7] 

    def track(self, frame, conf=0.25, device='mps'):
        # Fallback to cpu if mps not working well, but mostly it works
        try:
            results = self.model.track(
                frame,
                persist=True,
                classes=self.classes,
                tracker=self.tracker_config,
                conf=conf,
                device=device,
                verbose=False
            )
        except Exception:
            results = self.model.track(
                frame,
                persist=True,
                classes=self.classes,
                tracker=self.tracker_config,
                conf=conf,
                device='cpu',
                verbose=False
            )
        return results[0]

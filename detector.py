from ultralytics import YOLO

LABELS_OF_INTEREST = {"person", "backpack", "handbag", "suitcase", "bottle"}

_model = None


def load_model(path="models/yolov8n.pt"):
    global _model
    _model = YOLO(path)
    return _model


def detect(frame):
    if _model is None:
        raise RuntimeError("Call load_model() before detect()")
    results = _model(frame, verbose=False)[0]
    detections = []
    for box in results.boxes:
        label = _model.names[int(box.cls)]
        if label not in LABELS_OF_INTEREST:
            continue
        conf = float(box.conf)
        bbox = box.xyxy[0].tolist()
        detections.append({"label": label, "conf": conf, "bbox": bbox})
    return detections

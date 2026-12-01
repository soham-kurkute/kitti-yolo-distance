"""Thin wrapper around an Ultralytics YOLOv8 model that keeps only cars."""
from __future__ import annotations

from dataclasses import dataclass

from ultralytics import YOLO

COCO_CAR = 2  # class id of "car" in the COCO label set YOLOv8 was trained on


@dataclass
class Detection:
    box: tuple      # (x1, y1, x2, y2)
    score: float


class CarDetector:
    def __init__(self, weights: str = "yolov8m.pt", conf: float = 0.05, imgsz: int = 1280):
        # A low conf threshold keeps weak detections so we can draw the full
        # precision-recall curve; the operating point is chosen later.
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz

    def __call__(self, image_path) -> list[Detection]:
        res = self.model.predict(str(image_path), conf=self.conf, imgsz=self.imgsz,
                                 classes=[COCO_CAR], verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        return [Detection(tuple(map(float, b)), float(s)) for b, s in zip(boxes, scores)]

"""Ultralytics YOLO wrapper focused exclusively on Phase 1 vehicle detection."""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import VEHICLE_CLASS_MAP, DetectionConfig
from src.exceptions import (
    DependencyMissingError,
    InvalidMediaError,
    ModelLoadError,
)
from src.schemas import BoundingBox, FrameAnalysisResult, VehicleDetection


class VehicleDetector:
    """Detects Car, Motorcycle, Bus, and Truck objects using Ultralytics YOLO."""

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self.config = config or DetectionConfig()
        self._model = self._load_model(self.config.model_name)

    @staticmethod
    def _load_model(model_name: str):
        """Import Ultralytics lazily and initialize the requested YOLO weights."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DependencyMissingError(
                "Ultralytics is not installed. Run: python -m pip install ultralytics"
            ) from exc

        try:
            return YOLO(model_name)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO model '{model_name}': {exc}"
            ) from exc

    def _active_class_ids(self, selected_classes: Tuple[str, ...]) -> List[int]:
        """Map user-selected vehicle class names back to COCO class IDs."""
        selected_set = set(selected_classes)
        return [
            class_id
            for class_id, label in VEHICLE_CLASS_MAP.items()
            if label in selected_set
        ]

    def detect(
        self,
        frame_bgr: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> FrameAnalysisResult:
        """Run YOLO inference on a single BGR image/frame and return filtered vehicle detections."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise InvalidMediaError("Input frame is empty or not a valid image array.")

        active_config = config or self.config
        if active_config.model_name != self.config.model_name:
            self._model = self._load_model(active_config.model_name)
            self.config = active_config

        height, width = frame_bgr.shape[:2]
        target_class_ids = self._active_class_ids(active_config.selected_classes)
        if not target_class_ids:
            return FrameAnalysisResult.from_detections([], 0.0, (height, width))

        start_time = time.perf_counter()
        results = self._model.predict(
            source=frame_bgr,
            conf=active_config.confidence_threshold,
            iou=active_config.iou_threshold,
            imgsz=active_config.image_size,
            classes=target_class_ids,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        print("YOLO RAW PREDICTIONS:", [(int(box.cls[0]), float(box.conf[0])) for box in results[0].boxes])
        detections = self._parse_results(
            results=results,
            frame_width=width,
            frame_height=height,
            allowed_class_ids=set(target_class_ids),
        )
        return FrameAnalysisResult.from_detections(
            detections=detections,
            inference_time_ms=elapsed_ms,
            image_shape=(height, width),
        )

    @staticmethod
    def _parse_results(
        results,
        frame_width: int,
        frame_height: int,
        allowed_class_ids: set,
    ) -> List[VehicleDetection]:
        """Extract and clamp bounding boxes for allowed vehicle classes only."""
        detections: List[VehicleDetection] = []
        if not results:
            return detections

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for coords, conf, raw_cls_id in zip(xyxy_list, conf_list, cls_list):
            class_id = int(raw_cls_id)
            if class_id not in allowed_class_ids:
                continue

            class_name = VEHICLE_CLASS_MAP.get(class_id)
            if class_name is None:
                continue

            # Use half-open pixel bounds, matching NumPy crops [y1:y2, x1:x2].
            x1 = max(0, min(frame_width, int(np.floor(coords[0]))))
            y1 = max(0, min(frame_height, int(np.floor(coords[1]))))
            x2 = max(0, min(frame_width, int(np.ceil(coords[2]))))
            y2 = max(0, min(frame_height, int(np.ceil(coords[3]))))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                VehicleDetection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )

        # Sort highest confidence first for cleaner display in tables.
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections

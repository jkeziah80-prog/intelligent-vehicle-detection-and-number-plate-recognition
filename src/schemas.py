"""Typed data models shared across detection, visualization, and UI layers."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import VEHICLE_CLASSES


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box in (x1, y1, x2, y2) format."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class PlateDetection:
    """Phase 2 number plate localization and OCR recognition output for a vehicle."""

    bbox: Optional[BoundingBox] = None
    detection_confidence: float = 0.0
    detector_backend: str = "none"  # "yolo", "opencv_fallback", or "none"
    raw_text: str = ""
    recognized_text: str = ""
    ocr_confidence: float = 0.0
    status: str = "Plate Not Detected"  # "Recognized", "Uncertain", "Plate Not Detected", "OCR Failed"
    error_message: Optional[str] = None
    source_cropped_rgb: Optional[np.ndarray] = None
    cropped_rgb: Optional[np.ndarray] = None
    preprocessed_rgb: Optional[np.ndarray] = None

    @property
    def has_plate(self) -> bool:
        return self.bbox is not None

    @property
    def is_recognized(self) -> bool:
        return self.status == "Recognized" and bool(self.recognized_text)


@dataclass(frozen=True)
class VehicleDetection:
    """Single detected vehicle instance in a frame or image."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    # Populated in Phase 2 when plate recognition is enabled; None in Phase 1.
    plate_data: Optional[PlateDetection] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to a serializable dictionary for Phase 1 UI tables and export."""
        return {
            "Class": self.class_name,
            "Confidence": round(self.confidence, 4),
            "Confidence (%)": f"{self.confidence * 100:.1f}%",
            "BBox (x1, y1, x2, y2)": f"({self.bbox.x1}, {self.bbox.y1}, {self.bbox.x2}, {self.bbox.y2})",
            "Width (px)": self.bbox.width,
            "Height (px)": self.bbox.height,
        }

    def to_plate_dict(self, vehicle_index: int) -> Dict[str, Any]:
        """Convert vehicle + Phase 2 plate/OCR result into a table row."""
        plate = self.plate_data
        plate_text = (
            plate.recognized_text
            if plate and plate.recognized_text
            else ("Unreadable" if plate and plate.has_plate else "Not Detected")
        )
        ocr_conf = (
            f"{plate.ocr_confidence * 100:.1f}%"
            if plate and plate.ocr_confidence > 0
            else "—"
        )
        detector_label = (
            "YOLO"
            if plate and plate.detector_backend == "yolo"
            else ("OpenCV Fallback" if plate and plate.detector_backend == "opencv_fallback" else "—")
        )
        return {
            "#": vehicle_index,
            "Vehicle Class": self.class_name,
            "Vehicle Conf.": f"{self.confidence * 100:.1f}%",
            "Plate Status": plate.status if plate else "Plate Not Detected",
            "Recognized Plate Number": plate_text,
            "OCR Conf.": ocr_conf,
            "Plate Detector": detector_label,
        }


def empty_class_counts() -> Dict[str, int]:
    """Return a zero-initialized count dictionary for all vehicle categories."""
    return {vehicle_class: 0 for vehicle_class in VEHICLE_CLASSES}


def compute_class_counts(detections: List[VehicleDetection]) -> Dict[str, int]:
    """Count detections per vehicle category."""
    counts = empty_class_counts()
    for detection in detections:
        if detection.class_name in counts:
            counts[detection.class_name] += 1
        else:
            counts[detection.class_name] = 1
    return counts


@dataclass
class FrameAnalysisResult:
    """Detection results and counts for a single image or video frame."""

    detections: List[VehicleDetection] = field(default_factory=list)
    total_count: int = 0
    class_counts: Dict[str, int] = field(default_factory=empty_class_counts)
    inference_time_ms: float = 0.0
    image_shape: Tuple[int, int] = (0, 0)  # (height, width)

    @classmethod
    def from_detections(
        cls,
        detections: List[VehicleDetection],
        inference_time_ms: float = 0.0,
        image_shape: Tuple[int, int] = (0, 0),
    ) -> "FrameAnalysisResult":
        """Build a FrameAnalysisResult directly from a list of detections."""
        return cls(
            detections=detections,
            total_count=len(detections),
            class_counts=compute_class_counts(detections),
            inference_time_ms=inference_time_ms,
            image_shape=image_shape,
        )


@dataclass
class VideoAnalysisSummary:
    """Aggregate statistics across a processed video."""

    total_frames: int
    processed_frames: int
    fps: float
    duration_seconds: float
    frame_stride: int
    output_video_path: str
    output_mime_type: str
    codec_used: str
    peak_total_vehicles: int
    average_vehicles_per_frame: float
    total_frame_detections: int
    peak_class_counts: Dict[str, int]
    total_class_detections: Dict[str, int]
    average_inference_ms: float
    per_frame_counts: List[Dict[str, Any]] = field(default_factory=list)

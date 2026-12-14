"""Centralized configuration for Phase 1 Vehicle Object Detection."""

from dataclasses import dataclass
from typing import Dict, Tuple


# COCO class IDs mapped to display labels for the 4 target vehicle categories.
VEHICLE_CLASS_MAP: Dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

VEHICLE_CLASSES: Tuple[str, ...] = ("Car", "Motorcycle", "Bus", "Truck")

# Distinct BGR colors for OpenCV drawing (Blue, Green, Red).
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Car": (235, 165, 37),         # Bright blue-cyan
    "Motorcycle": (68, 198, 16),   # Emerald green
    "Bus": (0, 149, 255),          # Warm orange
    "Truck": (180, 65, 230),       # Vivid magenta-purple
}

# Matching HEX colors for Streamlit UI badges and charts.
CLASS_COLORS_HEX: Dict[str, str] = {
    "Car": "#25A5EB",
    "Motorcycle": "#10C644",
    "Bus": "#FF9500",
    "Truck": "#E641B4",
}

AVAILABLE_YOLO_MODELS: Dict[str, str] = {
    "yolov8n.pt": "YOLOv8 Nano (Fastest, lightweight)",
    "yolov8s.pt": "YOLOv8 Small (Balanced speed & accuracy)",
    "yolo11n.pt": "YOLO11 Nano (Modern, fast)",
    "yolo11s.pt": "YOLO11 Small (Higher accuracy)",
}

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = ("jpg", "jpeg", "png", "webp", "bmp")
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = ("mp4", "avi", "mov", "mkv")

# Phase 2: Number Plate Detection & OCR visualization colors.
PLATE_BBOX_COLOR_BGR: Tuple[int, int, int] = (0, 225, 255)   # Crisp yellow-gold
PLATE_BBOX_COLOR_HEX: str = "#FFE100"
DEFAULT_PLATE_MODEL_PATH: str = "weights/license_plate_detector.pt"
OCR_ALLOWLIST: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass(frozen=True)
class DetectionConfig:
    """Runtime settings for YOLO vehicle object detection."""

    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    image_size: int = 640
    selected_classes: Tuple[str, ...] = VEHICLE_CLASSES
    # Phase 2 integration flag (kept disabled in Phase 1).
    enable_plate_recognition: bool = False


@dataclass(frozen=True)
class PlateRecognitionConfig:
    """Runtime settings for Phase 2 number plate detection, preprocessing, and OCR."""

    plate_model_path: str = DEFAULT_PLATE_MODEL_PATH
    plate_confidence_threshold: float = 0.25
    plate_iou_threshold: float = 0.45
    plate_image_size: int = 640
    use_opencv_fallback: bool = True
    ocr_languages: Tuple[str, ...] = ("en",)
    ocr_confidence_threshold: float = 0.20
    ocr_gpu: bool = False
    # Keep the extracted preview tight around the plate detector's box.
    crop_padding_ratio: float = 0.02
    # Add modest side margins for edge characters without much vertical bodywork.
    crop_padding_x_ratio: float = 0.05
    crop_padding_y_ratio: float = 0.02
    # Phase 2 video can scan all visible vehicles instead of waiting for a
    # boundary event from the separate crossing workflow.
    scan_all_visible_vehicles: bool = False
    # Run OCR on sampled video frames while continuing plate detection every frame.
    ocr_frame_stride: int = 1

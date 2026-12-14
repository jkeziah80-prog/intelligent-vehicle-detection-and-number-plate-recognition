"""Phase 1 Vehicle Object Detection package."""

from src.config import (
    AVAILABLE_YOLO_MODELS,
    CLASS_COLORS_BGR,
    CLASS_COLORS_HEX,
    DEFAULT_PLATE_MODEL_PATH,
    PLATE_BBOX_COLOR_BGR,
    PLATE_BBOX_COLOR_HEX,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_MAP,
    DetectionConfig,
    PlateRecognitionConfig,
)
from src.detector import VehicleDetector
from src.exceptions import (
    DependencyMissingError,
    InvalidMediaError,
    ModelLoadError,
    OCRError,
    PlateDetectionError,
    VehicleDetectionError,
    VideoProcessingError,
)
from src.ocr_engine import OCRResult, PlateOCREngine
from src.pipeline import VehiclePipeline
from src.plate_detector import PlateCandidate, PlateDetector
from src.plate_processor import PlateImageProcessingOutput, PlateRecognizer
from src.schemas import (
    BoundingBox,
    FrameAnalysisResult,
    PlateDetection,
    VehicleDetection,
    VideoAnalysisSummary,
)
from src.visualizer import VehicleVisualizer

__all__ = [
    "AVAILABLE_YOLO_MODELS",
    "BoundingBox",
    "CLASS_COLORS_BGR",
    "CLASS_COLORS_HEX",
    "DEFAULT_PLATE_MODEL_PATH",
    "DependencyMissingError",
    "DetectionConfig",
    "FrameAnalysisResult",
    "InvalidMediaError",
    "ModelLoadError",
    "OCRError",
    "OCRResult",
    "PLATE_BBOX_COLOR_BGR",
    "PLATE_BBOX_COLOR_HEX",
    "PlateCandidate",
    "PlateDetection",
    "PlateDetectionError",
    "PlateDetector",
    "PlateImageProcessingOutput",
    "PlateOCREngine",
    "PlateRecognitionConfig",
    "PlateRecognizer",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "VEHICLE_CLASSES",
    "VEHICLE_CLASS_MAP",
    "VehicleDetection",
    "VehicleDetectionError",
    "VehicleDetector",
    "VehiclePipeline",
    "VehicleVisualizer",
    "VideoAnalysisSummary",
    "VideoProcessingError",
]

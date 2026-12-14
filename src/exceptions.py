"""Custom exception hierarchy for the Vehicle Detection System."""


class VehicleDetectionError(Exception):
    """Base exception for all vehicle detection system errors."""


class DependencyMissingError(VehicleDetectionError):
    """Raised when a required third-party library is not installed."""


class ModelLoadError(VehicleDetectionError):
    """Raised when the YOLO model fails to load or initialize."""


class InvalidMediaError(VehicleDetectionError):
    """Raised when an uploaded image or video is invalid, empty, or unreadable."""


class VideoProcessingError(VehicleDetectionError):
    """Raised when OpenCV encounters an error reading or encoding a video."""


class PlateDetectionError(VehicleDetectionError):
    """Raised when the number plate detector fails to load or run."""


class OCRError(VehicleDetectionError):
    """Raised when the OCR engine fails to initialize or process a plate crop."""

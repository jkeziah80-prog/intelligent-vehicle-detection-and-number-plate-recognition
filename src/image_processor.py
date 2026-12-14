"""OpenCV-based image decoding, validation, and detection processing."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import SUPPORTED_IMAGE_EXTENSIONS, DetectionConfig
from src.exceptions import InvalidMediaError
from src.pipeline import VehiclePipeline
from src.schemas import FrameAnalysisResult
from src.visualizer import VehicleVisualizer


@dataclass
class ImageProcessingOutput:
    """Container holding original RGB image, annotated RGB image, PNG bytes, and counts."""

    original_rgb: np.ndarray
    annotated_rgb: np.ndarray
    annotated_png_bytes: bytes
    result: FrameAnalysisResult


def validate_image_filename(filename: str) -> None:
    """Validate that an uploaded image file has a supported extension."""
    if "." not in filename:
        raise InvalidMediaError(f"Image file '{filename}' has no extension.")
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(SUPPORTED_IMAGE_EXTENSIONS)
        raise InvalidMediaError(
            f"Unsupported image format '.{ext}'. Supported formats: {supported}."
        )


def decode_image_bytes(image_bytes: bytes, filename: str = "upload.jpg") -> np.ndarray:
    """Decode raw uploaded bytes into an OpenCV BGR image array."""
    validate_image_filename(filename)
    if not image_bytes:
        raise InvalidMediaError("Uploaded image file is empty.")

    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise InvalidMediaError(
            f"Could not decode '{filename}'. The file may be corrupted or not a valid image."
        )
    return image_bgr


def encode_image_png(image_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image into PNG bytes for downloading."""
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise InvalidMediaError("Failed to encode annotated image as PNG.")
    return encoded.tobytes()


def process_image(
    image_bytes: bytes,
    filename: str,
    pipeline: VehiclePipeline,
    config: DetectionConfig | None = None,
) -> ImageProcessingOutput:
    """Decode an uploaded image, detect vehicles, draw bounding boxes, and return results."""
    image_bgr = decode_image_bytes(image_bytes, filename=filename)
    annotated_bgr, result = pipeline.analyze_frame(
        frame_bgr=image_bgr,
        config=config,
        draw_hud=False,
    )
    return ImageProcessingOutput(
        original_rgb=VehicleVisualizer.bgr_to_rgb(image_bgr),
        annotated_rgb=VehicleVisualizer.bgr_to_rgb(annotated_bgr),
        annotated_png_bytes=encode_image_png(annotated_bgr),
        result=result,
    )

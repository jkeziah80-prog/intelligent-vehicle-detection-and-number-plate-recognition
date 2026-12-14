"""Phase 2 orchestrator for image-based number plate detection, preprocessing, and OCR."""

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np
import cv2

from src.config import DetectionConfig, PlateRecognitionConfig
from src.exceptions import DependencyMissingError
from src.image_processor import decode_image_bytes, encode_image_png
from src.ocr_engine import PlateOCREngine
from src.plate_detector import PlateCandidate, PlateDetector
from src.plate_preprocessor import crop_plate_region, preprocess_plate_for_ocr
from src.schemas import (
    BoundingBox,
    FrameAnalysisResult,
    PlateDetection,
    VehicleDetection,
)
from src.visualizer import VehicleVisualizer


MIN_PLATE_CROP_WIDTH = 48
MIN_PLATE_CROP_HEIGHT = 14
# Admit mildly soft source crops for multi-frame OCR consensus; stronger blur still fails.
MIN_PLATE_CROP_SHARPNESS = 180.0


def _has_plate_character_pattern(plate_bgr: np.ndarray) -> bool:
    """Require several plate-sized glyph components before keeping an unreadable box."""
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if width < 18 or height < 8:
        return False
    for threshold_type in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, binary = cv2.threshold(
            gray, 0, 255, threshold_type + cv2.THRESH_OTSU
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        glyphs = 0
        for x, y, component_width, component_height, area in stats[1:]:
            if (
                0.25 * height <= component_height <= 0.90 * height
                and max(2, 0.015 * width) <= component_width <= 0.18 * width
                and area >= max(6, 0.001 * width * height)
            ):
                glyphs += 1
        if glyphs >= 3:
            return True
    return False


def _is_red_orange_lamp(crop_bgr: np.ndarray) -> bool:
    """Reject red/orange lamp-like crops when OCR found no plate glyphs."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    red_orange = (
        ((hsv[:, :, 0] <= 15) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 90)
        & (hsv[:, :, 2] >= 70)
    )
    return float(np.mean(red_orange)) > 0.30


def _has_plate_background(crop_bgr: np.ndarray) -> bool:
    """Require a substantial white or yellow plate field for unreadable crops."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 155)
    yellow = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 70)
    )
    return max(float(np.mean(white)), float(np.mean(yellow))) >= 0.22


@dataclass
class PlateImageProcessingOutput:
    """Complete output for Phase 2 image-based number plate recognition."""

    original_rgb: np.ndarray
    annotated_rgb: np.ndarray
    annotated_png_bytes: bytes
    result: FrameAnalysisResult
    table_rows: List[Dict[str, Any]]
    plates_detected_count: int
    plates_recognized_count: int
    plates_failed_or_missing_count: int
    active_backend: str
    backend_status_message: str


class PlateRecognizer:
    """Combines PlateDetector, OpenCV preprocessing, and EasyOCR for detected vehicles."""

    def __init__(
        self,
        config: Optional[PlateRecognitionConfig] = None,
        plate_detector: Optional[PlateDetector] = None,
        ocr_engine: Optional[PlateOCREngine] = None,
    ) -> None:
        self.config = config or PlateRecognitionConfig()
        self.plate_detector = plate_detector or PlateDetector(self.config)
        self.ocr_engine = ocr_engine or PlateOCREngine(self.config)

    @property
    def active_backend(self) -> str:
        return self.plate_detector.active_backend

    @property
    def backend_status_message(self) -> str:
        return self.plate_detector.status_message

    def _recognize_candidate(
        self,
        frame_bgr: np.ndarray,
        candidate: Optional[PlateCandidate],
        config: PlateRecognitionConfig,
        run_ocr: bool = True,
    ) -> PlateDetection:
        """Crop, preprocess, and run OCR on a plate candidate, handling failures cleanly."""
        if candidate is None:
            return PlateDetection(
                bbox=None,
                detection_confidence=0.0,
                detector_backend=self.plate_detector.active_backend,
                status="Plate Not Detected",
                error_message="No number plate region detected inside this vehicle.",
            )

        candidate_aspect = candidate.bbox.width / float(max(1, candidate.bbox.height))
        if candidate_aspect < 2.1 and candidate.confidence < 0.70:
            return PlateDetection(
                bbox=None,
                detection_confidence=0.0,
                detector_backend=candidate.backend,
                status="Plate Not Detected",
                error_message=(
                    "Candidate rejected because it lacks plate-character structure."
                ),
            )

        plate_bgr = crop_plate_region(
            frame_bgr=frame_bgr,
            bbox=candidate.bbox,
            padding_ratio=config.crop_padding_ratio,
            padding_x_ratio=config.crop_padding_x_ratio,
            padding_y_ratio=config.crop_padding_y_ratio,
        )
        # Keep the detector box for review, but do not run OCR on crops that are too
        # small, nearly uniform, or badly blurred. Upscaling cannot restore detail.
        gray_crop = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
        crop_h, crop_w = gray_crop.shape[:2]
        contrast = float(np.std(gray_crop))
        sharpness = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        character_pattern = _has_plate_character_pattern(plate_bgr)
        if (
            crop_w < MIN_PLATE_CROP_WIDTH
            or crop_h < MIN_PLATE_CROP_HEIGHT
            or contrast < 7.0
            or sharpness < MIN_PLATE_CROP_SHARPNESS
        ):
            if contrast < 7.0 or (
                not character_pattern and _is_red_orange_lamp(plate_bgr)
            ):
                return PlateDetection(
                    bbox=None,
                    detection_confidence=0.0,
                    detector_backend=candidate.backend,
                    status="Plate Not Detected",
                    error_message="Candidate rejected because it lacks plate structure.",
                )
            return PlateDetection(
                bbox=candidate.bbox,
                detection_confidence=candidate.confidence,
                detector_backend=candidate.backend,
                status="Uncertain",
                error_message="Plate crop is too small or too blurred to include.",
                source_cropped_rgb=cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB),
            )
        if not run_ocr:
            return PlateDetection(
                bbox=candidate.bbox,
                detection_confidence=candidate.confidence,
                detector_backend=candidate.backend,
                status="Uncertain",
                error_message="OCR is sampled on selected video frames.",
                source_cropped_rgb=cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB),
            )
        preprocessed = preprocess_plate_for_ocr(plate_bgr)
        try:
            ocr_result = self.ocr_engine.recognize(preprocessed, config=config)
        except DependencyMissingError as exc:
            if not character_pattern and candidate.confidence < 0.80:
                return PlateDetection(
                    bbox=None,
                    detection_confidence=0.0,
                    detector_backend=candidate.backend,
                    status="Plate Not Detected",
                    error_message=(
                        "Candidate rejected because it lacks plate-character structure."
                    ),
                )
            # Keep the localized plate available for review when the OCR runtime
            # is missing. Never infer registration characters from the crop.
            return PlateDetection(
                bbox=candidate.bbox,
                detection_confidence=candidate.confidence,
                detector_backend=candidate.backend,
                recognized_text="",
                ocr_confidence=0.0,
                status="Uncertain",
                error_message=str(exc),
                source_cropped_rgb=cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB),
                cropped_rgb=preprocessed.cropped_rgb,
                preprocessed_rgb=preprocessed.preprocessed_rgb,
            )

        if not ocr_result.success and (
            (not character_pattern and candidate.confidence < 0.80)
            or (not character_pattern and not _has_plate_background(plate_bgr))
        ):
            return PlateDetection(
                bbox=None,
                detection_confidence=0.0,
                detector_backend=candidate.backend,
                raw_text=ocr_result.raw_text,
                ocr_confidence=ocr_result.confidence,
                status="Plate Not Detected",
                error_message="Candidate rejected because no plate-character pattern was found.",
            )

        status = "Recognized" if ocr_result.success else "Uncertain"
        return PlateDetection(
            bbox=candidate.bbox,
            detection_confidence=candidate.confidence,
            detector_backend=candidate.backend,
            raw_text=ocr_result.raw_text,
            recognized_text=ocr_result.recognized_text,
            ocr_confidence=ocr_result.confidence,
            status=status,
            error_message=ocr_result.error_message,
            source_cropped_rgb=cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB),
            cropped_rgb=preprocessed.cropped_rgb,
            preprocessed_rgb=preprocessed.preprocessed_rgb,
        )

    def enrich_detections(
        self,
        frame_bgr: np.ndarray,
        detections: List[VehicleDetection],
        config: Optional[PlateRecognitionConfig] = None,
        preserve_candidate_boxes: bool = False,
        run_ocr: bool = True,
    ) -> List[VehicleDetection]:
        """Attach PlateDetection data to each vehicle (or scan full frame for close-up shots)."""
        active = config or self.config
        self.config = active

        if detections:
            enriched: List[VehicleDetection] = []
            for det in detections:
                candidate = self.plate_detector.detect_in_vehicle(
                    frame_bgr=frame_bgr,
                    vehicle_bbox=det.bbox,
                    config=active,
                )
                plate_data = self._recognize_candidate(
                    frame_bgr=frame_bgr,
                    candidate=candidate,
                    config=active,
                    run_ocr=run_ocr,
                )
                rejected_for_structure = bool(
                    plate_data.error_message
                    and any(marker in plate_data.error_message.lower() for marker in (
                        "lacks plate-character structure",
                        "no plate-character pattern",
                    ))
                )
                if (
                    preserve_candidate_boxes and candidate is not None
                    and not plate_data.has_plate and not rejected_for_structure
                ):
                    # In boundary-video mode, retain the model's localized plate box
                    # even when OCR quality is too weak to accept any text. The video
                    # renderer draws the box only and never labels uncertain text.
                    plate_data = replace(
                        plate_data,
                        bbox=candidate.bbox,
                        detection_confidence=candidate.confidence,
                        detector_backend=candidate.backend,
                        recognized_text="",
                        status="Uncertain",
                    )
                enriched.append(replace(det, plate_data=plate_data))
            return enriched

        # Close-up fallback: if Phase 1 found no full vehicle, scan the frame directly for a plate.
        frame_candidates = self.plate_detector.detect_in_frame(
            frame_bgr=frame_bgr,
            config=active,
        )
        if not frame_candidates:
            return []

        img_h, img_w = frame_bgr.shape[:2]
        top_candidate = frame_candidates[0]
        plate_data = self._recognize_candidate(
            frame_bgr=frame_bgr,
            candidate=top_candidate,
            config=active,
            run_ocr=run_ocr,
        )
        return [
            VehicleDetection(
                class_id=-1,
                class_name="Vehicle (Close-up)",
                confidence=top_candidate.confidence,
                bbox=BoundingBox(x1=0, y1=0, x2=max(1, img_w - 1), y2=max(1, img_h - 1)),
                plate_data=plate_data,
            )
        ]


def process_plate_image(
    image_bytes: bytes,
    filename: str,
    pipeline,
    detection_config: Optional[DetectionConfig] = None,
    plate_config: Optional[PlateRecognitionConfig] = None,
) -> PlateImageProcessingOutput:
    """Run Phase 1 vehicle detection + Phase 2 number plate detection & EasyOCR on an image."""
    image_bgr = decode_image_bytes(image_bytes, filename=filename)

    base_det_config = detection_config or pipeline.config
    phase2_det_config = replace(base_det_config, enable_plate_recognition=True)

    if pipeline.plate_recognizer is None:
        pipeline.plate_recognizer = PlateRecognizer(config=plate_config)
    elif plate_config is not None:
        pipeline.plate_recognizer.config = plate_config

    annotated_bgr, result = pipeline.analyze_frame(
        frame_bgr=image_bgr,
        config=phase2_det_config,
        draw_hud=False,
    )

    table_rows = [
        det.to_plate_dict(idx) for idx, det in enumerate(result.detections, start=1)
    ]
    plates_detected = sum(
        1 for det in result.detections if det.plate_data and det.plate_data.has_plate
    )
    plates_recognized = sum(
        1 for det in result.detections if det.plate_data and det.plate_data.is_recognized
    )
    plates_failed_or_missing = len(result.detections) - plates_recognized

    recognizer: PlateRecognizer = pipeline.plate_recognizer
    return PlateImageProcessingOutput(
        original_rgb=VehicleVisualizer.bgr_to_rgb(image_bgr),
        annotated_rgb=VehicleVisualizer.bgr_to_rgb(annotated_bgr),
        annotated_png_bytes=encode_image_png(annotated_bgr),
        result=result,
        table_rows=table_rows,
        plates_detected_count=plates_detected,
        plates_recognized_count=plates_recognized,
        plates_failed_or_missing_count=plates_failed_or_missing,
        active_backend=recognizer.active_backend,
        backend_status_message=recognizer.backend_status_message,
    )

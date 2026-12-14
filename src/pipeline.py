"""Unified detection pipeline coordinating Phase 1 vehicle detection and future Phase 2 extensions."""

from typing import Any, List, Optional, Tuple

import numpy as np

from src.config import DetectionConfig, PlateRecognitionConfig
from src.detector import VehicleDetector
from src.schemas import FrameAnalysisResult, VehicleDetection
from src.visualizer import VehicleVisualizer


class VehiclePipeline:
    """Orchestrates vehicle detection, visualization, and future Phase 2 plate recognition."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        detector: Optional[VehicleDetector] = None,
        visualizer: Optional[VehicleVisualizer] = None,
        plate_recognizer: Optional[Any] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self.detector = detector or VehicleDetector(self.config)
        self.visualizer = visualizer or VehicleVisualizer()
        # Extension hook for Phase 2 (Number Plate Detection + OCR). Unused in Phase 1.
        self.plate_recognizer = plate_recognizer

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        config: Optional[DetectionConfig] = None,
        draw_hud: bool = False,
    ) -> Tuple[np.ndarray, FrameAnalysisResult]:
        """Run Phase 1 vehicle detection and optional Phase 2 plate recognition."""
        active_config = config or self.config
        result = self.detect_vehicles(frame_bgr, config=active_config)

        if active_config.enable_plate_recognition and self.plate_recognizer is not None:
            enriched_detections = self.enrich_vehicles(frame_bgr, result.detections)
            result = FrameAnalysisResult.from_detections(
                detections=enriched_detections,
                inference_time_ms=result.inference_time_ms,
                image_shape=result.image_shape,
            )

        annotated_bgr = self.visualizer.draw_detections(
            frame_bgr=frame_bgr,
            result=result,
            show_hud=draw_hud,
        )
        return annotated_bgr, result

    def detect_vehicles(
        self,
        frame_bgr: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> FrameAnalysisResult:
        """Run the existing Phase 1 detector through the shared pipeline."""
        return self.detector.detect(frame_bgr, config=config or self.config)

    def enrich_vehicles(
        self,
        frame_bgr: np.ndarray,
        detections: List[VehicleDetection],
        config: Optional[PlateRecognitionConfig] = None,
        preserve_candidate_boxes: bool = False,
        run_ocr: bool = True,
    ) -> List[VehicleDetection]:
        """Run existing Phase 2 plate localization and OCR on selected vehicles."""
        if self.plate_recognizer is None:
            raise RuntimeError("Plate recognition is not configured on this vehicle pipeline.")
        if run_ocr:
            return self.plate_recognizer.enrich_detections(
                frame_bgr=frame_bgr,
                detections=detections,
                config=config,
                preserve_candidate_boxes=preserve_candidate_boxes,
            )
        return self.plate_recognizer.enrich_detections(
            frame_bgr=frame_bgr,
            detections=detections,
            config=config,
            preserve_candidate_boxes=preserve_candidate_boxes,
            run_ocr=False,
        )

"""OpenCV visualization utilities for rendering bounding boxes, labels, and HUD overlays."""

from typing import Tuple

import cv2
import numpy as np

from src.config import CLASS_COLORS_BGR, PLATE_BBOX_COLOR_BGR, VEHICLE_CLASSES
from src.exceptions import InvalidMediaError
from src.schemas import BoundingBox, FrameAnalysisResult, PlateDetection, VehicleDetection


class VehicleVisualizer:
    """Draws bounding boxes, class labels, confidence scores, and optional count HUDs."""

    @staticmethod
    def bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
        """Convert an OpenCV BGR image to RGB for Streamlit / PIL rendering."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise InvalidMediaError("Cannot convert an empty frame to RGB.")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _compute_scales(frame_shape: Tuple[int, int, int]) -> Tuple[int, float, int]:
        """Scale stroke thickness and font size dynamically for any image resolution."""
        height, width = frame_shape[:2]
        min_dim = max(1, min(height, width))
        box_thickness = max(2, int(round(min_dim / 320)))
        font_scale = max(0.5, min(1.0, min_dim / 900.0))
        text_thickness = max(1, int(round(font_scale * 2)))
        return box_thickness, font_scale, text_thickness

    def draw_detections(
        self,
        frame_bgr: np.ndarray,
        result: FrameAnalysisResult,
        show_hud: bool = False,
    ) -> np.ndarray:
        """Return a copy of frame_bgr annotated with bounding boxes, labels, and confidence."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise InvalidMediaError("Cannot draw detections on an empty frame.")

        annotated = frame_bgr.copy()
        box_thickness, font_scale, text_thickness = self._compute_scales(annotated.shape)

        for detection in result.detections:
            self._draw_single_detection(
                image=annotated,
                detection=detection,
                box_thickness=box_thickness,
                font_scale=font_scale,
                text_thickness=text_thickness,
            )

        if show_hud:
            self._draw_count_hud(annotated, result)

        return annotated

    @staticmethod
    def _draw_single_detection(
        image: np.ndarray,
        detection: VehicleDetection,
        box_thickness: int,
        font_scale: float,
        text_thickness: int,
    ) -> None:
        """Render a single vehicle bounding box and high-contrast label pill."""
        color = CLASS_COLORS_BGR.get(detection.class_name, (0, 220, 255))
        bbox = detection.bbox

        cv2.rectangle(
            image,
            (bbox.x1, bbox.y1),
            (max(bbox.x1, bbox.x2 - 1), max(bbox.y1, bbox.y2 - 1)),
            color,
            thickness=box_thickness,
            lineType=cv2.LINE_AA,
        )

        label = f"{detection.class_name} {detection.confidence * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )

        pad_x = 6
        pad_y = 4
        pill_w = text_w + pad_x * 2
        pill_h = text_h + baseline + pad_y * 2

        img_h, img_w = image.shape[:2]
        # Place label above box unless near top edge, then tuck inside top of box.
        if bbox.y1 - pill_h >= 0:
            pill_y1 = bbox.y1 - pill_h
            pill_y2 = bbox.y1
        else:
            pill_y1 = bbox.y1
            pill_y2 = min(img_h - 1, bbox.y1 + pill_h)

        pill_x1 = max(0, min(bbox.x1, img_w - pill_w))
        pill_x2 = min(img_w - 1, pill_x1 + pill_w)

        cv2.rectangle(
            image,
            (pill_x1, pill_y1),
            (pill_x2, pill_y2),
            color,
            thickness=cv2.FILLED,
        )

        text_x = pill_x1 + pad_x
        text_y = pill_y2 - baseline - pad_y
        cv2.putText(
            image,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

        if detection.plate_data is not None:
            VehicleVisualizer._draw_plate_overlay(
                image=image,
                plate=detection.plate_data,
                box_thickness=box_thickness,
                font_scale=font_scale,
                text_thickness=text_thickness,
            )

    @staticmethod
    def _draw_plate_overlay(
        image: np.ndarray,
        plate: PlateDetection,
        box_thickness: int,
        font_scale: float,
        text_thickness: int,
    ) -> None:
        """Render number plate bounding box and recognized OCR text pill."""
        if plate.bbox is None:
            return

        pb: BoundingBox = plate.bbox
        cv2.rectangle(
            image,
            (pb.x1, pb.y1),
            (max(pb.x1, pb.x2 - 1), max(pb.y1, pb.y2 - 1)),
            PLATE_BBOX_COLOR_BGR,
            thickness=max(2, box_thickness),
            lineType=cv2.LINE_AA,
        )

        if plate.is_recognized:
            plate_label = f"{plate.recognized_text} ({plate.ocr_confidence * 100:.0f}%)"
        else:
            plate_label = "Plate: OCR Failed"

        plate_font_scale = max(0.48, font_scale * 0.92)
        (text_w, text_h), baseline = cv2.getTextSize(
            plate_label,
            cv2.FONT_HERSHEY_SIMPLEX,
            plate_font_scale,
            text_thickness,
        )

        pad_x, pad_y = 6, 4
        pill_w = text_w + pad_x * 2
        pill_h = text_h + baseline + pad_y * 2
        img_h, img_w = image.shape[:2]

        if pb.y2 + pill_h < img_h:
            pill_y1 = pb.y2
            pill_y2 = pb.y2 + pill_h
        else:
            pill_y1 = max(0, pb.y1 - pill_h)
            pill_y2 = pb.y1

        pill_x1 = max(0, min(pb.x1, img_w - pill_w))
        pill_x2 = min(img_w - 1, pill_x1 + pill_w)

        cv2.rectangle(
            image,
            (pill_x1, pill_y1),
            (pill_x2, pill_y2),
            PLATE_BBOX_COLOR_BGR,
            thickness=cv2.FILLED,
        )
        cv2.putText(
            image,
            plate_label,
            (pill_x1 + pad_x, pill_y2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            plate_font_scale,
            (15, 23, 42),
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

    @staticmethod
    def _draw_count_hud(image: np.ndarray, result: FrameAnalysisResult) -> None:
        """Render a compact semi-transparent summary bar in the top-left corner of video frames."""
        summary_parts = [f"Total: {result.total_count}"] + [
            f"{cls_name}: {result.class_counts.get(cls_name, 0)}"
            for cls_name in VEHICLE_CLASSES
        ]
        hud_text = "  |  ".join(summary_parts)

        font_scale = 0.55
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(
            hud_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )

        pad_x, pad_y = 12, 8
        box_w = min(image.shape[1] - 16, text_w + pad_x * 2)
        box_h = text_h + baseline + pad_y * 2

        overlay = image.copy()
        cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (18, 24, 38), cv2.FILLED)
        cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)

        cv2.putText(
            image,
            hud_text,
            (8 + pad_x, 8 + pad_y + text_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (245, 248, 255),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )

"""Phase 2 number plate detection supporting custom YOLO weights and OpenCV fallback."""

from dataclasses import dataclass, replace
import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import PlateRecognitionConfig
from src.exceptions import DependencyMissingError, InvalidMediaError, PlateDetectionError
from src.schemas import BoundingBox


@dataclass(frozen=True)
class PlateCandidate:
    """Detected number plate candidate in full-image pixel coordinates."""

    bbox: BoundingBox
    confidence: float
    backend: str  # "yolo" or "opencv_fallback"


class PlateDetector:
    """Detects vehicle number plates using a YOLO plate model or an OpenCV fallback."""

    def __init__(self, config: Optional[PlateRecognitionConfig] = None) -> None:
        self.config = config or PlateRecognitionConfig()
        self._yolo_model = None
        self._loaded_model_path: Optional[str] = None
        self.active_backend, self.status_message = self._initialize_backend(self.config)

    def _initialize_backend(self, config: PlateRecognitionConfig) -> Tuple[str, str]:
        """Resolve whether to use a YOLO plate .pt model or OpenCV contour fallback."""
        model_path = (config.plate_model_path or "").strip()
        if model_path and os.path.isfile(model_path):
            self._yolo_model = self._load_yolo_model(model_path)
            self._loaded_model_path = model_path
            return "yolo", f"Using YOLO plate model: {model_path}"

        if config.use_opencv_fallback:
            self._yolo_model = None
            self._loaded_model_path = None
            if model_path:
                msg = (
                    f"Plate model '{model_path}' not found. "
                    "Using built-in OpenCV fallback detector."
                )
            else:
                msg = "No YOLO plate model configured. Using built-in OpenCV fallback detector."
            return "opencv_fallback", msg

        raise PlateDetectionError(
            f"YOLO number plate model '{model_path}' was not found and OpenCV fallback is disabled."
        )

    @staticmethod
    def _load_yolo_model(model_path: str):
        """Import Ultralytics lazily and load a custom/pretrained number plate YOLO model."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DependencyMissingError(
                "Ultralytics is not installed. Run: python -m pip install ultralytics"
            ) from exc

        try:
            return YOLO(model_path)
        except Exception as exc:
            raise PlateDetectionError(
                f"Failed to load YOLO plate model '{model_path}': {exc}"
            ) from exc

    def _ensure_config(self, config: Optional[PlateRecognitionConfig]) -> PlateRecognitionConfig:
        """Reload backend only if model path or fallback setting changed."""
        active = config or self.config
        if (
            active.plate_model_path != self.config.plate_model_path
            or active.use_opencv_fallback != self.config.use_opencv_fallback
        ):
            self.active_backend, self.status_message = self._initialize_backend(active)
        self.config = active
        return active

    def detect_in_vehicle(
        self,
        frame_bgr: np.ndarray,
        vehicle_bbox: BoundingBox,
        config: Optional[PlateRecognitionConfig] = None,
    ) -> Optional[PlateCandidate]:
        """Locate the most likely number plate inside a detected vehicle's bounding box."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise InvalidMediaError("Cannot detect number plates in an empty frame.")

        active = self._ensure_config(config)
        img_h, img_w = frame_bgr.shape[:2]

        x1 = max(0, min(img_w - 1, vehicle_bbox.x1))
        y1 = max(0, min(img_h - 1, vehicle_bbox.y1))
        x2 = max(0, min(img_w, vehicle_bbox.x2))
        y2 = max(0, min(img_h, vehicle_bbox.y2))
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None

        vehicle_crop = frame_bgr[y1:y2, x1:x2]
        if self.active_backend == "yolo" and self._yolo_model is not None:
            candidates = self._detect_with_yolo(
                roi_bgr=vehicle_crop,
                offset_x=x1,
                offset_y=y1,
                frame_w=img_w,
                frame_h=img_h,
                config=active,
            )
        else:
            candidates = self._detect_with_opencv(
                roi_bgr=vehicle_crop,
                offset_x=x1,
                offset_y=y1,
                frame_w=img_w,
                frame_h=img_h,
            )

        candidates = [
            candidate for candidate in candidates
            if candidate.confidence >= active.plate_confidence_threshold
            # Destination boards and shop signs sit high on buses/trucks. Vehicle
            # registration plates are normally mounted in the lower half.
            and (candidate.bbox.y1 + candidate.bbox.y2) / 2.0
            >= y1 + 0.50 * (y2 - y1)
            # Red Eicher badges in the supplied clip resemble horizontal plates.
            and not self._is_red_badge(frame_bgr, candidate.bbox)
        ]
        if not candidates:
            return None

        best = candidates[0]
        vehicle_area = float((x2 - x1) * (y2 - y1))
        # A plate model can occasionally return most of a motorcycle front as
        # one box. Never expose that as a plate crop: re-run the same model on
        # the lower, centered registration area and use it only to refine the
        # coarse detection's coordinates.
        if self.active_backend == "yolo" and self._yolo_model is not None \
                and best.bbox.area > 0.15 * vehicle_area:
            vehicle_w, vehicle_h = x2 - x1, y2 - y1
            search_x1 = x1 + int(round(0.05 * vehicle_w))
            search_x2 = x1 + int(round(0.70 * vehicle_w))
            search_y1 = y1 + int(round(0.35 * vehicle_h))
            search_y2 = y1 + int(round(0.72 * vehicle_h))
            localized_config = replace(active, plate_confidence_threshold=0.10)
            localized = self._detect_with_yolo(
                roi_bgr=frame_bgr[search_y1:search_y2, search_x1:search_x2],
                offset_x=search_x1,
                offset_y=search_y1,
                frame_w=img_w,
                frame_h=img_h,
                config=localized_config,
            )
            localized = [
                item for item in localized
                if item.bbox.area <= 0.15 * vehicle_area
                and (item.bbox.y1 + item.bbox.y2) / 2.0 >= y1 + 0.45 * vehicle_h
                and self._intersection_over_candidate(item.bbox, best.bbox) >= 0.60
                and not self._is_red_badge(frame_bgr, item.bbox)
            ]
            if not localized:
                return None
            refined = localized[0]
            # Keep the original detector's threshold-qualified confidence; the
            # second inference only supplies a tighter location inside that box.
            return PlateCandidate(
                bbox=refined.bbox,
                confidence=best.confidence,
                backend=best.backend,
            )

        return best


    @staticmethod
    def _intersection_over_candidate(candidate: BoundingBox, coarse: BoundingBox) -> float:
        """Return the fraction of a refined box that lies inside its coarse box."""
        x1, y1 = max(candidate.x1, coarse.x1), max(candidate.y1, coarse.y1)
        x2, y2 = min(candidate.x2, coarse.x2), min(candidate.y2, coarse.y2)
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        return intersection / float(candidate.area) if candidate.area else 0.0

    @staticmethod
    def _is_red_badge(frame_bgr: np.ndarray, bbox: BoundingBox) -> bool:
        """Reject strongly saturated red panels that look like maker badges."""
        img_h, img_w = frame_bgr.shape[:2]
        x1, y1 = max(0, bbox.x1), max(0, bbox.y1)
        x2, y2 = min(img_w, bbox.x2), min(img_h, bbox.y2)
        if x2 <= x1 or y2 <= y1:
            return False
        hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        red = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 70)
        )
        return float(np.mean(red)) > 0.30

    def detect_in_frame(
        self,
        frame_bgr: np.ndarray,
        config: Optional[PlateRecognitionConfig] = None,
    ) -> List[PlateCandidate]:
        """Fallback scan across the full frame (useful for close-up bumper/plate shots)."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise InvalidMediaError("Cannot detect number plates in an empty frame.")

        active = self._ensure_config(config)
        img_h, img_w = frame_bgr.shape[:2]

        if self.active_backend == "yolo" and self._yolo_model is not None:
            return self._detect_with_yolo(
                roi_bgr=frame_bgr,
                offset_x=0,
                offset_y=0,
                frame_w=img_w,
                frame_h=img_h,
                config=active,
            )
        candidates = self._detect_with_opencv(
            roi_bgr=frame_bgr,
            offset_x=0,
            offset_y=0,
            frame_w=img_w,
            frame_h=img_h,
        )
        return [
            candidate for candidate in candidates
            if candidate.confidence >= active.plate_confidence_threshold
        ]

    def _detect_with_yolo(
        self,
        roi_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        frame_w: int,
        frame_h: int,
        config: PlateRecognitionConfig,
    ) -> List[PlateCandidate]:
        """Run YOLO inference on an ROI and project boxes back to full-image coordinates."""
        try:
            results = self._yolo_model.predict(
                source=roi_bgr,
                conf=config.plate_confidence_threshold,
                iou=config.plate_iou_threshold,
                imgsz=config.plate_image_size,
                verbose=False,
            )
        except Exception as exc:
            raise PlateDetectionError(f"YOLO plate inference failed: {exc}") from exc

        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        candidates: List[PlateCandidate] = []
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        for coords, conf in zip(xyxy_list, conf_list):
            values = [float(value) for value in coords]
            confidence = float(conf)
            if len(values) != 4 or not all(math.isfinite(value) for value in values):
                continue
            if not math.isfinite(confidence) or confidence < config.plate_confidence_threshold:
                continue

            roi_h, roi_w = roi_bgr.shape[:2]
            # Treat XYXY as half-open pixel bounds. Floor starts and ceil ends so
            # fractional detector coordinates cannot shave off an edge character.
            local_x1 = max(0, min(roi_w, math.floor(values[0])))
            local_y1 = max(0, min(roi_h, math.floor(values[1])))
            local_x2 = max(0, min(roi_w, math.ceil(values[2])))
            local_y2 = max(0, min(roi_h, math.ceil(values[3])))
            box_w, box_h = local_x2 - local_x1, local_y2 - local_y1
            if box_w < 18 or box_h < 8:
                continue
            aspect = box_w / float(box_h)
            # Indian single/two-row plates vary, but extreme shapes are usually
            # vehicle trim, bumper edges, or malformed partial detections.
            if not 1.8 <= aspect <= 8.0:
                continue
            # A weak, nearly square detection is often a lamp or a panel edge.
            # Keep high-confidence compact boxes for legitimate two-row plates.
            if aspect < 2.1 and confidence < 0.70:
                continue

            px1 = max(0, min(frame_w, offset_x + local_x1))
            py1 = max(0, min(frame_h, offset_y + local_y1))
            px2 = max(0, min(frame_w, offset_x + local_x2))
            py2 = max(0, min(frame_h, offset_y + local_y2))
            if px2 <= px1 or py2 <= py1:
                continue
            candidates.append(
                PlateCandidate(
                    bbox=BoundingBox(x1=px1, y1=py1, x2=px2, y2=py2),
                    confidence=confidence,
                    backend="yolo",
                )
            )

        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return candidates

    @staticmethod
    def _detect_with_opencv(
        roi_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        frame_w: int,
        frame_h: int,
    ) -> List[PlateCandidate]:
        """Locate rectangular plate-like regions using OpenCV morphology and contour geometry."""
        roi_h, roi_w = roi_bgr.shape[:2]
        if roi_h < 20 or roi_w < 20:
            return []

        # Upscale small vehicle crops so plate edges and characters are detectable.
        scale = 1.0
        if roi_w < 320:
            scale = 320.0 / roi_w
        work_bgr = (
            cv2.resize(roi_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1.0
            else roi_bgr
        )
        work_h, work_w = work_bgr.shape[:2]
        work_area = float(work_h * work_w)

        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 9, 55, 55)

        # Combine morphological blackhat/tophat + horizontal Sobel edges to capture dark & light plates.
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        blackhat = cv2.morphologyEx(filtered, cv2.MORPH_BLACKHAT, rect_kernel)
        tophat = cv2.morphologyEx(filtered, cv2.MORPH_TOPHAT, rect_kernel)
        combined_morph = cv2.max(blackhat, tophat)

        grad_x = cv2.Sobel(combined_morph, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(np.max(grad_x))
        if max_val > 0:
            grad_x = (255.0 * grad_x / max_val).astype(np.uint8)
        else:
            grad_x = grad_x.astype(np.uint8)

        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, thresh_morph = cv2.threshold(
            grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        closed_morph = cv2.morphologyEx(thresh_morph, cv2.MORPH_CLOSE, close_kernel)
        closed_morph = cv2.dilate(closed_morph, None, iterations=1)

        # Secondary edge map from Canny for sharp rectangular plate borders.
        edges = cv2.Canny(filtered, 60, 180)
        closed_edges = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)),
        )

        raw_contours: List[np.ndarray] = []
        for binary_map in (closed_morph, closed_edges):
            found = cv2.findContours(
                binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = found[0] if len(found) == 2 else found[1]
            raw_contours.extend(contours)

        scored: List[Tuple[float, BoundingBox]] = []
        seen_boxes: List[Tuple[int, int, int, int]] = []

        for contour in raw_contours:
            rx, ry, rw, rh = cv2.boundingRect(contour)
            if rw < 28 or rh < 10:
                continue

            aspect = rw / float(rh)
            if not (1.8 <= aspect <= 6.5):
                continue

            box_area = float(rw * rh)
            area_ratio = box_area / work_area
            if not (0.0025 <= area_ratio <= 0.30):
                continue

            # Measure internal horizontal edge/contrast richness typical of alphanumeric plates.
            patch = filtered[ry : ry + rh, rx : rx + rw]
            patch_edges = edges[ry : ry + rh, rx : rx + rw]
            edge_density = float(np.count_nonzero(patch_edges)) / box_area
            contrast_std = float(np.std(patch))
            if edge_density < 0.04 or contrast_std < 18.0:
                continue

            # Favor standard horizontal aspect ratios (~2.0 to 5.0) and lower half of vehicle.
            aspect_score = 1.0 - min(1.0, abs(aspect - 3.4) / 3.5)
            center_y_norm = (ry + rh / 2.0) / work_h
            position_score = 1.0 if center_y_norm >= 0.35 else 0.55
            edge_score = min(1.0, edge_density / 0.22)
            contrast_score = min(1.0, contrast_std / 55.0)

            score = (
                0.35 * edge_score
                + 0.25 * aspect_score
                + 0.20 * contrast_score
                + 0.20 * position_score
            )

            # Keep detector geometry tight and in source-frame coordinates.
            # crop_plate_region applies the one configurable margin when extracting
            # pixels, so the displayed box and crop do not accumulate padding.
            fx1 = max(0, min(frame_w, offset_x + int(math.floor(rx / scale))))
            fy1 = max(0, min(frame_h, offset_y + int(math.floor(ry / scale))))
            fx2 = max(0, min(frame_w, offset_x + int(math.ceil((rx + rw) / scale))))
            fy2 = max(0, min(frame_h, offset_y + int(math.ceil((ry + rh) / scale))))
            if fx2 - fx1 < 18 or fy2 - fy1 < 8:
                continue

            box_tuple = (fx1, fy1, fx2, fy2)
            if any(
                abs(fx1 - sx1) < 10 and abs(fy1 - sy1) < 10 and abs(fx2 - sx2) < 10
                for sx1, sy1, sx2, sy2 in seen_boxes
            ):
                continue
            seen_boxes.append(box_tuple)

            # Convert heuristic score into a conservative [0.15, 0.90] confidence estimate.
            confidence = round(min(0.90, max(0.15, score)), 4)
            scored.append((confidence, BoundingBox(x1=fx1, y1=fy1, x2=fx2, y2=fy2)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            PlateCandidate(bbox=bbox, confidence=conf, backend="opencv_fallback")
            for conf, bbox in scored
        ]

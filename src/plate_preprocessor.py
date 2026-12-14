"""OpenCV cropping and image enhancement utilities for number plate OCR."""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.exceptions import InvalidMediaError
from src.schemas import BoundingBox


@dataclass(frozen=True)
class PreprocessedPlate:
    """Original and enhanced plate crops prepared for EasyOCR and UI display."""

    cropped_bgr: np.ndarray
    cropped_rgb: np.ndarray
    enhanced_gray: np.ndarray
    binary_otsu: np.ndarray
    preprocessed_rgb: np.ndarray


def crop_plate_region(
    frame_bgr: np.ndarray,
    bbox: BoundingBox,
    padding_ratio: float = 0.08,
    padding_x_ratio: Optional[float] = None,
    padding_y_ratio: Optional[float] = None,
) -> np.ndarray:
    """Safely crop the detected number plate region from frame_bgr with optional padding."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise InvalidMediaError("Cannot crop number plate from an empty image.")

    img_h, img_w = frame_bgr.shape[:2]
    ratio_x = max(0.0, padding_ratio if padding_x_ratio is None else padding_x_ratio)
    ratio_y = max(0.0, padding_ratio if padding_y_ratio is None else padding_y_ratio)
    pad_x = int(round(bbox.width * ratio_x))
    pad_y = int(round(bbox.height * ratio_y))
    if ratio_x > 0:
        pad_x = max(1, pad_x)
    if ratio_y > 0:
        pad_y = max(1, pad_y)

    x1 = max(0, bbox.x1 - pad_x)
    y1 = max(0, bbox.y1 - pad_y)
    x2 = min(img_w, bbox.x2 + pad_x)
    y2 = min(img_h, bbox.y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        raise InvalidMediaError("Plate bounding box has zero area after clamping.")

    return frame_bgr[y1:y2, x1:x2].copy()


def _ordered_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    return np.asarray([
        points[np.argmin(sums)],
        points[np.argmin(differences)],
        points[np.argmax(sums)],
        points[np.argmax(differences)],
    ], dtype=np.float32)


def find_reliable_plate_quad(plate_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Find matching, inset plate corners in two edge maps or reject as ambiguous."""
    if plate_bgr is None or plate_bgr.size == 0:
        return None
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if width < 40 or height < 14:
        return None

    maps = []
    for low, high in ((35, 120), (65, 180)):
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), low, high)
        maps.append(cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1,
        ))

    candidates = []
    margin_x = max(2, int(round(width * 0.015)))
    margin_y = max(2, int(round(height * 0.04)))
    for map_index, binary in enumerate(maps):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            if perimeter < 20:
                continue
            approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = _ordered_quad(approx.reshape(4, 2))
            if (
                np.any(quad[:, 0] < margin_x)
                or np.any(quad[:, 0] > width - 1 - margin_x)
                or np.any(quad[:, 1] < margin_y)
                or np.any(quad[:, 1] > height - 1 - margin_y)
            ):
                continue
            area_fraction = float(cv2.contourArea(quad)) / float(width * height)
            top = np.linalg.norm(quad[1] - quad[0])
            bottom = np.linalg.norm(quad[2] - quad[3])
            left = np.linalg.norm(quad[3] - quad[0])
            right = np.linalg.norm(quad[2] - quad[1])
            aspect = ((top + bottom) / 2.0) / max(1.0, (left + right) / 2.0)
            if 0.30 <= area_fraction <= 0.94 and 1.8 <= aspect <= 7.0:
                candidates.append((map_index, quad, area_fraction, aspect))

    for index, first, first_area, first_aspect in candidates:
        for other_index, second, second_area, second_aspect in candidates:
            if index == other_index:
                continue
            if abs(first_aspect - second_aspect) > 0.25 or abs(first_area - second_area) > 0.18:
                continue
            mean_corner_distance = float(np.mean(np.linalg.norm(first - second, axis=1)))
            if mean_corner_distance <= max(2.0, 0.025 * np.hypot(width, height)):
                return first
    return None


def rectify_plate_for_ocr(plate_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Perspective-correct only reliable plate corners; otherwise return a source copy."""
    quad = find_reliable_plate_quad(plate_bgr)
    if quad is None:
        return plate_bgr.copy(), False
    top_left, top_right, bottom_right, bottom_left = quad
    output_width = int(round(max(
        np.linalg.norm(top_right - top_left),
        np.linalg.norm(bottom_right - bottom_left),
    )))
    output_height = int(round(max(
        np.linalg.norm(bottom_left - top_left),
        np.linalg.norm(bottom_right - top_right),
    )))
    if output_width < 24 or output_height < 10:
        return plate_bgr.copy(), False
    target = np.asarray([
        [0, 0], [output_width - 1, 0],
        [output_width - 1, output_height - 1], [0, output_height - 1],
    ], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(quad, target)
    corrected = cv2.warpPerspective(
        plate_bgr, transform, (output_width, output_height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
    return corrected, True


def preprocess_plate_for_ocr(
    plate_bgr: np.ndarray,
    target_min_height: int = 96,
) -> PreprocessedPlate:
    """Upscale, denoise, contrast-enhance, and threshold a plate crop for OCR."""
    if plate_bgr is None or plate_bgr.size == 0:
        raise InvalidMediaError("Cannot preprocess an empty number plate crop.")

    # Keep the displayed source crop intact; all corrections affect only OCR input.
    ocr_source, _ = rectify_plate_for_ocr(plate_bgr)
    height, width = ocr_source.shape[:2]
    if height < target_min_height:
        scale = target_min_height / float(max(1, height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        upscaled_bgr = cv2.resize(ocr_source, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    else:
        upscaled_bgr = ocr_source.copy()

    gray = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(denoised)

    # Mild unsharp mask to crisp up character strokes without introducing heavy noise.
    blurred = cv2.GaussianBlur(enhanced_gray, (0, 0), sigmaX=1.2)
    sharpened_gray = cv2.addWeighted(enhanced_gray, 1.35, blurred, -0.35, 0)

    _, binary_otsu = cv2.threshold(
        sharpened_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cropped_rgb = cv2.cvtColor(upscaled_bgr, cv2.COLOR_BGR2RGB)
    preprocessed_rgb = cv2.cvtColor(sharpened_gray, cv2.COLOR_GRAY2RGB)

    return PreprocessedPlate(
        cropped_bgr=upscaled_bgr,
        cropped_rgb=cropped_rgb,
        enhanced_gray=sharpened_gray,
        binary_otsu=binary_otsu,
        preprocessed_rgb=preprocessed_rgb,
    )

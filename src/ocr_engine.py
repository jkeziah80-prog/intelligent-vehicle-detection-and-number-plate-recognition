"""EasyOCR integration for recognizing text from preprocessed number plate images."""

from dataclasses import dataclass
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import OCR_ALLOWLIST, PlateRecognitionConfig
from src.exceptions import DependencyMissingError, OCRError
from src.plate_preprocessor import PreprocessedPlate


INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA",
    "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML",
    "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN",
    "TS", "TR", "UA", "UK", "UP", "WB",
})


@dataclass(frozen=True)
class OCRResult:
    """Normalized OCR recognition output for a single number plate crop."""

    raw_text: str
    recognized_text: str
    confidence: float
    success: bool
    error_message: Optional[str] = None


def normalize_plate_text(raw_text: str) -> str:
    """Clean and normalize OCR text into uppercase registration characters."""
    if not raw_text:
        return ""
    upper = raw_text.upper().strip()
    # Keep alphanumeric characters and spaces/hyphens, then collapse separators cleanly.
    cleaned = re.sub(r"[^A-Z0-9\-\s]", "", upper)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    return cleaned


def _alnum_length(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _looks_like_registration(text: str) -> bool:
    """Accept common UK, Indian, and Turkish plate layouts, not sign fragments."""
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    uk_current = re.fullmatch(r"[A-Z]{2}\d{2}[A-Z]{3}", compact)
    india = re.fullmatch(r"([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})", compact)
    if india:
        state_code, district_code, _, _ = india.groups()
        if (
            state_code not in INDIAN_STATE_CODES
            or not 1 <= int(district_code) <= 99
        ):
            india = None
    turkey = re.fullmatch(r"(\d{2})([A-Z]{1,3})(\d{2,5})", compact)
    if turkey:
        province, letters, digits = turkey.groups()
        turkey = (
            1 <= int(province) <= 81
            and (len(letters), len(digits)) in {
                (1, 4), (1, 5), (2, 3), (2, 4), (3, 2), (3, 3)
            }
        )
    return bool(uk_current or india or turkey)


def _correct_indian_ten_character_reading(text: str, numeric_suffix: str) -> str:
    """Correct common OCR confusions only where a standard Indian plate has fixed character types.

    The four trailing digits must also be independently read from the plate's numeric
    area, and agree with at least three digits from the full-crop OCR result.
    """
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    suffix = re.sub(r"[^0-9]", "", numeric_suffix)
    if len(compact) == 11:
        # EasyOCR can append a neighboring stroke to the final character. The
        # independently read numeric area below must validate the ten-char core.
        compact = compact[:10]
    if len(compact) != 10 or not compact[:2].isalpha() or len(suffix) not in (4, 5):
        return ""

    to_digit = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                              "Z": "2", "S": "5", "B": "8", "G": "6"})
    to_letter = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"})
    district = compact[2:4].translate(to_digit)
    series = compact[4:6].translate(to_letter)
    original_suffix = compact[6:10].translate(to_digit)
    if len(suffix) == 5 and suffix.endswith(original_suffix):
        # The numeric crop can include one adjacent series stroke on the left.
        suffix = suffix[-4:]
    if len(suffix) != 4:
        return ""
    matching_digits = sum(a == b for a, b in zip(original_suffix, suffix))
    if not district.isdigit() or not series.isalpha() or matching_digits < 3:
        return ""

    corrected = compact[:2] + district + series + suffix
    return corrected if _looks_like_registration(corrected) else ""


class PlateOCREngine:
    """Wraps EasyOCR with lazy initialization, multi-pass fallback, and error handling."""

    def __init__(self, config: Optional[PlateRecognitionConfig] = None) -> None:
        self.config = config or PlateRecognitionConfig()
        self._reader = None
        self._loaded_signature: Optional[Tuple[Tuple[str, ...], bool]] = None

    def _get_reader(self, config: PlateRecognitionConfig):
        """Lazily initialize EasyOCR Reader only when OCR is actually needed."""
        signature = (tuple(config.ocr_languages), bool(config.ocr_gpu))
        if self._reader is not None and self._loaded_signature == signature:
            return self._reader

        try:
            import easyocr
        except ImportError as exc:
            raise DependencyMissingError(
                "EasyOCR is not installed. Run: python -m pip install easyocr"
            ) from exc

        try:
            self._reader = easyocr.Reader(
                list(config.ocr_languages),
                gpu=config.ocr_gpu,
                verbose=False,
            )
            self._loaded_signature = signature
            return self._reader
        except Exception as exc:
            raise OCRError(f"Failed to initialize EasyOCR reader: {exc}") from exc

    def _read_single_image(
        self,
        reader,
        image: np.ndarray,
        allowlist: str = OCR_ALLOWLIST,
    ) -> Tuple[str, str, float]:
        """Run EasyOCR on one image variant and merge text segments cleanly."""
        results = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            allowlist=allowlist,
        )
        if not results:
            return "", "", 0.0

        # Sort left-to-right, top-to-bottom for multi-line plates.
        def sort_key(item):
            bbox_pts = item[0]
            ys = [pt[1] for pt in bbox_pts]
            xs = [pt[0] for pt in bbox_pts]
            return (round(min(ys) / 15.0), min(xs))

        ordered = sorted(results, key=sort_key)
        raw_segments: List[str] = []
        confidences: List[float] = []

        for _, text, conf in ordered:
            cleaned_seg = normalize_plate_text(str(text))
            if cleaned_seg:
                raw_segments.append(str(text))
                confidences.append(float(conf))

        if not raw_segments:
            return "", "", 0.0

        raw_joined = " ".join(raw_segments)
        normalized = normalize_plate_text(raw_joined)
        avg_conf = sum(confidences) / len(confidences)
        return raw_joined, normalized, float(avg_conf)

    def recognize(
        self,
        preprocessed: PreprocessedPlate,
        config: Optional[PlateRecognitionConfig] = None,
    ) -> OCRResult:
        """Recognize plate text across enhanced grayscale, color crop, and Otsu variants."""
        active = config or self.config
        reader = self._get_reader(active)

        candidates: List[Tuple[str, str, float]] = []
        for variant in (
            preprocessed.enhanced_gray,
            preprocessed.cropped_bgr,
            preprocessed.binary_otsu,
        ):
            try:
                raw_text, normalized, conf = self._read_single_image(reader, variant)
            except Exception as exc:
                raise OCRError(f"EasyOCR failed while reading plate crop: {exc}") from exc

            if _alnum_length(normalized) >= 3:
                candidates.append((raw_text, normalized, conf))

        if not candidates:
            return OCRResult(
                raw_text="",
                recognized_text="",
                confidence=0.0,
                success=False,
                error_message="No readable characters detected on the number plate crop.",
            )

        # Full-plate OCR often confuses O/0, Z/2, or the final 4/L. For a standard
        # ten-character Indian registration only, independently read the four-digit
        # area. This uses the existing plate crop and never guesses characters from
        # a single ambiguous full-crop OCR result.
        numeric_suffix = ""
        numeric_confidence = 0.0
        used_position_correction = False
        has_complete_valid_candidate = any(
            _looks_like_registration(item[1]) for item in candidates
        )
        needs_indian_correction = not has_complete_valid_candidate and any(
            len(re.sub(r"[^A-Z0-9]", "", item[1].upper())) in (10, 11)
            and not _looks_like_registration(item[1])
            and re.sub(r"[^A-Z]", "", item[1].upper())[:2]
            for item in candidates
        )
        if needs_indian_correction:
            crop = preprocessed.cropped_bgr
            crop_height, crop_width = crop.shape[:2]
            numeric_area = crop[:, max(0, int(crop_width * 0.60)):]
            if numeric_area.size and numeric_area.shape[1] >= 8:
                scale = max(1.0, 96.0 / max(1, numeric_area.shape[0]))
                if scale > 1.0:
                    numeric_area = cv2.resize(
                        numeric_area, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                try:
                    _, numeric_suffix, numeric_confidence = self._read_single_image(
                        reader, numeric_area, allowlist="0123456789"
                    )
                except Exception as exc:
                    raise OCRError(f"EasyOCR failed while reading plate digits: {exc}") from exc
                numeric_suffix = re.sub(r"[^0-9]", "", numeric_suffix)
                if numeric_confidence < max(0.55, active.ocr_confidence_threshold):
                    numeric_suffix = ""

            if numeric_suffix:
                used_position_correction = True
                corrected_candidates = []
                for raw_text, normalized, confidence in candidates:
                    corrected = _correct_indian_ten_character_reading(
                        normalized, numeric_suffix
                    )
                    if corrected:
                        corrected_candidates.append((raw_text, corrected, confidence))
                candidates = corrected_candidates
            if not candidates:
                return OCRResult(
                    raw_text="",
                    recognized_text="",
                    confidence=numeric_confidence,
                    success=False,
                    error_message="The complete plate did not agree with its independently read digits.",
                )

        valid_candidates = [item for item in candidates if _looks_like_registration(item[1])]
        valid_by_text: dict[str, List[Tuple[str, str, float]]] = {}
        for item in valid_candidates:
            compact = re.sub(r"[^A-Z0-9]", "", item[1].upper())
            valid_by_text.setdefault(compact, []).append(item)

        if len(valid_by_text) > 1 and used_position_correction:
            ranked = sorted(valid_by_text.items(), key=lambda item: len(item[1]), reverse=True)
            if len(ranked[0][1]) >= 2 and len(ranked[0][1]) > len(ranked[1][1]):
                valid_by_text = {ranked[0][0]: ranked[0][1]}

        if len(valid_by_text) != 1 or len(next(iter(valid_by_text.values()), [])) < 2:
            best_raw, _, best_conf = max(candidates, key=lambda item: item[2])
            has_conflicting_valid_reads = len(valid_by_text) > 1
            return OCRResult(
                raw_text="" if has_conflicting_valid_reads else best_raw,
                recognized_text="",
                confidence=best_conf,
                success=False,
                error_message=(
                    "OCR variants disagree on the complete registration."
                    if has_conflicting_valid_reads
                    else "A complete registration did not repeat across OCR variants."
                ),
            )

        compact_text, agreeing = next(iter(valid_by_text.items()))
        best_raw, best_norm, _ = max(agreeing, key=lambda item: item[2])
        confidence = sum(item[2] for item in agreeing) / len(agreeing)

        if confidence < active.ocr_confidence_threshold:
            return OCRResult(
                raw_text=best_raw,
                recognized_text="",
                confidence=confidence,
                success=False,
                error_message=(
                    f"OCR confidence ({confidence * 100:.1f}%) below threshold "
                    f"({active.ocr_confidence_threshold * 100:.0f}%)."
                ),
            )

        return OCRResult(
            raw_text=best_raw,
            recognized_text=compact_text or best_norm,
            confidence=confidence,
            success=True,
            error_message=None,
        )

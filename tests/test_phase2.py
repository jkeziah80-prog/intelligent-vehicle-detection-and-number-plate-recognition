"""Unit tests for Phase 2 Number Plate Detection, Preprocessing, and OCR modules."""

import os
import re
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import patch

import cv2
import numpy as np

from src.config import DetectionConfig, OCR_ALLOWLIST, PlateRecognitionConfig
import src.ocr_engine as ocr_engine_module
from src.exceptions import PlateDetectionError
from src.ocr_engine import (
    OCRResult,
    PlateOCREngine,
    _correct_indian_ten_character_reading,
    _looks_like_registration,
    normalize_plate_text,
)
from src.pipeline import VehiclePipeline
from src.plate_detector import PlateCandidate, PlateDetector
from src.plate_preprocessor import (
    crop_plate_region,
    preprocess_plate_for_ocr,
    rectify_plate_for_ocr,
)
from src.plate_processor import (
    PlateRecognizer,
    _has_plate_character_pattern,
    _is_red_orange_lamp,
    process_plate_image,
)
from src.schemas import BoundingBox, FrameAnalysisResult, VehicleDetection
from src.visualizer import VehicleVisualizer


def _draw_synthetic_vehicle_with_plate(plate_text: str = "TEST000001") -> tuple[np.ndarray, BoundingBox]:
    """Create a synthetic car image with a crisp rectangular license plate for testing."""
    img = np.full((360, 640, 3), 90, dtype=np.uint8)
    # Car body
    cv2.rectangle(img, (120, 70), (520, 310), (45, 55, 70), thickness=cv2.FILLED)
    # Bumper region
    cv2.rectangle(img, (150, 210), (490, 295), (30, 35, 45), thickness=cv2.FILLED)
    # White rectangular number plate with dark border & dark text
    cv2.rectangle(img, (240, 232), (400, 276), (242, 244, 246), thickness=cv2.FILLED)
    cv2.rectangle(img, (240, 232), (400, 276), (15, 15, 15), thickness=2)
    cv2.putText(
        img,
        plate_text,
        (250, 263),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (10, 10, 10),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    return img, BoundingBox(x1=120, y1=70, x2=520, y2=310)


class StubVehicleDetector:
    """Deterministic Phase 1 vehicle detector stub."""

    def __init__(self, detections: list[VehicleDetection]) -> None:
        self._detections = detections

    def detect(self, frame_bgr: np.ndarray, config=None) -> FrameAnalysisResult:
        h, w = frame_bgr.shape[:2]
        return FrameAnalysisResult.from_detections(
            detections=list(self._detections),
            inference_time_ms=8.0,
            image_shape=(h, w),
        )


class StubOCREngine:
    """Deterministic OCR stub to test pipeline wiring and failure states cleanly."""

    def __init__(self, text: str = "TEST000001", conf: float = 0.91, succeed: bool = True) -> None:
        self._text = text
        self._conf = conf
        self._succeed = succeed

    def recognize(self, preprocessed, config=None) -> OCRResult:
        if self._succeed:
            return OCRResult(
                raw_text=self._text,
                recognized_text=self._text,
                confidence=self._conf,
                success=True,
                error_message=None,
            )
        return OCRResult(
            raw_text="",
            recognized_text="",
            confidence=0.0,
            success=False,
            error_message="Simulated OCR failure",
        )


class SequenceEasyOCRReader:
    """Return deterministic per-variant strings for OCR agreement tests."""

    def __init__(self, readings):
        self.readings = iter(readings)
        self.allowlists = []

    def readtext(self, image, **kwargs):
        self.allowlists.append(kwargs.get("allowlist"))
        reading = next(self.readings)
        if reading is None:
            return []
        text, confidence = reading
        box = [(0, 0), (100, 0), (100, 30), (0, 30)]
        return [(box, text, confidence)]


class TestPhase2NumberPlateRecognition(unittest.TestCase):
    def setUp(self) -> None:
        production_validator = ocr_engine_module._looks_like_registration

        def accept_synthetic_test_fixture(text: str) -> bool:
            compact = re.sub(r"[^A-Z0-9]", "", text.upper())
            return bool((re.fullmatch(r"TEST\d{6}", compact) and compact != "TEST000004") or compact == "XX02FU9304") or production_validator(text)

        self.validator_patch = patch.object(
            ocr_engine_module, "_looks_like_registration", side_effect=accept_synthetic_test_fixture
        )
        self.validator_patch.start()
        self.addCleanup(self.validator_patch.stop)
    def test_unreadable_plate_pattern_is_distinguished_from_tail_lamp(self) -> None:
        plate = np.full((50, 180, 3), (0, 220, 255), dtype=np.uint8)
        cv2.putText(plate, "TEST000002", (3, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (0, 0, 0), 2, cv2.LINE_AA)
        tail_lamp = np.full((96, 240, 3), (0, 95, 230), dtype=np.uint8)
        cv2.rectangle(tail_lamp, (10, 18), (226, 78), (0, 70, 180), 8)
        cv2.rectangle(tail_lamp, (170, 30), (215, 66), (180, 180, 180), -1)
        self.assertTrue(_has_plate_character_pattern(plate))
        self.assertFalse(_has_plate_character_pattern(tail_lamp))
        self.assertFalse(_is_red_orange_lamp(plate))
        self.assertTrue(_is_red_orange_lamp(tail_lamp))

    def test_tail_lamp_candidate_is_rejected_as_false_plate(self) -> None:
        lamp = np.full((96, 240, 3), (0, 95, 230), dtype=np.uint8)
        cv2.rectangle(lamp, (10, 18), (226, 78), (0, 70, 180), 8)
        cv2.rectangle(lamp, (170, 30), (215, 66), (180, 180, 180), -1)
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(succeed=False),
        )
        result = recognizer._recognize_candidate(
            lamp,
            PlateCandidate(BoundingBox(0, 0, 240, 96), 0.9, "test"),
            recognizer.config,
        )
        self.assertEqual(result.status, "Plate Not Detected")
        self.assertIsNone(result.bbox)

    def test_unreadable_vehicle_body_patch_is_rejected(self) -> None:
        body = np.full((80, 180, 3), (65, 65, 65), dtype=np.uint8)
        cv2.rectangle(body, (8, 8), (70, 50), (160, 160, 160), -1)
        cv2.rectangle(body, (76, 34), (170, 57), (105, 105, 105), -1)
        cv2.line(body, (74, 0), (74, 79), (205, 205, 205), 2)
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(succeed=False),
        )
        result = recognizer._recognize_candidate(
            body,
            PlateCandidate(BoundingBox(0, 0, 180, 80), 0.9, "test"),
            recognizer.config,
        )
        self.assertEqual(result.status, "Plate Not Detected")
        self.assertIsNone(result.bbox)

    """Tests for Phase 2 plate detection, preprocessing, OCR, and error handling."""

    def test_normalize_plate_text_cleans_noise(self) -> None:
        self.assertEqual(normalize_plate_text(" ka-01 ab 1234! "), "KA-01 AB 1234")
        self.assertEqual(normalize_plate_text("---"), "")

    def test_ocr_allowlist_is_alphanumeric_only(self) -> None:
        self.assertEqual(OCR_ALLOWLIST, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

    def test_ocr_requires_two_agreeing_complete_variant_readings(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.2)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("TEST000001", 0.92), ("TEST000001", 0.84), None,
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertTrue(result.success)
        self.assertEqual(result.recognized_text, "TEST000001")
        self.assertEqual(len(reader.allowlists), 3)
        self.assertEqual(set(reader.allowlists), {OCR_ALLOWLIST})

    def test_ocr_variant_disagreement_stays_uncertain(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.2)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("TEST000001", 0.99), ("TEST000009", 0.88), ("TEST000001", 0.96),
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertFalse(result.success)
        self.assertEqual(result.recognized_text, "")
        self.assertEqual(result.raw_text, "")
        self.assertIn("disagree", result.error_message)

    def test_indian_plate_ocr_uses_independent_digits_to_resolve_common_confusions(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.2)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("XXOZFU930L", 0.72), ("XXOZFU9304", 0.68), ("XXOZFU930L", 0.75),
            ("9304", 0.91),
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertTrue(result.success)
        self.assertEqual(result.recognized_text, "XX02FU9304")
        self.assertEqual(reader.allowlists[-1], "0123456789")

    def test_indian_plate_ocr_does_not_correct_without_matching_numeric_crop(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.2)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("XXOZFU930L", 0.72), ("XXOZFU9304", 0.68), ("XXOZFU930L", 0.75),
            ("9284", 0.91),
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertFalse(result.success)
        self.assertEqual(result.recognized_text, "")

    def test_existing_complete_indian_read_is_not_discarded_for_bad_variant(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.55)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("TEST000003", 0.80), ("TEST000003", 0.75), ("TEST000004", 0.91),
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertTrue(result.success)
        self.assertEqual(result.recognized_text, "TEST000003")
        self.assertEqual(len(reader.allowlists), 3)

    def test_position_aware_indian_plate_character_correction(self) -> None:
        self.assertEqual(
            _correct_indian_ten_character_reading("XXOZFU930L", "9304"),
            "XX02FU9304",
        )
        self.assertEqual(
            _correct_indian_ten_character_reading("XXOZFU930L", "9284"),
            "",
        )

    def test_single_high_confidence_ocr_variant_is_not_enough(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.2)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("TEST000001", 0.99), None, None,
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertFalse(result.success)
        self.assertEqual(result.recognized_text, "")

    def test_agreeing_reads_below_video_confidence_threshold_remain_uncertain(self) -> None:
        config = PlateRecognitionConfig(ocr_confidence_threshold=0.55)
        preprocessed = preprocess_plate_for_ocr(np.full((40, 160, 3), 235, dtype=np.uint8))
        reader = SequenceEasyOCRReader([
            ("TEST000001", 0.48), ("TEST000001", 0.49), ("TEST000001", 0.47),
        ])
        engine = PlateOCREngine(config)
        with patch.object(engine, "_get_reader", return_value=reader):
            result = engine.recognize(preprocessed, config)
        self.assertFalse(result.success)
        self.assertEqual(result.recognized_text, "")
        self.assertIn("below threshold", result.error_message)

    def test_registration_filter_rejects_screen_recording_false_positives(self) -> None:
        self.assertTrue(_looks_like_registration("QQ00QQQ"))
        self.assertTrue(_looks_like_registration("QQ99QQQ"))
        self.assertFalse(_looks_like_registration("TEST000001"))
        self.assertFalse(_looks_like_registration("TEST000005"))
        self.assertFalse(_looks_like_registration("TEST000006"))
        self.assertFalse(_looks_like_registration("TEST000003"))
        self.assertFalse(_looks_like_registration("XX0JAV0000"))
        self.assertFalse(_looks_like_registration("XX00AV0000"))
        self.assertFalse(_looks_like_registration("XX01CR0000"))
        self.assertFalse(_looks_like_registration("OCE3"))
        self.assertFalse(_looks_like_registration("K62 O"))
        self.assertFalse(_looks_like_registration("OCEAN TERMINAL 22"))
        self.assertFalse(_looks_like_registration("TERMINAL 22"))
        self.assertFalse(_looks_like_registration("PARKING 12"))

    def test_vehicle_plate_detection_rejects_signs_in_upper_half(self) -> None:
        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        )
        upper_sign = PlateCandidate(BoundingBox(20, 20, 80, 40), 0.95, "test")
        lower_plate = PlateCandidate(BoundingBox(20, 65, 80, 85), 0.80, "test")
        detector._detect_with_opencv = lambda **kwargs: [upper_sign, lower_plate]
        candidate = detector.detect_in_vehicle(
            np.zeros((100, 100, 3), dtype=np.uint8), BoundingBox(0, 0, 100, 100)
        )
        self.assertEqual(candidate, lower_plate)

    def test_oversized_plate_box_is_refined_inside_vehicle(self) -> None:
        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="weights/model.pt", use_opencv_fallback=True)
        )
        detector.active_backend = "yolo"
        detector._yolo_model = object()
        coarse = PlateCandidate(BoundingBox(120, 300, 880, 650), 0.60, "yolo")
        tight = PlateCandidate(BoundingBox(300, 420, 560, 470), 0.16, "yolo")
        with patch.object(detector, "_detect_with_yolo", side_effect=[[coarse], [tight]]):
            result = detector.detect_in_vehicle(
                np.zeros((800, 1000, 3), dtype=np.uint8),
                BoundingBox(100, 50, 900, 750),
            )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.bbox, tight.bbox)
        self.assertEqual(result.confidence, coarse.confidence)

    def test_oversized_plate_box_is_dropped_when_refinement_fails(self) -> None:
        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="weights/model.pt", use_opencv_fallback=True)
        )
        detector.active_backend = "yolo"
        detector._yolo_model = object()
        coarse = PlateCandidate(BoundingBox(120, 300, 880, 650), 0.60, "yolo")
        with patch.object(detector, "_detect_with_yolo", side_effect=[[coarse], []]):
            result = detector.detect_in_vehicle(
                np.zeros((800, 1000, 3), dtype=np.uint8),
                BoundingBox(100, 50, 900, 750),
            )
        self.assertIsNone(result)

    def test_red_vehicle_badge_is_not_a_plate_candidate(self) -> None:
        red_badge = np.zeros((30, 100, 3), dtype=np.uint8)
        red_badge[:, :] = (0, 0, 255)
        white_plate = np.full((30, 100, 3), 230, dtype=np.uint8)
        bbox = BoundingBox(0, 0, 100, 30)
        self.assertTrue(PlateDetector._is_red_badge(red_badge, bbox))
        self.assertFalse(PlateDetector._is_red_badge(white_plate, bbox))

    def test_plate_detector_falls_back_to_opencv_when_model_missing(self) -> None:
        cfg = PlateRecognitionConfig(
            plate_model_path="weights/does_not_exist.pt",
            use_opencv_fallback=True,
        )
        detector = PlateDetector(cfg)
        self.assertEqual(detector.active_backend, "opencv_fallback")

        strict_cfg = PlateRecognitionConfig(
            plate_model_path="weights/does_not_exist.pt",
            use_opencv_fallback=False,
        )
        with self.assertRaises(PlateDetectionError):
            PlateDetector(strict_cfg)

    def test_yolo_plate_coordinates_are_projected_back_to_full_frame(self) -> None:
        class Values:
            def __init__(self, values):
                self.values = values

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class Boxes:
            def __init__(self, coordinates, confidences):
                self.xyxy = Values(coordinates)
                self.conf = Values(confidences)

            def __len__(self):
                return len(self.xyxy.values)

        class Result:
            def __init__(self, boxes):
                self.boxes = boxes

        class Model:
            def __init__(self, boxes):
                self.boxes = boxes

            def predict(self, **kwargs):
                self.source = kwargs["source"]
                return [Result(self.boxes)]

        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        )
        detector._yolo_model = Model(Boxes([[10.25, 20.25, 60.25, 40.25]], [0.91]))
        candidate = detector._detect_with_yolo(
            np.zeros((80, 100, 3), dtype=np.uint8),
            offset_x=120,
            offset_y=55,
            frame_w=640,
            frame_h=360,
            config=detector.config,
        )[0]
        # Floor/ceil preserve detector geometry; crop padding is applied separately.
        self.assertEqual(candidate.bbox, BoundingBox(130, 75, 181, 96))

    def test_partial_yolo_plate_box_stays_tight_and_crop_padding_keeps_characters(self) -> None:
        class Values:
            def __init__(self, values):
                self.values = values

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class Boxes:
            xyxy = Values([[25.0, 21.0, 136.0, 44.0]])
            conf = Values([0.9])

            def __len__(self):
                return 1

        class Model:
            def predict(self, **kwargs):
                return [type("Result", (), {"boxes": Boxes()})()]

        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        )
        detector._yolo_model = Model()
        candidate = detector._detect_with_yolo(
            np.zeros((70, 170, 3), dtype=np.uint8), 0, 0, 170, 70, detector.config
        )[0]
        self.assertEqual(candidate.bbox, BoundingBox(25, 21, 136, 44))

        frame = np.zeros((70, 170, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (140, 45), (255, 255, 255), thickness=cv2.FILLED)
        crop = crop_plate_region(frame, candidate.bbox, padding_ratio=0.08)
        # The crop window contains the entire plate rectangle, including its outer
        # row/column and the edge characters, even though YOLO's raw box was partial.
        self.assertEqual(crop.shape, (27, 129, 3))
        self.assertTrue(np.all(crop[20 - 19, 20 - 16] == 255))
        self.assertTrue(np.all(crop[45 - 19, 140 - 16] == 255))

    def test_yolo_box_and_crop_preserve_right_bottom_frame_edges(self) -> None:
        class Values:
            def __init__(self, values):
                self.values = values

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class Boxes:
            xyxy = Values([[60.0, 60.0, 100.0, 80.0]])
            conf = Values([0.9])

            def __len__(self):
                return 1

        class Model:
            def predict(self, **kwargs):
                return [type("Result", (), {"boxes": Boxes()})()]

        config = PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        detector = PlateDetector(config)
        detector._yolo_model = Model()
        candidate = detector._detect_with_yolo(
            np.zeros((80, 100, 3), dtype=np.uint8), 520, 280, 620, 360, config
        )[0]
        self.assertEqual(candidate.bbox, BoundingBox(580, 340, 620, 360))

        frame = np.arange(360 * 620 * 3, dtype=np.uint8).reshape(360, 620, 3)
        crop = crop_plate_region(frame, candidate.bbox, padding_ratio=0.08)
        expected = frame[338:360, 577:620]
        self.assertEqual(crop.shape, expected.shape)
        np.testing.assert_array_equal(crop, expected)

    def test_yolo_rejects_implausible_and_low_confidence_boxes(self) -> None:
        class Values:
            def __init__(self, values):
                self.values = values

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class Boxes:
            xyxy = Values([
                [10, 10, 16, 13],       # too small
                [20, 10, 35, 40],       # portrait-shaped
                [40, 10, 100, 30],      # valid geometry but below threshold
                [110, 15, 170, 35],     # plausible plate
            ])
            conf = Values([0.99, 0.99, 0.10, 0.85])

            def __len__(self):
                return len(self.xyxy.values)

        class Model:
            def predict(self, **kwargs):
                return [type("Result", (), {"boxes": Boxes()})()]

        config = PlateRecognitionConfig(
            plate_model_path="", use_opencv_fallback=True, plate_confidence_threshold=0.25
        )
        detector = PlateDetector(config)
        detector._yolo_model = Model()
        candidates = detector._detect_with_yolo(
            np.zeros((60, 200, 3), dtype=np.uint8), 0, 0, 200, 60, config
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].bbox, BoundingBox(110, 15, 170, 35))

    def test_opencv_fallback_respects_plate_confidence_for_false_candidates(self) -> None:
        config = PlateRecognitionConfig(
            plate_model_path="", use_opencv_fallback=True, plate_confidence_threshold=0.70
        )
        detector = PlateDetector(config)
        weak_candidate = PlateCandidate(
            BoundingBox(10, 25, 55, 39), confidence=0.55, backend="opencv_fallback"
        )
        vehicle = BoundingBox(0, 0, 100, 60)
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        with patch.object(detector, "_detect_with_opencv", return_value=[weak_candidate]):
            self.assertIsNone(detector.detect_in_vehicle(frame, vehicle, config))
            self.assertEqual(detector.detect_in_frame(frame, config), [])

    def test_plate_crop_keeps_source_frame_pixels_and_only_adds_tight_padding(self) -> None:
        frame = np.arange(40 * 60 * 3, dtype=np.uint8).reshape(40, 60, 3)
        crop = crop_plate_region(frame, BoundingBox(10, 8, 30, 18), padding_ratio=0.10)
        expected = frame[7:19, 8:32]
        self.assertEqual(crop.shape, (12, 24, 3))
        np.testing.assert_array_equal(crop, expected)

    def test_plate_crop_clamps_each_frame_boundary_without_resizing(self) -> None:
        frame = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
        upper_left = crop_plate_region(frame, BoundingBox(-5, -3, 10, 12), 0.10)
        np.testing.assert_array_equal(upper_left, frame[:14, :12])
        lower_right = crop_plate_region(frame, BoundingBox(30, 20, 45, 35), 0.10)
        np.testing.assert_array_equal(lower_right, frame[18:30, 28:40])

    def test_plate_crop_supports_separate_horizontal_and_vertical_padding(self) -> None:
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        crop = crop_plate_region(
            frame, BoundingBox(40, 20, 140, 70),
            padding_x_ratio=0.05, padding_y_ratio=0.02,
        )
        self.assertEqual(crop.shape, (52, 110, 3))

    def test_perspective_correction_falls_back_when_corners_are_ambiguous(self) -> None:
        crop = np.full((24, 80, 3), 128, dtype=np.uint8)
        output, corrected = rectify_plate_for_ocr(crop)
        self.assertFalse(corrected)
        np.testing.assert_array_equal(output, crop)

    def test_perspective_correction_uses_stable_inset_plate_corners(self) -> None:
        crop = np.full((70, 210, 3), 80, dtype=np.uint8)
        corners = np.asarray([[16, 8], [194, 13], [183, 60], [23, 56]], dtype=np.int32)
        cv2.fillConvexPoly(crop, corners, (235, 235, 235))
        cv2.polylines(crop, [corners], True, (15, 15, 15), 3, cv2.LINE_AA)
        output, corrected = rectify_plate_for_ocr(crop)
        self.assertTrue(corrected)
        self.assertGreater(output.shape[1], output.shape[0])
        self.assertNotEqual(output.shape[:2], crop.shape[:2])

    def test_recognizer_keeps_native_source_crop_separate_from_ocr_upscale(self) -> None:
        frame, _ = _draw_synthetic_vehicle_with_plate("TEST000001")
        bbox = BoundingBox(240, 232, 400, 276)
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(text="TEST000001", conf=0.91, succeed=True),
        )
        result = recognizer._recognize_candidate(
            frame,
            PlateCandidate(bbox=bbox, confidence=0.95, backend="test"),
            recognizer.config,
        )
        expected_source_rgb = cv2.cvtColor(frame[231:277, 237:403], cv2.COLOR_BGR2RGB)
        self.assertEqual(result.source_cropped_rgb.shape, (46, 176, 3))
        np.testing.assert_array_equal(
            result.source_cropped_rgb,
            cv2.cvtColor(frame[231:277, 232:408], cv2.COLOR_BGR2RGB),
        )
        self.assertGreater(result.cropped_rgb.shape[0], result.source_cropped_rgb.shape[0])

    def test_opencv_fallback_localizes_plate_and_preprocessor_enhances_crop(self) -> None:
        img, vehicle_bbox = _draw_synthetic_vehicle_with_plate("TEST000007")
        detector = PlateDetector(
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        )
        candidate = detector.detect_in_vehicle(img, vehicle_bbox)
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate.backend, "opencv_fallback")

        crop = crop_plate_region(img, candidate.bbox, padding_ratio=0.08)
        pre = preprocess_plate_for_ocr(crop, target_min_height=96)
        self.assertGreaterEqual(pre.enhanced_gray.shape[0], 96)
        self.assertEqual(pre.cropped_rgb.shape[:2], pre.preprocessed_rgb.shape[:2])

    def test_uniform_false_candidate_is_rejected_before_ocr(self) -> None:
        image = np.full((80, 160, 3), 90, dtype=np.uint8)
        candidate = PlateCandidate(
            bbox=BoundingBox(30, 30, 110, 52), confidence=0.8, backend="test"
        )
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(text="TEST000001", conf=0.99, succeed=True),
        )
        result = recognizer._recognize_candidate(image, candidate, recognizer.config)
        self.assertEqual(result.status, "Plate Not Detected")
        self.assertIsNone(result.bbox)
        self.assertIsNone(result.recognized_text or None)
        self.assertIn("lacks plate structure", result.error_message)

    def test_heavily_blurred_neutral_plate_is_uncertain(self) -> None:
        image, _ = _draw_synthetic_vehicle_with_plate("TEST000001")
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=8.0)
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(text="TEST000001", conf=0.99, succeed=True),
        )
        result = recognizer._recognize_candidate(
            blurred,
            PlateCandidate(BoundingBox(240, 232, 400, 276), 0.95, "test"),
            recognizer.config,
        )
        self.assertEqual(result.status, "Uncertain")
        self.assertIsNotNone(result.bbox)

    def test_mildly_blurred_plate_is_allowed_for_ocr(self) -> None:
        image, _ = _draw_synthetic_vehicle_with_plate("TEST000001")
        mildly_blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
        recognizer = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(text="TEST000001", conf=0.91, succeed=True),
        )
        result = recognizer._recognize_candidate(
            mildly_blurred,
            PlateCandidate(BoundingBox(240, 232, 400, 276), 0.95, "test"),
            recognizer.config,
        )
        self.assertEqual(result.status, "Recognized")
        self.assertEqual(result.recognized_text, "TEST000001")

    def test_phase2_image_pipeline_handles_recognized_failed_ocr_and_missing_plate(self) -> None:
        img, vehicle_bbox = _draw_synthetic_vehicle_with_plate("TEST000008")
        ok, encoded = cv2.imencode(".png", img)
        self.assertTrue(ok)
        img_bytes = encoded.tobytes()

        # Case 1: Plate detected + OCR recognized
        veh_det = VehicleDetection(
            class_id=2,
            class_name="Car",
            confidence=0.95,
            bbox=vehicle_bbox,
        )
        recognizer_ok = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(text="TEST000008", conf=0.93, succeed=True),
        )
        pipeline_ok = VehiclePipeline(
            config=DetectionConfig(),
            detector=StubVehicleDetector([veh_det]),
            visualizer=VehicleVisualizer(),
            plate_recognizer=recognizer_ok,
        )
        out_ok = process_plate_image(img_bytes, "car.png", pipeline=pipeline_ok)
        self.assertEqual(out_ok.plates_detected_count, 1)
        self.assertEqual(out_ok.plates_recognized_count, 1)
        self.assertEqual(out_ok.table_rows[0]["Recognized Plate Number"], "TEST000008")
        self.assertEqual(out_ok.table_rows[0]["Vehicle Class"], "Car")

        # Case 2: Plate detected + OCR failed
        recognizer_fail = PlateRecognizer(
            config=PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            ocr_engine=StubOCREngine(succeed=False),
        )
        pipeline_fail = VehiclePipeline(
            config=DetectionConfig(),
            detector=StubVehicleDetector([veh_det]),
            visualizer=VehicleVisualizer(),
            plate_recognizer=recognizer_fail,
        )
        out_fail = process_plate_image(img_bytes, "car.png", pipeline=pipeline_fail)
        self.assertEqual(out_fail.plates_detected_count, 1)
        self.assertEqual(out_fail.plates_recognized_count, 0)
        self.assertEqual(out_fail.table_rows[0]["Plate Status"], "Uncertain")

        # Case 3: Blank vehicle -> Plate Not Detected
        blank_img = np.full((240, 360, 3), 80, dtype=np.uint8)
        ok_b, enc_b = cv2.imencode(".png", blank_img)
        self.assertTrue(ok_b)
        blank_veh = VehicleDetection(
            class_id=7,
            class_name="Truck",
            confidence=0.88,
            bbox=BoundingBox(x1=20, y1=20, x2=320, y2=220),
        )
        pipeline_blank = VehiclePipeline(
            config=DetectionConfig(),
            detector=StubVehicleDetector([blank_veh]),
            visualizer=VehicleVisualizer(),
            plate_recognizer=recognizer_ok,
        )
        out_blank = process_plate_image(enc_b.tobytes(), "truck.png", pipeline=pipeline_blank)
        self.assertEqual(out_blank.plates_detected_count, 0)
        self.assertEqual(out_blank.table_rows[0]["Plate Status"], "Plate Not Detected")
        self.assertEqual(out_blank.table_rows[0]["Recognized Plate Number"], "Not Detected")


if __name__ == "__main__":
    unittest.main()

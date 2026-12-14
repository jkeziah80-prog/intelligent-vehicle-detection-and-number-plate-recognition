"""Video Phase 2 tracking and plate-only output tests."""

import os
import re
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from src.config import DetectionConfig, PlateRecognitionConfig
from src.exceptions import InvalidMediaError
import src.ocr_engine as ocr_engine_module
from src.plate_processor import PlateRecognizer
from src.pipeline import VehiclePipeline
from src.schemas import BoundingBox, FrameAnalysisResult, PlateDetection, VehicleDetection
from src.video_plate_processor import (
    Track,
    _create_plate_writer,
    _deduplicate_vehicle_detections,
    _draw_plate_only,
    _render_annotated_frame,
    _crossed_boundary,
    _eligible_for_plate_scan,
    _match_tracks_to_detections,
    _resolve_video_plate_consensus,
    _associate_vehicle_track_fragments,
    _smoothed_plate_bbox,
    VideoPlateSummary,
    build_video_plate_csv_rows,
    build_video_plate_report,
    PlateReadObservation,
    PlateFrameObservation,
    _resolve_plate_consensus,
    process_plate_video_bytes,
)


class MovingDetector:
    def __init__(self):
        self.frame = 0

    def detect(self, image, config=None):
        x = 30 + self.frame * 2
        y = self.frame * 15
        self.frame += 1
        detections = [
            VehicleDetection(2, "Car", 0.9, BoundingBox(x, y, x + 100, y + 70)),
            VehicleDetection(7, "Truck", 0.88, BoundingBox(120, y - 5, 190, y + 75)),
        ]
        return FrameAnalysisResult.from_detections(detections, image_shape=image.shape[:2])


class StationaryStraddlingDetector:
    def detect(self, image, config=None):
        vehicle = VehicleDetection(2, "Car", 0.9, BoundingBox(10, 50, 110, 100))
        return FrameAnalysisResult.from_detections([vehicle], image_shape=image.shape[:2])


class OneFrameMissDetector(MovingDetector):
    def detect(self, image, config=None):
        frame_idx = self.frame
        result = super().detect(image, config)
        if frame_idx == 1:
            result.detections = result.detections[1:]
            result = FrameAnalysisResult.from_detections(result.detections, image_shape=image.shape[:2])
        return result


class PlateStub(PlateRecognizer):
    def __init__(self, succeed=True):
        # Avoid initializing model backends or EasyOCR.
        self.config = PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        self.plate_detector = type("Backend", (), {"active_backend": "test", "status_message": "test"})()
        self.ocr_engine = None
        self.succeed = succeed

    def enrich_detections(self, frame_bgr, detections, config=None, preserve_candidate_boxes=False):
        enriched = []
        for detection in detections:
            x = detection.bbox.x1 + 30
            plate = PlateDetection(
                bbox=BoundingBox(x, 75, x + 42, 89), detector_backend="test",
                raw_text="TEST000001" if self.succeed else "",
                recognized_text="TEST000001" if self.succeed else "",
                ocr_confidence=0.91 if self.succeed else 0.0,
                status="Recognized" if self.succeed else "OCR Failed",
                error_message=None if self.succeed else "Simulated low confidence OCR",
                cropped_rgb=np.full((14, 42, 3), 180, dtype=np.uint8),
            )
            enriched.append(VehicleDetection(detection.class_id, detection.class_name,
                                             detection.confidence, detection.bbox, plate))
        return enriched


class CountingPlateStub(PlateStub):
    def __init__(self):
        super().__init__()
        self.enriched_vehicle_count = 0

    def enrich_detections(self, frame_bgr, detections, config=None, preserve_candidate_boxes=False):
        self.enriched_vehicle_count += len(detections)
        return super().enrich_detections(frame_bgr, detections, config, preserve_candidate_boxes)


class InvalidFormatPlateStub(PlateStub):
    def __init__(self):
        super().__init__(succeed=False)

    def enrich_detections(self, frame_bgr, detections, config=None, preserve_candidate_boxes=False):
        enriched = super().enrich_detections(frame_bgr, detections, config, preserve_candidate_boxes)
        return [
            replace(
                vehicle,
                plate_data=replace(
                    vehicle.plate_data,
                    raw_text="HHOZFU9304",
                    status="Uncertain",
                    ocr_confidence=0.76,
                ),
            )
            for vehicle in enriched
        ]


def make_video_bytes(frame_count=3):
    with tempfile.TemporaryDirectory() as temp:
        path = os.path.join(temp, "sample.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (200, 120))
        if not writer.isOpened():
            raise RuntimeError("MJPG writer unavailable")
        for _ in range(frame_count):
            writer.write(np.zeros((120, 200, 3), dtype=np.uint8))
        writer.release()
        with open(path, "rb") as stream:
            return stream.read()


class TestVideoPlatePipeline(unittest.TestCase):
    def setUp(self) -> None:
        production_validator = ocr_engine_module._looks_like_registration

        def accept_synthetic_test_fixture(text: str) -> bool:
            compact = re.sub(r"[^A-Z0-9]", "", text.upper())
            return bool(re.fullmatch(r"TEST\d{6}", compact)) or production_validator(text)

        self.validator_patch = patch(
            "src.video_plate_processor._looks_like_registration",
            side_effect=accept_synthetic_test_fixture,
        )
        self.validator_patch.start()
        self.addCleanup(self.validator_patch.stop)
    def test_download_report_preserves_counts_and_hides_uncertain_text(self):
        summary = VideoPlateSummary(
            output_video_path="output.mp4",
            output_mime_type="video/mp4",
            codec_used="mp4v",
            total_frames=401,
            processed_frames=401,
            fps=30.0,
            plates_detected=2,
            plates_recognized=1,
            plates_uncertain=1,
            records=[
                {
                    "tracking_id": 1, "status": "Recognized", "plate_text": "TEST000001",
                    "first_seen_timestamp": "0:00:00.200000", "latest_seen_timestamp": "0:00:00.400000",
                    "detection_confidence": 0.9, "ocr_confidence": 0.8, "accepted_read_count": 2,
                    "bbox_xyxy_pixels": [10, 20, 80, 40],
                },
                {
                    "tracking_id": 2, "status": "Uncertain", "plate_text": None,
                    "first_seen_timestamp": "0:00:01.000000", "latest_seen_timestamp": "0:00:01.200000",
                    "detection_confidence": 0.85, "ocr_confidence": 0.48, "accepted_read_count": 0,
                    "bbox_xyxy_pixels": [100, 120, 180, 145], "raw_text": "UNVERIFIED",
                },
            ],
        )
        report = build_video_plate_report(summary)
        csv_rows = build_video_plate_csv_rows(summary)
        self.assertEqual(report["frames_processed"], 401)
        self.assertEqual(report["plates_detected"], 2)
        self.assertEqual(report["plates_recognized"], 1)
        self.assertEqual(report["plates_uncertain"], 1)
        self.assertIsNone(report["records"][1]["plate_text"])
        self.assertNotIn("raw_text", report["records"][1])
        self.assertEqual(csv_rows[0]["registration"], "TEST000001")
        self.assertEqual(csv_rows[1]["registration"], "")
        self.assertEqual(csv_rows[0]["vehicle_track_ids"], "1")

    def test_boundary_crossing_requires_observed_side_change(self):
        boundary = 77.0
        self.assertFalse(_crossed_boundary(None, 90.0, boundary))
        self.assertFalse(_crossed_boundary(85.0, 90.0, boundary))
        self.assertFalse(_crossed_boundary(60.0, 70.0, boundary))
        self.assertTrue(_crossed_boundary(70.0, 80.0, boundary))
        self.assertTrue(_crossed_boundary(80.0, 70.0, boundary))

    def test_initially_beyond_vehicle_is_scanned_without_faking_a_crossing(self):
        self.assertFalse(_crossed_boundary(None, 90.0, 77.0))
        self.assertTrue(_eligible_for_plate_scan(False, True, False))
        self.assertFalse(_eligible_for_plate_scan(False, True, True))
        self.assertFalse(_eligible_for_plate_scan(False, False, False))

    def test_phase3_records_each_observed_vehicle_crossing_once(self):
        summary = process_plate_video_bytes(
            make_video_bytes(), "crossings.avi", MovingDetector(), PlateStub(),
            DetectionConfig(),
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True,
                                   scan_all_visible_vehicles=True),
            record_boundary_events=True,
        )
        try:
            event_ids = [event["vehicle_track_id"] for event in summary.boundary_events]
            self.assertEqual(len(event_ids), len(set(event_ids)))
            self.assertTrue(event_ids)
            self.assertTrue(all(event["direction"] == "top_to_bottom" for event in summary.boundary_events))
            self.assertTrue(all(
                event["recognition_status"] != "Confirmed" or event["registration"]
                for event in summary.boundary_events
            ))
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_vehicle_already_beyond_line_at_clip_start_triggers_plate_scan(self):
        recognizer = CountingPlateStub()
        summary = process_plate_video_bytes(
            make_video_bytes(), "static_straddler.avi", StationaryStraddlingDetector(),
            recognizer, DetectionConfig(),
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
        )
        try:
            self.assertGreater(recognizer.enriched_vehicle_count, 0)
            self.assertGreaterEqual(summary.plates_detected, 1)
            self.assertTrue(summary.records[0]["initially_beyond_boundary"])
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_preview_and_export_do_not_draw_boundary_line(self):
        preview_frames = []
        summary = process_plate_video_bytes(
            make_video_bytes(), "boundary.avi", MovingDetector(), PlateStub(),
            DetectionConfig(), PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            progress_callback=lambda _, frame: preview_frames.append(frame.copy()),
        )
        try:
            boundary_y = int(round((120 - 1) * 0.65))
            self.assertTrue(preview_frames)
            # Progress frames are RGB; the source frame stays clear at the old line row.
            np.testing.assert_array_equal(preview_frames[0][boundary_y, 10], [0, 0, 0])
            cap = cv2.VideoCapture(summary.output_video_path)
            self.assertTrue(cap.isOpened())
            ok, output_frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            # Exported frames are BGR and have no line at that row.
            np.testing.assert_array_equal(output_frame[boundary_y, 10], [0, 0, 0])
            self.assertLess(int(output_frame[20, 100].max()), 40)
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_preview_receives_exact_final_export_annotation_frames(self):
        preview_frames = []
        rendered_frames = []
        render_annotations = []
        original_render = _render_annotated_frame

        def capture_render(frame, tracks):
            annotated = original_render(frame, tracks)
            rendered_frames.append(annotated.copy())
            render_annotations.append([
                (track.visible_plate.bbox.x1, track.visible_plate.bbox.y1,
                 track.visible_plate.bbox.x2, track.visible_plate.bbox.y2,
                 track.visible_plate.is_recognized, track.visible_plate.recognized_text)
                for track in tracks
                if track.visible_plate is not None and track.visible_plate.bbox is not None
            ])
            return annotated

        with patch("src.video_plate_processor._render_annotated_frame", side_effect=capture_render):
            summary = process_plate_video_bytes(
                make_video_bytes(), "smoothed_boxes.avi", MovingDetector(), PlateStub(),
                DetectionConfig(), PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
                progress_callback=lambda _, frame: preview_frames.append(frame.copy()),
            )
        try:
            self.assertEqual(len(rendered_frames), 3)
            self.assertEqual(len(preview_frames), len(rendered_frames))
            for preview, rendered in zip(preview_frames, rendered_frames):
                np.testing.assert_array_equal(
                    preview, cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
                )
            self.assertTrue(any(
                recognized and text == "TEST000001"
                for frame_annotations in render_annotations
                for *_, recognized, text in frame_annotations
            ))
            self.assertTrue(any(frame_annotations for frame_annotations in render_annotations))
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_repeated_identical_full_reading_confirms(self):
        observations = [
            PlateReadObservation(0, 0.0, BoundingBox(20, 70, 80, 90), "TEST000002", 0.55, True),
            PlateReadObservation(1, 0.2, BoundingBox(21, 70, 81, 90), "TEST000002", 0.62, True),
        ]
        result = _resolve_plate_consensus(observations)
        self.assertEqual(result.status, "Recognized")
        self.assertEqual(result.plate_text, "TEST000002")
        self.assertAlmostEqual(result.confidence, 0.585)

    def test_exact_plate_reads_confirm_across_split_vehicle_tracks(self):
        first_box = BoundingBox(0, 0, 100, 80)
        second_box = BoundingBox(8, 1, 108, 81)
        first = Track(1, first_box, 0, 0, class_id=2, initial_bbox=first_box)
        second = Track(2, second_box, 1, 1, class_id=2, initial_bbox=second_box)
        first.read_observations.append(
            PlateReadObservation(0, 0.0, BoundingBox(20, 50, 60, 65), "TEST000004", 0.72, True, 1)
        )
        second.read_observations.append(
            PlateReadObservation(1, 0.2, BoundingBox(25, 50, 65, 65), "TEST000004", 0.81, True, 2)
        )
        consensus = _resolve_video_plate_consensus({1: first, 2: second})
        self.assertEqual(consensus[1].status, "Recognized")
        self.assertEqual(consensus[2].plate_text, "TEST000004")
        self.assertEqual(_associate_vehicle_track_fragments({1: first, 2: second}), [[1, 2]])

    def test_same_text_on_unrelated_tracks_does_not_create_global_consensus(self):
        first = Track(1, BoundingBox(0, 0, 100, 80), 0, 0, class_id=2)
        second = Track(2, BoundingBox(500, 0, 600, 80), 1, 1, class_id=2)
        first.read_observations.append(
            PlateReadObservation(0, 0.0, BoundingBox(20, 50, 60, 65), "TEST000004", 0.72, True, 1)
        )
        second.read_observations.append(
            PlateReadObservation(1, 0.2, BoundingBox(520, 50, 560, 65), "TEST000004", 0.81, True, 2)
        )
        consensus = _resolve_video_plate_consensus({1: first, 2: second})
        self.assertEqual(consensus, {})

    def test_ambiguous_fragment_match_is_not_stitched(self):
        first_box = BoundingBox(100, 100, 200, 180)
        left_box = BoundingBox(80, 100, 180, 180)
        right_box = BoundingBox(120, 100, 220, 180)
        first = Track(1, first_box, 0, 0, class_id=2, initial_bbox=first_box)
        left = Track(2, left_box, 1, 1, class_id=2, initial_bbox=left_box)
        right = Track(3, right_box, 1, 1, class_id=2, initial_bbox=right_box)
        first.read_observations.append(
            PlateReadObservation(0, 0.0, BoundingBox(120, 150, 160, 165), "TEST000004", 0.72, True, 1)
        )
        left.read_observations.append(
            PlateReadObservation(1, 0.2, BoundingBox(100, 150, 140, 165), "TEST000004", 0.81, True, 2)
        )
        groups = _associate_vehicle_track_fragments({1: first, 2: left, 3: right})
        self.assertEqual(groups, [[1], [2], [3]])
        self.assertEqual(_resolve_video_plate_consensus({1: first, 2: left, 3: right}), {})

    def test_one_read_per_fragment_is_uncertain_without_safe_vehicle_link(self):
        first_box = BoundingBox(0, 0, 100, 80)
        second_box = BoundingBox(500, 0, 600, 80)
        first = Track(1, first_box, 0, 0, class_id=2, initial_bbox=first_box)
        second = Track(2, second_box, 1, 1, class_id=2, initial_bbox=second_box)
        first.read_observations.append(
            PlateReadObservation(0, 0.0, BoundingBox(20, 50, 60, 65), "TEST000004", 0.72, True, 1)
        )
        second.read_observations.append(
            PlateReadObservation(1, 0.2, BoundingBox(520, 50, 560, 65), "TEST000004", 0.81, True, 2)
        )
        self.assertEqual(_resolve_video_plate_consensus({1: first, 2: second}), {})

    def test_duplicate_same_frame_reads_do_not_confirm_across_tracks(self):
        first = Track(1, BoundingBox(0, 0, 100, 80), 0, 0, class_id=2)
        second = Track(2, BoundingBox(120, 0, 220, 80), 0, 0, class_id=2)
        for track_id, track in ((1, first), (2, second)):
            track.read_observations.append(
                PlateReadObservation(0, 0.0, BoundingBox(20, 50, 60, 65), "TEST000004", 0.8, True)
            )
        consensus = _resolve_video_plate_consensus({1: first, 2: second})
        self.assertEqual(consensus, {})

    def test_conflicting_complete_readings_remain_uncertain(self):
        observations = [
            PlateReadObservation(0, 0.0, BoundingBox(20, 70, 80, 90), "TEST000002", 0.75, True),
            PlateReadObservation(1, 0.2, BoundingBox(21, 70, 81, 90), "TEST000002", 0.73, True),
            PlateReadObservation(2, 0.4, BoundingBox(22, 70, 82, 90), "TEST000003", 0.69, True),
        ]
        result = _resolve_plate_consensus(observations)
        self.assertEqual(result.status, "Uncertain")
        self.assertIsNone(result.plate_text)
        self.assertEqual(result.candidate_readings, {"TEST000002": 2, "TEST000003": 1})

    def test_rejected_conflicting_hypothesis_does_not_veto_two_accepted_reads(self):
        observations = [
            PlateReadObservation(0, 0.0, BoundingBox(20, 70, 80, 90), "TEST000005", 0.81, True),
            PlateReadObservation(1, 0.2, BoundingBox(21, 70, 81, 90), "TEST000005", 0.76, True),
            PlateReadObservation(2, 0.4, BoundingBox(22, 70, 82, 90), "TEST000006", 0.42, False),
        ]
        result = _resolve_plate_consensus(observations)
        self.assertEqual(result.status, "Recognized")
        self.assertEqual(result.plate_text, "TEST000005")
        self.assertEqual(result.candidate_readings, {"TEST000005": 2, "TEST000006": 1})

    def test_single_complete_reading_remains_uncertain(self):
        observation = PlateReadObservation(
            0, 0.0, BoundingBox(20, 70, 80, 90), "TEST000007", 0.88, True
        )
        result = _resolve_plate_consensus([observation])
        self.assertEqual(result.status, "Uncertain")
        self.assertIsNone(result.plate_text)

    def test_plate_box_median_smoothing_rejects_single_frame_jitter(self):
        track = Track(4, BoundingBox(0, 0, 100, 80), 0, 4)
        track.plate_observations = [
            PlateFrameObservation(i, i * 0.1, box, 0.8)
            for i, box in enumerate((
                BoundingBox(30, 60, 70, 76),
                BoundingBox(31, 61, 71, 77),
                BoundingBox(80, 10, 120, 26),
                BoundingBox(32, 60, 72, 76),
                BoundingBox(33, 61, 73, 77),
            ))
        ]
        self.assertEqual(_smoothed_plate_bbox(track), BoundingBox(32, 60, 72, 76))

    def test_near_identical_cross_class_detections_do_not_duplicate_plate_tracks(self):
        detections = [
            VehicleDetection(2, "Car", 0.88, BoundingBox(10, 10, 110, 90)),
            VehicleDetection(7, "Truck", 0.62, BoundingBox(11, 10, 111, 90)),
            VehicleDetection(2, "Car", 0.80, BoundingBox(180, 10, 280, 90)),
        ]
        kept = _deduplicate_vehicle_detections(detections)
        self.assertEqual([item.class_name for item in kept], ["Car", "Car"])

    def test_overlapping_vehicle_matches_are_global_and_detection_order_independent(self):
        tracks = {
            1: Track(1, BoundingBox(0, 0, 100, 80), 0, 0),
            2: Track(2, BoundingBox(80, 0, 180, 80), 0, 0),
        }
        detections = [
            VehicleDetection(2, "Car", 0.9, BoundingBox(20, 0, 120, 80)),
            VehicleDetection(2, "Car", 0.9, BoundingBox(0, 0, 100, 80)),
        ]
        matches = _match_tracks_to_detections(tracks, [1, 2], detections, 0.25)
        self.assertEqual(matches, {1: 1, 0: 2})

    def test_vehicle_track_survives_nearby_low_iou_box_shift(self):
        tracks = {
            1: Track(1, BoundingBox(100, 100, 300, 240), 0, 0, class_id=2),
        }
        detections = [VehicleDetection(2, "Car", 0.9, BoundingBox(145, 100, 345, 240))]
        self.assertEqual(_match_tracks_to_detections(tracks, [1], detections, 0.25), {0: 1})

    def test_nearby_vehicle_of_another_class_does_not_steal_track(self):
        tracks = {
            1: Track(1, BoundingBox(100, 100, 300, 240), 0, 0, class_id=2),
        }
        detections = [VehicleDetection(7, "Truck", 0.9, BoundingBox(105, 100, 305, 240))]
        self.assertEqual(_match_tracks_to_detections(tracks, [1], detections, 0.25), {})

    def test_plate_overlay_contains_only_registration_text(self):
        plate = PlateDetection(
            bbox=BoundingBox(30, 60, 90, 80), recognized_text="TEST000008",
            ocr_confidence=0.88, status="Recognized",
        )
        track = Track(7, BoundingBox(10, 20, 130, 100), 0, 6,
                      visible_plate=plate, latest_plate_seconds=1.2)
        with patch("src.video_plate_processor.cv2.putText") as put_text, \
                patch("src.video_plate_processor.cv2.rectangle", wraps=cv2.rectangle) as rectangles:
            output = _draw_plate_only(np.zeros((120, 160, 3), dtype=np.uint8), [track])
        drawn_text = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(drawn_text, ["TEST000008"])
        self.assertEqual(rectangles.call_args_list[0].args[3], (0, 0, 255))
        self.assertEqual(output.shape, (120, 160, 3))

    def test_uncertain_candidate_is_labelled_without_guessing_text(self):
        plate = PlateDetection(
            bbox=BoundingBox(30, 60, 90, 80), recognized_text="",
            ocr_confidence=0.42, status="Uncertain",
        )
        track = Track(8, BoundingBox(10, 20, 130, 100), 0, 0,
                      visible_plate=plate, latest_plate_seconds=0.2)
        with patch("src.video_plate_processor.cv2.putText") as put_text, \
                patch("src.video_plate_processor.cv2.rectangle", wraps=cv2.rectangle) as rectangles:
            output = _draw_plate_only(np.zeros((120, 160, 3), dtype=np.uint8), [track])
        drawn_text = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(drawn_text, [])
        self.assertEqual(rectangles.call_args_list[0].args[3], (0, 0, 255))
        self.assertEqual(output.shape, (120, 160, 3))

    def test_live_callbacks_update_every_frame_and_publish_plate_crop_metadata(self):
        progress_updates = []
        crop_updates = []
        summary = process_plate_video_bytes(
            make_video_bytes(), "live.avi", MovingDetector(), PlateStub(),
            DetectionConfig(),
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
            progress_callback=lambda ratio, frame: progress_updates.append((ratio, frame.shape)),
            crop_callback=lambda crops: crop_updates.append(crops),
        )
        try:
            self.assertEqual(len(progress_updates), 3)
            self.assertEqual([round(item[0], 2) for item in progress_updates], [0.33, 0.67, 1.0])
            self.assertTrue(all(shape == (120, 200, 3) for _, shape in progress_updates))
            self.assertEqual(len(crop_updates), 2)
            latest = crop_updates[-1]
            self.assertEqual([crop["tracking_id"] for crop in latest], [1, 2])
            self.assertTrue(all(crop["status"] == "Recognized" for crop in latest))
            self.assertTrue(all(crop["plate_text"] == "TEST000001" for crop in latest))
            self.assertTrue(all(crop["image_rgb"].shape == (16, 46, 3) for crop in latest))
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_top_edge_label_is_placed_beside_plate_not_below(self):
        plate = PlateDetection(
            bbox=BoundingBox(80, 5, 140, 25), recognized_text="TEST000008",
            ocr_confidence=0.88, status="Recognized",
        )
        track = Track(3, BoundingBox(50, 0, 170, 40), 0, 1,
                      visible_plate=plate, latest_plate_seconds=0.2)
        with patch("src.video_plate_processor.cv2.rectangle", wraps=cv2.rectangle) as rectangles:
            _draw_plate_only(np.zeros((120, 640, 3), dtype=np.uint8), [track])
        # First rectangle is the plate box; second is its label panel.
        plate_box, label_panel = [call.args[1:3] for call in rectangles.call_args_list]
        self.assertEqual(plate_box, ((80, 5), (140, 25)))
        self.assertGreaterEqual(label_panel[0][0], plate_box[1][0])
        self.assertLess(label_panel[0][1], plate_box[1][1])

    def test_writer_falls_back_to_mjpg_avi(self):
        attempts = []

        class FakeWriter:
            def __init__(self, opened):
                self.opened = opened

            def isOpened(self):
                return self.opened

            def release(self):
                pass

        def fake_writer(path, fourcc, fps, size):
            attempts.append(path)
            return FakeWriter(True)

        with tempfile.TemporaryDirectory() as temp, \
                patch("src.video_plate_processor.cv2.VideoWriter", side_effect=fake_writer), \
                patch("src.video_plate_processor.cv2.VideoWriter_fourcc", return_value=1), \
                patch("src.video_plate_processor.codec_roundtrip_works", side_effect=[False, False, False, True]):
            writer, path, mime, codec = _create_plate_writer(temp, 25.0, (320, 240))
        self.assertEqual(codec, "MJPG")
        self.assertEqual(mime, "video/x-msvideo")
        self.assertTrue(path.endswith(".avi"))
        self.assertEqual(len(attempts), 1)
        writer.release()

    def test_tracks_moving_vehicle_and_writes_plate_only_video(self):
        detection_config = DetectionConfig()
        plate_config = PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True)
        pipeline = VehiclePipeline(
            config=detection_config,
            detector=MovingDetector(),
            plate_recognizer=PlateStub(),
        )
        captured_tracks = {}

        def capture_track_associations(tracks, *args, **kwargs):
            captured_tracks.update(tracks)
            return _resolve_video_plate_consensus(tracks, *args, **kwargs)

        with patch(
            "src.video_plate_processor._resolve_video_plate_consensus",
            side_effect=capture_track_associations,
        ):
            summary = process_plate_video_bytes(
                make_video_bytes(), "sample.avi", pipeline, None,
                detection_config, plate_config,
            )
        try:
            self.assertEqual(summary.total_frames, 3)
            self.assertEqual(summary.plates_detected, 2)
            self.assertEqual(summary.plates_recognized, 2)
            self.assertEqual(len(summary.records), 2)
            self.assertEqual([r["tracking_id"] for r in summary.records], [1, 2])
            self.assertEqual([r["vehicle_track_ids"] for r in summary.records], [[1], [2]])
            self.assertTrue(all(r["plate_text"] == "TEST000001" for r in summary.records))
            self.assertTrue(all(r["status"] == "Recognized" for r in summary.records))
            for track_id, track in captured_tracks.items():
                self.assertGreaterEqual(len({
                    item.frame_idx for item in track.read_observations if item.accepted
                }), 2)
                self.assertTrue(all(
                    item.vehicle_track_id == track_id for item in track.read_observations
                ))
                self.assertTrue(all(
                    item.vehicle_track_id == track_id for item in track.plate_observations
                ))
            self.assertTrue(all(r["first_seen_timestamp"] == "0:00:00.200000" for r in summary.records))
            self.assertTrue(all(r["latest_seen_timestamp"] == "0:00:00.400000" for r in summary.records))
            self.assertEqual(len(summary.crop_previews), 2)
            # PlateStub's OCR crop is deliberately a different constant image; previews
            # should instead be cut from the decoded source frame at the plate bbox.
            self.assertEqual(summary.crop_previews[0]["image_rgb"].shape, (16, 46, 3))
            self.assertLess(float(summary.crop_previews[0]["image_rgb"].mean()), 5.0)
            self.assertIn(summary.codec_used, ("avc1", "H264", "mp4v", "MJPG"))
            cap = cv2.VideoCapture(summary.output_video_path)
            self.assertTrue(cap.isOpened())
            decoded_frames = 0
            first_frame = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if first_frame is None:
                    first_frame = frame
                decoded_frames += 1
            cap.release()
            self.assertEqual(decoded_frames, summary.total_frames)
            self.assertIsNotNone(first_frame)
            self.assertEqual(first_frame.shape[:2], (120, 200))
            # Vehicle bbox corner stays untouched; only the plate boxes are rendered.
            self.assertLess(int(first_frame[30, 30].max()), 40)
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_video_hides_unconfirmed_candidate_text(self):
        summary = process_plate_video_bytes(
            make_video_bytes(), "failed.avi", MovingDetector(), PlateStub(succeed=False),
            DetectionConfig(), PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
        )
        try:
            self.assertEqual(summary.plates_detected, 2)
            self.assertEqual(summary.plates_recognized, 0)
            self.assertEqual(summary.plates_uncertain, 0)
            self.assertEqual(summary.plates_unreadable, 2)
            self.assertEqual(len(summary.records), 2)
            self.assertTrue(all(record["status"] == "Uncertain" for record in summary.records))
            self.assertTrue(all(record["plate_text"] is None for record in summary.records))
            self.assertTrue(all("raw_text" not in record for record in summary.records))
            self.assertEqual(len(summary.crop_previews), 2)
            self.assertTrue(all(crop["status"] == "Unreadable" for crop in summary.crop_previews))
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_invalid_ocr_text_keeps_plate_box_as_uncertain(self):
        summary = process_plate_video_bytes(
            make_video_bytes(), "invalid_reading.avi", MovingDetector(),
            InvalidFormatPlateStub(), DetectionConfig(),
            PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
        )
        try:
            self.assertEqual(summary.plates_recognized, 0)
            self.assertEqual(summary.plates_uncertain, 2)
            self.assertEqual(summary.plates_detected, 2)
            self.assertEqual(len(summary.records), 2)
            self.assertTrue(all(record["status"] == "Uncertain" for record in summary.records))
            self.assertTrue(all(record["plate_text"] is None for record in summary.records))
            self.assertEqual(len(summary.crop_previews), 2)
            self.assertTrue(all(crop["status"] == "Uncertain" for crop in summary.crop_previews))
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_vehicle_track_id_survives_a_temporary_missed_frame(self):
        summary = process_plate_video_bytes(
            make_video_bytes(frame_count=4), "missed.avi", OneFrameMissDetector(), PlateStub(),
            DetectionConfig(), PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True),
        )
        try:
            self.assertEqual([row["tracking_id"] for row in summary.records], [1, 2])
            self.assertEqual(len(summary.records), 2)
            self.assertEqual(summary.records[0]["latest_seen_timestamp"], "0:00:00.600000")
        finally:
            if os.path.exists(summary.output_video_path):
                os.remove(summary.output_video_path)
            parent = os.path.dirname(summary.output_video_path)
            if os.path.isdir(parent):
                os.rmdir(parent)

    def test_missing_or_invalid_video_is_reported(self):
        args = (MovingDetector(), PlateStub(), DetectionConfig(),
                PlateRecognitionConfig(plate_model_path="", use_opencv_fallback=True))
        with self.assertRaises(InvalidMediaError):
            process_plate_video_bytes(b"", "empty.mp4", *args)
        with self.assertRaises(InvalidMediaError):
            process_plate_video_bytes(b"video bytes", "wrong.txt", *args)
        with self.assertRaises(InvalidMediaError):
            process_plate_video_bytes(b"not a video", "broken.mp4", *args)


if __name__ == "__main__":
    unittest.main()

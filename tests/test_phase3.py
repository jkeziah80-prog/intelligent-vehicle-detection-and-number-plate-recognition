"""Phase 3 event validation and export safeguards."""

import unittest

import numpy as np

from src.config import CLASS_COLORS_BGR
from src.schemas import BoundingBox, PlateDetection
from src.video_plate_processor import (
    Track,
    VideoPlateSummary,
    _render_phase3_annotated_frame,
    build_video_plate_report,
)
from src.phase3_processor import (
    BOUNDARY_LINE_COLOR_BGR,
    _draw_phase3_boundary_line,
    build_boundary_event_csv_rows,
    validate_phase3_summary,
)


def make_summary(events, total_frames=556, processed_frames=None):
    return VideoPlateSummary(
        output_video_path="annotated.mp4",
        output_mime_type="video/mp4",
        codec_used="mp4v",
        total_frames=total_frames,
        processed_frames=total_frames if processed_frames is None else processed_frames,
        fps=30.0,
        plates_detected=1,
        plates_recognized=0,
        boundary_events=events,
    )


class Phase3EventTests(unittest.TestCase):
    def test_phase3_boundary_line_is_drawn_at_existing_65_percent_position(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        rendered = _draw_phase3_boundary_line(frame)
        boundary_y = round((frame.shape[0] - 1) * 0.65)
        self.assertEqual(tuple(rendered[boundary_y, 80]), BOUNDARY_LINE_COLOR_BGR)
        self.assertEqual(tuple(frame[boundary_y, 80]), (0, 0, 0))

    def test_phase3_renderer_draws_vehicle_id_and_plate_box(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        vehicle = Track(9, BoundingBox(10, 20, 60, 80), 0, 0, class_id=2)
        plate = Track(
            9, BoundingBox(10, 20, 60, 80), 0, 0,
            visible_plate=PlateDetection(
                bbox=BoundingBox(20, 40, 45, 55), status="Uncertain",
            ),
        )
        rendered = _render_phase3_annotated_frame(frame, [vehicle], [plate])
        self.assertEqual(tuple(rendered[50, 10]), CLASS_COLORS_BGR["Car"])
        self.assertEqual(tuple(rendered[48, 20]), (0, 0, 255))

    def test_uncertain_event_never_exports_registration(self):
        event = {
            "vehicle_track_id": 4,
            "vehicle_track_ids": [4],
            "frame_number": 81,
            "timestamp_seconds": 2.7,
            "direction": "top_to_bottom",
            "boundary_y_px": 831.35,
            "vehicle_bbox_xyxy_pixels": [100, 700, 300, 850],
            "recognition_status": "Uncertain",
            "registration": None,
        }
        summary = make_summary([event])
        self.assertEqual(build_boundary_event_csv_rows(summary)[0]["registration"], "")
        self.assertTrue(validate_phase3_summary(summary, 556)["passed"])

    def test_duplicate_vehicle_events_fail_validation(self):
        event = {
            "vehicle_track_id": 4,
            "vehicle_track_ids": [4, 9],
            "frame_number": 81,
            "timestamp_seconds": 2.7,
            "direction": "top_to_bottom",
            "boundary_y_px": 831.35,
            "vehicle_bbox_xyxy_pixels": [100, 700, 300, 850],
            "recognition_status": "Uncertain",
            "registration": None,
        }
        result = validate_phase3_summary(make_summary([event, dict(event)]), 556)
        self.assertFalse(result["passed"])
        self.assertEqual(result["duplicate_vehicle_event_count"], 1)

    def test_incomplete_frame_run_fails_validation(self):
        summary = make_summary([])
        summary.processed_frames = 555
        self.assertFalse(validate_phase3_summary(summary, 556)["all_frames_processed"])

    def test_variable_length_video_passes_when_every_frame_is_processed(self):
        summary = make_summary([], total_frames=635)
        result = validate_phase3_summary(summary, 635)
        self.assertTrue(result["all_frames_processed"])
        self.assertTrue(result["passed"])

    def test_variable_length_video_still_fails_when_frames_are_missing(self):
        summary = make_summary([], total_frames=635, processed_frames=634)
        result = validate_phase3_summary(summary, 635)
        self.assertFalse(result["all_frames_processed"])
        self.assertFalse(result["passed"])

    def test_phase2_report_shape_unchanged_when_no_phase3_events(self):
        report = build_video_plate_report(make_summary([]))
        self.assertNotIn("boundary_events", report)

    def test_report_includes_only_the_supplied_deduplicated_events(self):
        event = {
            "vehicle_track_id": 2,
            "vehicle_track_ids": [2],
            "frame_number": 25,
            "timestamp_seconds": 0.833,
            "direction": "bottom_to_top",
            "boundary_y_px": 831.35,
            "vehicle_bbox_xyxy_pixels": [20, 700, 100, 840],
            "recognition_status": "Confirmed",
            "registration": "TEST000001",
        }
        self.assertEqual(build_video_plate_report(make_summary([event]))["boundary_events"], [event])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Phase 1 Vehicle Object Detection modules."""

import builtins
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

from src.charts import build_html_table, build_vehicle_timeline_html

from src.config import VEHICLE_CLASSES, DetectionConfig
from src.exceptions import InvalidMediaError
from src.image_processor import decode_image_bytes, process_image
from src.pipeline import VehiclePipeline
from src.schemas import BoundingBox, FrameAnalysisResult, VehicleDetection
from src.video_processor import process_video_file
from src.visualizer import VehicleVisualizer


class StubDetector:
    """Lightweight deterministic detector stub for testing without model weights."""

    def detect(self, frame_bgr: np.ndarray, config=None) -> FrameAnalysisResult:
        height, width = frame_bgr.shape[:2]
        detections = [
            VehicleDetection(
                class_id=2,
                class_name="Car",
                confidence=0.92,
                bbox=BoundingBox(x1=20, y1=30, x2=140, y2=110),
            ),
            VehicleDetection(
                class_id=7,
                class_name="Truck",
                confidence=0.84,
                bbox=BoundingBox(x1=150, y1=20, x2=280, y2=150),
            ),
            VehicleDetection(
                class_id=2,
                class_name="Car",
                confidence=0.77,
                bbox=BoundingBox(x1=10, y1=0, x2=70, y2=45),
            ),
        ]
        return FrameAnalysisResult.from_detections(
            detections=detections,
            inference_time_ms=12.5,
            image_shape=(height, width),
        )


def _sample_bgr_bytes() -> bytes:
    img = np.zeros((200, 320, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode test PNG.")
    return encoded.tobytes()


class TestPhase1VehicleDetection(unittest.TestCase):
    """Tests for Phase 1 counting, OpenCV rendering, and image/video pipelines."""

    def test_frame_analysis_counts_all_categories(self) -> None:
        detector = StubDetector()
        img = np.zeros((200, 320, 3), dtype=np.uint8)
        result = detector.detect(img)

        self.assertEqual(result.total_count, 3)
        self.assertEqual(result.class_counts["Car"], 2)
        self.assertEqual(result.class_counts["Truck"], 1)
        self.assertEqual(result.class_counts["Bus"], 0)
        self.assertEqual(result.class_counts["Motorcycle"], 0)
        self.assertEqual(set(result.class_counts.keys()), set(VEHICLE_CLASSES))

    def test_visualizer_draws_without_clipping_or_mutating_input(self) -> None:
        img = np.zeros((200, 320, 3), dtype=np.uint8)
        original_copy = img.copy()
        result = StubDetector().detect(img)

        annotated = VehicleVisualizer().draw_detections(img, result, show_hud=True)

        self.assertTrue(np.array_equal(img, original_copy))
        self.assertEqual(annotated.shape, img.shape)
        self.assertFalse(np.array_equal(annotated, img))

    def test_decode_image_rejects_invalid_and_empty_inputs(self) -> None:
        with self.assertRaises(InvalidMediaError):
            decode_image_bytes(b"", filename="empty.png")

        with self.assertRaises(InvalidMediaError):
            decode_image_bytes(b"not-an-image", filename="bad.png")

        with self.assertRaises(InvalidMediaError):
            decode_image_bytes(_sample_bgr_bytes(), filename="sample.txt")

    def test_image_pipeline_end_to_end_with_stub_detector(self) -> None:
        pipeline = VehiclePipeline(
            config=DetectionConfig(),
            detector=StubDetector(),
            visualizer=VehicleVisualizer(),
        )
        output = process_image(
            image_bytes=_sample_bgr_bytes(),
            filename="street.png",
            pipeline=pipeline,
        )

        self.assertEqual(output.original_rgb.shape, (200, 320, 3))
        self.assertEqual(output.annotated_rgb.shape, (200, 320, 3))
        self.assertGreater(len(output.annotated_png_bytes), 0)
        self.assertEqual(output.result.total_count, 3)
        self.assertEqual(output.result.class_counts["Car"], 2)
        self.assertEqual(output.result.class_counts["Truck"], 1)

    def test_video_pipeline_end_to_end_with_stub_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_video = os.path.join(tmp_dir, "sample.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(input_video, fourcc, 10.0, (320, 200))
            self.assertTrue(writer.isOpened())

            for _ in range(5):
                writer.write(np.zeros((200, 320, 3), dtype=np.uint8))
            writer.release()

            pipeline = VehiclePipeline(
                config=DetectionConfig(),
                detector=StubDetector(),
                visualizer=VehicleVisualizer(),
            )
            summary = process_video_file(
                input_path=input_video,
                pipeline=pipeline,
                frame_stride=2,
                draw_hud=True,
            )
            try:
                self.assertEqual(summary.total_frames, 5)
                self.assertEqual(summary.processed_frames, 3)
                self.assertEqual(summary.peak_total_vehicles, 3)
                self.assertEqual(summary.peak_class_counts["Car"], 2)
                self.assertEqual(summary.total_frame_detections, 9)
                self.assertTrue(os.path.exists(summary.output_video_path))
                output = cv2.VideoCapture(summary.output_video_path)
                self.assertTrue(output.isOpened())
                decoded_frames = 0
                while True:
                    ok, _ = output.read()
                    if not ok:
                        break
                    decoded_frames += 1
                output.release()
                self.assertEqual(decoded_frames, summary.total_frames)
            finally:
                shutil.rmtree(os.path.dirname(summary.output_video_path), ignore_errors=True)

    def test_timeline_chart_renders_expected_series_without_pandas(self) -> None:
        chart_data = {
            "Time (s)": [0.0, 0.5, 1.0],
            "Total": [3, 5, 2],
            "Car": [2, 3, 1],
            "Motorcycle": [0, 1, 0],
            "Bus": [0, 0, 1],
            "Truck": [1, 1, 0],
        }
        real_import = builtins.__import__

        def block_pandas(name, *args, **kwargs):
            if name == "pandas" or name.startswith("pandas."):
                raise ImportError("Simulated Application Control block on pandas")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = block_pandas
        try:
            html_output = build_vehicle_timeline_html(chart_data)
            table_output = build_html_table(
                [{"Frame": 0, "Time (s)": 0.0, "Total": 3, "Car": 2}]
            )
        finally:
            builtins.__import__ = real_import

        self.assertIn("<svg", html_output)
        self.assertIn("<polyline", html_output)
        self.assertIn("Total", html_output)
        self.assertIn("Motorcycle", html_output)
        self.assertIn("<table", table_output)
        self.assertNotIn("pandas", sys.modules)

    def test_timeline_chart_handles_single_point_zeros_and_invalid_data(self) -> None:
        single_point = {
            "Time (s)": [0.0],
            "Total": [0],
            "Car": [0],
            "Motorcycle": [0],
            "Bus": [0],
            "Truck": [0],
        }
        html_output = build_vehicle_timeline_html(single_point)
        self.assertIn("<circle", html_output)

        with self.assertRaises(ValueError):
            build_vehicle_timeline_html({"Time (s)": [], "Total": []})


if __name__ == "__main__":
    unittest.main()

"""OpenCV-based video reading, frame-by-frame detection, encoding, and metrics aggregation."""

import os
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import SUPPORTED_VIDEO_EXTENSIONS, VEHICLE_CLASSES, DetectionConfig
from src.exceptions import InvalidMediaError, VideoProcessingError
from src.pipeline import VehiclePipeline
from src.schemas import FrameAnalysisResult, VideoAnalysisSummary, empty_class_counts
from src.visualizer import VehicleVisualizer
from src.video_writer_utils import codec_roundtrip_works


ProgressCallback = Callable[[float, Optional[np.ndarray], FrameAnalysisResult], None]

# Ordered from best browser HTML5 compatibility to broad OpenCV fallback.
CODEC_CANDIDATES: Tuple[Tuple[str, str, str], ...] = (
    ("mp4v", ".mp4", "video/mp4"),
    ("avc1", ".mp4", "video/mp4"),
    ("H264", ".mp4", "video/mp4"),
    ("vp80", ".webm", "video/webm"),
)


def validate_video_filename(filename: str) -> str:
    """Validate uploaded video extension and return normalized extension with leading dot."""
    if "." not in filename:
        raise InvalidMediaError(f"Video file '{filename}' has no extension.")
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise InvalidMediaError(
            f"Unsupported video format '.{ext}'. Supported formats: {supported}."
        )
    return f".{ext}"


def create_video_writer(
    output_dir: str,
    fps: float,
    frame_size: Tuple[int, int],
) -> Tuple[cv2.VideoWriter, str, str, str]:
    """Choose a codec after confirming that it can encode and decode a frame."""
    safe_fps = fps if fps and fps > 0 else 24.0
    width, height = frame_size

    for codec, ext, mime_type in CODEC_CANDIDATES:
        output_path = os.path.join(output_dir, f"annotated_output{ext}")
        if os.path.exists(output_path):
            os.remove(output_path)

        if not codec_roundtrip_works(output_dir, codec, ext, safe_fps, (width, height)):
            continue

        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer, output_path, mime_type, codec
        writer.release()

    raise VideoProcessingError(
        "Could not initialize an OpenCV VideoWriter with any supported codec."
    )


def process_video_bytes(
    video_bytes: bytes,
    filename: str,
    pipeline: VehiclePipeline,
    config: Optional[DetectionConfig] = None,
    frame_stride: int = 1,
    draw_hud: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
) -> VideoAnalysisSummary:
    """Write uploaded video bytes to a temp file, run frame-by-frame YOLO detection, and save output."""
    ext = validate_video_filename(filename)
    if not video_bytes:
        raise InvalidMediaError("Uploaded video file is empty.")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1.")

    input_temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    input_path = input_temp_file.name
    try:
        input_temp_file.write(video_bytes)
        input_temp_file.close()
        return process_video_file(
            input_path=input_path,
            pipeline=pipeline,
            config=config,
            frame_stride=frame_stride,
            draw_hud=draw_hud,
            progress_callback=progress_callback,
        )
    finally:
        if not input_temp_file.closed:
            input_temp_file.close()
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except OSError:
                pass


def process_video_file(
    input_path: str,
    pipeline: VehiclePipeline,
    config: Optional[DetectionConfig] = None,
    frame_stride: int = 1,
    draw_hud: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
) -> VideoAnalysisSummary:
    """Process a local video file with OpenCV and return aggregated statistics."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        cap.release()
        raise InvalidMediaError("OpenCV could not open the uploaded video file.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 0:
        fps = 24.0
    total_frames_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        raise InvalidMediaError("Video has invalid frame dimensions.")

    output_dir = tempfile.mkdtemp(prefix="vehicle_det_out_")
    writer: Optional[cv2.VideoWriter] = None

    try:
        writer, output_path, mime_type, codec_used = create_video_writer(
            output_dir=output_dir,
            fps=fps,
            frame_size=(width, height),
        )

        frame_idx = 0
        processed_count = 0
        last_result = FrameAnalysisResult.from_detections([], 0.0, (height, width))

        peak_total = 0
        peak_class_counts = empty_class_counts()
        total_class_detections = empty_class_counts()
        total_frame_detections = 0
        inference_times: List[float] = []
        per_frame_counts: List[Dict[str, int | float]] = []

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride == 0:
                annotated_bgr, last_result = pipeline.analyze_frame(
                    frame_bgr=frame_bgr,
                    config=config,
                    draw_hud=draw_hud,
                )
                processed_count += 1
                inference_times.append(last_result.inference_time_ms)
                total_frame_detections += last_result.total_count
                peak_total = max(peak_total, last_result.total_count)

                for cls_name in VEHICLE_CLASSES:
                    cls_val = last_result.class_counts.get(cls_name, 0)
                    peak_class_counts[cls_name] = max(peak_class_counts[cls_name], cls_val)
                    total_class_detections[cls_name] += cls_val

                per_frame_counts.append(
                    {
                        "Frame": frame_idx,
                        "Time (s)": round(frame_idx / fps, 2),
                        "Total": last_result.total_count,
                        **{cls_name: last_result.class_counts.get(cls_name, 0) for cls_name in VEHICLE_CLASSES},
                    }
                )

                if progress_callback is not None:
                    ratio = (
                        min(1.0, (frame_idx + 1) / total_frames_prop)
                        if total_frames_prop > 0
                        else 0.0
                    )
                    preview_rgb = VehicleVisualizer.bgr_to_rgb(annotated_bgr)
                    progress_callback(ratio, preview_rgb, last_result)
            else:
                # Re-use previous detections on skipped frames so output playback stays smooth.
                annotated_bgr = pipeline.visualizer.draw_detections(
                    frame_bgr=frame_bgr,
                    result=last_result,
                    show_hud=draw_hud,
                )

            writer.write(annotated_bgr)
            frame_idx += 1

        if frame_idx == 0:
            raise InvalidMediaError("Uploaded video contains zero readable frames.")

        duration_seconds = frame_idx / fps
        average_vehicles = (
            total_frame_detections / processed_count if processed_count > 0 else 0.0
        )
        avg_inference_ms = (
            sum(inference_times) / len(inference_times) if inference_times else 0.0
        )

        return VideoAnalysisSummary(
            total_frames=frame_idx,
            processed_frames=processed_count,
            fps=fps,
            duration_seconds=duration_seconds,
            frame_stride=frame_stride,
            output_video_path=output_path,
            output_mime_type=mime_type,
            codec_used=codec_used,
            peak_total_vehicles=peak_total,
            average_vehicles_per_frame=average_vehicles,
            total_frame_detections=total_frame_detections,
            peak_class_counts=peak_class_counts,
            total_class_detections=total_class_detections,
            average_inference_ms=avg_inference_ms,
            per_frame_counts=per_frame_counts,
        )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

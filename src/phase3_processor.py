"""Phase 3 orchestration and persistent result bundle generation."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List

import cv2

from src.config import DetectionConfig, PlateRecognitionConfig
from src.video_plate_processor import (
    BOUNDARY_POSITION,
    VideoPlateSummary,
    _create_plate_writer,
    build_video_plate_csv_rows,
    build_video_plate_report,
    process_plate_video_bytes,
)


BOUNDARY_LINE_COLOR_BGR = (0, 255, 255)


def _draw_phase3_boundary_line(frame):
    """Draw the existing Phase 3 counting line without changing event logic."""
    out = frame.copy()
    height, width = out.shape[:2]
    boundary_y = int(round((height - 1) * BOUNDARY_POSITION))
    cv2.line(
        out, (0, boundary_y), (width - 1, boundary_y),
        BOUNDARY_LINE_COLOR_BGR, 3, cv2.LINE_AA,
    )

    label = "PHASE 3 COUNTING BOUNDARY (65%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    label_bottom = max(text_height + baseline + 6, boundary_y - 6)
    label_top = max(0, label_bottom - text_height - baseline - 8)
    cv2.rectangle(
        out,
        (10, label_top),
        (min(width - 1, 20 + text_width), label_bottom),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        out, label, (15, label_bottom - baseline - 3), font, scale,
        BOUNDARY_LINE_COLOR_BGR, thickness, cv2.LINE_AA,
    )
    return out


def _add_phase3_boundary_overlay(summary: VideoPlateSummary) -> None:
    """Add a visual copy of the 65% boundary to the Phase 3 annotated video."""
    capture = cv2.VideoCapture(summary.output_video_path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not reopen the Phase 3 annotated video for boundary overlay.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or summary.fps or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width < 2 or height < 2:
        capture.release()
        raise ValueError("Phase 3 annotated video has invalid dimensions.")

    output_dir = tempfile.mkdtemp(prefix="phase3_boundary_overlay_")
    writer, output_path, output_mime, codec = _create_plate_writer(
        output_dir, fps, (width, height)
    )
    overlay_frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(_draw_phase3_boundary_line(frame))
            overlay_frames += 1
    finally:
        capture.release()
        writer.release()

    expected_frames = summary.processed_frames
    if overlay_frames != expected_frames or (reported_frames and reported_frames != overlay_frames):
        raise ValueError(
            "Phase 3 boundary overlay frame count mismatch: "
            f"read {overlay_frames}, expected {expected_frames}."
        )

    summary.output_video_path = output_path
    summary.output_mime_type = output_mime
    summary.codec_used = codec


def probe_video_frame_count(video_bytes: bytes, filename: str) -> int:
    """Read the container's frame count before running the expensive pipeline."""
    suffix = Path(filename).suffix or ".mp4"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(video_bytes)
            temporary_path = temporary.name
        capture = cv2.VideoCapture(temporary_path)
        try:
            if not capture.isOpened():
                raise ValueError("OpenCV could not read the uploaded original video.")
            return max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        finally:
            capture.release()
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


def build_boundary_event_csv_rows(summary: VideoPlateSummary) -> List[Dict[str, Any]]:
    """Return one row per deduplicated vehicle crossing; uncertain text is blank."""
    return [{
        "vehicle_track_id": event["vehicle_track_id"],
        "vehicle_track_ids": ",".join(map(str, event["vehicle_track_ids"])),
        "frame_number": event["frame_number"],
        "timestamp_seconds": event["timestamp_seconds"],
        "direction": event["direction"],
        "boundary_y_px": event["boundary_y_px"],
        "vehicle_bbox_xyxy_pixels": ",".join(map(str, event["vehicle_bbox_xyxy_pixels"])),
        "recognition_status": event["recognition_status"],
        "registration": event["registration"] if event["recognition_status"] == "Confirmed" else "",
    } for event in summary.boundary_events]


def validate_phase3_summary(summary: VideoPlateSummary, expected_frames: int) -> Dict[str, Any]:
    """Check completeness and event/registration invariants without claiming accuracy."""
    event_ids = [event["vehicle_track_id"] for event in summary.boundary_events]
    duplicate_vehicle_events = len(event_ids) - len(set(event_ids))
    invalid_confirmations = [
        event for event in summary.boundary_events
        if event["recognition_status"] != "Confirmed" and event.get("registration")
    ]
    return {
        "expected_frames": expected_frames,
        "processed_frames": summary.processed_frames,
        "all_frames_processed": summary.processed_frames == expected_frames == summary.total_frames,
        "unique_vehicle_crossing_events": duplicate_vehicle_events == 0,
        "uncertain_events_have_no_registration": not invalid_confirmations,
        "crossing_event_count": len(summary.boundary_events),
        "duplicate_vehicle_event_count": duplicate_vehicle_events,
        "invalid_uncertain_registration_count": len(invalid_confirmations),
        "passed": (
            summary.processed_frames == expected_frames == summary.total_frames
            and duplicate_vehicle_events == 0 and not invalid_confirmations
        ),
    }


def save_phase3_results(
    summary: VideoPlateSummary,
    source_filename: str,
    input_video_path: str,
    detection_config: DetectionConfig,
    plate_config: PlateRecognitionConfig,
    results_root: Path,
    expected_frames: int,
) -> Path:
    """Write a new timestamped Phase3_Results run without touching prior outputs."""
    source_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source_filename).stem).strip("_") or "video"
    run_dir = results_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{source_stem}"
    run_dir.mkdir(parents=True, exist_ok=False)
    crops_dir = run_dir / "plate_crops"
    crops_dir.mkdir()

    annotated_name = f"{source_stem}_phase3_annotated{Path(summary.output_video_path).suffix}"
    shutil.copy2(summary.output_video_path, run_dir / annotated_name)
    for crop in summary.crop_previews:
        image = crop.get("image_rgb")
        if image is None:
            continue
        crop_path = crops_dir / f"vehicle_{crop['tracking_id']}_{crop['status'].lower()}.png"
        cv2.imwrite(str(crop_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    report = build_video_plate_report(summary)
    report.update({
        "phase": 3,
        "boundary_events": summary.boundary_events,
        "source_video": str(input_video_path),
        "source_filename": source_filename,
        "annotated_video": annotated_name,
        "boundary_position_fraction": 0.65,
        "validation": validate_phase3_summary(summary, expected_frames),
        "settings": {
            "vehicle_model": detection_config.model_name,
            "vehicle_confidence_threshold": detection_config.confidence_threshold,
            "vehicle_iou_threshold": detection_config.iou_threshold,
            "plate_model_path": plate_config.plate_model_path,
            "ocr_confidence_threshold": plate_config.ocr_confidence_threshold,
            "ocr_frame_stride": plate_config.ocr_frame_stride,
            "scan_all_visible_vehicles": plate_config.scan_all_visible_vehicles,
            "two_distinct_frame_confirmation": True,
            "boundary_overlay": True,
        },
    })
    (run_dir / "phase3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        fieldnames = list(rows[0]) if rows else (
            ["tracking_id", "vehicle_detection_id", "vehicle_track_ids", "status",
             "recognition_status", "registration", "detection_confidence", "ocr_confidence",
             "first_seen_timestamp", "latest_seen_timestamp", "accepted_read_count",
             "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
            if path.name == "plate_records.csv" else
            ["vehicle_track_id", "vehicle_track_ids", "frame_number", "timestamp_seconds",
             "direction", "boundary_y_px", "vehicle_bbox_xyxy_pixels",
             "recognition_status", "registration"]
        )
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(run_dir / "plate_records.csv", build_video_plate_csv_rows(summary))
    write_csv(run_dir / "boundary_events.csv", build_boundary_event_csv_rows(summary))
    return run_dir


def process_phase3_video_bytes(*args: Any, **kwargs: Any) -> VideoPlateSummary:
    """Use the existing pipeline, record crossings, and overlay the boundary."""
    kwargs["record_boundary_events"] = True
    summary = process_plate_video_bytes(*args, **kwargs)
    _add_phase3_boundary_overlay(summary)
    return summary

"""Video based plate recognition with vehicle tracking and plate-only output."""

from dataclasses import dataclass, field, replace
from datetime import timedelta
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    CLASS_COLORS_BGR,
    VEHICLE_CLASS_MAP,
    DetectionConfig,
    PlateRecognitionConfig,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from src.exceptions import InvalidMediaError, VideoProcessingError
from src.ocr_engine import _looks_like_registration, normalize_plate_text
from src.plate_processor import PlateRecognizer
from src.plate_preprocessor import crop_plate_region, find_reliable_plate_quad
from src.pipeline import VehiclePipeline
from src.schemas import BoundingBox, PlateDetection
from src.video_writer_utils import codec_roundtrip_works


@dataclass
class PlateReadObservation:
    frame_idx: int
    timestamp: float
    bbox: BoundingBox
    text: str
    confidence: float
    accepted: bool
    vehicle_track_id: Optional[int] = None


@dataclass
class PlateFrameObservation:
    frame_idx: int
    timestamp: float
    bbox: BoundingBox
    detection_confidence: float
    ocr_confidence: float = 0.0
    render_bbox: Optional[BoundingBox] = None
    vehicle_track_id: Optional[int] = None


@dataclass(frozen=True)
class PlateConsensus:
    status: str
    plate_text: Optional[str]
    confidence: float
    candidate_readings: Dict[str, int] = field(default_factory=dict)


def _resolve_plate_consensus(observations: List[PlateReadObservation]) -> PlateConsensus:
    """Confirm one accepted full reading repeated in distinct frames.

    Low-confidence or otherwise rejected OCR hypotheses remain visible in the
    candidate counts, but cannot veto repeated reads that passed per-frame checks.
    Conflicting accepted readings still keep the track uncertain.
    """
    counts: Dict[str, int] = {}
    accepted_by_text: Dict[str, List[PlateReadObservation]] = {}
    for observation in observations:
        counts[observation.text] = counts.get(observation.text, 0) + 1
        if observation.accepted:
            accepted_by_text.setdefault(observation.text, []).append(observation)

    if len(accepted_by_text) != 1:
        return PlateConsensus("Uncertain", None, 0.0, counts)

    text, accepted = next(iter(accepted_by_text.items()))
    accepted_frames = {read.frame_idx for read in accepted}
    if len(accepted_frames) < 2:
        return PlateConsensus("Uncertain", None, 0.0, counts)

    mean_confidence = sum(read.confidence for read in accepted) / len(accepted)
    return PlateConsensus("Recognized", text, mean_confidence, counts)


def _resolve_video_plate_consensus(
    tracks: Dict[int, "Track"],
    max_lost_frames: int = 12,
    iou_threshold: float = 0.25,
) -> Dict[int, PlateConsensus]:
    """Confirm reads only within one track or an unambiguous vehicle-track fragment group."""
    confirmed: Dict[int, PlateConsensus] = {}
    for group in _associate_vehicle_track_fragments(
        tracks, max_lost_frames=max_lost_frames, iou_threshold=iou_threshold
    ):
        observations = [
            observation
            for track_id in group
            for observation in tracks[track_id].read_observations
            if observation.vehicle_track_id in (None, track_id)
        ]
        consensus = _resolve_plate_consensus(observations)
        if consensus.status == "Recognized":
            for track_id in group:
                confirmed[track_id] = consensus
    return confirmed


def _crop_sharpness_score(crop_rgb: np.ndarray) -> float:
    """Compare focus at a common height while leaving the stored crop untouched."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape[:2]
    target_height = 32
    target_width = max(1, int(round(width * target_height / max(1, height))))
    interpolation = cv2.INTER_AREA if height > target_height else cv2.INTER_CUBIC
    normalized = cv2.resize(gray, (target_width, target_height), interpolation=interpolation)
    return float(cv2.Laplacian(normalized, cv2.CV_64F).var())


def _crop_quality_score(
    crop_rgb: np.ndarray,
    bbox: BoundingBox,
    frame_shape: Tuple[int, ...],
) -> Tuple[float, float]:
    """Rank source crops by focus, visible plate border, and frame-edge/occlusion risk."""
    sharpness = _crop_sharpness_score(crop_rgb)
    normalized_sharpness = min(1.0, sharpness / 3000.0)
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    reliable_quad = find_reliable_plate_quad(crop_bgr) is not None
    frame_h, frame_w = frame_shape[:2]
    edge_margin_x = max(2, int(round(bbox.width * 0.02)))
    edge_margin_y = max(2, int(round(bbox.height * 0.05)))
    touches_frame_edge = (
        bbox.x1 <= edge_margin_x or bbox.y1 <= edge_margin_y
        or bbox.x2 >= frame_w - edge_margin_x
        or bbox.y2 >= frame_h - edge_margin_y
    )
    # A stable four-corner plate border is evidence of a complete, unobscured crop.
    # If corners cannot be confirmed, keep the crop eligible but assign neutral scores.
    completeness = 1.0 if reliable_quad else 0.5
    occlusion_risk = 0.0 if reliable_quad else 0.5
    if touches_frame_edge:
        completeness *= 0.35
        occlusion_risk = max(occlusion_risk, 0.8)
    quality = (
        0.65 * normalized_sharpness
        + 0.20 * completeness
        + 0.15 * (1.0 - occlusion_risk)
    )
    return quality, sharpness


@dataclass
class Track:
    track_id: int
    bbox: BoundingBox
    first_frame: int
    last_frame: int
    plate: Optional[PlateDetection] = None
    visible_plate: Optional[PlateDetection] = None
    first_plate_frame: Optional[int] = None
    first_plate_seconds: Optional[float] = None
    latest_plate_seconds: Optional[float] = None
    latest_plate_rgb: Optional[np.ndarray] = None
    latest_plate_bbox: Optional[BoundingBox] = None
    best_plate_seconds: Optional[float] = None
    best_crop_sharpness: float = -1.0
    best_crop_quality: float = -1.0
    read_observations: List[PlateReadObservation] = field(default_factory=list)
    plate_observations: List[PlateFrameObservation] = field(default_factory=list)
    best_detection_confidence: float = 0.0
    saw_plate_candidate: bool = False
    previous_center: Optional[Tuple[float, float]] = None
    crossed_boundary: bool = False
    crossing_event_recorded: bool = False
    initially_beyond_boundary: bool = False
    confirmed: bool = False
    class_id: Optional[int] = None
    initial_bbox: Optional[BoundingBox] = None
    ocr_runtime_unavailable: bool = False


@dataclass
class VideoPlateSummary:
    output_video_path: str
    output_mime_type: str
    codec_used: str
    total_frames: int
    processed_frames: int
    fps: float
    plates_detected: int
    plates_recognized: int
    plates_uncertain: int = 0
    plates_unreadable: int = 0
    records: List[Dict[str, Any]] = field(default_factory=list)
    crop_previews: List[Dict[str, Any]] = field(default_factory=list)
    boundary_events: List[Dict[str, Any]] = field(default_factory=list)


def build_video_plate_report(summary: VideoPlateSummary) -> Dict[str, Any]:
    """Build a downloadable report with counts and confirmed/uncertain track records."""
    report = {
        "total_frames": summary.total_frames,
        "frames_processed": summary.processed_frames,
        "fps": summary.fps,
        "duration_seconds": round(summary.total_frames / summary.fps, 3) if summary.fps else 0.0,
        "plates_detected": summary.plates_detected,
        "plates_recognized": summary.plates_recognized,
        "plates_uncertain": summary.plates_uncertain,
        "plates_unreadable": summary.plates_unreadable,
        "records": [
            {
                "tracking_id": record["tracking_id"],
                "vehicle_detection_id": record.get("vehicle_detection_id", record["tracking_id"]),
                "vehicle_track_ids": record.get("vehicle_track_ids", [record["tracking_id"]]),
                "status": record["status"],
                "recognition_status": record.get(
                    "recognition_status",
                    "Confirmed" if record["status"] == "Recognized" else "Uncertain",
                ),
                "plate_text": record["plate_text"] if record["status"] == "Recognized" else None,
                "first_seen_timestamp": record["first_seen_timestamp"],
                "latest_seen_timestamp": record["latest_seen_timestamp"],
                "detection_confidence": record["detection_confidence"],
                "ocr_confidence": record["ocr_confidence"],
                "accepted_read_count": record["accepted_read_count"],
                "bbox_xyxy_pixels": record["bbox_xyxy_pixels"],
                "initially_beyond_boundary": record.get("initially_beyond_boundary", False),
            }
            for record in summary.records
        ],
    }
    if summary.boundary_events:
        report["boundary_events"] = summary.boundary_events
    return report


def build_video_plate_csv_rows(summary: VideoPlateSummary) -> List[Dict[str, Any]]:
    """Return report rows; uncertain OCR text is always blank."""
    rows = []
    for record in summary.records:
        bbox = record["bbox_xyxy_pixels"] or (None, None, None, None)
        rows.append({
            "tracking_id": record["tracking_id"],
            "vehicle_detection_id": record.get("vehicle_detection_id", record["tracking_id"]),
            "vehicle_track_ids": ",".join(
                str(track_id) for track_id in record.get(
                    "vehicle_track_ids", [record["tracking_id"]]
                )
            ),
            "status": record["status"],
            "recognition_status": record.get(
                "recognition_status",
                "Confirmed" if record["status"] == "Recognized" else "Uncertain",
            ),
            "registration": record["plate_text"] if record["status"] == "Recognized" else "",
            "detection_confidence": record["detection_confidence"],
            "ocr_confidence": record["ocr_confidence"],
            "first_seen_timestamp": record["first_seen_timestamp"],
            "latest_seen_timestamp": record["latest_seen_timestamp"],
            "accepted_read_count": record["accepted_read_count"],
            "bbox_x1": bbox[0],
            "bbox_y1": bbox[1],
            "bbox_x2": bbox[2],
            "bbox_y2": bbox[3],
        })
    return rows


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = a.area + b.area - intersection
    return intersection / union if union else 0.0


def _plate_crop_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Compare plate crops after normalizing their size and grayscale contrast."""
    if a is None or b is None or a.size == 0 or b.size == 0:
        return 0.0
    gray_a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a
    gray_b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY) if b.ndim == 3 else b
    if min(float(np.std(gray_a)), float(np.std(gray_b))) < 8.0:
        return 0.0
    normalized_a = cv2.resize(gray_a, (64, 16), interpolation=cv2.INTER_AREA)
    normalized_b = cv2.resize(gray_b, (64, 16), interpolation=cv2.INTER_AREA)
    score = float(cv2.matchTemplate(normalized_a, normalized_b, cv2.TM_CCOEFF_NORMED)[0, 0])
    return score if np.isfinite(score) else 0.0


def _associate_vehicle_track_fragments(
    tracks: Dict[int, Track],
    max_lost_frames: int = 12,
    iou_threshold: float = 0.25,
) -> List[List[int]]:
    """Join only temporally adjacent, same-class fragments with an unambiguous spatial match.

    Mutual unique-best matching is deliberately conservative. Ambiguous or distant
    tracks remain separate, so their OCR evidence cannot confirm one another.
    """
    ordered = sorted(tracks.values(), key=lambda item: (item.first_frame, item.track_id))
    successors: Dict[int, int] = {}
    predecessors: Dict[int, int] = {}
    outgoing: Dict[int, List[Tuple[float, int]]] = {track.track_id: [] for track in ordered}
    incoming: Dict[int, List[Tuple[float, int]]] = {track.track_id: [] for track in ordered}

    for earlier in ordered:
        for later in ordered:
            if earlier.track_id == later.track_id or later.first_frame <= earlier.last_frame:
                continue
            gap = later.first_frame - earlier.last_frame - 1
            if gap > max_lost_frames:
                continue
            scores = []
            same_vehicle_class = (
                earlier.class_id is not None
                and later.class_id is not None
                and earlier.class_id == later.class_id
            )
            if same_vehicle_class:
                end_box = earlier.bbox
                start_box = later.initial_bbox or later.bbox
                overlap = _iou(end_box, start_box)
                if overlap >= max(0.50, iou_threshold):
                    scores.append(1.0 + overlap)
                else:
                    center_a = ((end_box.x1 + end_box.x2) / 2.0,
                                (end_box.y1 + end_box.y2) / 2.0)
                    center_b = ((start_box.x1 + start_box.x2) / 2.0,
                                (start_box.y1 + start_box.y2) / 2.0)
                    distance = float(np.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1]))
                    size_a, size_b = np.sqrt(end_box.area), np.sqrt(start_box.area)
                    area_ratio = min(end_box.area, start_box.area) / max(end_box.area, start_box.area, 1)
                    distance_limit = max(30.0, 0.35 * max(size_a, size_b))
                    if distance <= distance_limit and area_ratio >= 0.45:
                        scores.append(1.0 - distance / distance_limit)

            # Vehicle tracking can fragment even when the same plate remains in
            # nearly the same pixels. Use a stricter plate-box match to join those
            # fragments and prevent counting one plate twice.
            if earlier.plate_observations and later.plate_observations:
                end_plate = max(earlier.plate_observations, key=lambda item: item.frame_idx)
                start_plate = min(later.plate_observations, key=lambda item: item.frame_idx)
                plate_gap = start_plate.frame_idx - end_plate.frame_idx - 1
                if 0 <= plate_gap <= max_lost_frames:
                    plate_overlap = _iou(end_plate.bbox, start_plate.bbox)
                    plate_center_a = (
                        (end_plate.bbox.x1 + end_plate.bbox.x2) / 2.0,
                        (end_plate.bbox.y1 + end_plate.bbox.y2) / 2.0,
                    )
                    plate_center_b = (
                        (start_plate.bbox.x1 + start_plate.bbox.x2) / 2.0,
                        (start_plate.bbox.y1 + start_plate.bbox.y2) / 2.0,
                    )
                    plate_distance = float(np.hypot(
                        plate_center_a[0] - plate_center_b[0],
                        plate_center_a[1] - plate_center_b[1],
                    ))
                    plate_size_a = np.sqrt(end_plate.bbox.area)
                    plate_size_b = np.sqrt(start_plate.bbox.area)
                    plate_area_ratio = min(end_plate.bbox.area, start_plate.bbox.area) / max(
                        end_plate.bbox.area, start_plate.bbox.area, 1
                    )
                    plate_distance_limit = max(8.0, 0.45 * max(plate_size_a, plate_size_b))
                    if plate_overlap >= 0.25:
                        scores.append(1.25 + plate_overlap)
                    elif plate_distance <= plate_distance_limit and plate_area_ratio >= 0.65:
                        scores.append(0.95 - plate_distance / plate_distance_limit)
                    elif (
                        plate_distance <= max(20.0, 0.8 * max(plate_size_a, plate_size_b))
                        and plate_area_ratio >= 0.60
                        and _plate_crop_similarity(
                            earlier.latest_plate_rgb, later.latest_plate_rgb
                        ) >= 0.90
                    ):
                        # Nearby high-similarity crops catch detector fragments
                        # whose small boxes jitter enough to lower their IoU.
                        scores.append(1.10 + _plate_crop_similarity(
                            earlier.latest_plate_rgb, later.latest_plate_rgb
                        ) * 0.10)

            if scores:
                score = max(scores)
                outgoing[earlier.track_id].append((score, later.track_id))
                incoming[later.track_id].append((score, earlier.track_id))

    def unique_best(candidates: List[Tuple[float, int]]) -> Optional[int]:
        if not candidates:
            return None
        ranked = sorted(candidates, reverse=True)
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] <= 0.05:
            return None
        return ranked[0][1]

    for track_id, candidates in outgoing.items():
        candidate_id = unique_best(candidates)
        if candidate_id is not None:
            successors[track_id] = candidate_id
    for track_id, candidates in incoming.items():
        candidate_id = unique_best(candidates)
        if candidate_id is not None:
            predecessors[track_id] = candidate_id

    links = {
        earlier_id: later_id
        for earlier_id, later_id in successors.items()
        if predecessors.get(later_id) == earlier_id
    }
    linked_targets = set(links.values())
    groups: List[List[int]] = []
    visited = set()
    roots = sorted(
        (track_id for track_id in tracks if track_id not in linked_targets),
        key=lambda track_id: (tracks[track_id].first_frame, track_id),
    )
    for root in roots:
        group = []
        current = root
        while current not in visited:
            group.append(current)
            visited.add(current)
            if current not in links:
                break
            current = links[current]
        groups.append(group)
    for track_id in tracks:
        if track_id not in visited:
            groups.append([track_id])
    return groups


def _smoothed_plate_bbox(track: Track, window: int = 5) -> Optional[BoundingBox]:
    """Use a short coordinate median to prevent plate boxes from jittering frame to frame."""
    recent = [item.bbox for item in track.plate_observations[-max(1, window):]]
    if not recent:
        return None
    coordinates = np.asarray(
        [(box.x1, box.y1, box.x2, box.y2) for box in recent], dtype=np.float32
    )
    x1, y1, x2, y2 = np.median(coordinates, axis=0).round().astype(int).tolist()
    return BoundingBox(x1=x1, y1=y1, x2=max(x1 + 1, x2), y2=max(y1 + 1, y2))


def _crossed_boundary(previous_anchor: Optional[float], current_anchor: float,
                      boundary: float) -> bool:
    """Return true only when an observed vehicle anchor changes sides of the line."""
    if previous_anchor is None:
        return False
    return (
        previous_anchor < boundary <= current_anchor
        or current_anchor < boundary <= previous_anchor
    )


def _eligible_for_plate_scan(crossed_boundary: bool, initially_beyond_boundary: bool,
                             confirmed: bool) -> bool:
    """Scan after a real crossing or when the clip begins with a vehicle past the line."""
    return (crossed_boundary or initially_beyond_boundary) and not confirmed


def _match_tracks_to_detections(
    tracks: Dict[int, Track],
    active_track_ids: List[int],
    detections: List[Any],
    iou_threshold: float,
) -> Dict[int, int]:
    """Match strongest overlaps first so detector ordering cannot steal a track."""
    overlaps = []
    for track_id in active_track_ids:
        track = tracks[track_id]
        for detection_index, detection in enumerate(detections):
            detection_class = getattr(detection, "class_id", None)
            if track.class_id is not None and detection_class is not None \
                    and track.class_id != detection_class:
                continue
            overlap = _iou(track.bbox, detection.bbox)
            if overlap >= iou_threshold:
                overlaps.append((1.0 + overlap, track_id, detection_index))
                continue

            # IoU alone drops IDs when YOLO boxes shift or change size between
            # adjacent frames. Keep plausible same-class objects linked by
            # nearby centers and a reasonable area ratio.
            a, b = track.bbox, detection.bbox
            center_a = ((a.x1 + a.x2) / 2.0, (a.y1 + a.y2) / 2.0)
            center_b = ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0)
            distance = float(np.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1]))
            size_a, size_b = np.sqrt(a.area), np.sqrt(b.area)
            area_ratio = min(a.area, b.area) / max(a.area, b.area, 1)
            distance_limit = max(30.0, 0.35 * max(size_a, size_b))
            if distance <= distance_limit and area_ratio >= 0.45:
                overlaps.append((1.0 - distance / distance_limit, track_id, detection_index))
    overlaps.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_tracks = set()
    matched_detections: Dict[int, int] = {}
    for score, track_id, detection_index in overlaps:
        if track_id in matched_tracks or detection_index in matched_detections:
            continue
        matched_tracks.add(track_id)
        matched_detections[detection_index] = track_id
    return matched_detections


def _deduplicate_vehicle_detections(detections: List[Any], iou_threshold: float = 0.90) -> List[Any]:
    """Drop near-identical cross-class boxes that create duplicate plate crops."""
    kept: List[Any] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if any(_iou(detection.bbox, previous.bbox) >= iou_threshold for previous in kept):
            continue
        kept.append(detection)
    return kept


def _format_timestamp(seconds: float) -> str:
    """Format an offset from the start of the video to millisecond precision."""
    milliseconds = max(0, int(round(seconds * 1000)))
    return str(timedelta(milliseconds=milliseconds))


def _frame_timestamp(cap: cv2.VideoCapture, frame_idx: int, fps: float, previous: float) -> float:
    """Use the decoder's presentation timestamp, falling back to frame index / FPS."""
    reported = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    if np.isfinite(reported) and reported >= previous and (reported > previous or frame_idx == 0):
        return reported
    return max(previous, frame_idx / fps)


def _create_plate_writer(output_dir: str, fps: float, size: Tuple[int, int]):
    """Try common browser codecs, then use MJPG AVI as a final fallback."""
    codecs = (
        ("mp4v", ".mp4", "video/mp4"),
        ("avc1", ".mp4", "video/mp4"),
        ("H264", ".mp4", "video/mp4"),
        ("MJPG", ".avi", "video/x-msvideo"),
    )
    for code, extension, mime in codecs:
        path = os.path.join(output_dir, "recognized_plates" + extension)
        if not codec_roundtrip_works(output_dir, code, extension, fps, size):
            continue
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer, path, mime, code
        writer.release()
        try:
            os.remove(path)
        except OSError:
            pass
    raise VideoProcessingError("Could not initialize MP4 or AVI output video writers.")


def _draw_plate_only(frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
    """Draw number-plate boxes and confirmed text only; never label uncertain OCR."""
    out = frame.copy()
    for track in tracks:
        plate = track.visible_plate
        if plate is None or plate.bbox is None:
            continue
        b = plate.bbox
        cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), (0, 0, 255), 5, cv2.LINE_AA)
        if not plate.is_recognized:
            continue
        text = plate.recognized_text
        labels = (text,)
        font_scale = 0.48
        text_sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                      for line in labels]
        while max(size[0][0] for size in text_sizes) > max(1, out.shape[1] - 14) and font_scale > 0.28:
            font_scale -= 0.04
            text_sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                          for line in labels]
        text_width = max(size[0][0] for size in text_sizes)
        line_height = max(size[0][1] + size[1] for size in text_sizes)
        panel_width = min(out.shape[1] - 1, text_width + 10)
        panel_height = 2 * line_height + 10
        if b.y1 >= panel_height + 2:
            y1 = b.y1 - panel_height - 2
            x1 = min(max(0, b.x1), max(0, out.shape[1] - panel_width))
        elif b.x2 + panel_width + 2 <= out.shape[1]:
            x1 = b.x2 + 2
            y1 = min(max(0, b.y1), max(0, out.shape[0] - panel_height))
        elif b.x1 >= panel_width + 2:
            x1 = b.x1 - panel_width - 2
            y1 = min(max(0, b.y1), max(0, out.shape[0] - panel_height))
        else:
            x1, y1 = 0, 0
        cv2.rectangle(out, (x1, y1), (x1 + panel_width, y1 + panel_height), (0, 225, 255), -1)
        for line_idx, (line, (size, baseline)) in enumerate(zip(labels, text_sizes)):
            text_y = y1 + 5 + (line_idx + 1) * line_height - baseline
            cv2.putText(out, line, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (15, 23, 42), 1, cv2.LINE_AA)
    return out


BOUNDARY_POSITION = 0.65


def _render_annotated_frame(frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
    """Render only the plate annotations for preview and export."""
    return _draw_plate_only(frame, tracks)


def _render_phase3_annotated_frame(
    frame: np.ndarray,
    vehicle_tracks: List[Track],
    plate_tracks: List[Track],
) -> np.ndarray:
    """Render tracked vehicle boxes/IDs plus the existing plate-only labels for Phase 3."""
    out = frame.copy()
    for track in vehicle_tracks:
        box = track.bbox
        class_name = VEHICLE_CLASS_MAP.get(track.class_id, "Vehicle")
        color = CLASS_COLORS_BGR.get(class_name, (255, 180, 0))
        cv2.rectangle(out, (box.x1, box.y1), (box.x2, box.y2), color, 2, cv2.LINE_AA)
        label = f"{class_name} ID {track.track_id}"
        font_scale = 0.5
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        label_y = box.y1 - 5 if box.y1 > text_height + baseline + 4 else box.y1 + text_height + baseline + 5
        cv2.rectangle(
            out,
            (box.x1, max(0, label_y - text_height - baseline - 3)),
            (min(out.shape[1] - 1, box.x1 + text_width + 6), min(out.shape[0] - 1, label_y + 3)),
            color,
            -1,
        )
        cv2.putText(
            out, label, (box.x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (15, 23, 42), 1, cv2.LINE_AA,
        )
    return _draw_plate_only(out, plate_tracks)


def process_plate_video_bytes(
    video_bytes: bytes,
    filename: str,
    detector: Any,
    recognizer: Optional[PlateRecognizer],
    detection_config: DetectionConfig,
    plate_config: PlateRecognitionConfig,
    progress_callback: Optional[Callable[[float, np.ndarray], None]] = None,
    iou_threshold: float = 0.25,
    max_lost_frames: int = 12,
    crop_callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    record_boundary_events: bool = False,
) -> VideoPlateSummary:
    """Process all frames and return annotated video, per-track history, and crop previews."""
    extension = os.path.splitext(filename)[1].lower().lstrip(".")
    if extension not in SUPPORTED_VIDEO_EXTENSIONS:
        raise InvalidMediaError("Supported video formats are MP4, AVI, MOV, and MKV.")
    if not video_bytes:
        raise InvalidMediaError("Uploaded video is empty.")

    if isinstance(detector, VehiclePipeline):
        phase3_pipeline = detector
        if phase3_pipeline.plate_recognizer is None:
            raise VideoProcessingError("The vehicle pipeline has no configured plate recognizer.")
    else:
        if recognizer is None:
            raise VideoProcessingError("A plate recognizer is required for video processing.")
        phase3_pipeline = VehiclePipeline(
            config=detection_config,
            detector=detector,
            plate_recognizer=recognizer,
        )

    with tempfile.NamedTemporaryFile(suffix="." + extension, delete=False) as source:
        source.write(video_bytes)
        input_path = source.name
    output_dir: Optional[str] = None
    cap = cv2.VideoCapture(input_path)
    writer = None
    succeeded = False
    try:
        if not cap.isOpened():
            raise InvalidMediaError("OpenCV could not decode the uploaded video. Check its format and codec.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 24.0
        total_reported = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width < 2 or height < 2:
            raise InvalidMediaError("Video has invalid or unreadable frame dimensions.")
        output_dir = tempfile.mkdtemp(prefix="plate_video_")
        writer, output_path, output_mime, codec = _create_plate_writer(output_dir, fps, (width, height))

        tracks: Dict[int, Track] = {}
        vehicle_annotations: Dict[int, List[Track]] = {}
        latest_crop_records: Dict[int, Dict[str, Any]] = {}
        raw_boundary_events: List[Dict[str, Any]] = []
        next_id = 1
        frame_idx = 0
        previous_timestamp = -1.0
        while True:
            ok, frame = cap.read()
            if not ok:
                if total_reported and frame_idx < total_reported:
                    raise VideoProcessingError(
                        f"Video decoding stopped at frame {frame_idx} of {total_reported}."
                    )
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                raise VideoProcessingError(f"Frame {frame_idx} dimensions changed during decoding.")
            timestamp = _frame_timestamp(cap, frame_idx, fps, previous_timestamp)
            previous_timestamp = timestamp
            detection_result = phase3_pipeline.detect_vehicles(frame, config=detection_config)

            vehicles = _deduplicate_vehicle_detections(detection_result.detections)
            active_ids = [track_id for track_id, track in tracks.items()
                          if frame_idx - track.last_frame <= max_lost_frames]
            matched_tracks = _match_tracks_to_detections(
                tracks, active_ids, vehicles, iou_threshold
            )
            current: List[Track] = []
            for detection_index, vehicle in enumerate(vehicles):
                match = matched_tracks.get(detection_index)
                if match is not None:
                    track = tracks[match]
                    track.bbox, track.last_frame = vehicle.bbox, frame_idx
                    track.class_id = vehicle.class_id
                else:
                    track = Track(
                        next_id, vehicle.bbox, frame_idx, frame_idx,
                        class_id=vehicle.class_id, initial_bbox=vehicle.bbox,
                    )
                    tracks[next_id] = track
                    next_id += 1
                # Use the bottom-center anchor for line crossing. In this road
                # camera view vehicles enter from above; their box bottoms reach
                # the count line before the box centers do.
                center = ((vehicle.bbox.x1 + vehicle.bbox.x2) / 2,
                          vehicle.bbox.y2)
                coordinate = center[1]
                boundary_px = (height - 1) * BOUNDARY_POSITION
                previous_coordinate = (
                    track.previous_center[1] if track.previous_center is not None else None
                )
                # A clip may start after a vehicle has already passed the line.
                # Allow OCR for that initial observation without inventing a crossing.
                if previous_coordinate is None and coordinate >= boundary_px:
                    track.initially_beyond_boundary = True
                crossed_now = _crossed_boundary(previous_coordinate, coordinate, boundary_px)
                if crossed_now:
                    track.crossed_boundary = True
                    if record_boundary_events and not track.crossing_event_recorded:
                        raw_boundary_events.append({
                            "track_id": track.track_id,
                            "frame_number": frame_idx,
                            "timestamp_seconds": round(timestamp, 3),
                            "direction": "top_to_bottom" if coordinate > previous_coordinate else "bottom_to_top",
                            "boundary_y_px": round(boundary_px, 2),
                            "vehicle_bbox_xyxy_pixels": [
                                vehicle.bbox.x1, vehicle.bbox.y1,
                                vehicle.bbox.x2, vehicle.bbox.y2,
                            ],
                        })
                        track.crossing_event_recorded = True
                track.previous_center = center
                current.append(track)

            if record_boundary_events:
                vehicle_annotations[frame_idx] = [
                    Track(
                        track_id=track.track_id,
                        bbox=track.bbox,
                        first_frame=frame_idx,
                        last_frame=frame_idx,
                        class_id=track.class_id,
                    )
                    for track in current
                ]

            eligible_indices = (
                list(range(len(current)))
                if plate_config.scan_all_visible_vehicles
                else [i for i, track in enumerate(current)
                      if _eligible_for_plate_scan(
                          track.crossed_boundary,
                          track.initially_beyond_boundary,
                          track.confirmed,
                      )]
            )
            enriched = (
                phase3_pipeline.enrich_vehicles(
                    frame_bgr=frame,
                    detections=[vehicles[i] for i in eligible_indices],
                    config=plate_config,
                    preserve_candidate_boxes=True,
                    run_ocr=(
                        frame_idx % max(1, int(plate_config.ocr_frame_stride)) == 0
                    ),
                )
                if eligible_indices else []
            )
            if len(enriched) != len(eligible_indices):
                raise VideoProcessingError("Plate recognizer returned a different number of results than vehicle tracks.")
            for track in current:
                track.visible_plate = None
            crops_updated = False
            for track_index, enriched_vehicle in zip(eligible_indices, enriched):
                track = current[track_index]
                candidate = enriched_vehicle.plate_data
                if candidate is None or not candidate.has_plate:
                    continue
                if candidate.error_message and "easyocr is not installed" in candidate.error_message.lower():
                    track.ocr_runtime_unavailable = True

                raw_text = candidate.recognized_text or candidate.raw_text
                normalized = normalize_plate_text(raw_text)
                # Remove only separators for exact frame-to-frame comparison. No
                # characters are substituted, inferred, or completed.
                reading = "".join(character for character in normalized if character.isalnum())
                if reading and not _looks_like_registration(reading):
                    # Ignore invalid OCR text, but keep the detector's plate box and
                    # source crop so the candidate is shown as Uncertain.
                    reading = ""

                if reading:
                    track.read_observations.append(PlateReadObservation(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        bbox=candidate.bbox,
                        text=reading,
                        confidence=candidate.ocr_confidence,
                        accepted=candidate.is_recognized,
                        vehicle_track_id=track.track_id,
                    ))
                if candidate.bbox is not None:
                    plate_observation = PlateFrameObservation(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        bbox=candidate.bbox,
                        detection_confidence=candidate.detection_confidence,
                        ocr_confidence=candidate.ocr_confidence,
                        vehicle_track_id=track.track_id,
                    )
                    track.plate_observations.append(plate_observation)
                    track.plate_observations[-1] = replace(
                        plate_observation,
                        render_bbox=_smoothed_plate_bbox(track) or candidate.bbox,
                    )
                consensus = _resolve_plate_consensus(track.read_observations)
                track.saw_plate_candidate = True
                if track.first_plate_frame is None:
                    track.first_plate_frame = frame_idx
                    track.first_plate_seconds = timestamp
                track.latest_plate_seconds = timestamp
                track.best_detection_confidence = max(
                    track.best_detection_confidence, candidate.detection_confidence
                )

                # Keep the best native-resolution crop for this plate candidate.
                source_crop = candidate.source_cropped_rgb
                if source_crop is None and candidate.bbox is not None:
                    source_bgr = crop_plate_region(
                        frame,
                        candidate.bbox,
                        padding_ratio=plate_config.crop_padding_ratio,
                        padding_x_ratio=plate_config.crop_padding_x_ratio,
                        padding_y_ratio=plate_config.crop_padding_y_ratio,
                    )
                    source_crop = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
                if source_crop is not None:
                    crop_quality, crop_sharpness = _crop_quality_score(
                        source_crop, candidate.bbox, frame.shape
                    )
                    if crop_quality > track.best_crop_quality:
                        track.latest_plate_rgb = source_crop.copy()
                        track.latest_plate_bbox = candidate.bbox
                        track.best_plate_seconds = timestamp
                        track.best_crop_sharpness = crop_sharpness
                        track.best_crop_quality = crop_quality

                if candidate.is_recognized and track.plate is None:
                    track.plate = candidate
                elif candidate.is_recognized and track.plate is not None \
                        and candidate.ocr_confidence > track.plate.ocr_confidence:
                    track.plate = candidate
                if consensus.status == "Recognized":
                    track.confirmed = True
                    track.visible_plate = replace(
                        candidate, recognized_text=consensus.plate_text or reading,
                        ocr_confidence=consensus.confidence, status="Recognized",
                        bbox=track.plate_observations[-1].render_bbox or candidate.bbox,
                    )
                else:
                    track.visible_plate = replace(
                        candidate,
                        recognized_text="",
                        status=(
                            "Uncertain"
                            if track.ocr_runtime_unavailable or candidate.ocr_confidence > 0
                            else "Unreadable"
                        ),
                        bbox=track.plate_observations[-1].render_bbox or candidate.bbox,
                    )

                live_confidence = consensus.confidence or max(
                    (observation.confidence for observation in track.read_observations),
                    default=candidate.ocr_confidence,
                )
                if track.latest_plate_rgb is not None:
                    latest_crop_records[track.track_id] = {
                        "tracking_id": track.track_id,
                        "timestamp": _format_timestamp(
                            track.best_plate_seconds
                            if track.best_plate_seconds is not None else timestamp
                        ),
                        "plate_text": consensus.plate_text if consensus.status == "Recognized" else None,
                        "status": consensus.status,
                        "image_rgb": track.latest_plate_rgb.copy() if track.latest_plate_rgb is not None else None,
                        "bbox": (
                            track.latest_plate_bbox.x1, track.latest_plate_bbox.y1,
                            track.latest_plate_bbox.x2, track.latest_plate_bbox.y2,
                        ) if track.latest_plate_bbox is not None else None,
                    }
                    crops_updated = True

            # Write clean source frames on this pass. Final annotations depend on
            # full-video OCR consensus and are rendered on the second pass.
            writer.write(frame)
            if crop_callback and crops_updated:
                crop_callback([
                    latest_crop_records[track_id]
                    for track_id in sorted(latest_crop_records)
                    if latest_crop_records[track_id]["image_rgb"] is not None
                ])
            frame_idx += 1

        if frame_idx == 0:
            raise InvalidMediaError("Uploaded video contains no readable frames.")
        writer.release()
        writer = None

        records: List[Dict[str, Any]] = []
        previews: List[Dict[str, Any]] = []
        consensus_by_track = _resolve_video_plate_consensus(
            tracks, max_lost_frames=max_lost_frames, iou_threshold=iou_threshold
        )
        fragment_groups = _associate_vehicle_track_fragments(
            tracks, max_lost_frames=max_lost_frames, iou_threshold=iou_threshold
        )
        for group in fragment_groups:
            group_tracks = [tracks[track_id] for track_id in group]
            observed_tracks = [track for track in group_tracks if track.plate_observations]
            if not observed_tracks:
                continue
            consensus = next(
                (consensus_by_track[track_id] for track_id in group
                 if track_id in consensus_by_track),
                None,
            )
            first_seen = min(
                track.first_plate_seconds for track in observed_tracks
                if track.first_plate_seconds is not None
            )
            latest_seen = max(
                track.latest_plate_seconds for track in observed_tracks
                if track.latest_plate_seconds is not None
            )
            crop_tracks = [track for track in observed_tracks if track.latest_plate_rgb is not None]
            best_crop_track = max(crop_tracks, key=lambda track: track.best_crop_quality) \
                if crop_tracks else None
            bbox = best_crop_track.latest_plate_bbox if best_crop_track else None
            group_observations = [
                observation for track in observed_tracks for observation in track.plate_observations
            ]
            observed_confidence = float(np.mean(
                [item.ocr_confidence for item in group_observations]
            )) if group_observations else 0.0
            plate_text = consensus.plate_text if consensus else None
            recognition_status = (
                "Confirmed" if consensus else
                "Uncertain" if any(track.ocr_runtime_unavailable for track in observed_tracks)
                or observed_confidence > 0 else "Unreadable"
            )
            root_track_id = group[0]
            records.append({
                "tracking_id": root_track_id,
                "vehicle_detection_id": root_track_id,
                "vehicle_track_ids": list(group),
                "plate_text": plate_text,
                "first_seen_timestamp": _format_timestamp(first_seen),
                "latest_seen_timestamp": _format_timestamp(latest_seen),
                "detection_confidence": round(max(
                    track.best_detection_confidence for track in observed_tracks
                ), 4),
                "ocr_confidence": round(consensus.confidence if consensus else observed_confidence, 4),
                "status": "Recognized" if consensus else "Uncertain",
                "recognition_status": recognition_status,
                "accepted_read_count": sum(
                    item.accepted and item.text == plate_text
                    for track in observed_tracks for item in track.read_observations
                ) if plate_text else 0,
                "bbox_xyxy_pixels": [bbox.x1, bbox.y1, bbox.x2, bbox.y2] if bbox else None,
                "initially_beyond_boundary": any(
                    track.initially_beyond_boundary for track in observed_tracks
                ),
                "crop_width_px": best_crop_track.latest_plate_rgb.shape[1]
                    if best_crop_track else 0,
                "crop_height_px": best_crop_track.latest_plate_rgb.shape[0]
                    if best_crop_track else 0,
            })
            if best_crop_track is not None:
                previews.append({
                    "tracking_id": root_track_id,
                    "vehicle_track_ids": list(group),
                    "image_rgb": best_crop_track.latest_plate_rgb,
                    "status": recognition_status,
                    "plate_text": plate_text if consensus else None,
                    "ocr_confidence": consensus.confidence if consensus else observed_confidence,
                    "timestamp": _format_timestamp(best_crop_track.best_plate_seconds or 0.0),
                    "bbox_xyxy_pixels": [bbox.x1, bbox.y1, bbox.x2, bbox.y2] if bbox else None,
                })

        # Merge track fragments to one vehicle and retain at most one crossing event
        # for that vehicle. Registration values come only from confirmed records.
        canonical_track_ids = {
            track_id: group[0] for group in fragment_groups for track_id in group
        }
        confirmed_by_root = {
            record["tracking_id"]: record["plate_text"]
            for record in records if record["recognition_status"] == "Confirmed"
        }
        boundary_events: List[Dict[str, Any]] = []
        if record_boundary_events:
            earliest_by_vehicle: Dict[int, Dict[str, Any]] = {}
            for raw_event in raw_boundary_events:
                root_id = canonical_track_ids.get(raw_event["track_id"], raw_event["track_id"])
                if root_id not in earliest_by_vehicle:
                    event = dict(raw_event)
                    event["vehicle_track_id"] = root_id
                    event["vehicle_track_ids"] = next(
                        (group for group in fragment_groups if root_id in group), [root_id]
                    )
                    registration = confirmed_by_root.get(root_id)
                    event["recognition_status"] = "Confirmed" if registration else "Uncertain"
                    event["registration"] = registration
                    earliest_by_vehicle[root_id] = event
            boundary_events = sorted(
                earliest_by_vehicle.values(), key=lambda item: item["frame_number"]
            )

        # Rewrite after consensus so only confirmed plate reads appear in the output.
        try:
            os.remove(output_path)
        except OSError:
            pass
        writer, output_path, output_mime, codec = _create_plate_writer(
            output_dir, fps, (width, height)
        )
        cap.release()
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise VideoProcessingError("Could not reopen the input video for final annotations.")
        plate_annotations: Dict[int, List[Track]] = {}
        canonical_track_ids = {
            track_id: group[0]
            for group in fragment_groups
            for track_id in group
        }
        for track in tracks.values():
            if not track.plate_observations:
                continue
            consensus = consensus_by_track.get(track.track_id)
            for observation in track.plate_observations:
                confirmed_read = next((read for read in track.read_observations
                                       if read.frame_idx == observation.frame_idx
                                       and read.vehicle_track_id in (None, track.track_id)
                                       and read.accepted
                                       and consensus is not None
                                       and read.text == consensus.plate_text), None)
                confirmed = confirmed_read is not None
                plate_annotations.setdefault(observation.frame_idx, []).append(Track(
                    track_id=canonical_track_ids.get(track.track_id, track.track_id),
                    bbox=track.bbox,
                    first_frame=observation.frame_idx,
                    last_frame=observation.frame_idx,
                    visible_plate=PlateDetection(
                        bbox=observation.render_bbox or observation.bbox,
                        recognized_text=consensus.plate_text or "" if confirmed and consensus else "",
                        ocr_confidence=(
                            consensus.confidence if confirmed else observation.ocr_confidence
                        ),
                        status=(
                            "Recognized" if confirmed else
                            "Uncertain" if track.ocr_runtime_unavailable else "Unreadable"
                        ),
                    ),
                    latest_plate_seconds=observation.timestamp,
                ))

        output_frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if record_boundary_events:
                annotated = _render_phase3_annotated_frame(
                    frame,
                    vehicle_annotations.get(output_frame_idx, []),
                    plate_annotations.get(output_frame_idx, []),
                )
            else:
                annotated = _render_annotated_frame(
                    frame, plate_annotations.get(output_frame_idx, [])
                )
            writer.write(annotated)
            if progress_callback:
                fraction = min(1.0, (output_frame_idx + 1) / total_reported) if total_reported else 0.0
                progress_callback(fraction, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            output_frame_idx += 1
        writer.release()
        writer = None
        succeeded = True
        return VideoPlateSummary(
            output_video_path=output_path, output_mime_type=output_mime, codec_used=codec,
            total_frames=frame_idx, processed_frames=frame_idx, fps=fps,
            plates_detected=len(records),
            plates_recognized=sum(record["status"] == "Recognized" for record in records),
            plates_uncertain=sum(record["recognition_status"] == "Uncertain" for record in records),
            plates_unreadable=sum(record["recognition_status"] == "Unreadable" for record in records),
            records=records, crop_previews=previews,
            boundary_events=boundary_events,
        )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        try:
            os.remove(input_path)
        except OSError:
            pass
        if not succeeded and output_dir and os.path.isdir(output_dir):
            import shutil
            shutil.rmtree(output_dir, ignore_errors=True)

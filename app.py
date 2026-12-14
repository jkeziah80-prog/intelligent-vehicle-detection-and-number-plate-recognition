"""Streamlit UI for Phase 1 (Vehicle Detection) & Phase 2 (Number Plate & OCR)."""

import json
import os
import csv
import io
from dataclasses import replace
from pathlib import Path
from typing import Dict

import streamlit as st
import streamlit.components.v1 as components

from src.charts import build_html_table, build_vehicle_timeline_html
from src.config import (
    AVAILABLE_YOLO_MODELS,
    CLASS_COLORS_HEX,
    DEFAULT_PLATE_MODEL_PATH,
    PLATE_BBOX_COLOR_HEX,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    VEHICLE_CLASSES,
    DetectionConfig,
    PlateRecognitionConfig,
)
from src.exceptions import VehicleDetectionError
from src.image_processor import process_image
from src.pipeline import VehiclePipeline
from src.plate_processor import PlateRecognizer, process_plate_image
from src.schemas import FrameAnalysisResult, VideoAnalysisSummary
from src.video_processor import process_video_bytes
from src.video_plate_processor import (
    build_video_plate_csv_rows,
    build_video_plate_report,
    process_plate_video_bytes,
)
from src.phase3_processor import (
    process_phase3_video_bytes,
    probe_video_frame_count,
    save_phase3_results,
)


st.set_page_config(
    page_title="Intelligent Vehicle & Plate Recognition System",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean, modern styling for header, KPI cards, and category badges."""
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            border: 1px solid #334155;
            margin-bottom: 1.25rem;
        }
        .hero-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            background-color: #2563eb;
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.5rem;
        }
        .hero-title {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0.4rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .stat-card {
            background-color: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            text-align: left;
        }
        .stat-label {
            font-size: 0.82rem;
            color: #94a3b8;
            font-weight: 600;
            margin-bottom: 0.25rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .color-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
        }
        .stat-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }
        .stat-sub {
            font-size: 0.75rem;
            color: #64748b;
            margin-top: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_pipeline(model_name: str) -> VehiclePipeline:
    """Cache the YOLO detector pipeline per model weight so UI interactions stay fast."""
    return VehiclePipeline(config=DetectionConfig(model_name=model_name))


@st.cache_resource(show_spinner="Initializing Number Plate & EasyOCR engines...")
def get_plate_recognizer(
    plate_model_path: str,
    use_opencv_fallback: bool,
) -> PlateRecognizer:
    """Cache Phase 2 PlateDetector + EasyOCR Reader across Streamlit reruns."""
    return PlateRecognizer(
        config=PlateRecognitionConfig(
            plate_model_path=plate_model_path,
            use_opencv_fallback=use_opencv_fallback,
        )
    )


def render_header() -> None:
    """Render top application banner."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">PHASE 1 &amp; PHASE 2 &bull; VEHICLE &amp; NUMBER PLATE AI</div>
            <h1 class="hero-title">AI-Powered Vehicle &amp; Number Plate Recognition System</h1>
            <p class="hero-subtitle">
                Phase 1: Detect &amp; count Cars, Motorcycles, Buses, and Trucks in images and videos.
                Phase 2: Localize vehicle number plates and recognize registration text with EasyOCR.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[DetectionConfig, int, bool]:
    """Render sidebar controls and return active DetectionConfig and video options."""
    st.sidebar.header("Detection Settings")

    model_options = list(AVAILABLE_YOLO_MODELS.keys())
    model_name = st.sidebar.selectbox(
        "YOLO Model",
        options=model_options,
        index=0,
        format_func=lambda name: f"{name} — {AVAILABLE_YOLO_MODELS[name]}",
        help="Nano models are fastest; Small models improve accuracy at higher compute cost.",
    )

    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Minimum confidence required to accept a detected vehicle.",
    )

    iou = st.sidebar.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Intersection-over-Union threshold for suppressing overlapping boxes.",
    )

    selected_classes = st.sidebar.multiselect(
        "Vehicle Classes",
        options=list(VEHICLE_CLASSES),
        default=list(VEHICLE_CLASSES),
        help="Choose which vehicle categories to detect and count.",
    )

    st.sidebar.divider()
    st.sidebar.header("Video Options")
    frame_stride = st.sidebar.slider(
        "Process Every N-th Frame",
        min_value=1,
        max_value=10,
        value=1,
        step=1,
        help="Use 1 for every frame, or 2-5 to speed up processing on long videos.",
    )
    draw_hud = st.sidebar.checkbox(
        "Show Count Overlay on Video",
        value=True,
        help="Render a live vehicle count bar at the top of annotated video frames.",
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Phase 1: Vehicle Detection & Counting | Phase 2: Image Number Plate Detection & EasyOCR."
    )

    config = DetectionConfig(
        model_name=model_name,
        confidence_threshold=confidence,
        iou_threshold=iou,
        selected_classes=tuple(selected_classes),
    )
    return config, frame_stride, draw_hud


def render_category_cards(
    total_label: str,
    total_value: str,
    total_sub: str,
    class_counts: Dict[str, int],
    sub_suffix: str = "detected",
) -> None:
    """Render total vehicle card alongside individual category count cards."""
    cols = st.columns(5)

    with cols[0]:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">
                    <span class="color-dot" style="background-color:#38bdf8;"></span>
                    {total_label}
                </div>
                <div class="stat-value">{total_value}</div>
                <div class="stat-sub">{total_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for idx, cls_name in enumerate(VEHICLE_CLASSES, start=1):
        color_hex = CLASS_COLORS_HEX.get(cls_name, "#94a3b8")
        count_val = class_counts.get(cls_name, 0)
        with cols[idx]:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-label">
                        <span class="color-dot" style="background-color:{color_hex};"></span>
                        {cls_name}
                    </div>
                    <div class="stat-value">{count_val}</div>
                    <div class="stat-sub">{sub_suffix}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_image_tab(config: DetectionConfig) -> None:
    """Render the Image Upload & Detection workflow."""
    uploaded_image = st.file_uploader(
        "Upload an image to detect vehicles",
        type=list(SUPPORTED_IMAGE_EXTENSIONS),
        key="image_uploader",
    )

    if uploaded_image is None:
        st.info(
            "Upload a traffic or street image (JPG, PNG, WEBP, BMP) to run YOLO vehicle detection."
        )
        return

    if not config.selected_classes:
        st.warning("Select at least one vehicle class in the sidebar to run detection.")
        return

    try:
        pipeline = get_pipeline(config.model_name)
        with st.spinner("Running vehicle detection on image..."):
            output = process_image(
                image_bytes=uploaded_image.getvalue(),
                filename=uploaded_image.name,
                pipeline=pipeline,
                config=config,
            )
    except VehicleDetectionError as exc:
        st.error(f"Image processing failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error while processing image: {exc}")
        return

    result: FrameAnalysisResult = output.result

    st.subheader("Detection Summary")
    render_category_cards(
        total_label="Total Vehicles",
        total_value=str(result.total_count),
        total_sub=f"Inference: {result.inference_time_ms:.1f} ms",
        class_counts=result.class_counts,
        sub_suffix="in image",
    )

    st.write("")
    col_orig, col_det = st.columns(2)
    with col_orig:
        st.markdown("**Original Image**")
        st.image(output.original_rgb, use_container_width=True)
    with col_det:
        st.markdown("**Detection Results**")
        st.image(output.annotated_rgb, use_container_width=True)

    st.subheader("Detected Vehicles Details")
    if result.detections:
        rows = [det.to_dict() for det in result.detections]
        try:
            st.markdown(build_html_table(rows), unsafe_allow_html=True)
        except Exception as exc:
            st.warning(f"Could not render detection table: {exc}")
    else:
        st.info("No vehicles matched the current confidence threshold and selected classes.")

    dl_col1, dl_col2 = st.columns(2)
    base_name = os.path.splitext(uploaded_image.name)[0]
    with dl_col1:
        st.download_button(
            label="Download Annotated Image (PNG)",
            data=output.annotated_png_bytes,
            file_name=f"{base_name}_detected.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl_col2:
        summary_payload = {
            "filename": uploaded_image.name,
            "model": config.model_name,
            "confidence_threshold": config.confidence_threshold,
            "total_vehicles": result.total_count,
            "class_counts": result.class_counts,
            "inference_time_ms": round(result.inference_time_ms, 2),
            "detections": [det.to_dict() for det in result.detections],
        }
        st.download_button(
            label="Download Detection Report (JSON)",
            data=json.dumps(summary_payload, indent=2),
            file_name=f"{base_name}_report.json",
            mime="application/json",
            use_container_width=True,
        )


def render_video_tab(config: DetectionConfig, frame_stride: int, draw_hud: bool) -> None:
    """Render the Video Upload & Frame-by-Frame Detection workflow."""
    uploaded_video = st.file_uploader(
        "Upload a video to detect vehicles",
        type=list(SUPPORTED_VIDEO_EXTENSIONS),
        key="video_uploader",
    )

    if uploaded_video is None:
        st.info(
            "Upload a traffic video (MP4, AVI, MOV, MKV) to run frame-by-frame YOLO vehicle detection."
        )
        return

    if not config.selected_classes:
        st.warning("Select at least one vehicle class in the sidebar to run detection.")
        return

    video_bytes = uploaded_video.getvalue()
    col_orig_preview, col_live_preview = st.columns(2)
    with col_orig_preview:
        st.markdown("**Original Video**")
        st.video(video_bytes)

    with col_live_preview:
        st.markdown("**Annotated Detection Output**")
        live_frame_slot = st.empty()
        live_status_slot = st.empty()

    run_clicked = st.button(
        "Run Vehicle Detection on Video",
        type="primary",
        use_container_width=True,
    )

    # Clear cached result if user uploads a different file or re-runs.
    video_cache_key = f"{uploaded_video.name}:{len(video_bytes)}:{config.model_name}:{config.confidence_threshold}:{config.iou_threshold}:{config.selected_classes}:{frame_stride}:{draw_hud}"

    if run_clicked:
        progress_bar = st.progress(0, text="Initializing YOLO detector...")
        try:
            video_config = replace(config, enable_plate_recognition=True)

            plate_recognizer = get_plate_recognizer(
                DEFAULT_PLATE_MODEL_PATH,
                True,
            )

            pipeline = VehiclePipeline(
                config=video_config,
                plate_recognizer=plate_recognizer,
            )

            def on_progress(ratio: float, preview_rgb, frame_res: FrameAnalysisResult) -> None:
                pct = int(round(ratio * 100))
                progress_bar.progress(
                    min(100, pct),
                    text=f"Processing video... {pct}% | Vehicles in current frame: {frame_res.total_count}",
                )
                if preview_rgb is not None:
                    live_frame_slot.image(preview_rgb, use_container_width=True)
                    live_status_slot.caption(
                        f"Live frame counts — Total: {frame_res.total_count} | "
                        + " | ".join(
                            f"{cls}: {frame_res.class_counts.get(cls, 0)}"
                            for cls in VEHICLE_CLASSES
                        )
                    )

            summary = process_video_bytes(
                video_bytes=video_bytes,
                filename=uploaded_video.name,
                pipeline=pipeline,
                config=video_config,
                frame_stride=frame_stride,
                draw_hud=draw_hud,
                progress_callback=on_progress,
            )
            progress_bar.progress(100, text="Video detection complete!")
            st.session_state["video_summary"] = summary
            st.session_state["video_cache_key"] = video_cache_key
        except VehicleDetectionError as exc:
            progress_bar.empty()
            st.error(f"Video processing failed: {exc}")
            return
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Unexpected error while processing video: {exc}")
            return
                

    summary: VideoAnalysisSummary | None = st.session_state.get("video_summary")
    if summary is None or st.session_state.get("video_cache_key") != video_cache_key:
        with col_live_preview:
            live_status_slot.info(
                "Click **Run Vehicle Detection on Video** to process frames and view detection results."
            )
        return

    with col_live_preview:
        live_frame_slot.empty()
        live_status_slot.empty()
        if os.path.exists(summary.output_video_path):
            with open(summary.output_video_path, "rb") as video_file:
                annotated_video_bytes = video_file.read()
            st.video(annotated_video_bytes, format=summary.output_mime_type)
            if summary.codec_used == "mp4v":
                st.caption(
                    "Note: Encoded with OpenCV `mp4v` fallback. If inline browser playback is blank, use the Download button below."
                )
        else:
            annotated_video_bytes = b""
            st.warning("Annotated output video file is no longer available. Re-run detection to regenerate.")

    st.subheader("Video Detection Summary")
    st.caption(
        "Counts below summarize per-frame vehicle detections (Phase 1 performs frame-level object detection without cross-frame tracking)."
    )
    render_category_cards(
        total_label="Peak Vehicles / Frame",
        total_value=str(summary.peak_total_vehicles),
        total_sub=f"Avg: {summary.average_vehicles_per_frame:.1f}/frame | {summary.average_inference_ms:.1f} ms/frame",
        class_counts=summary.peak_class_counts,
        sub_suffix="peak in single frame",
    )

    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Frame Detections", summary.total_frame_detections)
    m2.metric("Processed / Total Frames", f"{summary.processed_frames} / {summary.total_frames}")
    m3.metric("Video FPS", f"{summary.fps:.1f}")
    m4.metric("Duration", f"{summary.duration_seconds:.1f} s")

    st.markdown("**Cumulative Frame Detections by Category**")
    sum_cols = st.columns(4)
    for idx, cls_name in enumerate(VEHICLE_CLASSES):
        sum_cols[idx].metric(
            f"{cls_name} (frame detections)",
            summary.total_class_detections.get(cls_name, 0),
        )

    if summary.per_frame_counts:
        st.subheader("Vehicle Counts Over Time")
        chart_data = {
            "Time (s)": [row["Time (s)"] for row in summary.per_frame_counts],
            "Total": [row["Total"] for row in summary.per_frame_counts],
            **{
                cls_name: [row[cls_name] for row in summary.per_frame_counts]
                for cls_name in VEHICLE_CLASSES
            },
        }
        try:
            timeline_html = build_vehicle_timeline_html(chart_data)
            components.html(timeline_html, height=390, scrolling=False)
        except Exception as exc:
            st.warning(f"Could not render Vehicle Counts Over Time chart: {exc}")

        with st.expander("View Per-Frame Count Table"):
            try:
                st.markdown(
                    build_html_table(summary.per_frame_counts),
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.warning(f"Could not render per-frame count table: {exc}")

    base_name = os.path.splitext(uploaded_video.name)[0]
    dl1, dl2 = st.columns(2)
    with dl1:
        if annotated_video_bytes:
            out_ext = os.path.splitext(summary.output_video_path)[1]
            st.download_button(
                label="Download Annotated Video",
                data=annotated_video_bytes,
                file_name=f"{base_name}_detected{out_ext}",
                mime=summary.output_mime_type,
                use_container_width=True,
            )
    with dl2:
        video_report = {
            "filename": uploaded_video.name,
            "model": config.model_name,
            "confidence_threshold": config.confidence_threshold,
            "total_frames": summary.total_frames,
            "processed_frames": summary.processed_frames,
            "fps": round(summary.fps, 2),
            "duration_seconds": round(summary.duration_seconds, 2),
            "peak_total_vehicles": summary.peak_total_vehicles,
            "average_vehicles_per_frame": round(summary.average_vehicles_per_frame, 2),
            "total_frame_detections": summary.total_frame_detections,
            "peak_class_counts": summary.peak_class_counts,
            "total_class_detections": summary.total_class_detections,
        }
        st.download_button(
            label="Download Video Report (JSON)",
            data=json.dumps(video_report, indent=2),
            file_name=f"{base_name}_video_report.json",
            mime="application/json",
            use_container_width=True,
        )


def render_video_plate_tab(config: DetectionConfig) -> None:
    """Main Phase 2 workflow: track vehicles and annotate only plates."""
    st.subheader("Video Number Plate Recognition")
    model_path = st.text_input("YOLO number plate model path (.pt)", DEFAULT_PLATE_MODEL_PATH, key="video_plate_model_path")
    fallback = st.checkbox("Allow experimental OpenCV fallback", True, key="video_plate_fallback",
                           help="Fallback localization is heuristic and may be inaccurate.")
    video_ocr_conf = st.slider(
        "Video OCR minimum confidence",
        min_value=0.20,
        max_value=0.90,
        value=0.55,
        step=0.05,
        help="EasyOCR model score threshold. Lower-scoring reads remain uncertain; the score is not a calibrated probability.",
    )
    upload = st.file_uploader("Upload traffic video", type=list(SUPPORTED_VIDEO_EXTENSIONS), key="plate_video_uploader")
    if upload is None:
        st.info("Upload traffic footage to detect and read vehicle number plates.")
        return
    video_bytes = upload.getvalue()
    run = st.button("Process video for number plates", type="primary", key="run_plate_video")
    key = f"plate-only-no-boundary-v5-fullrate-ocr:{upload.name}:{len(video_bytes)}:{model_path}:{fallback}:{video_ocr_conf}:{config.model_name}:{config.confidence_threshold}:{config.iou_threshold}:{config.selected_classes}"
    if run:
        progress = st.progress(0, text="Loading detectors…")
        live_video_col, live_crops_col = st.columns([3, 2])
        with live_video_col:
            st.markdown("**Live annotated video**")
            live_video = st.empty()
        with live_crops_col:
            st.markdown("**Detected plate crops**")
            live_crops = st.empty()
            live_crops.info("Waiting for plate detections")
        try:
            plate_cfg = PlateRecognitionConfig(
                plate_model_path=model_path.strip(),
                use_opencv_fallback=fallback,
                ocr_confidence_threshold=video_ocr_conf,
                scan_all_visible_vehicles=True,
                ocr_frame_stride=1,
            )
            recognizer = get_plate_recognizer(plate_cfg.plate_model_path, fallback)
            base_pipeline = get_pipeline(config.model_name)
            phase3_pipeline = VehiclePipeline(
                config=replace(config, enable_plate_recognition=False),
                detector=base_pipeline.detector,
                plate_recognizer=recognizer,
            )
            def on_progress(ratio, rgb):
                progress.progress(int(ratio * 100), text=f"Processing video… {int(ratio * 100)}%")
                live_video.image(rgb, caption="Plate boxes", use_container_width=True)

            def on_crop_update(crops):
                with live_crops.container():
                    for crop in crops:
                        if crop.get("status") != "Recognized":
                            continue
                        with st.container(border=True):
                            st.image(crop["image_rgb"], use_container_width=True)
                            st.caption(crop["plate_text"])
            summary = process_plate_video_bytes(video_bytes, upload.name, phase3_pipeline, None,
                                                replace(config, enable_plate_recognition=False), plate_cfg,
                                                progress_callback=on_progress, crop_callback=on_crop_update)
            st.session_state["plate_video_summary"] = summary
            st.session_state["plate_video_key"] = key
            st.session_state["plate_video_backend"] = recognizer.active_backend
            progress.progress(100, text="Processing complete")
        except VehicleDetectionError as exc:
            st.error(f"Video plate processing failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected video processing error: {exc}")
            return
    summary = st.session_state.get("plate_video_summary")
    if summary is None or st.session_state.get("plate_video_key") != key:
        return
    backend = st.session_state.get("plate_video_backend", "unknown")
    if backend == "opencv_fallback":
        st.warning("OpenCV fallback is experimental; detections may be inaccurate. Trained plate model weights are recommended.")
    if os.path.exists(summary.output_video_path):
        with open(summary.output_video_path, "rb") as f:
            output = f.read()
        st.video(output, format=summary.output_mime_type)
        output_ext = os.path.splitext(summary.output_video_path)[1]
        st.download_button("Download processed video", output,
                           file_name=f"{os.path.splitext(upload.name)[0]}_plates{output_ext}",
                           mime=summary.output_mime_type)
    else:
        st.error("The processed video file is missing. Run processing again.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Plate candidates", summary.plates_detected)
    m2.metric("Confirmed plates", summary.plates_recognized)
    m3.metric("Uncertain candidates", summary.plates_uncertain)
    m4.metric("Unreadable candidates", summary.plates_unreadable)
    duration = summary.total_frames / summary.fps if summary.fps else 0.0
    st.caption(
        f"Frames processed: {summary.processed_frames}/{summary.total_frames} "
        f"at {summary.fps:.1f} FPS ({duration:.2f} seconds)"
    )
    confirmed_records = [r for r in summary.records if r["status"] == "Recognized"]
    confirmed_crops = []
    if confirmed_records:
        st.markdown("**Confirmed registrations**")
        for record in confirmed_records:
            st.write(
                f"Vehicle {record.get('vehicle_detection_id', record['tracking_id'])}: "
                f"{record['plate_text']} · OCR {record['ocr_confidence'] * 100:.1f}% · "
                f"box {record['bbox_xyxy_pixels']}"
            )
        confirmed_ids = {r["tracking_id"] for r in confirmed_records}
        seen_confirmed_plates = set()
        for crop in summary.crop_previews:
            if crop["tracking_id"] not in confirmed_ids:
                continue
            plate_key = "".join(str(crop.get("plate_text") or "").upper().split())
            if plate_key and plate_key not in seen_confirmed_plates:
                confirmed_crops.append(crop)
                seen_confirmed_plates.add(plate_key)
    st.markdown("**Detected plate crops**")
    if confirmed_crops:
        preview_cols = st.columns(min(2, len(confirmed_crops)))
        for idx, crop in enumerate(confirmed_crops):
            with preview_cols[idx % len(preview_cols)]:
                st.image(
                    crop["image_rgb"],
                    caption=crop["plate_text"],
                    use_container_width=True,
                )
    elif summary.crop_previews:
        # Keep one genuine detector crop visible for review when OCR has not
        # confirmed any registration. Never display a candidate as recognized.
        uncertain_candidates = [
            crop for crop in summary.crop_previews
            if crop.get("status") != "Confirmed"
        ]
        candidate = max(
            uncertain_candidates or summary.crop_previews,
            key=lambda crop: float(crop.get("ocr_confidence", 0.0)),
        )
        st.image(
            candidate["image_rgb"],
            caption=(f"Vehicle {candidate['tracking_id']} · {candidate['status']} · "
                     f"OCR {candidate['ocr_confidence'] * 100:.1f}% · not confirmed"),
            use_container_width=True,
        )
    if not confirmed_records:
        st.info("No registration was confirmed. The crop above is a detector candidate; its registration is not confirmed. Remaining candidates are listed with their boxes and OCR status.")
    if summary.records:
        st.markdown("**Plate candidate records**")
        st.dataframe(summary.records, use_container_width=True, hide_index=True)
    report = build_video_plate_report(summary)
    report["confirmed_registrations"] = [r["plate_text"] for r in confirmed_records]
    st.download_button("Download JSON report", json.dumps(report, indent=2),
                       file_name=f"{os.path.splitext(upload.name)[0]}_plate_report.json", mime="application/json")
    csv_buffer = io.StringIO(newline="")
    csv_rows = build_video_plate_csv_rows(summary)
    csv_fields = [
        "tracking_id", "vehicle_detection_id", "vehicle_track_ids", "status", "recognition_status",
        "registration", "detection_confidence", "ocr_confidence",
        "first_seen_timestamp", "latest_seen_timestamp", "accepted_read_count",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    ]
    writer = csv.DictWriter(csv_buffer, fieldnames=csv_fields)
    writer.writeheader()
    writer.writerows(csv_rows)
    st.download_button("Download CSV results", csv_buffer.getvalue(),
                       file_name=f"{os.path.splitext(upload.name)[0]}_plate_report.csv", mime="text/csv")


def render_phase3_tab(config: DetectionConfig) -> None:
    """Run integrated Phase 3 processing on a newly supplied original video."""
    st.subheader("Phase 3: Vehicle and Plate Boundary Events")
    st.caption(
        "Upload the original, unannotated input video used for Phase 2. "
        "Phase 3 results are saved in a new Phase3_Results run folder."
    )
    model_path = st.text_input(
        "YOLO number plate model path (.pt)", DEFAULT_PLATE_MODEL_PATH,
        key="phase3_plate_model_path",
    )
    fallback = st.checkbox(
        "Allow experimental OpenCV fallback", True, key="phase3_plate_fallback",
    )
    upload = st.file_uploader(
        "Upload original video (not the Phase 2 processed video)",
        type=list(SUPPORTED_VIDEO_EXTENSIONS), key="phase3_original_video_uploader",
    )
    if upload is None:
        st.info("Choose the original video to run the integrated Phase 3 pipeline.")
        return
    payload = upload.getvalue()
    run_key = (
        f"phase3:{upload.name}:{len(payload)}:{model_path}:{fallback}:"
        f"{config.model_name}:{config.confidence_threshold}:{config.iou_threshold}"
    )
    if st.button("Process original video for Phase 3", type="primary", key="run_phase3"):
        progress = st.progress(0, text="Loading Phase 1 and Phase 2 components…")
        try:
            expected_frames = probe_video_frame_count(payload, upload.name)
            if expected_frames <= 0:
                st.error(
                    "Could not read a valid frame count from the selected video. "
                    "Check that the video is readable and try again."
                )
                return
            phase3_config = replace(config, enable_plate_recognition=False)
            plate_cfg = PlateRecognitionConfig(
                plate_model_path=model_path.strip(),
                use_opencv_fallback=fallback,
                ocr_confidence_threshold=0.55,
                scan_all_visible_vehicles=True,
                ocr_frame_stride=1,
            )
            recognizer = get_plate_recognizer(plate_cfg.plate_model_path, fallback)
            base_pipeline = get_pipeline(config.model_name)
            pipeline = VehiclePipeline(
                config=phase3_config,
                detector=base_pipeline.detector,
                plate_recognizer=recognizer,
            )

            def update_progress(ratio, _rgb):
                progress.progress(min(99, int(ratio * 100)), text=f"Processing original video… {int(ratio * 100)}%")

            summary = process_phase3_video_bytes(
                payload, upload.name, pipeline, None, phase3_config, plate_cfg,
                progress_callback=update_progress,
            )
            run_dir = save_phase3_results(
                summary, upload.name, upload.name, phase3_config, plate_cfg,
                Path.cwd() / "Phase3_Results", expected_frames,
            )
            st.session_state["phase3_summary"] = summary
            st.session_state["phase3_run_dir"] = str(run_dir)
            st.session_state["phase3_run_key"] = run_key
            st.session_state["phase3_backend"] = recognizer.active_backend
            progress.progress(100, text="Phase 3 processing complete")
        except VehicleDetectionError as exc:
            st.error(f"Phase 3 processing failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected Phase 3 processing error: {exc}")
            return

    summary = st.session_state.get("phase3_summary")
    run_dir = st.session_state.get("phase3_run_dir")
    if summary is None or run_dir is None or st.session_state.get("phase3_run_key") != run_key:
        return
    st.video(summary.output_video_path, format=summary.output_mime_type)
    st.success(f"Phase 3 artifacts saved to `{run_dir}`")
    st.write(
        f"Frames processed: {summary.processed_frames}/{summary.total_frames} · "
        f"confirmed plates: {summary.plates_recognized} · "
        f"uncertain candidates: {summary.plates_uncertain} · "
        f"boundary events: {len(summary.boundary_events)}"
    )
    if summary.boundary_events:
        st.dataframe(summary.boundary_events, use_container_width=True, hide_index=True)
    if summary.records:
        st.markdown("**Plate and vehicle associations**")
        st.dataframe(summary.records, use_container_width=True, hide_index=True)


def render_plate_tab(config: DetectionConfig) -> None:
    """Render Phase 2: Image-Based Number Plate Detection and EasyOCR Recognition."""
    with st.expander("Number Plate & OCR Settings", expanded=False):
        col_path, col_upload = st.columns([2, 1])
        with col_path:
            plate_model_path = st.text_input(
                "YOLO Number Plate Model Path (.pt)",
                value=st.session_state.get("plate_model_path", DEFAULT_PLATE_MODEL_PATH),
                help=(
                    "Path to a custom or pretrained YOLO number plate .pt model. "
                    "If the file does not exist, the built-in OpenCV fallback detector is used."
                ),
            )
            st.session_state["plate_model_path"] = plate_model_path
        with col_upload:
            uploaded_weights = st.file_uploader(
                "Optional: Upload YOLO Plate Weights (.pt)",
                type=["pt"],
                key="plate_weights_uploader",
            )
            if uploaded_weights is not None:
                os.makedirs("weights", exist_ok=True)
                saved_path = os.path.join("weights", uploaded_weights.name)
                with open(saved_path, "wb") as weight_file:
                    weight_file.write(uploaded_weights.getvalue())
                plate_model_path = saved_path
                st.session_state["plate_model_path"] = saved_path
                st.success(f"Saved plate weights to `{saved_path}`")

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            use_opencv_fallback = st.checkbox(
                "Enable OpenCV Fallback Detector",
                value=True,
                help="Automatically locate plates via OpenCV contours when no YOLO plate .pt file is loaded.",
            )
        with s_col2:
            plate_conf = st.slider(
                "Plate Detection Confidence",
                min_value=0.10,
                max_value=0.90,
                value=0.25,
                step=0.05,
            )
        with s_col3:
            ocr_conf = st.slider(
                "OCR Minimum Confidence",
                min_value=0.05,
                max_value=0.90,
                value=0.20,
                step=0.05,
            )

    try:
        recognizer = get_plate_recognizer(
            plate_model_path=plate_model_path.strip(),
            use_opencv_fallback=use_opencv_fallback,
        )
        if recognizer.active_backend == "yolo":
            st.success(recognizer.backend_status_message)
        else:
            st.info(recognizer.backend_status_message)
    except VehicleDetectionError as exc:
        st.error(f"Plate detector configuration error: {exc}")
        return

    uploaded_image = st.file_uploader(
        "Upload a vehicle image for number plate recognition",
        type=list(SUPPORTED_IMAGE_EXTENSIONS),
        key="plate_image_uploader",
    )

    if uploaded_image is None:
        st.info(
            "Upload an image (JPG, PNG, WEBP, BMP) containing vehicles to detect number plates and recognize registration text."
        )
        return

    if not config.selected_classes:
        st.warning("Select at least one vehicle class in the sidebar to run detection.")
        return

    plate_config = PlateRecognitionConfig(
        plate_model_path=plate_model_path.strip(),
        plate_confidence_threshold=plate_conf,
        use_opencv_fallback=use_opencv_fallback,
        ocr_confidence_threshold=ocr_conf,
    )

    try:
        base_pipeline = get_pipeline(config.model_name)
        phase2_pipeline = VehiclePipeline(
            config=config,
            detector=base_pipeline.detector,
            visualizer=base_pipeline.visualizer,
            plate_recognizer=recognizer,
        )
        with st.spinner("Detecting vehicles, localizing number plates, and running EasyOCR..."):
            output = process_plate_image(
                image_bytes=uploaded_image.getvalue(),
                filename=uploaded_image.name,
                pipeline=phase2_pipeline,
                detection_config=config,
                plate_config=plate_config,
            )
    except VehicleDetectionError as exc:
        st.error(f"Number plate recognition failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error during number plate recognition: {exc}")
        return

    result: FrameAnalysisResult = output.result
    st.subheader("Number Plate Recognition Summary")

    k1, k2, k3, k4 = st.columns(4)
    kpi_items = [
        ("Vehicles Detected", str(result.total_count), f"Inference: {result.inference_time_ms:.1f} ms", "#38bdf8"),
        ("Plates Detected", str(output.plates_detected_count), f"Backend: {output.active_backend}", PLATE_BBOX_COLOR_HEX),
        ("Plates Recognized", str(output.plates_recognized_count), "EasyOCR readable", "#10C644"),
        ("Not Detected / Failed", str(output.plates_failed_or_missing_count), "Unreadable or hidden plate", "#f97316"),
    ]
    for col, (label, val, sub, dot_color) in zip((k1, k2, k3, k4), kpi_items):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-label">
                        <span class="color-dot" style="background-color:{dot_color};"></span>
                        {label}
                    </div>
                    <div class="stat-value">{val}</div>
                    <div class="stat-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    col_orig, col_det = st.columns(2)
    with col_orig:
        st.markdown("**Original Image**")
        st.image(output.original_rgb, use_container_width=True)
    with col_det:
        st.markdown("**Vehicle & Number Plate Detection Results**")
        st.image(output.annotated_rgb, use_container_width=True)

    st.subheader("Vehicle & Recognized Number Plate Results")
    if output.table_rows:
        try:
            st.markdown(build_html_table(output.table_rows), unsafe_allow_html=True)
        except Exception as exc:
            st.warning(f"Could not render plate results table: {exc}")
    else:
        st.info("No vehicles or number plates were detected in this image.")

    if result.detections:
        st.subheader("Cropped Number Plate Regions & OCR Preprocessing")
        for idx, det in enumerate(result.detections, start=1):
            plate = det.plate_data
            with st.container(border=True):
                header_text = f"Vehicle #{idx}: **{det.class_name}** ({det.confidence * 100:.1f}%)"
                if plate and plate.is_recognized:
                    st.markdown(
                        f"{header_text} — Recognized Plate: **`{plate.recognized_text}`** "
                        f"(OCR Confidence: {plate.ocr_confidence * 100:.1f}%)"
                    )
                elif plate and plate.has_plate:
                    reason = plate.error_message or "OCR could not read text reliably."
                    st.markdown(f"{header_text} — **OCR Failed:** {reason}")
                else:
                    reason = plate.error_message if plate and plate.error_message else "Number plate not detected."
                    st.markdown(f"{header_text} — **Plate Not Detected:** {reason}")

                if plate and plate.has_plate and plate.cropped_rgb is not None:
                    c1, c2 = st.columns(2)
                    with c1:
                        source_crop = (
                            plate.source_cropped_rgb
                            if plate.source_cropped_rgb is not None
                            else plate.cropped_rgb
                        )
                        crop_h, crop_w = source_crop.shape[:2]
                        st.caption(
                            f"Source crop: {crop_w} × {crop_h} px · "
                            f"bbox ({plate.bbox.x1}, {plate.bbox.y1})–"
                            f"({plate.bbox.x2}, {plate.bbox.y2})"
                        )
                        st.image(source_crop, use_container_width=False)
                    with c2:
                        if plate.preprocessed_rgb is not None:
                            st.caption("Preprocessed for OCR (Upscaled + Denoised + CLAHE)")
                            st.image(plate.preprocessed_rgb, use_container_width=False)

    dl1, dl2 = st.columns(2)
    base_name = os.path.splitext(uploaded_image.name)[0]
    with dl1:
        st.download_button(
            label="Download Annotated Plate Image (PNG)",
            data=output.annotated_png_bytes,
            file_name=f"{base_name}_plates_detected.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl2:
        report_payload = {
            "filename": uploaded_image.name,
            "vehicle_model": config.model_name,
            "plate_detector_backend": output.active_backend,
            "vehicles_detected": result.total_count,
            "plates_detected": output.plates_detected_count,
            "plates_recognized": output.plates_recognized_count,
            "results": output.table_rows,
        }
        st.download_button(
            label="Download Plate Recognition Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name=f"{base_name}_plate_report.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    """Application entry point."""
    inject_custom_css()
    render_header()
    config, frame_stride, draw_hud = render_sidebar()

    video_plate_tab, image_tab, video_tab, plate_tab, phase3_tab = st.tabs(
        ["Video Plate Recognition", "Image Detection", "Phase 1 Vehicle Detection", "Image Plate Recognition", "Phase 3 Boundary Events"]
    )
    with video_plate_tab:
        render_video_plate_tab(config)
    with image_tab:
        render_image_tab(config)
    with video_tab:
        render_video_tab(config, frame_stride=frame_stride, draw_hud=draw_hud)
    with plate_tab:
        render_plate_tab(config)
    with phase3_tab:
        render_phase3_tab(config)


if __name__ == "__main__":
    main()

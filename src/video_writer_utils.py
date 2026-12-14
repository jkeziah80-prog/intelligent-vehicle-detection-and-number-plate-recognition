"""Small helpers for checking that OpenCV codecs can encode and decode video."""

import os
import tempfile
from typing import Tuple

import cv2
import numpy as np


def codec_roundtrip_works(
    output_dir: str,
    codec: str,
    extension: str,
    fps: float,
    frame_size: Tuple[int, int],
) -> bool:
    """Probe a codec by writing one frame and decoding it back before selection."""
    width, height = frame_size
    probe_file = tempfile.NamedTemporaryFile(
        prefix="codec_probe_", suffix=extension, dir=output_dir, delete=False
    )
    probe_path = probe_file.name
    probe_file.close()

    writer = None
    capture = None
    try:
        writer = cv2.VideoWriter(
            probe_path, cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if not writer.isOpened():
            return False
        writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        writer.release()
        writer = None

        capture = cv2.VideoCapture(probe_path)
        if not capture.isOpened():
            return False
        ok, decoded = capture.read()
        return bool(ok and decoded is not None and decoded.shape[:2] == (height, width))
    except (cv2.error, OSError):
        return False
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        try:
            os.remove(probe_path)
        except OSError:
            pass


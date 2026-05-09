"""MediaPipe Pose → normalized polylines for full-body skeleton strokes."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options as mp_base_options
from mediapipe.tasks.python.vision import PoseLandmarker
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerOptions, PoseLandmarksConnections

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSE_MODEL_FILE = "pose_landmarker_lite.task"


def default_pose_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / POSE_MODEL_FILE


def ensure_pose_model(dest: Path | None = None) -> Path:
    path = dest or default_pose_model_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(POSE_MODEL_URL, path)
    return path


def extract_pose_skeleton_paths_norm(bgr: np.ndarray) -> list[list[tuple[float, float]]]:
    """
    One open polyline per blaze-pose edge (start→end), normalized [0,1].

    Uses visibility implicitly via landmark presence; draws only if both endpoints exist.
    """
    model_path = ensure_pose_model()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    base_options = mp_base_options.BaseOptions(model_asset_path=str(model_path))
    options = PoseLandmarkerOptions(base_options=base_options, min_pose_detection_confidence=0.3)
    paths: list[list[tuple[float, float]]] = []

    with PoseLandmarker.create_from_options(options) as pose_lm:
        result = pose_lm.detect(mp_image)

    if not result.pose_landmarks:
        return paths

    lm = result.pose_landmarks[0]
    for conn in PoseLandmarksConnections.POSE_LANDMARKS:
        a, b = conn.start, conn.end
        if a >= len(lm) or b >= len(lm):
            continue
        pa, pb = lm[a], lm[b]
        va = getattr(pa, "visibility", 1.0) or 1.0
        vb = getattr(pb, "visibility", 1.0) or 1.0
        if va < 0.3 or vb < 0.3:
            continue
        paths.append([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])

    return paths

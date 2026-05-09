"""Encoder: MediaPipe Face Landmarker → normalized (0–1) outline paths per facial feature."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options as mp_base_options

from facemapper.face_mesh_topology import FEATURE_GROUPS, NOSE_ORDERED_PATHS
from facemapper.graph_paths import edges_to_vertex_paths

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / MODEL_FILENAME


def ensure_face_landmarker_model(path: Path | None = None) -> Path:
    """Download the bundled Face Landmarker model once if missing."""
    dest = path or default_model_path()
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, dest)
    return dest


@dataclass(frozen=True)
class EncoderParams:
    model_path: Path | None = None
    num_faces: int = 1


def load_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def encode_landmarks_from_bgr(
    bgr: np.ndarray,
    params: EncoderParams | None = None,
) -> dict[str, list[tuple[list[tuple[float, float]], bool]]]:
    """
    Run Face Landmarker and return feature-named paths in normalized image coordinates.

    Each path is ``(points, is_closed_loop)`` for spline fitting.
    Coordinates match MediaPipe: x,y in [0,1] relative to image width/height.
    """
    p = params or EncoderParams()
    model_file = ensure_face_landmarker_model(p.model_path)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    base_options = mp_base_options.BaseOptions(model_asset_path=str(model_file))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=p.num_faces,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    paths_by_feature: dict[str, list[tuple[list[tuple[float, float]], bool]]] = {}

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return paths_by_feature

    landmarks = result.face_landmarks[0]

    def xy_norm(idx: int) -> tuple[float, float]:
        lm = landmarks[idx]
        return float(lm.x), float(lm.y)

    for name, edge_set in FEATURE_GROUPS.items():
        if not edge_set:
            continue
        idx_paths = edges_to_vertex_paths(edge_set)
        feat_paths: list[tuple[list[tuple[float, float]], bool]] = []
        for seq, is_closed in idx_paths:
            if len(seq) < 2:
                continue
            feat_paths.append(([xy_norm(i) for i in seq], is_closed))
        if feat_paths:
            paths_by_feature[name] = feat_paths

    for name, indices, closed in NOSE_ORDERED_PATHS:
        pts = [xy_norm(i) for i in indices]
        if len(pts) >= 2:
            paths_by_feature.setdefault(name, []).append((pts, closed))

    return paths_by_feature


def encode_landmarks_from_file(
    path: str,
    params: EncoderParams | None = None,
) -> tuple[dict[str, list[tuple[list[tuple[float, float]], bool]]], tuple[int, int]]:
    """Load image from disk and encode; returns (paths, (width, height))."""
    bgr = load_image_bgr(path)
    h, w = bgr.shape[:2]
    return encode_landmarks_from_bgr(bgr, params), (w, h)

"""Person vs background: MediaPipe Image Segmenter (DeepLab VOC) + morphology + silhouette contour."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options as mp_base_options
from mediapipe.tasks.python.vision import ImageSegmenter, ImageSegmenterOptions

# Public GCS URL (selfie_segmenter.task is not published; DeepLab gives a "person" class mask).
DEEPLAB_V3_TFLITE_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "deeplab_v3/float32/latest/deeplab_v3.tflite"
)

MODEL_FILENAME = "deeplab_v3.tflite"


def default_segmenter_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / MODEL_FILENAME


def ensure_segmentation_model(dest: Path | None = None) -> Path:
    path = dest or default_segmenter_model_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEEPLAB_V3_TFLITE_URL, path)
    return path


@dataclass(frozen=True)
class SegmentationParams:
    """``confidence_threshold`` is reserved for confidence-mask models; DeepLab uses category labels."""
    confidence_threshold: float = 0.5
    morph_kernel: int = 5
    morph_close_iters: int = 2
    morph_open_iters: int = 1
    contour_epsilon_ratio: float = 0.003


def _category_mask_for_class(
    category_image: mp.Image,
    image_shape: tuple[int, int, int],
    class_index: int,
) -> np.ndarray:
    """Resize uint8 category indices to full image; return uint8 {0,255} for one class."""
    h, w = image_shape[:2]
    arr = np.copy(category_image.numpy_view())
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    mask = (arr == class_index).astype(np.uint8) * 255
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def refine_mask(mask_uint8: np.ndarray, params: SegmentationParams) -> np.ndarray:
    """Close small gaps, trim speckles (hair-friendly cleanup)."""
    k = max(3, params.morph_kernel | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = mask_uint8
    if params.morph_close_iters > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=params.morph_close_iters)
    if params.morph_open_iters > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=params.morph_open_iters)
    return m


def largest_contour_polygon_norm(
    mask_uint8: np.ndarray,
    w: int,
    h: int,
    epsilon_ratio: float,
) -> list[tuple[float, float]]:
    """Largest external contour → simplified closed polygon in normalized coords."""
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 100:
        return []
    eps = max(2.0, min(w, h) * epsilon_ratio)
    approx = cv2.approxPolyDP(best, eps, closed=True)
    if len(approx) < 3:
        return []
    return [(float(pt[0][0]) / w, float(pt[0][1]) / h) for pt in approx]


def compute_person_mask_and_silhouette(
    bgr: np.ndarray,
    params: SegmentationParams | None = None,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """
    Returns (uint8 mask 0/255 person=white) and one outer silhouette polyline in normalized coords.
    """
    p = params or SegmentationParams()
    model_path = ensure_segmentation_model()
    h, w = bgr.shape[:2]

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    base_options = mp_base_options.BaseOptions(model_asset_path=str(model_path))
    options = ImageSegmenterOptions(
        base_options=base_options,
        output_confidence_masks=False,
        output_category_mask=True,
    )

    with ImageSegmenter.create_from_options(options) as segmenter:
        labels = segmenter.labels
        if "person" not in labels:
            return np.zeros((h, w), dtype=np.uint8), []
        person_idx = labels.index("person")
        result = segmenter.segment(mp_image)

    if result.category_mask is None:
        return np.zeros((h, w), dtype=np.uint8), []

    mask_bool = _category_mask_for_class(result.category_mask, bgr.shape, person_idx)
    mask_bool = refine_mask(mask_bool, p)
    contour_norm = largest_contour_polygon_norm(mask_bool, w, h, p.contour_epsilon_ratio)
    return mask_bool, contour_norm


def apply_mask_to_bgr(bgr: np.ndarray, mask_uint8: np.ndarray, background_bgr: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """Zero-out background (replace with solid color for edge detectors)."""
    out = bgr.copy()
    m = (mask_uint8 > 127).astype(np.uint8)
    bg = np.full_like(out, background_bgr, dtype=np.uint8)
    return np.where(m[..., None] > 0, out, bg)

"""Phase 1: simplify a photo into high-contrast binary edges for tracing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessParams:
    """Tunable knobs for edge extraction."""

    blur_kernel: tuple[int, int] = (5, 5)
    blur_sigma: float = 1.4
    canny_low: int = 50
    canny_high: int = 150
    threshold_type: int = cv2.THRESH_BINARY
    threshold_max: int = 255


def load_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray: np.ndarray, params: PreprocessParams) -> np.ndarray:
    return cv2.GaussianBlur(gray, params.blur_kernel, params.blur_sigma)


def canny_edges(blurred: np.ndarray, params: PreprocessParams) -> np.ndarray:
    return cv2.Canny(blurred, params.canny_low, params.canny_high)


def binary_mask(edges: np.ndarray, params: PreprocessParams) -> np.ndarray:
    _, binary = cv2.threshold(edges, 127, params.threshold_max, params.threshold_type)
    return binary


def preprocess_image(bgr: np.ndarray, params: PreprocessParams | None = None) -> np.ndarray:
    """
    Full cleaning pipeline: grayscale → blur → Canny → binary image.

    Returns a single-channel uint8 image with pixel values 0 or 255 (foreground edges).
    """
    p = params or PreprocessParams()
    gray = to_grayscale(bgr)
    blurred = gaussian_blur(gray, p)
    edges = canny_edges(blurred, p)
    return binary_mask(edges, p)


def preprocess_from_file(path: str, params: PreprocessParams | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """Load BGR image from disk and return (binary_edge_image, (width, height))."""
    bgr = load_image_bgr(path)
    h, w = bgr.shape[:2]
    binary = preprocess_image(bgr, params)
    return binary, (w, h)

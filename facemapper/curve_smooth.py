"""RDP simplification + B-spline smoothing for organic strokes (normalized image coords)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import splprep, splev


def _pixels(path_norm: list[tuple[float, float]], w: int, h: int) -> np.ndarray:
    return np.array([[x * w, y * h] for x, y in path_norm], dtype=np.float64)


def _norm_pts(pix: np.ndarray, w: int, h: int) -> list[tuple[float, float]]:
    return [(float(r[0]) / w, float(r[1]) / h) for r in pix]


def rdp_in_pixels(path_norm: list[tuple[float, float]], w: int, h: int, epsilon_px: float) -> list[tuple[float, float]]:
    if len(path_norm) < 3:
        return path_norm
    pts = _pixels(path_norm, w, h).astype(np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(pts, epsilon_px, closed=False)
    flat = approx.reshape(-1, 2)
    return _norm_pts(flat, w, h)


def bspline_smooth_open(path_norm: list[tuple[float, float]], samples: int, s_factor: float) -> list[tuple[float, float]]:
    """Uniform cubic B-spline via scipy (same family as smooth Bézier-like curves)."""
    if len(path_norm) < 4:
        return path_norm
    arr = np.asarray(path_norm, dtype=np.float64)
    tck, _ = splprep([arr[:, 0], arr[:, 1]], s=s_factor * len(path_norm))
    u = np.linspace(0, 1, samples)
    xs, ys = splev(u, tck)
    return [(float(xs[i]), float(ys[i])) for i in range(len(u))]


def bspline_smooth_closed(path_norm: list[tuple[float, float]], samples: int, s_factor: float) -> list[tuple[float, float]]:
    if len(path_norm) < 4:
        return path_norm
    arr = np.asarray(path_norm, dtype=np.float64)
    tck, _ = splprep([arr[:, 0], arr[:, 1]], s=s_factor * len(path_norm), per=1)
    u = np.linspace(0, 1, samples, endpoint=False)
    xs, ys = splev(u, tck)
    return [(float(xs[i]), float(ys[i])) for i in range(len(u))]


def rdp_then_bspline(
    path_norm: list[tuple[float, float]],
    w: int,
    h: int,
    *,
    closed: bool,
    rdp_epsilon_ratio: float = 0.002,
    spline_samples: int = 40,
    spline_smooth: float = 0.001,
) -> list[tuple[float, float]]:
    eps_px = max(0.5, min(w, h) * rdp_epsilon_ratio)
    simp = rdp_in_pixels(path_norm, w, h, eps_px)
    if closed:
        return bspline_smooth_closed(simp, spline_samples, spline_smooth)
    return bspline_smooth_open(simp, spline_samples, spline_smooth)


# Eyes + strict nose paths: smoother B-spline ink (not pixel-choppy Canny substitutes).
FINE_INK_KEYS = frozenset(
    {
        "path_left_eye",
        "path_right_eye",
        "path_nose_bridge",
        "path_nose_base",
        "path_nose_left_nostril",
        "path_nose_right_nostril",
    }
)


def smooth_landmark_structure(
    raw: dict[str, list[tuple[list[tuple[float, float]], bool]]],
    w: int,
    h: int,
    rdp_epsilon_ratio: float = 0.002,
    spline_samples: int = 44,
    spline_smooth: float = 0.0009,
) -> dict[str, list[tuple[list[tuple[float, float]], bool]]]:
    """Apply RDP + B-spline to each MediaPipe loop in normalized coordinates."""
    out: dict[str, list[tuple[list[tuple[float, float]], bool]]] = {}
    for name, paths in raw.items():
        fine = name in FINE_INK_KEYS
        bucket: list[tuple[list[tuple[float, float]], bool]] = []
        for path, is_closed in paths:
            sm = rdp_then_bspline(
                path,
                w,
                h,
                closed=is_closed,
                rdp_epsilon_ratio=rdp_epsilon_ratio * (0.82 if fine else 1.0),
                spline_samples=spline_samples + (14 if fine else 0),
                spline_smooth=spline_smooth * (1.7 if fine else 1.0),
            )
            bucket.append((sm, is_closed))
        out[name] = bucket
    return out

"""Translator: smooth landmark paths and map normalized coords → turtle space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import splprep, splev

from facemapper.stabilize import stabilize_path


@dataclass(frozen=True)
class TranslatorParams:
    """Spline smoothing and turtle canvas scaling."""

    turtle_half_extent: float = 300.0
    smoothing: float = 0.0008
    samples_per_segment: int = 48
    stabilize_sigma: float = 0.0


def _smooth_closed(xy: np.ndarray, smoothing: float, samples: int) -> np.ndarray:
    if len(xy) < 4:
        return xy
    w = xy[:, 0]
    z = xy[:, 1]
    tck, _ = splprep([w, z], s=smoothing * len(xy), per=1)
    u = np.linspace(0, 1, samples, endpoint=False)
    out_w, out_z = splev(u, tck)
    return np.column_stack([out_w, out_z])


def _smooth_open(xy: np.ndarray, smoothing: float, samples: int) -> np.ndarray:
    if len(xy) < 4:
        return xy
    w = xy[:, 0]
    z = xy[:, 1]
    tck, _ = splprep([w, z], s=smoothing * len(xy))
    u = np.linspace(0, 1, samples)
    out_w, out_z = splev(u, tck)
    return np.column_stack([out_w, out_z])


def _is_closed(poly: list[tuple[float, float]], tol: float = 1e-4) -> bool:
    if len(poly) < 3:
        return False
    x0, y0 = poly[0]
    x1, y1 = poly[-1]
    return abs(x0 - x1) < tol and abs(y0 - y1) < tol


def smooth_path(
    path: list[tuple[float, float]],
    *,
    smoothing: float,
    samples: int,
    closed: bool | None = None,
) -> list[tuple[float, float]]:
    """Apply periodic spline for closed paths, regular spline for open chains."""
    if smoothing <= 0:
        return path
    if len(path) < 3:
        return path
    arr = np.asarray(path, dtype=np.float64)
    if closed is None:
        closed = _is_closed(path)
    if closed:
        arr = _smooth_closed(arr, smoothing, samples)
    else:
        arr = _smooth_open(arr, smoothing, samples)
    if len(arr) > 1 and float(np.max(np.std(arr, axis=0))) < 1e-9:
        arr = np.asarray(path, dtype=np.float64)
    return [(float(r[0]), float(r[1])) for r in arr]


def translate_features(
    features: dict[str, list[tuple[list[tuple[float, float]], bool]]],
    params: TranslatorParams | None = None,
) -> dict[str, list[list[tuple[float, float]]]]:
    """
    Smooth each path, then apply one global uniform scale so the face fits in the turtle canvas.

    Mapping: centered normalized coords with y flipped for turtle (origin center, y up),
    scaled into [-half_extent, half_extent] on both axes.
    """
    p = params or TranslatorParams()
    all_x: list[float] = []
    all_y: list[float] = []

    smoothed: dict[str, list[list[tuple[float, float]]]] = {}
    for name, paths in features.items():
        bucket: list[list[tuple[float, float]]] = []
        for path, is_closed in paths:
            sp = path
            if p.stabilize_sigma > 0:
                sp = stabilize_path(path, p.stabilize_sigma, closed=is_closed)
            sm = smooth_path(
                sp,
                smoothing=p.smoothing,
                samples=p.samples_per_segment,
                closed=is_closed,
            )
            bucket.append(sm)
            for px, py in sm:
                all_x.append(px)
                all_y.append(py)
        smoothed[name] = bucket

    if not all_x:
        return {}

    xs = np.asarray(all_x, dtype=np.float64)
    ys = np.asarray(all_y, dtype=np.float64)
    xc = xs - 0.5
    yc = -(ys - 0.5)
    m = float(max(np.max(np.abs(xc)), np.max(np.abs(yc)), 1e-6))
    scale = p.turtle_half_extent / m

    hlim = p.turtle_half_extent

    def map_point(x: float, y: float) -> tuple[float, float]:
        xt = (x - 0.5) * scale
        yt = (0.5 - y) * scale
        return max(-hlim, min(hlim, xt)), max(-hlim, min(hlim, yt))

    out: dict[str, list[list[tuple[float, float]]]] = {}
    for name, paths in smoothed.items():
        out[name] = [[map_point(px, py) for px, py in path] for path in paths]

    return out


def translate_hq_bundle(
    structure: dict[str, list[tuple[list[tuple[float, float]], bool]]],
    lsd_paths: list[list[tuple[float, float]]],
    tree_levels: list[tuple[int, list[list[tuple[float, float]]]]],
    shading_paths: list[list[tuple[float, float]]],
    params: TranslatorParams | None = None,
    *,
    body_outline_paths: list[list[tuple[float, float]]] | None = None,
    pose_skeleton_paths: list[list[tuple[float, float]]] | None = None,
) -> tuple[
    dict[str, list[list[tuple[float, float]]]],
    list[list[tuple[float, float]]],
    list[list[tuple[float, float]]],
    list[list[tuple[float, float]]],
    list[tuple[int, list[list[tuple[float, float]]]]],
    list[list[tuple[float, float]]],
]:
    """
    Single global scale from MediaPipe structure + LSD + contour tree + shading paths.

    Phase 1 stabilization/splines apply only to landmark ``structure``; outlines/shading
    use geometric paths as-is (already simplified upstream).

    Optional ``body_outline_paths`` / ``pose_skeleton_paths`` (normalized) share the same
    global scale (full-body + portrait in one frame).

    Returns (structure, body_outline, pose, lsd, tree, shade) in turtle coordinates.
    """
    p = params or TranslatorParams()
    body_outline_paths = body_outline_paths or []
    pose_skeleton_paths = pose_skeleton_paths or []
    all_x: list[float] = []
    all_y: list[float] = []

    smoothed_struct: dict[str, list[list[tuple[float, float]]]] = {}
    for name, paths in structure.items():
        bucket: list[list[tuple[float, float]]] = []
        for path, is_closed in paths:
            sp = path
            if p.stabilize_sigma > 0:
                sp = stabilize_path(path, p.stabilize_sigma, closed=is_closed)
            sm = smooth_path(
                sp,
                smoothing=p.smoothing,
                samples=p.samples_per_segment,
                closed=is_closed,
            )
            bucket.append(sm)
            for px, py in sm:
                all_x.append(px)
                all_y.append(py)
        smoothed_struct[name] = bucket

    for path in body_outline_paths:
        for px, py in path:
            all_x.append(px)
            all_y.append(py)

    for path in pose_skeleton_paths:
        for px, py in path:
            all_x.append(px)
            all_y.append(py)

    for path in lsd_paths:
        for px, py in path:
            all_x.append(px)
            all_y.append(py)

    for _lev, pls in tree_levels:
        for path in pls:
            for px, py in path:
                all_x.append(px)
                all_y.append(py)

    for path in shading_paths:
        for px, py in path:
            all_x.append(px)
            all_y.append(py)

    if not all_x:
        return {}, [], [], [], [], []

    xs = np.asarray(all_x, dtype=np.float64)
    ys = np.asarray(all_y, dtype=np.float64)
    xc = xs - 0.5
    yc = -(ys - 0.5)
    m = float(max(np.max(np.abs(xc)), np.max(np.abs(yc)), 1e-6))
    scale = p.turtle_half_extent / m
    hlim = p.turtle_half_extent

    def map_point(x: float, y: float) -> tuple[float, float]:
        xt = (x - 0.5) * scale
        yt = (0.5 - y) * scale
        return max(-hlim, min(hlim, xt)), max(-hlim, min(hlim, yt))

    out_struct = {
        name: [[map_point(px, py) for px, py in path] for path in paths]
        for name, paths in smoothed_struct.items()
    }
    out_body = [[map_point(px, py) for px, py in path] for path in body_outline_paths]
    out_pose = [[map_point(px, py) for px, py in path] for path in pose_skeleton_paths]
    out_lsd = [[map_point(px, py) for px, py in path] for path in lsd_paths]
    out_tree = [
        (lev, [[map_point(px, py) for px, py in path] for path in pls])
        for lev, pls in tree_levels
    ]
    out_shade = [[map_point(px, py) for px, py in path] for path in shading_paths]

    return out_struct, out_body, out_pose, out_lsd, out_tree, out_shade

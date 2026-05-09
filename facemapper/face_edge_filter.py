"""Suppress photometric edges (LSD / contour tree) that fall inside the face oval — landmarks draw the face."""

from __future__ import annotations

import cv2
import numpy as np


def longest_feature_polyline(
    feature: list[tuple[list[tuple[float, float]], bool]] | None,
) -> list[tuple[float, float]] | None:
    """Pick the longest path from a smoothed landmark feature (e.g. jawline)."""
    if not feature:
        return None
    best_path, _closed = max(feature, key=lambda item: len(item[0]))
    return best_path if len(best_path) >= 3 else None


def suppress_paths_inside_face_oval(
    paths: list[list[tuple[float, float]]],
    jaw_polygon_norm: list[tuple[float, float]] | None,
    w: int,
    h: int,
    *,
    dilate_px: int = 18,
    max_inside_fraction: float = 0.38,
) -> list[list[tuple[float, float]]]:
    """
    Drop paths whose samples mostly lie inside a filled face oval (from landmark jaw).

    Keeps hair / clothing edges outside the mask; eyes/nose/mouth come from landmarks only.
    """
    if jaw_polygon_norm is None or not paths:
        return paths
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[int(x * w), int(y * h)] for x, y in jaw_polygon_norm], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    if dilate_px > 0:
        k = max(3, dilate_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel)

    kept: list[list[tuple[float, float]]] = []
    for path in paths:
        if len(path) < 2:
            continue
        inside = 0
        for x, y in path:
            xi = int(np.clip(round(x * w), 0, w - 1))
            yi = int(np.clip(round(y * h), 0, h - 1))
            if mask[yi, xi] >= 128:
                inside += 1
        if inside / len(path) <= max_inside_fraction:
            kept.append(path)
    return kept


def suppress_tree_inside_face_oval(
    tree: list[tuple[int, list[list[tuple[float, float]]]]],
    jaw_polygon_norm: list[tuple[float, float]] | None,
    w: int,
    h: int,
    **kwargs,
) -> list[tuple[int, list[list[tuple[float, float]]]]]:
    return [
        (level, suppress_paths_inside_face_oval(paths, jaw_polygon_norm, w, h, **kwargs))
        for level, paths in tree
    ]

"""Partition strokes into silhouette vs detail pensizes; classify LSD / contour tree."""

from __future__ import annotations

import numpy as np

from facemapper.path_order import greedy_nearest_polyline_order, greedy_nearest_weighted_strokes

# Visual hierarchy: outer silhouette vs interior facial ink (eyes/nose/lips inner).
PEN_SILHOUETTE = 2
PEN_HAIR = 2
PEN_BROW = 2
PEN_DETAIL = 1

SILHOUETTE_KEYS = frozenset({"path_jawline", "path_lips_outer"})
MID_KEYS = frozenset({"path_left_eyebrow", "path_right_eyebrow"})


def _path_length_norm(path: list[tuple[float, float]]) -> float:
    if len(path) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(path)):
        a, b = path[i - 1], path[i]
        s += float(np.hypot(a[0] - b[0], a[1] - b[1]))
    return s


def partition_structure_weights(name: str) -> int:
    if name in SILHOUETTE_KEYS:
        return PEN_SILHOUETTE
    if name in MID_KEYS:
        return PEN_BROW
    return PEN_DETAIL


def build_sketch_strokes(
    structure: dict[str, list[list[tuple[float, float]]]],
    lsd_paths: list[list[tuple[float, float]]],
    contour_tree: list[tuple[int, list[list[tuple[float, float]]]]],
    *,
    lsd_bold_length: float = 0.12,
) -> tuple[list[tuple[int, list[tuple[float, float]]]], list[tuple[int, list[tuple[float, float]]]]]:
    """
    Split into silhouette strokes (thick) vs fine detail strokes (thin).

    - Structure: jaw & outer lips thick; brows medium; eyes, nose, inner lips thin.
    - LSD: long chains → hair/silhouette (thick); short → texture (thin).
    - Contour tree: outer boundary (depth 0) thick; holes / inner thick darker shapes thin.
    """
    silhouette_lm: list[tuple[int, list[tuple[float, float]]]] = []
    detail_lm: list[tuple[int, list[tuple[float, float]]]] = []

    # Face oval / brows / outer lips & hair edges first; eyes + nose strips last (clean layering).
    order_keys = (
        "path_jawline",
        "path_left_eyebrow",
        "path_right_eyebrow",
        "path_lips_outer",
        "path_lips_inner",
        "path_left_eye",
        "path_right_eye",
        "path_nose_bridge",
        "path_nose_base",
        "path_nose_left_nostril",
        "path_nose_right_nostril",
    )
    for key in order_keys:
        for path in structure.get(key, []):
            if len(path) < 2:
                continue
            w = partition_structure_weights(key)
            if w >= PEN_BROW:
                silhouette_lm.append((w, path))
            else:
                detail_lm.append((w, path))

    silhouette_edges: list[tuple[int, list[tuple[float, float]]]] = []
    detail_edges: list[tuple[int, list[tuple[float, float]]]] = []

    for path in lsd_paths:
        if len(path) < 2:
            continue
        if _path_length_norm(path) >= lsd_bold_length:
            silhouette_edges.append((PEN_HAIR, path))
        else:
            detail_edges.append((PEN_DETAIL, path))

    for level, paths in contour_tree:
        for path in paths:
            if len(path) < 2:
                continue
            if level == 0:
                silhouette_edges.append((PEN_HAIR, path))
            else:
                detail_edges.append((PEN_DETAIL, path))

    silhouette = silhouette_lm + greedy_nearest_weighted_strokes(silhouette_edges)
    detail = detail_lm + greedy_nearest_weighted_strokes(detail_edges)

    return silhouette, detail


def order_shading_paths(paths: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    return greedy_nearest_polyline_order(paths)

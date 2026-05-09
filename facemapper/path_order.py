"""Greedy nearest-neighbor ordering of polylines (TSP heuristic for plotters)."""

from __future__ import annotations

import numpy as np


def greedy_nearest_polyline_order(paths: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """
    Sort polylines so each stroke starts near where the previous ended.

    Chooses orientation per stroke (reverse if its end is closer to current pen).
    Start position defaults to origin (0, 0) — center of turtle canvas after mapping.
    """
    if not paths:
        return []

    remaining = list(range(len(paths)))
    ordered: list[list[tuple[float, float]]] = []
    pos = (0.0, 0.0)

    def d(a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    while remaining:
        best_j = -1
        best_cost = float("inf")
        reverse = False
        for j in remaining:
            p = paths[j]
            c0 = d(pos, p[0])
            c1 = d(pos, p[-1])
            if c0 <= c1 and c0 < best_cost:
                best_cost, best_j, reverse = c0, j, False
            elif c1 < c0 and c1 < best_cost:
                best_cost, best_j, reverse = c1, j, True
        pth = paths[best_j][:]
        if reverse:
            pth.reverse()
        ordered.append(pth)
        pos = pth[-1]
        remaining.remove(best_j)

    return ordered


def greedy_nearest_weighted_strokes(
    strokes: list[tuple[int, list[tuple[float, float]]]],
) -> list[tuple[int, list[tuple[float, float]]]]:
    """Same as above but each item is (pensize, path); pensize preserved."""
    if not strokes:
        return []
    remaining = list(range(len(strokes)))
    ordered: list[tuple[int, list[tuple[float, float]]]] = []
    pos = (0.0, 0.0)

    def d(a: tuple[float, float], b: tuple[float, float]) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    while remaining:
        best_j = -1
        best_cost = float("inf")
        reverse = False
        for j in remaining:
            _w, p = strokes[j]
            c0 = d(pos, p[0])
            c1 = d(pos, p[-1])
            if c0 <= c1 and c0 < best_cost:
                best_cost, best_j, reverse = c0, j, False
            elif c1 < c0 and c1 < best_cost:
                best_cost, best_j, reverse = c1, j, True
        w, pth = strokes[best_j]
        pth = pth[:]
        if reverse:
            pth.reverse()
        ordered.append((w, pth))
        pos = pth[-1]
        remaining.remove(best_j)

    return ordered

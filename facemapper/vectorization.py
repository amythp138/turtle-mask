"""Phase 2: contours → simplified polylines in turtle coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class VectorizeParams:
    """Contour simplification and filtering."""

    approx_epsilon_ratio: float = 0.002
    min_contour_area: float = 30.0


def image_to_turtle_xy(
    x_img: float,
    y_img: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Map image (top-left origin, y down) to turtle (center origin, y up)."""
    x_t = x_img - width / 2.0
    y_t = height / 2.0 - y_img
    return x_t, y_t


def contours_to_paths(
    binary_edges: np.ndarray,
    width: int,
    height: int,
    params: VectorizeParams | None = None,
) -> list[list[tuple[float, float]]]:
    """
    Extract contours from a binary edge image and return ordered turtle-space paths.

    Each path is a list of (x, y) tuples suitable for turtle.goto().
    """
    p = params or VectorizeParams()
    # White strokes on black background: find white regions as contours.
    contours, _ = cv2.findContours(binary_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    paths: list[list[tuple[float, float]]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < p.min_contour_area:
            continue

        peri = cv2.arcLength(cnt, True)
        epsilon = max(p.approx_epsilon_ratio * peri, 0.5)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        pts: list[tuple[float, float]] = []
        for point in approx.reshape(-1, 2):
            x_i, y_i = float(point[0]), float(point[1])
            xt, yt = image_to_turtle_xy(x_i, y_i, width, height)
            pts.append((xt, yt))

        if len(pts) >= 2:
            paths.append(pts)

    return paths

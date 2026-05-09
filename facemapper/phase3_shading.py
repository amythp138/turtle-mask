"""Tonal shading: luminance grid → cross-hatching; nearest-neighbor stroke ordering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ShadingParams:
    grid: int = 28
    # Normalized luminance in [0,1]: above light_thresh → skip (paper white).
    light_thresh: float = 0.70
    # Below medium_thresh → cross-hatch; between medium_thresh and light_thresh → single hatch.
    medium_thresh: float = 0.40
    hatch_margin: float = 0.12


def extract_shading_paths(gray: np.ndarray, w: int, h: int, params: ShadingParams | None = None) -> list[list[tuple[float, float]]]:
    """
    Map darkness zones to turtle space **later** via the same affine map as landmarks:

    1. Sample mean grayscale per grid cell → luminance L ∈ [0,1] (0=black).
    2. Cell corners in pixel space → normalized (x/w, y/h).
    3. After ``translate_hq_bundle``, those become turtle (x,y) with origin center.

    Hatch rules: L ≥ light_thresh → skip; L < medium_thresh → cross-hatch;
    medium_thresh ≤ L < light_thresh → single diagonal.
    """
    p = params or ShadingParams()
    small = cv2.resize(gray, (p.grid, p.grid), interpolation=cv2.INTER_AREA)
    small_f = small.astype(np.float64) / 255.0

    paths: list[list[tuple[float, float]]] = []
    cw = w / p.grid
    ch = h / p.grid
    m = p.hatch_margin

    for gy in range(p.grid):
        for gx in range(p.grid):
            lum = float(small_f[gy, gx])
            if lum >= p.light_thresh:
                continue  # highlights / paper — no hatch
            x0, y0 = gx * cw, gy * ch
            x1, y1 = x0 + cw, y0 + ch
            ix0, iy0 = x0 + m * cw, y0 + m * ch
            ix1, iy1 = x1 - m * cw, y1 - m * ch
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            def npt(px: float, py: float) -> tuple[float, float]:
                return (px / w, py / h)

            if lum < p.medium_thresh:
                paths.append([npt(ix0, iy0), npt(ix1, iy1)])
                paths.append([npt(ix1, iy0), npt(ix0, iy1)])
            else:
                paths.append([npt(ix0, iy0), npt(ix1, iy1)])

    from facemapper.path_order import greedy_nearest_polyline_order

    return greedy_nearest_polyline_order(paths)


def extract_shading_paths_masked(
    gray: np.ndarray,
    mask_uint8: np.ndarray,
    w: int,
    h: int,
    params: ShadingParams | None = None,
) -> list[list[tuple[float, float]]]:
    """Shading cells outside the person are treated as paper white (no hatch)."""
    m = (mask_uint8 > 127).astype(np.uint8)
    paper = np.where(m > 0, gray, 255).astype(np.uint8)
    return extract_shading_paths(paper, w, h, params)

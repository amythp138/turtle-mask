"""Low-pass filtering along landmark polylines to reduce jitter from noise / grain."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def stabilize_path(
    path: list[tuple[float, float]],
    sigma: float,
    *,
    closed: bool,
) -> list[tuple[float, float]]:
    """1D Gaussian smoothing on x and y along the polyline index."""
    if sigma <= 0 or len(path) < 3:
        return path
    arr = np.asarray(path, dtype=np.float64)
    mode: str = "wrap" if closed else "nearest"
    xs = ndimage.gaussian_filter1d(arr[:, 0], sigma, mode=mode)
    ys = ndimage.gaussian_filter1d(arr[:, 1], sigma, mode=mode)
    return [(float(xs[i]), float(ys[i])) for i in range(len(path))]

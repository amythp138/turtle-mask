"""Structural outlines: LSD line segments + RDP, and RETR_TREE contour hierarchy."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class OutlineParams:
    lsd_merge_distance_px: float = 10.0
    rdp_epsilon_ratio: float = 0.003
    contour_min_area_ratio: float = 0.0002
    canny_low: int = 40
    canny_high: int = 120


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _merge_lsd_segments(segments: np.ndarray, merge_dist: float) -> list[list[tuple[float, float]]]:
    """Chain colinear-ish LSD segments into pixel-space polylines."""
    if segments is None or len(segments) == 0:
        return []
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for s in segments.reshape(-1, 4):
        lines.append(((float(s[0]), float(s[1])), (float(s[2]), float(s[3]))))

    used = [False] * len(lines)
    paths: list[list[tuple[float, float]]] = []

    def extend_forward(chain: list[tuple[float, float]]) -> None:
        while True:
            tail = chain[-1]
            found = False
            for j in range(len(lines)):
                if used[j]:
                    continue
                a, b = lines[j]
                if _dist(tail, a) < merge_dist:
                    chain.append(b)
                    used[j] = True
                    found = True
                    break
                if _dist(tail, b) < merge_dist:
                    chain.append(a)
                    used[j] = True
                    found = True
                    break
            if not found:
                break

    def extend_backward(chain: list[tuple[float, float]]) -> None:
        while True:
            head = chain[0]
            found = False
            for j in range(len(lines)):
                if used[j]:
                    continue
                a, b = lines[j]
                if _dist(head, b) < merge_dist:
                    chain.insert(0, a)
                    used[j] = True
                    found = True
                    break
                if _dist(head, a) < merge_dist:
                    chain.insert(0, b)
                    used[j] = True
                    found = True
                    break
            if not found:
                break

    for i in range(len(lines)):
        if used[i]:
            continue
        a, b = lines[i]
        used[i] = True
        chain = [a, b]
        extend_forward(chain)
        extend_backward(chain)
        paths.append(chain)

    return paths


def _rdp_pixels(path: list[tuple[float, float]], epsilon_px: float) -> list[tuple[float, float]]:
    if len(path) < 3:
        return path
    pts = np.array(path, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(pts, epsilon_px, closed=False)
    out = approx.reshape(-1, 2)
    return [(float(r[0]), float(r[1])) for r in out]


def extract_lsd_paths(bgr: np.ndarray, params: OutlineParams | None = None) -> list[list[tuple[float, float]]]:
    """Return paths in normalized [0,1] coordinates."""
    p = params or OutlineParams()
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector()
    segments, _, _, _ = lsd.detect(gray)
    if segments is None:
        return []
    pixel_paths = _merge_lsd_segments(segments, p.lsd_merge_distance_px)
    eps = max(1.0, min(w, h) * p.rdp_epsilon_ratio)
    norm_paths: list[list[tuple[float, float]]] = []
    for chain in pixel_paths:
        if len(chain) < 2:
            continue
        simp = _rdp_pixels(chain, eps)
        if len(simp) < 2:
            continue
        norm_paths.append([(x / w, y / h) for x, y in simp])
    return norm_paths


def extract_lsd_paths_masked(
    bgr: np.ndarray,
    mask_uint8: np.ndarray,
    params: OutlineParams | None = None,
) -> list[list[tuple[float, float]]]:
    """LSD on intensity image with background forced to white outside the person mask."""
    p = params or OutlineParams()
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = (mask_uint8 > 127).astype(np.uint8)
    gray_masked = np.where(m > 0, gray, 255).astype(np.uint8)
    lsd = cv2.createLineSegmentDetector()
    segments, _, _, _ = lsd.detect(gray_masked)
    if segments is None:
        return []
    pixel_paths = _merge_lsd_segments(segments, p.lsd_merge_distance_px)
    eps = max(1.0, min(w, h) * p.rdp_epsilon_ratio)
    norm_paths: list[list[tuple[float, float]]] = []
    for chain in pixel_paths:
        if len(chain) < 2:
            continue
        simp = _rdp_pixels(chain, eps)
        if len(simp) < 2:
            continue
        norm_paths.append([(x / w, y / h) for x, y in simp])
    return norm_paths


def extract_contour_tree_paths(bgr: np.ndarray, params: OutlineParams | None = None) -> list[tuple[int, list[list[tuple[float, float]]]]]:
    """
    RETR_TREE nested contours → depth level and simplified paths in normalized coords.
    Level 0 = outer boundaries; deeper levels are holes / inner shapes (e.g. glasses rims).
    """
    p = params or OutlineParams()
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, p.canny_low, p.canny_high)
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []

    min_area = (w * h) * p.contour_min_area_ratio
    eps = max(1.5, min(w, h) * p.rdp_epsilon_ratio)
    hier = hierarchy[0]

    by_level: dict[int, list[list[tuple[float, float]]]] = {}

    def contour_depth(idx: int) -> int:
        d = 0
        par = hier[idx][3]
        while par >= 0:
            d += 1
            par = hier[par][3]
        return d

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        level = contour_depth(i)
        approx = cv2.approxPolyDP(cnt, eps, closed=True)
        if len(approx) < 2:
            continue
        path = [(float(pt[0][0]) / w, float(pt[0][1]) / h) for pt in approx]
        by_level.setdefault(level, []).append(path)

    return sorted(by_level.items(), key=lambda x: x[0])


def extract_contour_tree_paths_masked(
    bgr: np.ndarray,
    mask_uint8: np.ndarray,
    params: OutlineParams | None = None,
) -> list[tuple[int, list[list[tuple[float, float]]]]]:
    """Canny contours only inside the person mask (background edges suppressed)."""
    p = params or OutlineParams()
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = (mask_uint8 > 127).astype(np.uint8)
    gray_masked = np.where(m > 0, gray, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(gray_masked, (5, 5), 0)
    edges = cv2.Canny(blur, p.canny_low, p.canny_high)
    edges = cv2.bitwise_and(edges, edges, mask=m)
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []

    min_area = (w * h) * p.contour_min_area_ratio
    eps = max(1.5, min(w, h) * p.rdp_epsilon_ratio)
    hier = hierarchy[0]

    def contour_depth(idx: int) -> int:
        d = 0
        par = hier[idx][3]
        while par >= 0:
            d += 1
            par = hier[par][3]
        return d

    by_level: dict[int, list[list[tuple[float, float]]]] = {}
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        level = contour_depth(i)
        approx = cv2.approxPolyDP(cnt, eps, closed=True)
        if len(approx) < 2:
            continue
        path = [(float(pt[0][0]) / w, float(pt[0][1]) / h) for pt in approx]
        by_level.setdefault(level, []).append(path)

    return sorted(by_level.items(), key=lambda x: x[0])

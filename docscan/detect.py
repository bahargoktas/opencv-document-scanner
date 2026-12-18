"""Three page-corner detectors with different failure modes, plus an edge-support ensemble.

contour   : Canny edges -> largest 4-vertex polygon (the classic phone-scanner recipe)
segment   : "bright and unsaturated" pixels -> largest blob -> convex hull -> 4 corners
hough     : long line segments -> two orientation families -> best-scoring line quadruple
ensemble  : run all three and keep the candidate with the best boundary score
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from .geometry import auto_canny, boundary_score, edge_map, is_plausible, order_corners, paperness


def detect_contour(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(auto_canny(gray), np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        peri = cv2.arcLength(cnt, True)
        for eps in (0.015, 0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                quad = order_corners(approx.reshape(4, 2))
                if is_plausible(quad, image.shape):
                    return quad
    return None


def _hull_to_quad(hull: np.ndarray) -> np.ndarray | None:
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))
        if len(approx) < 4:
            break
    return None


def detect_segment(image: np.ndarray) -> np.ndarray | None:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value, sat = hsv[..., 2].astype(np.int16), hsv[..., 1].astype(np.int16)
    score = np.clip(value - sat, 0, 255).astype(np.uint8)  # paper: bright and grey
    score = cv2.GaussianBlur(score, (7, 7), 0)
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (labels == biggest).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    quad = _hull_to_quad(hull)
    if quad is None:
        quad = order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))
    return quad if is_plausible(quad, image.shape) else None


def _intersect(l1, l2) -> np.ndarray | None:
    """Lines in Hesse normal form (rho, theta): x cos(theta) + y sin(theta) = rho."""
    a = np.array([[np.cos(l1[1]), np.sin(l1[1])], [np.cos(l2[1]), np.sin(l2[1])]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([l1[0], l2[0]]))


def _same_line(a, b, d_rho: float = 12.0, d_theta: float = np.radians(4)) -> bool:
    dt = abs(a[1] - b[1])
    if dt < d_theta:
        return abs(a[0] - b[0]) < d_rho
    if np.pi - dt < d_theta:  # theta wraps at pi, where rho flips sign
        return abs(a[0] + b[0]) < d_rho
    return False


def _boundary_length(paper: np.ndarray, rho: float, theta: float, offset: float = 7.0,
                     step: float = 3.0, min_contrast: float = 15.0) -> float:
    """Length (px) of the line along which one side looks like paper and the other does not.

    Text rows and table rules collect many Hough votes too, but they have paper
    on both sides, so this length stays near zero for them.
    """
    h, w = paper.shape
    n = np.array([np.cos(theta), np.sin(theta)])
    d = np.array([-np.sin(theta), np.cos(theta)])
    t = np.arange(-2 * max(h, w), 2 * max(h, w), step)[:, None]
    pts = rho * n + t * d
    a, b = np.rint(pts + offset * n).astype(int), np.rint(pts - offset * n).astype(int)
    ok = ((a[:, 0] >= 0) & (a[:, 0] < w) & (a[:, 1] >= 0) & (a[:, 1] < h)
          & (b[:, 0] >= 0) & (b[:, 0] < w) & (b[:, 1] >= 0) & (b[:, 1] < h))
    if not ok.any():
        return 0.0
    diff = paper[a[ok, 1], a[ok, 0]] - paper[b[ok, 1], b[ok, 0]]
    return step * float(max((diff > min_contrast).sum(), (diff < -min_contrast).sum()))


def detect_hough(image: np.ndarray, top_k: int = 6) -> np.ndarray | None:
    """Standard Hough transform: every edge pixel on a line votes for it, so a page
    edge broken by a pen or a shadow still collects the votes of all its pieces.
    Candidate lines are then ranked by how much of them looks like a paper boundary."""
    edges = edge_map(image)
    paper = paperness(image)
    h, w = edges.shape
    raw = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.1 * min(h, w)))
    if raw is None:
        return None
    raw = np.asarray(raw).reshape(-1, 2)  # sorted by votes; OpenCV 4 adds a middle axis
    lines: list = []
    for rho, theta in raw:  # non-maximum suppression in (rho, theta)
        if not any(_same_line((rho, theta), m) for m in lines):
            lines.append((float(rho), float(theta)))
        if len(lines) >= 80:
            break
    min_len = 0.1 * min(h, w)
    scored = [(ln, _boundary_length(paper, *ln)) for ln in lines]
    lines = [ln for ln, length in sorted(scored, key=lambda x: -x[1]) if length >= min_len]
    if len(lines) < 4:
        return None
    # two orientation families: k-means on the doubled angle so 0 and pi coincide
    feats = np.array([[np.cos(2 * t), np.sin(2 * t)] for _, t in lines], np.float32)
    _, lab, _ = cv2.kmeans(feats, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3),
                           5, cv2.KMEANS_PP_CENTERS)
    groups = [[ln for ln, g in zip(lines, lab.ravel()) if g == k][:top_k] for k in (0, 1)]
    if min(len(g) for g in groups) < 2:
        return None
    best, best_score = None, 0.0
    for a1, a2 in combinations(groups[0], 2):
        for b1, b2 in combinations(groups[1], 2):
            pts = [_intersect(a, b) for a, b in ((a1, b1), (a1, b2), (a2, b2), (a2, b1))]
            if any(p is None for p in pts):
                continue
            quad = order_corners(np.array(pts))
            if not is_plausible(quad, image.shape):
                continue
            score = boundary_score(paper, edges, quad)
            if score > best_score:
                best, best_score = quad, score
    return best


DETECTORS = {"contour": detect_contour, "segment": detect_segment, "hough": detect_hough}


def choose_best(image: np.ndarray, candidates: dict) -> tuple[np.ndarray | None, str | None]:
    """Pick the candidate quad with the best boundary score (no ground truth needed).

    The outline must sit on image edges AND separate paper-like pixels inside
    from different-looking pixels outside.
    """
    edges = edge_map(image)
    paper = paperness(image)
    scored = {name: boundary_score(paper, edges, q) for name, q in candidates.items() if q is not None}
    if not scored:
        return None, None
    choice = max(scored, key=scored.get)
    return candidates[choice], choice


def detect_ensemble(image: np.ndarray, return_choice: bool = False):
    """Run the three detectors and keep the candidate with the best boundary score."""
    quad, choice = choose_best(image, {name: fn(image) for name, fn in DETECTORS.items()})
    return (quad, choice) if return_choice else quad


METHODS = {**DETECTORS, "ensemble": detect_ensemble}
METHOD_LABELS = {"contour": "Contour (Canny)", "segment": "Segmentation", "hough": "Hough lines",
                 "ensemble": "Ensemble"}

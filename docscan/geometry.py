"""Corner ordering, edge maps and the edge-support score shared by all detectors."""

from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return 4 points in clockwise image order starting from the top-left-most one."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # clockwise, because the image y axis points down
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny with thresholds placed around the median intensity."""
    v = float(np.median(gray))
    lo, hi = int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v))
    return cv2.Canny(gray, lo, hi)


def edge_map(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return auto_canny(gray)


def edge_support(edges: np.ndarray, quad: np.ndarray, samples_per_side: int = 60) -> float:
    """Fraction of points along the quad's sides that lie within ~2 px of an image edge.

    This is a ground-truth-free quality score: a correct page outline sits on
    strong edges along its whole length; a wrong one crosses texture or empty space.
    """
    tol = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
    h, w = edges.shape
    t = np.linspace(0.05, 0.95, samples_per_side)[:, None]
    hits = total = 0
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        pts = np.rint(p * (1 - t) + q * t).astype(int)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        hits += int(tol[pts[valid, 1], pts[valid, 0]].sum())
        total += samples_per_side
    return hits / total


def quad_area(quad: np.ndarray) -> float:
    return float(cv2.contourArea(quad.astype(np.float32)))


def is_plausible(quad: np.ndarray, shape: tuple, min_area_frac: float = 0.08) -> bool:
    """Convex, large enough and (almost) inside the frame."""
    h, w = shape[:2]
    q = quad.astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if quad_area(q) < min_area_frac * h * w:
        return False
    return bool(np.all((q[:, 0] > -5) & (q[:, 0] < w + 5) & (q[:, 1] > -5) & (q[:, 1] < h + 5)))


def paperness(image: np.ndarray) -> np.ndarray:
    """Per-pixel 'looks like paper' score: bright and unsaturated -> high."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    score = hsv[..., 2].astype(np.float32) - hsv[..., 1].astype(np.float32)
    return cv2.GaussianBlur(score, (5, 5), 0)


def side_contrast(paper: np.ndarray, quad: np.ndarray, offset: float = 7.0, samples: int = 40) -> np.ndarray:
    """Median paperness just inside minus just outside, for each of the 4 sides."""
    h, w = paper.shape
    center = quad.mean(axis=0)
    t = np.linspace(0.1, 0.9, samples)[:, None]
    out = np.empty(4)
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = q - p
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        if np.dot((p + q) / 2 - center, n) < 0:  # make the normal point away from the page
            n = -n
        pts = p * (1 - t) + q * t
        inner = np.rint(pts - n * offset).astype(int)
        outer = np.rint(pts + n * offset).astype(int)
        inner[:, 0] = np.clip(inner[:, 0], 0, w - 1); inner[:, 1] = np.clip(inner[:, 1], 0, h - 1)
        outer[:, 0] = np.clip(outer[:, 0], 0, w - 1); outer[:, 1] = np.clip(outer[:, 1], 0, h - 1)
        out[i] = np.median(paper[inner[:, 1], inner[:, 0]] - paper[outer[:, 1], outer[:, 0]])
    return out


def boundary_score(paper: np.ndarray, edges: np.ndarray, quad: np.ndarray, full_credit: float = 30.0) -> float:
    """Edge alignment x paper-vs-background contrast; both are needed for a true page outline.

    A line *inside* the page (a table border, a text baseline) has paper on both
    sides, so its contrast is ~0 even though it sits on a strong edge.
    """
    contrast = side_contrast(paper, quad)
    per_side = np.clip(contrast / full_credit, 0, 1)
    return edge_support(edges, quad) * float(per_side.mean()) * float((contrast > 5).mean())

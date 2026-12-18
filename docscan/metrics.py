"""Scoring a detected quad against ground truth."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .rectify import flatten_illumination, rectify
from .synth import PAGE_H, PAGE_W, SCENE_H, SCENE_W

IMAGE_DIAGONAL = float(np.hypot(SCENE_W, SCENE_H))
SUCCESS_FRACTION = 0.015  # a detection succeeds if every corner is within 1.5% of the image diagonal
SUCCESS_PX = SUCCESS_FRACTION * IMAGE_DIAGONAL  # = 18 px for a 960 x 720 photo


def align_to_truth(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Re-index the prediction (any start corner, either winding) to best match the truth."""
    best, best_err = pred, np.inf
    for seq in (pred, pred[::-1]):
        for shift in range(4):
            cand = np.roll(seq, -shift, axis=0)
            err = np.linalg.norm(cand - truth, axis=1).mean()
            if err < best_err:
                best, best_err = cand, err
    return best


def corner_errors(pred: np.ndarray | None, truth: np.ndarray) -> np.ndarray:
    """Per-corner Euclidean error in pixels; inf for a missed detection."""
    if pred is None:
        return np.full(4, np.inf)
    return np.linalg.norm(align_to_truth(pred, truth) - truth, axis=1)


def page_fidelity(image: np.ndarray, corners: np.ndarray, truth: np.ndarray, clean_page: np.ndarray) -> float:
    """SSIM between the rectified, illumination-flattened page and the clean render."""
    aligned = align_to_truth(corners, truth)
    warped = cv2.cvtColor(rectify(image, aligned, size=(PAGE_W, PAGE_H)), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(flatten_illumination(warped), flatten_illumination(clean_page),
                                       data_range=255))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well-behaved near 0 and 1)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_median_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(values, (n_boot, len(values)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))

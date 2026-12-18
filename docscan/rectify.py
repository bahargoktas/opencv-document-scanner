"""Perspective rectification and the final black-and-white "scan"."""

from __future__ import annotations

import cv2
import numpy as np


def rectify(image: np.ndarray, corners: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Warp the quad (TL, TR, BR, BL) to a fronto-parallel rectangle.

    Without an explicit (width, height) the output keeps the longer of each
    pair of opposite sides, which preserves the page's aspect ratio.
    """
    tl, tr, br, bl = corners.astype(np.float32)
    if size is None:
        width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    else:
        width, height = size
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    hom = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(image, hom, (width, height), flags=cv2.INTER_CUBIC)


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper background to remove shadows and gradients."""
    k = max(15, (min(gray.shape) // 20) | 1)
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), k)
    return cv2.divide(gray, background, scale=255)


def to_scan(rectified: np.ndarray) -> np.ndarray:
    """Illumination-normalised, adaptively thresholded black-on-white page."""
    gray = rectified if rectified.ndim == 2 else cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    flat = cv2.GaussianBlur(flatten_illumination(gray), (3, 3), 0)  # suppress sensor-noise speckles
    return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 15)

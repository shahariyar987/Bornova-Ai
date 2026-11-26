"""Page cleanup before line segmentation.

All functions take and return numpy arrays (OpenCV images).
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR or gray image -> uint8 grayscale."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.uint8)


def binarize(gray: np.ndarray, block: int = 41, c: int = 15) -> np.ndarray:
    """Ink = 255, paper = 0. Adaptive threshold copes with uneven lighting in phone photos."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)
    # remove salt noise: tiny specks that are not strokes
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def estimate_skew(ink: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    """Angle (degrees) that makes text lines most horizontal.

    Tries small rotations and keeps the one whose row profile is 'sharpest'
    (highest variance): horizontal lines give tall peaks and clean gaps.
    """
    small = cv2.resize(ink, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-9, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        rot = cv2.warpAffine(small, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best, best_score = float(a), score
    return best


def rotate(img: np.ndarray, angle: float, border: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def clean_ink(ink: np.ndarray, line_frac: float = 3.0) -> np.ndarray:
    """Remove ink that is not handwriting.

    1. Blobs touching the page edge: scanner borders, shadows, the next page.
    2. Long straight rules: printed notebook lines, folds, table borders.
       A rule must be at least 1/line_frac of the page wide (or tall), much
       longer than the matra (top bar) of even a long Bangla word, so matras stay.
    """
    H, W = ink.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h = (stats[:, i] for i in range(4))
    touches = (x == 0) | (y == 0) | (x + w >= W) | (y + h >= H)
    touches[0] = False
    out = np.where(touches[labels], 0, ink).astype(np.uint8)
    horiz = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(W / line_frac)), 1)))
    vert = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, int(H / line_frac)))))
    return cv2.subtract(out, cv2.bitwise_or(horiz, vert))

"""Training-time augmentation for line images (ink = 1, paper = 0, float32).

Deliberately small and dependency-free so it works everywhere. Owner: Joya.
Extend it (elastic distortion, ink thickness via erosion/dilation, background
noise) and compare with/without it as experiment E3.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def train_augment(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    # small rotation + shear, keeping the same canvas size
    angle = random.uniform(-3, 3)
    shear = random.uniform(-0.3, 0.3)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[0, 1] += shear
    m[0, 2] -= shear * h / 2
    img = cv2.warpAffine(img, m, (w, h), borderValue=0.0)

    # ink thickness
    r = random.random()
    kernel = np.ones((2, 2), np.uint8)
    if r < 0.2:
        img = cv2.dilate(img, kernel)
    elif r < 0.4:
        img = cv2.erode(img, kernel)

    # blur
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    # contrast / brightness of the ink
    img = img * random.uniform(0.7, 1.0) + random.uniform(0.0, 0.1)
    return np.clip(img, 0.0, 1.0).astype(np.float32)

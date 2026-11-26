"""Synthetic corruptions for robustness tests, and rotation helpers with exact box transforms."""
from __future__ import annotations

import cv2
import numpy as np

from .page import to_gray

CONDITIONS = ["clean", "rot5", "rot10", "noise", "blur", "jpeg", "shadow", "contrast", "warp"]


def bgcol(im):
    """Median paper colour (tuple for colour images, int for grey)."""
    if im.ndim == 3:
        return tuple(int(v) for v in np.median(im.reshape(-1, im.shape[2]), axis=0))
    return int(np.median(im))


def rot(im, deg):
    """Rotate on an enlarged canvas filled with paper colour; returns image and 2x3 matrix."""
    H, W = im.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * s + W * c), int(H * c + W * s)
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    return cv2.warpAffine(im, M, (nW, nH), borderValue=bgcol(im)), M


def rot_boxes(boxes, M, W, H):
    """Axis-aligned boxes after an affine transform (bounding box of the 4 corners)."""
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], float) @ np.asarray(M).T
        out.append((max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min())),
                    min(W - 1, int(pts[:, 0].max())), min(H - 1, int(pts[:, 1].max()))))
    return out


def compose(M2, M1):
    """Matrix of 'apply M1, then M2'."""
    return (np.vstack([M2, [0, 0, 1]]) @ np.vstack([M1, [0, 0, 1]]))[:2]


def deskew(im, max_deg=12, step=0.5):
    """Angle (degrees) that, passed to rot(), makes text lines horizontal."""
    g = cv2.resize(to_gray(im), None, fx=0.25, fy=0.25)
    ink = (255 - g).astype(np.uint8)
    angles = np.arange(-max_deg, max_deg + 1e-6, step)
    return float(max(angles, key=lambda d: np.var(rot(ink, d)[0].sum(1))))


def warp(im, rng):
    """Smooth elastic distortion (wavy lines, folded paper)."""
    H, W = im.shape[:2]
    a, s = 0.04 * min(H, W), 0.08 * min(H, W)

    def field():
        d = cv2.GaussianBlur(rng.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), s)
        return d * (a / (np.abs(d).max() + 1e-6))

    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(im, gx + field(), gy + field(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def corrupt(name, im, gold, rng, fix_skew=False):
    """Apply one corruption. Rotations transform the ORIGINAL boxes once (no double inflation)."""
    if name == "clean":
        return im, gold
    if name.startswith("rot"):
        deg = float(name[3:]) * (1 if rng.random() < 0.5 else -1)
        out, M = rot(im, deg)
        if fix_skew:
            out, M2 = rot(out, deskew(out))
            M = compose(M2, M)
        return out, rot_boxes(gold, M, out.shape[1], out.shape[0])
    if name == "jpeg":
        _, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 15])
        return cv2.imdecode(b, 1), gold
    if name == "warp":
        return warp(im, rng), gold
    f = im.astype(np.float32)
    W = im.shape[1]
    if name == "noise":
        f += rng.normal(0, 25, f.shape)
    elif name == "blur":
        f = cv2.GaussianBlur(f, (0, 0), 1.5)
    elif name == "shadow":
        g = np.linspace(1.0, 0.45, W, dtype=np.float32)[None, :, None]
        f *= g if rng.random() < 0.5 else g[:, ::-1]
    elif name == "contrast":
        f = 160 + 0.4 * (f - 160)
    else:
        raise ValueError(name)
    return np.clip(f, 0, 255).astype(np.uint8), gold

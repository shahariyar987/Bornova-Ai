"""Page orientation (0 / 90 / 180 / 270 degrees) for phone photos.

Class names follow the training folders: r000, r090, r180, r270 = the page was turned
clockwise by that many degrees. undo() turns it back upright.
"""
from __future__ import annotations

import cv2
import numpy as np

CLASSES = ('r000', 'r090', 'r180', 'r270')
_ROT = {0: None, 1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}
_UNDO = {0: None, 1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}


def rotate(img, k: int):
    """Turn an upright image clockwise by k x 90 degrees."""
    return img if _ROT[k % 4] is None else cv2.rotate(img, _ROT[k % 4])


def undo(img, k: int):
    """Inverse of rotate(img, k)."""
    return img if _UNDO[k % 4] is None else cv2.rotate(img, _UNDO[k % 4])


def to_square(img, size: int = 512):
    """Resize the longer side to `size` and pad to a square with the border colour, so
    nothing is cropped (the classifier's own centre crop then sees the whole page)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    col = tuple(float(v) for v in np.atleast_1d(np.median(edge, axis=0)))
    t = (size - img.shape[0]) // 2
    l = (size - img.shape[1]) // 2
    return cv2.copyMakeBorder(img, t, size - img.shape[0] - t, l, size - img.shape[1] - l,
                              cv2.BORDER_CONSTANT, value=col)


class OrientationClassifier:
    """Wrapper around the YOLOv8s-cls orientation model.

    weights: path to best.pt (loaded with ultralytics); or pass a ready `model` (tests).
    """

    def __init__(self, weights: str | None = None, imgsz: int = 512, device=None, model=None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)
        self.model, self.imgsz, self.device = model, imgsz, device
        names = model.names
        self._to_k = {int(i): CLASSES.index(n) for i, n in names.items()}

    def predict(self, img):
        """Returns (k, confidence): the page is turned clockwise by k x 90 degrees."""
        kw = {'imgsz': self.imgsz, 'verbose': False}
        if self.device is not None:
            kw['device'] = self.device
        r = self.model.predict(to_square(img, self.imgsz), **kw)[0]
        return self._to_k[int(r.probs.top1)], float(r.probs.top1conf)

    def upright(self, img):
        """Returns (upright image, k, confidence)."""
        k, c = self.predict(img)
        return undo(img, k), k, c

    def consistency(self, img) -> int:
        """Self-check: turn the image by 0..3 x 90 degrees; count how often the prediction
        moves by the same amount (4 = fully consistent)."""
        k0, _ = self.predict(img)
        return sum(self.predict(rotate(img, i))[0] == (k0 + i) % 4 for i in range(4))

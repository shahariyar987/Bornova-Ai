"""Page layout for handwritten Bangla: group word boxes into lines, estimate a local
angle for every word (straight, skewed or curved lines), order them, cut straightened
word crops, and compose a clean page on a white background.

All boxes are axis-aligned [x1, y1, x2, y2] in page pixels. Angles are in degrees;
positive means the text runs downward to the right (clockwise tilt in image coords).
"""
from __future__ import annotations

import math
import numpy as np
import cv2

# ---------------------------------------------------------------- grouping

def _centres(B):
    return (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2


def _link_cost(B, i, j, h):
    """Cost of putting word j directly to the right of word i (inf if implausible)."""
    xi2, yi = B[i, 2], (B[i, 1] + B[i, 3]) / 2
    xj1, yj = B[j, 0], (B[j, 1] + B[j, 3]) / 2
    dx, dy = xj1 - xi2, yj - yi
    if dx < -0.6 * h or B[j, 2] <= B[i, 2]:          # j must lie to the right of i
        return math.inf
    if dx > 4.0 * h:                                 # too far: different column / line
        return math.inf
    ov = min(B[i, 3], B[j, 3]) - max(B[i, 1], B[j, 1])
    if ov < 0.15 * min(B[i, 3] - B[i, 1], B[j, 3] - B[j, 1]) and abs(dy) > 0.6 * h:
        return math.inf                              # no vertical overlap and far apart
    return math.hypot(max(dx, 0.0), 3.0 * dy)        # vertical offset costs 3x


def _deskew_boxes(B, deg):
    """Express word boxes in a frame rotated by -deg (page skew removed), shrinking the
    axis-aligned boxes back towards the true word size."""
    t = math.radians(deg); c, s = math.cos(t), math.sin(t)
    cx, cy = _centres(B)
    x, y = cx * c + cy * s, -cx * s + cy * c
    out = []
    for (x1, y1, x2, y2), xc, yc in zip(B, x, y):
        w, h = _true_size(x2 - x1, y2 - y1, deg)
        out.append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return np.array(out)


def page_skew(B, lines):
    """Median direction (deg) of lines with 3+ words."""
    sl = []
    for L in lines:
        if len(L) >= 3:
            cx, cy = _centres(B[L])
            if np.ptp(cx) > 0:
                sl.append(np.polyfit(cx, cy, 1)[0])
    return math.degrees(math.atan(float(np.median(sl)))) if sl else 0.0


def group_lines(boxes, max_iter: int = 2, skew_pass: bool = True):
    """Chain words into lines by mutual nearest right/left neighbours.

    Pass 1 groups in page coordinates; if the page is clearly skewed, the boxes are
    re-expressed in a de-skewed frame (coordinates only, the image is not touched) and
    grouped again. Returns a list of lines; each line is a list of word indices.
    """
    B = np.asarray(boxes, dtype=float).reshape(-1, 4)
    lines = _group(B, max_iter)
    if skew_pass and len(B) > 2:
        deg = page_skew(B, lines)
        if abs(deg) >= 2.0:
            # The second pass exists to re-join lines that a skewed page broke apart, so it is
            # kept only when it gives fewer lines. Otherwise one steep line (the only line with
            # 3+ words, e.g. "কি অবস্থা ?" in rub_hr_5) would tilt the frame for every other
            # line and split straight ones.
            lines2 = _group(_deskew_boxes(B, deg), max_iter)
            if len(lines2) < len(lines):
                lines = lines2
    return lines


def _group(B, max_iter):
    n = len(B)
    if n == 0:
        return []
    h = float(np.median(B[:, 3] - B[:, 1]))
    C = np.full((n, n), math.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i, j] = _link_cost(B, i, j, h)
    right = np.where(np.isfinite(C.min(1)), C.argmin(1), -1)
    left = np.where(np.isfinite(C.min(0)), C.argmin(0), -1)
    nxt = {i: int(right[i]) for i in range(n) if right[i] >= 0 and left[right[i]] == i}
    has_prev = set(nxt.values())
    lines = []
    for s in range(n):
        if s in has_prev:
            continue
        line, k = [s], s
        while k in nxt and len(line) <= n:
            k = nxt[k]; line.append(k)
        lines.append(line)
    seen = {k for L in lines for k in L}               # cycles (should not happen)
    lines += [[k] for k in range(n) if k not in seen]

    # second pass: join line fragments whose ends meet along the fitted direction
    for _ in range(max_iter):
        merged = False
        fits = [fit_line(B[L]) for L in lines]
        order = sorted(range(len(lines)), key=lambda a: B[lines[a][0], 0])
        for a in order:
            if not lines[a]:
                continue
            ea = lines[a][-1]
            best, bc = None, math.inf
            for b in range(len(lines)):
                if b == a or not lines[b]:
                    continue
                sb = lines[b][0]
                dx = B[sb, 0] - B[ea, 2]
                if dx < -0.6 * h or dx > 4.0 * h:
                    continue
                y_pred = fits[a](B[sb, 0])[0]          # where line a expects the next word
                dy = (B[sb, 1] + B[sb, 3]) / 2 - y_pred
                if abs(dy) > 0.5 * h:
                    continue
                c = math.hypot(max(dx, 0.0), 3.0 * dy)
                if c < bc:
                    best, bc = b, c
            if best is not None:
                lines[a] = lines[a] + lines[best]; lines[best] = []; merged = True
        lines = [L for L in lines if L]
        if not merged:
            break
    return lines


# ---------------------------------------------------------------- line geometry

class _Fit:
    """y = poly(x); returns (y, slope) at x."""
    def __init__(self, coef):
        self.coef = np.asarray(coef, float)
        self.d = np.polyder(self.coef) if len(self.coef) > 1 else np.array([0.0])

    def __call__(self, x):
        return float(np.polyval(self.coef, x)), float(np.polyval(self.d, x))

    @property
    def degree(self):
        return len(self.coef) - 1


def fit_line(B, curve_min: int = 4, gain: float = 0.5):
    """Robust straight or quadratic fit through word centres of one line."""
    B = np.asarray(B, float).reshape(-1, 4)
    cx, cy = _centres(B)
    if len(B) == 1:
        return _Fit([cy[0]])
    keep = np.ones(len(B), bool)
    lin = np.polyfit(cx, cy, 1)
    if len(B) >= 4:                                   # drop one-off outliers once
        r = np.abs(cy - np.polyval(lin, cx))
        mad = np.median(r) + 1e-6
        keep = r <= max(3 * mad, 0.35 * np.median(B[:, 3] - B[:, 1]))
        if keep.sum() >= 2:
            lin = np.polyfit(cx[keep], cy[keep], 1)
    best = lin
    if keep.sum() >= curve_min:
        quad = np.polyfit(cx[keep], cy[keep], 2)
        r1 = np.mean((cy[keep] - np.polyval(lin, cx[keep])) ** 2)
        r2 = np.mean((cy[keep] - np.polyval(quad, cx[keep])) ** 2)
        xs = np.linspace(cx[keep].min(), cx[keep].max(), 20)
        bend = np.abs(np.polyval(quad, xs) - np.polyval(lin, xs)).max()
        hmed = float(np.median(B[:, 3] - B[:, 1]))
        if r2 < gain * r1 and bend > 0.25 * hmed:     # clearly better AND visibly bent
            best = quad
    return _Fit(best)


def layout(boxes):
    """Group, fit and order. Returns a list of lines (top to bottom); each line is a dict
    with 'idx' (word indices, reading order), 'angles' (deg per word), 'fit', 'degree'."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    if len(B) == 0:
        return []
    lines = group_lines(B)
    out = []
    for L in lines:
        f = fit_line(B[L])
        cx, _ = _centres(B[L])
        L = [L[k] for k in np.argsort(cx)]
        ang = [math.degrees(math.atan(f((B[k, 0] + B[k, 2]) / 2)[1])) for k in L]
        out.append({'idx': L, 'angles': ang, 'fit': f, 'degree': f.degree})
    # single-word lines borrow the angle of the nearest multi-word line
    multi = [o for o in out if len(o['idx']) > 1]
    for o in out:
        if len(o['idx']) == 1 and multi:
            k = o['idx'][0]; cy = (B[k, 1] + B[k, 3]) / 2; cx = (B[k, 0] + B[k, 2]) / 2
            near = min(multi, key=lambda m: abs(m['fit'](cx)[0] - cy))
            o['angles'] = [math.degrees(math.atan(near['fit'](cx)[1]))]
    # reading order of lines: move every line's middle to the page's centre column along
    # the page's typical slope (median of multi-word lines), then sort by height there
    xc = float(np.median((B[:, 0] + B[:, 2]) / 2))
    slopes = [math.tan(math.radians(float(np.median(o['angles'])))) for o in multi]
    s_med = float(np.median(slopes)) if slopes else 0.0
    def y_at_centre(o):
        cxs = (B[o['idx'], 0] + B[o['idx'], 2]) / 2
        xm = float(np.median(cxs)); ym = o['fit'](xm)[0]
        return ym + s_med * (xc - xm)
    out.sort(key=y_at_centre)
    return out


# ---------------------------------------------------------------- straightened crops

def _true_size(w, h, deg):
    t = math.radians(abs(deg)); c, s = math.cos(t), math.sin(t)
    d = c * c - s * s
    if d < 0.3:
        return w, h
    W, H = (w * c - h * s) / d, (h * c - w * s) / d
    return (W, H) if W > 4 and H > 4 else (w, h)


def straight_crop(page, box, deg, pad: int = 3):
    """Rotate the word by -deg around its centre and cut it out upright.

    The crop size comes from the ink, not only from geometry: handwriting is not a perfect
    tilted rectangle, so the size implied by the box (`_true_size`) can cut off a dot, a '!'
    or a descender. Ink inside the detector box that touches the word (after a small
    dilation) is always kept; ink from neighbouring lines that only reaches into the box's
    corners stays outside.
    """
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    R = int(math.ceil(max(w, h) * 0.75)) + pad + 2
    H, W = page.shape[:2]
    X1, Y1, X2, Y2 = int(max(cx - R, 0)), int(max(cy - R, 0)), int(min(cx + R, W)), int(min(cy + R, H))
    sub = page[Y1:Y2, X1:X2]
    if abs(deg) < 0.5:
        a, b = int(max(x1 - pad, 0)), int(max(y1 - pad, 0))
        return page[b:int(min(y2 + pad, H)), a:int(min(x2 + pad, W))].copy()
    border = tuple(map(float, np.median(sub.reshape(-1, sub.shape[2] if sub.ndim == 3 else 1), 0)))
    M = cv2.getRotationMatrix2D((cx - X1, cy - Y1), deg, 1.0)
    size = (sub.shape[1], sub.shape[0])
    rot = cv2.warpAffine(sub, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    inbox = np.zeros(sub.shape[:2], np.uint8)
    inbox[int(max(y1 - Y1, 0)):int(y2 - Y1) + 1, int(max(x1 - X1, 0)):int(x2 - X1) + 1] = 255
    inbox = cv2.warpAffine(inbox, M, size, flags=cv2.INTER_NEAREST) > 0

    tw, th = _true_size(w, h, deg)                       # geometric core of the word
    ccx, ccy = cx - X1, cy - Y1
    core = [ccx - tw / 2, ccy - th / 2, ccx + tw / 2, ccy + th / 2]
    ext = list(core)
    g = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY) if rot.ndim == 3 else rot
    vals = g[inbox]
    if vals.size > 20 and np.ptp(vals) > 30:
        thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = ((g <= thr) & inbox).astype(np.uint8)
        k = max(3, int(round(min(tw, th) * 0.25)) | 1)
        blobs = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab = cv2.connectedComponents(blobs)
        ci = [int(max(core[1], 0)), int(core[3]) + 1, int(max(core[0], 0)), int(core[2]) + 1]
        touch = set(np.unique(lab[ci[0]:ci[1], ci[2]:ci[3]])) - {0}
        if touch:
            ys, xs = np.where(np.isin(lab, list(touch)) & (ink > 0))
            if len(xs):
                ext = [min(ext[0], xs.min()), min(ext[1], ys.min()), max(ext[2], xs.max() + 1), max(ext[3], ys.max() + 1)]
    a, b = int(math.floor(ext[0])) - pad, int(math.floor(ext[1])) - pad
    a2, b2 = int(math.ceil(ext[2])) + pad, int(math.ceil(ext[3])) + pad
    a, b = max(a, 0), max(b, 0)
    a2, b2 = min(max(a2, a + 1), rot.shape[1]), min(max(b2, b + 1), rot.shape[0])
    return rot[b:b2, a:a2].copy()


def word_crops(page, boxes, lines=None, pad: int = 3):
    """Straightened crops in reading order: list of dicts {line, word, box, angle, image}."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    lines = layout(B) if lines is None else lines
    out = []
    for li, o in enumerate(lines):
        for wi, (k, a) in enumerate(zip(o['idx'], o['angles'])):
            out.append({'line': li, 'word': wi, 'box': B[k].tolist(), 'angle': a,
                        'image': straight_crop(page, B[k], a, pad)})
    return out


# ---------------------------------------------------------------- clean page

def whiten(crop):
    """Soft background flattening: paper -> white, ink kept (no hard threshold)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()
    k = max(15, (max(g.shape) // 2) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 3).astype(np.float32) + 1
    out = np.clip(g.astype(np.float32) / bg * 255, 0, 255)
    return out.astype(np.uint8)


def headline_row(gray):
    """Row of the matra (Bangla headline): darkest row in the upper 60%."""
    ink = (255 - gray.astype(np.float32)).sum(1)
    top = max(1, int(len(ink) * 0.6))
    return int(np.argmax(ink[:top]))


def compose_page(crops, gap: float = 0.45, margin: int = 30, line_gap: float = 0.8):
    """Place straightened, whitened crops on white lines, matras aligned."""
    if not crops:
        return np.full((100, 100), 255, np.uint8)
    rows = {}
    for c in crops:
        rows.setdefault(c['line'], []).append(c)
    hmed = float(np.median([c['image'].shape[0] for c in crops]))
    sp = int(gap * hmed)
    placed, y, width = [], margin, 0
    for li in sorted(rows):
        ws = [whiten(c['image']) for c in sorted(rows[li], key=lambda c: c['word'])]
        heads = [headline_row(w) for w in ws]
        above = max(heads); below = max(w.shape[0] - hd for w, hd in zip(ws, heads))
        x = margin
        for w, hd in zip(ws, heads):
            placed.append((w, x, y + above - hd)); x += w.shape[1] + sp
        width = max(width, x); y += above + below + int(line_gap * hmed)
    canvas = np.full((y + margin, width + margin), 255, np.uint8)
    for w, x, yy in placed:
        region = canvas[yy:yy + w.shape[0], x:x + w.shape[1]]
        np.minimum(region, w[:region.shape[0], :region.shape[1]], out=region)
    return canvas

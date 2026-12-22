"""Lines that follow the writing: words chained along their own direction (segmentation v2).

layout.group_lines() links a word to its nearest neighbour to the right, so a line that bends
down a page margin joins the straight lines beside it. Here every word first gets its own
direction from its ink (oriented.py); a word B can follow word A only if B lies ahead of A along
A's direction, close to that direction, not too far, and tilted about the same way. Links are made
when A and B choose each other (mutual best), so a chain can bend gradually but does not jump to
a line going another way.

Short roundish words ("কি", "সে") say little about direction by themselves; they take the
direction of the nearest clearly elongated word, and after chaining the direction of their line.
"""
from __future__ import annotations

import math

import numpy as np

from .oriented import ink_direction, tilted_rect, word_ink_points


def word_geometry(page, boxes, quads=None, elong_min: float = 1.8):
    """Per word: centre (x, y), direction angle (deg, None when the ink is too short to say),
    length along and height across that direction."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    quads = [None] * len(B) if quads is None else quads
    geo = []
    for b, q in zip(B, quads):
        pts = word_ink_points(page, b, quad=q)
        if pts is None:
            geo.append({'c': ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), 'a': 0.0 if q is None else None,
                        'known': False, 'w': b[2] - b[0], 'h': b[3] - b[1]})
            continue
        a, el = ink_direction(pts)
        known = el >= elong_min or q is not None
        centre, size, _ = tilted_rect(pts, a if known else 0.0, pad=0)
        geo.append({'c': centre, 'a': a if known else None, 'known': known, 'w': size[0], 'h': size[1]})
    # short words: direction of the nearest elongated word within a few word heights, else level
    known = [i for i, g in enumerate(geo) if g['known']]
    hmed = float(np.median([g['h'] for g in geo])) if geo else 1.0
    for g in geo:
        if g['a'] is None or not g['known']:
            if known:
                d = [math.dist(g['c'], geo[k]['c']) for k in known]
                k = known[int(np.argmin(d))]
                g['a'] = geo[k]['a'] if min(d) < 6 * hmed else 0.0
            else:
                g['a'] = 0.0
    return geo


def _angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def _link_cost(gi, gj, hmed, max_gap=3.0, max_perp=0.6, max_turn=30.0):
    # a short word's own direction is a guess: when it links to a clearly directed word, use that
    # word's direction and do not count the turn
    # two directed words: measure along their mean direction, so one word's angle error (a slanted
    # ascender, a long tail) counts only half
    if gi['known'] and gj['known'] and _angle_diff(gi['a'], gj['a']) <= max_turn:
        d = gj['a'] - gi['a']
        d = d - 180 if d > 90 else d + 180 if d < -90 else d
        a = gi['a'] + d / 2
    else:
        a = gi['a'] if gi['known'] or not gj['known'] else gj['a']
    t = math.radians(a)
    u = (math.cos(t), math.sin(t)); v = (-math.sin(t), math.cos(t))
    dx, dy = gj['c'][0] - gi['c'][0], gj['c'][1] - gi['c'][1]
    along, perp = dx * u[0] + dy * u[1], abs(dx * v[0] + dy * v[1])
    if along <= 0:
        return math.inf
    h = max(min(gi['h'], gj['h']), 0.5 * hmed)
    gap = along - gi['w'] / 2 - gj['w'] / 2
    turn = _angle_diff(gi['a'], gj['a']) if (gi['known'] and gj['known']) else 0.0
    if gap > max_gap * h or gap < -0.6 * h or perp > max_perp * max(gi['h'], gj['h']) or turn > max_turn:
        return math.inf
    return max(gap, 0.0) + 3.0 * perp + (turn / max_turn) * h


def direction_lines(page, boxes, quads=None, **kw):
    """Lines in reading order, as layout() returns them: [{'idx': [...], 'angles': [...]}].
    Angles are each word's own direction; a short word takes the mean direction of its line."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    n = len(B)
    if n == 0:
        return []
    geo = word_geometry(page, B, quads)
    hmed = float(np.median([g['h'] for g in geo]))
    C = np.full((n, n), math.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i, j] = _link_cost(geo[i], geo[j], hmed, **kw)
    right = np.where(np.isfinite(C.min(1)), C.argmin(1), -1)
    left = np.where(np.isfinite(C.min(0)), C.argmin(0), -1)
    nxt = {i: int(right[i]) for i in range(n) if right[i] >= 0 and left[right[i]] == i}
    has_prev = set(nxt.values())
    chains, seen = [], set()
    for s in range(n):
        if s in has_prev:
            continue
        line, k = [s], s
        while k in nxt and nxt[k] not in seen and len(line) <= n:
            k = nxt[k]; line.append(k)
        seen.update(line); chains.append(line)
    for s in range(n):                                  # cycles (should not happen)
        if s not in seen:
            chains.append([s]); seen.add(s)
    out = []
    for L in chains:
        known = [geo[k]['a'] for k in L if geo[k]['known']]
        mean_a = float(np.median(known)) if known else float(np.median([geo[k]['a'] for k in L]))
        angles = [float(geo[k]['a']) if geo[k]['known'] else mean_a for k in L]
        start = geo[L[0]]['c']
        out.append({'idx': [int(k) for k in L], 'angles': angles, 'path': [geo[k]['c'] for k in L],
                    'start': start})
    # reading order: by the height of the line's start; a line starting within half a word height
    # of another is ordered left to right
    out.sort(key=lambda o: (round(o['start'][1] / max(hmed * 0.5, 1)), o['start'][0]))
    return out

"""Mushin's handle finder: the suite's colour finder plus a finder for plain metal handles.

The suite's ordinary finder (``uzumaki_skills.mushin_eval.finder``) looks for coloured bars and,
with ``grey``, for mid-grey ones. Plain metal handles are shaded tubes: neutral in colour but
anywhere from dark grey to white, with two posts below the grip bar. That finder misses most of
them (40% of handles found in rows of metal handles, on training scenes), and when it finds one
its mark sits between the grip and the posts, so the robot's aim can snap to the drawer below.

Here a metal handle is a blob of neutral pixels (red, green and blue within a few levels of each
other, not dark); its grip bar is the blob's widest rows, and the mark goes on that bar. It uses
the picture alone, like the suite's finder; thresholds were set on training scenes only.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

#: Neutral: the channels differ by at most this many levels (of 255), or this share of the
#: brightness when that is more.
CHROMA_LEVELS = 12
CHROMA_SHARE = 0.06
MIN_VALUE = 90
#: The grip bar: rows at least this share of the blob's widest row.
GRIP_SHARE = 0.7
MIN_BAR_PX = 14
MIN_BAR_THICKNESS_PX = 2  # one-pixel lines are table and cabinet edges
MAX_BAR_THICKNESS_PX = 12
MIN_ELONGATION = 2.2
MIN_PIXELS = 12
#: With cameras mounted on the robot (``MUSHIN_MOUNTED``), the robot's own grey links are in
#: the picture: a neutral blob bigger than any handle is the robot, not a handle.
MAX_BLOB_PIXELS = 450
MAX_BLOB_ROWS = 28
#: A metal bar this close (fraction of the width) to a coloured one is that handle's posts.
SAME_HANDLE = 0.04


def _metal_bars(image: Any) -> list[Any]:
    from uzumaki_skills.mushin_eval.finder import Bar, _blobs

    rgb = image.astype(np.int16)
    top, low = rgb.max(axis=2), rgb.min(axis=2)
    mask = (top - low <= np.maximum(CHROMA_LEVELS, CHROMA_SHARE * top)) & (top >= MIN_VALUE)
    height, width = mask.shape
    mounted = bool(os.environ.get("MUSHIN_MOUNTED"))
    bars = []
    for rows, cols in _blobs(mask):
        if rows.size < MIN_PIXELS:
            continue
        if mounted and (rows.size > MAX_BLOB_PIXELS or rows.max() - rows.min() > MAX_BLOB_ROWS):
            continue
        edge = rows.min() <= 1 or cols.min() <= 1 or rows.max() >= height - 2
        if edge or cols.max() >= width - 2:
            continue  # cut by the picture's edge
        # Count pixels per row, not the row's extent: the posts below make every row of a
        # U-shaped handle as wide as its grip.
        counts = {int(r): int((rows == r).sum()) for r in np.unique(rows)}
        widest = max(counts.values())
        if widest < MIN_BAR_PX:
            continue
        grip = [r for r, n in counts.items() if n >= GRIP_SHARE * widest]
        thick = max(grip) - min(grip) + 1
        thin = MIN_BAR_THICKNESS_PX <= thick <= MAX_BAR_THICKNESS_PX
        if not thin or widest < MIN_ELONGATION * thick:
            continue
        keep = np.isin(rows, grip)
        bars.append(Bar(colour="grey", u=round(float(cols[keep].mean() + 0.5) / width, 4),
                        v=round(float(rows[keep].mean() + 0.5) / height, 4),
                        length_px=float(widest), height_px=float(thick),
                        pixels=int(keep.sum())))
    return bars


def find_handles(image: Any) -> list[Any]:
    """Every handle the picture shows, coloured or plain metal, as the suite finder's ``Bar``."""
    from uzumaki_skills.mushin_eval.finder import find_bars

    coloured = find_bars(image, grey=False)
    out = list(coloured)
    for bar in _metal_bars(image):
        if any(abs(bar.u - c.u) < SAME_HANDLE and abs(bar.v - c.v) < 2 * SAME_HANDLE
               for c in coloured):
            continue
        out.append(bar)
    return out

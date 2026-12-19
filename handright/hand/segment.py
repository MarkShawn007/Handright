# coding: utf-8
"""Free-form segmentation of handwriting someone already has.

A photo or scan of horizontal Chinese handwriting (notes, letters, homework;
blank or ruled paper) is cleaned and cut into lines and character boxes.
The boxes are drawn on a numbered contact sheet that a multimodal agent
reads and transcribes; :func:`apply_labels` then files the labelled glyphs
into a :class:`~handright.hand.HandProfile`::

    session = segment_image("notes.jpg", work_dir="seg")
    # look at seg/contact.png (and seg/overlay.png), then
    apply_labels(profile, "seg", {"lines": {"L1": "今天天气很好，", ...}})

Every box id is ``L<line>-<n>`` (both 1-based, reading order). Box
coordinates refer to the *work image* ``work.jpg``: the photo after EXIF
rotation, downscaling to at most :data:`MAX_WORK` px, turning sideways or
upside-down writing upright (``session["rotation"]``) and deskewing.
"""
import copy
import hashlib
import json
import os
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import PIL.ImageOps

from handright.hand.profile import BASELINE, EM, HandProfile, \
    estimate_quality

__all__ = ("segment_image", "apply_labels", "edit_session", "load_session",
           "learn_habits", "forget_habits", "combine_habits",
           "MAX_WORK", "MAX_SHEET")

FORMAT = "handright-segment"
VERSION = 1
MAX_WORK = 3000  # longest side of the processed image, px
MAX_SHEET = 2000  # longest side of any image written for an agent to view
INK_EM = 0.8  # typical ideograph ink height as a fraction of the em
MAX_SKEW = 7.0  # degrees searched by the deskew
#: Ink height of a line's characters (work px) below which its samples
#: are flagged ``low_res`` (and filed with lower quality), and the height
#: worth aiming for; compare ingest.MIN_CELL_PX for sample sheets.
MIN_CHAR_PX = 40
GOOD_CHAR_PX = 60
LOW_RES_PENALTY = 0.25

_SAUVOLA_K = 0.2
_SAUVOLA_R = 128.0
_CELL = 96  # contact sheet glyph cell, px
_LABEL_H = 30  # contact sheet label strip under each cell, px
_HEADER_H = 30  # contact sheet line header, px
_HINT_H = 26  # contact sheet hint at the top of a wide page, px
_HINT = ("Check every box against its character: a radical missing or one "
         "too many means a wrong cut (move, merge or split before labelling)")
_PAD = 8
_ID_RE = re.compile(r"^L(\d+)$")
_BOX_RE = re.compile(r"^L(\d+)-(\w+)$")
#: Placeholders for a box the agent cannot read, in line labels (the
#: full-width ？ is real punctuation).
UNKNOWN = "?\u25a1\u25af\ufffd"


# -- image loading and cleaning -----------------------------------------------
def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 else n + 1


def _load_rgb(image) -> Tuple[np.ndarray, str, Optional[str]]:
    path = None
    if isinstance(image, (str, os.PathLike)):
        from handright.hand.ingest import HEIF_HINT, heif_opener
        path = os.path.abspath(os.fspath(image))
        if not heif_opener(path):
            raise ValueError("can not read {}: {}".format(path, HEIF_HINT))
        with PIL.Image.open(path) as im:
            rgb = _pil_rgb(PIL.ImageOps.exif_transpose(im))
        return rgb, os.path.basename(path), path
    if isinstance(image, PIL.Image.Image):
        name = os.path.basename(getattr(image, "filename", "") or "image")
        return _pil_rgb(PIL.ImageOps.exif_transpose(image)), name, None
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("image must be a path, a Pillow image or an "
                         "H x W (x 3|4) array")
    return _pil_rgb(PIL.Image.fromarray(arr.astype(np.uint8))), "image", None


def _pil_rgb(im: PIL.Image.Image) -> np.ndarray:
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P"
                                          and "transparency" in im.info):
        page = PIL.Image.new("RGBA", im.size, "white")
        page.alpha_composite(im.convert("RGBA"))
        im = page
    return np.array(im.convert("RGB"), dtype=np.uint8)


def _flat_field(gray: np.ndarray, gain: bool = False):
    """Divide out uneven lighting: paper becomes ~255 everywhere. With
    ``gain`` also return how much each pixel was brightened (>= 1): noise
    in the shade grows by that much."""
    h, w = gray.shape
    f = min(1.0, 640.0 / max(h, w))
    small = gray if f >= 1.0 else cv2.resize(
        gray, (max(1, int(round(w * f))), max(1, int(round(h * f)))),
        interpolation=cv2.INTER_AREA)
    k = _odd(max(5, max(small.shape) // 40))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # closing removes the strokes but keeps the edge of a shadow where it
    # is (a plain max filter or a blur would push the lit paper into the
    # shade and leave a dark band there that reads as ink)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.medianBlur(bg, 5)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip(gray.astype(np.float32) * 255.0 / bg, 0.0, 255.0)
    if not gain:
        return norm
    lit = float(np.percentile(bg, 90))
    return norm, np.clip(lit / bg, 1.0, 4.0).astype(np.float32)


def _background(rgb: np.ndarray) -> np.ndarray:
    """Mask of what is not paper: large dark areas reaching the image
    border (a desk around the page), grown over the page edge.

    A shadow on the page (a hand, the phone) is dark too, but keeps the
    paper's colour and the writing in it is flat-fielded back, so only
    areas of another colour (wood, a coloured desk) or near black count.
    """
    h, w = rgb.shape[:2]
    f = min(1.0, 500.0 / max(h, w))
    small = rgb if f >= 1.0 else cv2.resize(
        rgb, (max(1, int(w * f)), max(1, int(h * f))),
        interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.5)
    gray = small @ np.array([0.299, 0.587, 0.114], np.float32)
    level = float(np.percentile(gray, 90))
    chroma = small / np.maximum(small.sum(axis=2, keepdims=True), 1.0)
    paper = chroma[gray >= np.percentile(gray, 75)]
    hue = np.abs(chroma - np.median(paper, axis=0)).sum(axis=2)
    dark = ((gray < 0.45 * level) & ((hue > 0.18) | (gray < 0.15 * level))
            ).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)))  # strokes are ~2 px at this scale
    k = _odd(max(3, max(gray.shape) / 50.0))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    sh, sw = gray.shape
    near = 0.05 * max(sh, sw)  # deskewing pads the corners with white
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        border = (x <= near or y <= near or x + cw >= sw - near
                  or y + ch >= sh - near)
        keep[i] = border and area >= 0.002 * sh * sw
    mask = keep[lab].astype(np.uint8)
    if not mask.any():
        return np.zeros((h, w), bool)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                      (k, k)))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def _paper_floor(norm: np.ndarray, where: Optional[np.ndarray] = None
                 ) -> float:
    """Minimum darkness counted as ink, from the paper noise level (of
    the pixels ``where`` is true, if that is a fair sample)."""
    if where is not None and where.mean() > 0.2:
        norm = norm[where]
    med = float(np.median(norm))
    mad = float(np.median(np.abs(norm - med)))
    return float(np.clip(5.0 * 1.4826 * mad, 16.0, 60.0))


def _binarize(norm: np.ndarray, floor) -> np.ndarray:
    """Sauvola thresholding united with a global Otsu cut (keeps thick
    stroke interiors that Sauvola alone hollows out)."""
    h, w = norm.shape
    win = _odd(np.clip(min(h, w) // 20, 15, 151))
    mean = cv2.boxFilter(norm, cv2.CV_32F, (win, win),
                         borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(norm * norm, cv2.CV_32F, (win, win),
                       borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    sauvola = mean * (1.0 + _SAUVOLA_K * (std / _SAUVOLA_R - 1.0))
    otsu, _ = cv2.threshold(norm.astype(np.uint8), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cut = np.minimum(float(otsu), 255.0 - floor)
    return ((norm < sauvola) | (norm < cut)) & (norm < 255.0 - floor)


def _estimate_skew(ink: np.ndarray, max_angle: float = MAX_SKEW) -> float:
    """Angle (degrees, OpenCV convention) that makes text lines level,
    found by maximising the sharpness of the horizontal projection."""
    img = ink.astype(np.uint8) * 255
    h, w = img.shape
    f = min(1.0, 1000.0 / max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))),
                         interpolation=cv2.INTER_AREA)
    if not img.any():
        return 0.0
    pad = int(0.15 * max(img.shape))
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                             value=0)
    size = (img.shape[1], img.shape[0])
    center = (size[0] / 2.0, size[1] / 2.0)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR)
        prof = rot.sum(axis=1, dtype=np.float64)
        return float(np.dot(prof, prof))

    angles = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    scores = [score(a) for a in angles]
    best = float(angles[int(np.argmax(scores))])
    fine = np.arange(best - 0.5, best + 0.5 + 1e-9, 0.1)
    fscores = [score(a) for a in fine]
    best = float(fine[int(np.argmax(fscores))])
    base = score(0.0)
    if abs(best) < 0.15 or max(fscores) < base * 1.005:
        return 0.0
    return round(best, 2)


def _rotation(shape, angle: float) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw = int(np.ceil(h * s + w * c))
    nh = int(np.ceil(h * c + w * s))
    m[0, 2] += nw / 2.0 - w / 2.0
    m[1, 2] += nh / 2.0 - h / 2.0
    return m, (nw, nh)


def _bridge(src: np.ndarray, reach: int, vertical: bool) -> np.ndarray:
    """Pixels with ``src`` ink within ``reach`` px on both sides."""
    n = reach + 1
    if vertical:
        before = np.zeros((n, 1), np.uint8)
        before[:] = 1
        a = cv2.dilate(src, before, anchor=(0, n - 1))  # looks upwards
        b = cv2.dilate(src, before, anchor=(0, 0))  # looks downwards
    else:
        before = np.ones((1, n), np.uint8)
        a = cv2.dilate(src, before, anchor=(n - 1, 0))
        b = cv2.dilate(src, before, anchor=(0, 0))
    return (a > 0) & (b > 0)


def _rules(loose: np.ndarray, vertical: bool
           ) -> Tuple[np.ndarray, int, int]:
    """Mask of long thin ruled/grid lines, their count and thickness."""
    h, w = loose.shape
    img = loose.astype(np.uint8) * 255
    if vertical:
        img = img.T
        h, w = w, h
    length = max(25, w // 15)
    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_RECT, (length, 1)))
    if not opened.any():
        mask = np.zeros(img.shape, bool)
        return (mask.T if vertical else mask), 0, 0
    joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(
                                  cv2.MORPH_RECT, (max(3, w // 30), 3)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        thick = area / float(max(cw, 1))
        if cw >= 0.3 * w and thick <= max(5.0, 0.012 * h) \
                and ch <= max(12, 0.05 * h):
            keep[i] = True
    mask = keep[lab] & (opened > 0)
    count = int(keep.sum())
    length_sum = float(stats[keep, 2].sum()) if count else 1.0
    thick = int(round(mask.sum() / max(length_sum, 1.0))) if count else 0
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
    return (mask.T if vertical else mask), count, thick


def _remove_rules(ink: np.ndarray, loose: np.ndarray, norm: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Erase ruled and grid lines but keep strokes that cross them (ink
    on both sides) or lie on them (clearly darker than the line)."""
    hmask, nh, th = _rules(loose, vertical=False)
    vmask, nv, tv = _rules(loose, vertical=True)
    clean = ink.copy()
    removed = np.zeros(ink.shape, bool)
    dark = 255.0 - norm
    for mask, vertical, thick in ((hmask, True, th), (vmask, False, tv)):
        if not mask.any():
            continue
        thick = max(2, min(thick + 2, 14))
        hit = mask & clean
        rest = (clean & ~mask).astype(np.uint8)
        keep = _bridge(rest, thick + 2, vertical) & hit
        if rest.any() and hit.any():
            line_dark = float(np.median(dark[hit]))
            ink_dark = float(np.percentile(dark[rest > 0], 90))
            if ink_dark - line_dark > 40.0:
                keep |= hit & (dark >= 0.5 * (line_dark + ink_dark))
        drop = hit & ~keep
        clean &= ~drop
        removed |= drop
    return clean, removed, {"horizontal": nh, "vertical": nv}


def _soft_alpha(norm: np.ndarray, clean: np.ndarray, removed: np.ndarray,
                floor) -> np.ndarray:
    """Anti-aliased ink coverage (uint8, 255 = ink) without ruled lines."""
    dark = 255.0 - norm
    hi = float(np.percentile(dark[clean], 90)) if clean.any() else 200.0
    lo = np.asarray(floor, np.float32) * 0.5
    alpha = np.clip((dark - lo) / np.maximum(hi - lo, 1.0), 0.0, 1.0)
    alpha = (alpha * 255.0).astype(np.uint8)
    if removed.any():
        near = cv2.dilate(removed.astype(np.uint8), np.ones((3, 3), np.uint8))
        alpha[(near > 0) & ~clean] = 0
    return alpha


# -- orientation --------------------------------------------------------------
def _profile_bands(values: np.ndarray, sigma: float) -> List[Tuple[int, int]]:
    p = _smooth(values.astype(np.float64), max(1.0, sigma))
    pos = p[p > 0]
    if pos.size == 0:
        return []
    on = p > 0.04 * float(np.percentile(pos, 95))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8),
                                                   [0]))))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _runs_horizontally(clean: np.ndarray) -> Optional[bool]:
    """Whether the writing runs left-right (True), top-bottom (False) or
    cannot tell (None). Text lines are bands of the projection across
    them; the projection along them is one long band."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        clean.astype(np.uint8), connectivity=8)
    if n < 4:
        return None
    size = np.sqrt(stats[1:, 2] * stats[1:, 3]).astype(np.float64)
    s0 = _weighted_median(size, stats[1:, 4].astype(np.float64))
    rows = _profile_bands(clean.sum(axis=1), s0 / 4.0)
    cols = _profile_bands(clean.sum(axis=0), s0 / 4.0)
    if not rows or not cols:
        return None
    if len(rows) == 1 and len(cols) == 1:  # one line: its shape tells
        aspect = (cols[0][1] - cols[0][0]) / float(rows[0][1] - rows[0][0])
        if aspect >= 2.5:
            return True
        return False if aspect <= 0.4 else None
    if len(rows) >= 2 and len(cols) >= 2:
        return None
    many, one, many_rows = (rows, cols, True) if len(rows) >= 2 \
        else (cols, rows, False)
    width = float(np.median([b - a for a, b in many]))
    are_lines = (one[0][1] - one[0][0]) >= 2.0 * width
    return are_lines == many_rows


def _ring(mask: np.ndarray) -> bool:
    """Whether a small mark encloses paper (a handwritten 。)."""
    pad = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(pad, None, (0, 0), 1)
    return int((pad == 0).sum()) >= 2


def _marks_low(clean: np.ndarray) -> Tuple[int, int, int, int]:
    """Single small marks standing alone in a text line, counted
    ``(high, low, high rings, low rings)``: in upright writing ，。、 sit
    low; upside down they sit high. Two strokes side by side are “ or ”
    (high when upright) and do not count; nor do a character's dots."""
    bands = _profile_bands(clean.sum(axis=1), 1.0)
    if not bands:
        return 0, 0, 0, 0
    tall = float(np.median([b - a for a, b in bands]))
    bands = [(a, b) for a, b in bands if b - a >= 0.5 * tall]
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        clean.astype(np.uint8), connectivity=8)
    counts = [0, 0, 0, 0]
    for a, b in bands:
        h = b - a
        colsum = clean[a:b].sum(axis=0)
        found: Dict[bool, List[Tuple[float, int]]] = {True: [], False: []}
        for i in range(1, n):
            x, y, w, hh, area = (int(v) for v in st[i])
            cy = y + hh / 2.0
            if not a <= cy < b or max(w, hh) > 0.3 * h or area < 4:
                continue
            own = (lab[a:b, x:x + w] == i).sum(axis=0)
            if float((colsum[x:x + w] - own).sum()) > 0.1 * area:
                continue  # part of a character (主's dot)
            pos = (cy - a) / float(h)
            if pos > 0.62 or pos < 0.38:
                found[pos > 0.62].append((x + w / 2.0, i))
        for is_low, marks in found.items():
            marks.sort()
            xs = [m[0] for m in marks]
            for k, (x, i) in enumerate(marks):
                if (k and x - xs[k - 1] <= 0.4 * h) or (
                        k + 1 < len(xs) and xs[k + 1] - x <= 0.4 * h):
                    continue  # a pair: quotes
                bx, by, bw, bh = (int(v) for v in st[i][:4])
                ring = _ring(lab[by:by + bh, bx:bx + bw] == i)
                counts[1 if is_low else 0] += 1
                counts[3 if is_low else 2] += int(ring)
    return counts[0], counts[1], counts[2], counts[3]


def _orientation(rgb: np.ndarray) -> Tuple[int, dict]:
    """Clockwise turn (0, 90, 180 or 270) that makes horizontal writing
    upright, from a downscaled, binarised, rule-free copy."""
    f = min(1.0, 1000.0 / max(rgb.shape[:2]))
    small = rgb if f >= 1.0 else cv2.resize(
        rgb, (max(1, int(rgb.shape[1] * f)), max(1, int(rgb.shape[0] * f))),
        interpolation=cv2.INTER_AREA)
    norm = _flat_field(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    floor = _paper_floor(norm)
    clean, _, _ = _remove_rules(_binarize(norm, floor),
                                norm < 255.0 - floor, norm)
    info: Dict[str, Any] = {"runs": None, "marks": None, "sure": False}
    across = _runs_horizontally(clean)
    info["runs"] = {True: "horizontal", False: "vertical",
                    None: "unclear"}[across]
    if across is False:  # sideways: which way up?
        votes = []
        for turn in (90, 270):
            high, low, high_o, low_o = _marks_low(
                np.rot90(clean, -turn // 90))
            votes.append(int(low - high + 2 * (low_o - high_o)))
        info["marks"] = votes
        info["sure"] = abs(votes[0] - votes[1]) >= 4
        return (270 if votes[1] > votes[0] else 90), info
    # Most photos are upright: turn only when periods (rings, never
    # quotes) clearly sit high; otherwise just say it looks suspicious.
    high, low, high_o, low_o = _marks_low(clean)
    info["marks"] = {"high": high, "low": low, "high_rings": high_o,
                     "low_rings": low_o}
    if high_o >= 2 and low_o == 0 and high >= max(4, 2.5 * low):
        info["sure"] = True
        return 180, info
    info["upside_down"] = high >= max(3, 2 * low)
    info["sure"] = low >= high + 2
    return 0, info


# -- lines --------------------------------------------------------------------
def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if values.size < 3:
        return values.astype(np.float64)
    r = max(1, min(int(3 * sigma), values.size // 2))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return np.convolve(values, k / k.sum(), mode="same")


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2.0)])


class _Frag(object):
    """A run of ink smeared into one horizontal band: a word, a line or
    a lone mark, with the components it holds."""

    __slots__ = ("comps", "x0", "y0", "x1", "y1", "mass", "pts")

    def __init__(self, comps: List[int], bbox, mass: float,
                 pts: List[Tuple[float, float, float]]) -> None:
        self.comps = comps
        self.x0, self.y0, self.x1, self.y1 = (int(v) for v in bbox)
        self.mass = float(mass)
        self.pts = pts  # (x, y, weight) samples of the band's midline

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


class _Chain(object):
    """Fragments forming one text line, with its midline y = a + b x."""

    __slots__ = ("frags", "a", "b")

    def __init__(self, frags: List[_Frag]) -> None:
        self.frags = list(frags)
        self.fit()

    def fit(self) -> None:
        pts = [p for f in self.frags for p in f.pts]
        xs = np.array([p[0] for p in pts], np.float64)
        ys = np.array([p[1] for p in pts], np.float64)
        ws = np.array([p[2] for p in pts], np.float64)
        if xs.size < 2 or np.ptp(xs) < 1:
            self.a, self.b = float(np.average(ys, weights=ws)), 0.0
            return
        b, a = np.polyfit(xs, ys, 1, w=np.sqrt(ws))
        res = np.abs(ys - (a + b * xs))
        keep = res <= max(2.5 * float(np.median(res)), 1.0)
        if keep.sum() >= 2 and np.ptp(xs[keep]) >= 1:
            b, a = np.polyfit(xs[keep], ys[keep], 1, w=np.sqrt(ws[keep]))
        self.b = float(np.clip(b, -0.06, 0.06))
        self.a = float(np.average(ys - self.b * xs, weights=ws))

    def mid(self, x: float) -> float:
        return self.a + self.b * x

    @property
    def x0(self) -> int:
        return min(f.x0 for f in self.frags)

    @property
    def x1(self) -> int:
        return max(f.x1 for f in self.frags)

    @property
    def mass(self) -> float:
        return sum(f.mass for f in self.frags)

    @property
    def comps(self) -> List[int]:
        return [c for f in self.frags for c in f.comps]

    def y_center(self) -> float:
        return self.mid((self.x0 + self.x1) / 2.0)


def _midline_points(ink: np.ndarray, x0: int, y0: int, step: float
                    ) -> List[Tuple[float, float, float]]:
    """Midline samples of a band of ink: the ink's median row in slices
    about ``step`` px wide."""
    cols = ink.sum(axis=0)
    pts = []
    k = max(1, int(round(ink.shape[1] / max(step, 1.0))))
    edges = np.linspace(0, ink.shape[1], k + 1).astype(int)
    rows = np.arange(ink.shape[0], dtype=np.float64)
    for a, b in zip(edges[:-1], edges[1:]):
        weight = float(cols[a:b].sum())
        if weight <= 0:
            continue
        prof = ink[:, a:b].sum(axis=1).astype(np.float64)
        cum = np.cumsum(prof)
        my = float(rows[np.searchsorted(cum, cum[-1] / 2.0)])
        xs = np.flatnonzero(cols[a:b]) + a
        pts.append((x0 + float(xs.mean()), y0 + my, weight))
    return pts


def _valleys(prof: np.ndarray, k: int, min_gap: float) -> List[int]:
    """Up to ``k`` cut rows at clear minima of a smoothed projection:
    each well below the peaks on both sides and ``min_gap`` from the
    ends and from each other."""
    n = prof.size
    found = []
    for y in range(1, n - 1):
        if not (prof[y] <= prof[y - 1] and prof[y] <= prof[y + 1]):
            continue
        if y < min_gap or n - y < min_gap:
            continue
        left, right = float(prof[:y].max()), float(prof[y + 1:].max())
        if prof[y] < 0.5 * min(left, right):
            found.append((float(prof[y]) / max(min(left, right), 1e-9), y))
    cuts: List[int] = []
    for _, y in sorted(found):
        if len(cuts) >= k:
            break
        if all(abs(y - c) >= min_gap for c in cuts):
            cuts.append(y)
    return sorted(cuts)


def _streak(ink: np.ndarray, size: float) -> bool:
    """A long unbroken hairline, far thinner than any pen stroke: the edge
    of a brightness step (a page or desk edge, the fill around a rotated
    photo), not writing."""
    along = ink.any(axis=0 if ink.shape[1] >= ink.shape[0] else 1)
    if along.size < 1.5 * size or along.mean() < 0.6:
        return False
    return float(ink.sum()) < max(0.035 * size, 1.3) * float(along.sum())


def _fragments(mask: np.ndarray, lab: np.ndarray, stats: np.ndarray,
               alive: np.ndarray, size: float) -> List[_Frag]:
    """Smear the ink horizontally (run-length smoothing) so the
    characters of a line fuse into bands, and cut bands holding two
    lines (strokes touching across close lines) at their projection
    valley."""
    ink = mask.astype(np.uint8)
    reach = max(3, int(round(1.0 * size)))
    smear = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(
        cv2.MORPH_RECT, (reach, 1)))
    fill = max(1, int(round(0.12 * size)))
    smear = cv2.morphologyEx(smear, cv2.MORPH_CLOSE, np.ones((fill, 1),
                                                              np.uint8))
    smear |= ink
    nf, flab, fst, _ = cv2.connectedComponentsWithStats(smear, 8)
    # every component lies inside one smeared band
    owner = np.zeros(lab.max() + 1 if lab.size else 1, np.int32)
    on = ink.astype(bool)
    owner[lab[on]] = flab[on]
    members: List[List[int]] = [[] for _ in range(nf)]
    for c in np.flatnonzero(alive):
        members[int(owner[c])].append(int(c))
    raw = []
    for f in range(1, nf):
        if not members[f]:
            continue
        x, y, w, h, _ = (int(v) for v in fst[f])
        raw.append((f, x, y, w, h))
    wide = [h for _, _, _, w, h in raw if w >= 2.5 * size]
    tall = float(np.median(wide)) if wide else 1.25 * size
    frags: List[_Frag] = []
    for f, x, y, w, h in raw:
        region = ink[y:y + h, x:x + w] & (flab[y:y + h, x:x + w] == f)
        pieces = [(0, h)]
        if h > 1.7 * tall and w >= 1.5 * size:
            prof = _smooth(region.sum(axis=1).astype(np.float64),
                           max(1.0, size / 6.0))
            cuts = _valleys(prof, int(round(h / tall)) - 1, 0.55 * tall)
            pieces = list(zip([0] + cuts, cuts + [h]))
        comps = members[f]
        if len(pieces) > 1:
            mids = [(a + b) / 2.0 for a, b in pieces]
            parts: List[List[int]] = [[] for _ in pieces]
            for c in comps:
                cy = stats[c, 1] + stats[c, 3] / 2.0 - y
                k = next((i for i, (a, b) in enumerate(pieces)
                          if a <= cy < b), None)
                if k is None:
                    k = int(np.argmin([abs(cy - m) for m in mids]))
                parts[k].append(c)
        else:
            parts = [comps]
        for (a, b), part in zip(pieces, parts):
            if not part:
                continue
            sub = np.isin(lab[y + a:y + b, x:x + w], part)
            ys = np.flatnonzero(sub.any(axis=1))
            xs = np.flatnonzero(sub.any(axis=0))
            if ys.size == 0:
                continue
            sub = sub[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            if _streak(sub, size):
                continue
            bx, by = x + int(xs[0]), y + a + int(ys[0])
            frags.append(_Frag(part, (bx, by, bx + sub.shape[1],
                                      by + sub.shape[0]),
                               float(sub.sum()),
                               _midline_points(sub, bx, by, size)))
    return frags


def _find_lines(mask: np.ndarray, lab: np.ndarray, stats: np.ndarray,
                alive: np.ndarray, expected: Optional[int]
                ) -> List[List[int]]:
    """Components of each text line, top to bottom.

    Lines are found as chains of smeared ink bands (see
    :func:`_fragments`) following each line's own tilt, so close lines,
    lines drifting up or down and uneven light (already flat-fielded) do
    not run into each other the way a page-wide projection does. Small
    marks join the line whose band they sit in; specks far from every
    line are dropped."""
    idx = np.flatnonzero(alive)
    if idx.size == 0:
        return []
    size = _weighted_median(stats[idx, 3].astype(np.float64),
                            stats[idx, 4].astype(np.float64))
    size = max(size, 4.0)
    frags = _fragments(mask, lab, stats, alive, size)
    if not frags:
        return []
    big = [f for f in frags if max(f.w, f.h) >= 0.5 * size
           and f.mass >= 0.04 * size * size]
    small = [f for f in frags if not any(f is g for g in big)]
    tall = [f.h for f in big if f.w >= 2.5 * size]
    band = float(np.median(tall)) if tall else 1.2 * size
    chains: List[_Chain] = []
    for f in sorted(big, key=lambda f: (f.x0, f.y0)):
        fy = float(np.average([p[1] for p in f.pts],
                              weights=[p[2] for p in f.pts]))
        fx = (f.x0 + f.x1) / 2.0
        best = None
        for ch in chains:
            dx = f.x0 - ch.x1
            if dx > 6.0 * size or dx < -0.6 * size:
                continue
            dy = abs(ch.mid(fx) - fy)
            if dy <= 0.4 * band and (best is None or dy < best[0]):
                best = (dy, ch)
        if best is None:
            chains.append(_Chain([f]))
        else:
            best[1].frags.append(f)
            best[1].fit()
    # pieces of one line left apart by a wide gap or a tall neighbour
    merged = True
    while merged:
        merged = False
        chains.sort(key=lambda c: c.x0)
        for i, a in enumerate(chains):
            for b in chains[i + 1:]:
                over = min(a.x1, b.x1) - max(a.x0, b.x0)
                if over > 0.6 * size:
                    continue
                x = (a.x1 + b.x0) / 2.0 if a.x1 <= b.x0 else \
                    (b.x1 + a.x0) / 2.0
                if abs(a.mid(x) - b.mid(x)) <= 0.35 * band:
                    a.frags.extend(b.frags)
                    a.fit()
                    chains.remove(b)
                    merged = True
                    break
            if merged:
                break
    # a stroke written above or below the rest of its character (the
    # top of 后) makes a tiny chain of its own: treat it as a mark
    if len(chains) > 1:
        typical = float(np.median([c.mass for c in chains]))
        for c in list(chains):
            if len(c.frags) <= 2 and c.mass < 0.25 * typical:
                chains.remove(c)
                small.extend(c.frags)
    # marks (，。、 dots, quotes) join the band they sit in; specks far
    # from every line are dropped
    for f in sorted(small, key=lambda f: -f.mass):
        fx, fy = (f.x0 + f.x1) / 2.0, (f.y0 + f.y1) / 2.0
        near = [(abs(ch.mid(fx) - fy), ch) for ch in chains
                if ch.x0 - 2.0 * size <= fx <= ch.x1 + 2.0 * size]
        if near:
            dy, ch = min(near, key=lambda t: t[0])
            if dy <= 0.75 * band:
                ch.frags.append(f)
                continue
        if f.mass >= 0.25 * size * size:  # a short line, a signature
            chains.append(_Chain([f]))
    chains = [c for c in chains if c.comps]
    chains.sort(key=lambda c: c.y_center())
    if expected and chains:
        while len(chains) > expected and len(chains) > 1:
            i = min(range(len(chains) - 1), key=lambda j: (
                abs(chains[j + 1].y_center() - chains[j].y_center()),
                chains[j].mass + chains[j + 1].mass))
            chains[i] = _Chain(chains[i].frags + chains[i + 1].frags)
            del chains[i + 1]
        while len(chains) < expected:
            parts = _split_chain(max(chains, key=lambda c: max(
                f.y1 for f in c.frags) - min(f.y0 for f in c.frags)),
                lab, stats)
            if parts is None:
                break
            k = next(i for i, c in enumerate(chains) if c is parts[0])
            chains[k:k + 1] = parts[1:]
        chains.sort(key=lambda c: c.y_center())
    return [sorted(set(c.comps)) for c in chains]


def _split_chain(chain: _Chain, lab: np.ndarray, stats: np.ndarray
                 ) -> Optional[Tuple[_Chain, _Chain, _Chain]]:
    """Cut a line in two at the deepest valley of its projection (used
    only to reach a requested number of lines)."""
    comps = chain.comps
    if len(comps) < 2:
        return None
    cy = np.array([stats[c, 1] + stats[c, 3] / 2.0 for c in comps])
    mid = np.array([chain.mid(stats[c, 0] + stats[c, 2] / 2.0)
                    for c in comps])
    rel = cy - mid
    order = np.argsort(rel)
    gaps = np.diff(rel[order])
    if gaps.size == 0:
        return None
    k = int(np.argmax(gaps)) + 1
    top = [comps[i] for i in order[:k]]
    bottom = [comps[i] for i in order[k:]]

    def make(cs: List[int]) -> _Chain:
        pts = [(stats[c, 0] + stats[c, 2] / 2.0,
                stats[c, 1] + stats[c, 3] / 2.0, float(stats[c, 4]))
               for c in cs]
        x0 = min(stats[c, 0] for c in cs)
        y0 = min(stats[c, 1] for c in cs)
        x1 = max(stats[c, 0] + stats[c, 2] for c in cs)
        y1 = max(stats[c, 1] + stats[c, 3] for c in cs)
        return _Chain([_Frag(cs, (x0, y0, x1, y1),
                             float(sum(stats[c, 4] for c in cs)), pts)])

    return chain, make(top), make(bottom)


# -- characters ---------------------------------------------------------------
class _Box(object):
    """A character candidate: some components, optionally clipped to x
    columns [xa, xb)."""

    __slots__ = ("comps", "clip", "x0", "y0", "x1", "y1", "area", "fixed")

    def __init__(self, comps, bbox, area, clip=None) -> None:
        self.comps = list(comps)
        self.clip = clip
        self.x0, self.y0, self.x1, self.y1 = (int(v) for v in bbox)
        self.area = int(area)
        self.fixed = False  # a whole letter or digit: never merged

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    def union(self, other: "_Box") -> "_Box":
        clip = None
        if self.clip or other.clip:
            clip = (min(self.x0, other.x0), max(self.x1, other.x1))
        return _Box(self.comps + other.comps,
                    (min(self.x0, other.x0), min(self.y0, other.y0),
                     max(self.x1, other.x1), max(self.y1, other.y1)),
                    self.area + other.area, clip)


def _comp_box(i: int, stats: np.ndarray) -> _Box:
    x, y, w, h, a = (int(v) for v in stats[i])
    return _Box([i], (x, y, x + w, y + h), a)


def _box_mask(box: _Box, lab: np.ndarray) -> np.ndarray:
    region = lab[box.y0:box.y1, box.x0:box.x1]
    mask = np.isin(region, box.comps)
    if box.clip is not None:
        xs = np.arange(box.x0, box.x1)
        mask &= ((xs >= box.clip[0]) & (xs < box.clip[1]))[None, :]
    return mask


def _shrink(box: _Box, lab: np.ndarray) -> Optional[_Box]:
    """Recompute a clipped box's tight bbox from its pixels."""
    mask = _box_mask(box, lab)
    if not mask.any():
        return None
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    return _Box(box.comps, (box.x0 + xs[0], box.y0 + ys[0],
                            box.x0 + xs[-1] + 1, box.y0 + ys[-1] + 1),
                int(mask.sum()), box.clip)


class _Zone(object):
    """Midline and baseline of a line as y = a + b*x."""

    __slots__ = ("mid", "base")

    def __init__(self, boxes: Sequence[_Box], char_h: float) -> None:
        big = [b for b in boxes if b.h >= 0.5 * char_h] or list(boxes)
        xs = [b.cx for b in big]
        tol = 0.12 * char_h
        self.mid = _robust_line(xs, [b.cy for b in big], tol)
        self.base = _robust_line(xs, [b.y1 for b in big], tol)

    def mid_at(self, x: float) -> float:
        return self.mid[0] + self.mid[1] * x

    def base_at(self, x: float) -> float:
        return self.base[0] + self.base[1] * x


def _protected(b: _Box, char_h: float, zone: _Zone) -> bool:
    """Small marks sitting on the baseline (，。、．) stay on their own;
    a dot of 小 or 心 ends higher."""
    base = zone.base_at(b.cx)
    return (max(b.w, b.h) <= 0.4 * char_h
            and b.y0 >= base - 0.4 * char_h
            and b.y1 >= base - 0.12 * char_h)


def _has_hole(b: _Box, lab: np.ndarray) -> bool:
    """Whether a mark encloses paper (a handwritten 。)."""
    mask = np.zeros((b.h + 2, b.w + 2), np.uint8)
    mask[1:-1, 1:-1] = _box_mask(b, lab)
    cv2.floodFill(mask, None, (0, 0), 1)
    return int((mask == 0).sum()) >= 2


def _overlap_merge(boxes: List[_Box], lab: np.ndarray, char_h: float,
                   zone: _Zone) -> List[_Box]:
    """Merge pieces stacked over each other (horizontal overlap)."""
    def comma_like(small: _Box, big: _Box) -> bool:
        # a comma tucked under the right end of the previous character
        return (big.w >= 0.45 * char_h
                and small.cx >= big.x1 - 0.2 * char_h
                and (small.y0 >= big.y1 - 0.1 * char_h
                     or small.y1 >= zone.base_at(small.cx) + 0.06 * char_h
                     or _has_hole(small, lab))
                and _protected(small, char_h, zone))

    def dot_under(small: _Box, big: _Box) -> bool:
        # the dot of ！ or ？ under its stroke
        return (max(small.w, small.h) <= 0.3 * char_h
                and big.w <= 0.35 * char_h and big.h >= 0.35 * char_h
                and small.y0 >= big.y1 - 0.1 * char_h
                and small.y0 - big.y1 <= 0.35 * char_h)

    changed = True
    while changed:
        changed = False
        boxes.sort(key=lambda b: b.x0)
        for i in range(len(boxes)):
            a = boxes[i]
            for j in range(i + 1, len(boxes)):
                b = boxes[j]
                if b.x0 >= a.x1:
                    break
                ov = min(a.x1, b.x1) - max(a.x0, b.x0)
                small, big = (a, b) if a.area < b.area else (b, a)
                # stacked (主, 艹 over 日) or nested (回) pieces; pieces
                # side by side are left to _dp_merge
                vov = min(a.y1, b.y1) - max(a.y0, b.y0)
                stacked = (ov >= 0.5 * min(a.w, b.w)
                           and (ov >= 0.8 * min(a.w, b.w)
                                or vov <= 0.5 * min(a.h, b.h)))
                if not stacked and not dot_under(small, big):
                    continue
                if comma_like(small, big):
                    continue
                boxes[i] = a.union(b)
                del boxes[j]
                changed = True
                break
            if changed:
                break
    return boxes


def _bang(b: _Box, stats: np.ndarray, char_h: float) -> bool:
    """！ or ？: one narrow stroke with a separate dot at its foot (氵 has
    two dots over its foot)."""
    if len(b.comps) != 2 or b.w > 0.4 * char_h or b.h < 0.4 * char_h:
        return False
    low = max(b.comps, key=lambda c: stats[c, 1])
    lx, ly, lw, lh, _ = stats[low]
    rest = [c for c in b.comps if c != low]
    x0 = min(stats[c, 0] for c in rest)
    x1 = max(stats[c, 0] + stats[c, 2] for c in rest)
    y0 = min(stats[c, 1] for c in rest)
    y1 = max(stats[c, 1] + stats[c, 3] for c in rest)
    stroke = y1 - y0 >= 0.35 * char_h and y1 - y0 >= 1.3 * (x1 - x0)
    under = x0 - 0.1 * char_h <= lx + lw / 2.0 <= x1 + 0.1 * char_h
    return (stroke and under and max(lw, lh) <= 0.3 * char_h
            and ly >= y1 + 0.02 * char_h and ly + lh >= b.y1 - 1)


def _stack(b: _Box, stats: np.ndarray, char_h: float, size: float
           ) -> bool:
    """Two or more marks no bigger than ``size`` stacked with clear
    vertical gaps in a narrow column."""
    if b.w > 0.3 * char_h or len(b.comps) < 2:
        return False
    parts = sorted(b.comps, key=lambda c: stats[c, 1])
    if any(max(stats[c, 2], stats[c, 3]) > size * char_h for c in parts):
        return False
    return all(stats[d, 1] - (stats[c, 1] + stats[c, 3]) >= 0.08 * char_h
               for c, d in zip(parts[:-1], parts[1:]))


def _colon(b: _Box, stats: np.ndarray, char_h: float, zone: _Zone) -> bool:
    """：or ；: a stack of marks in the lower two thirds of the line
    (冫 reaches up to the top of the character)."""
    base = zone.base_at(b.cx)
    return (len(b.comps) == 2 and _stack(b, stats, char_h, 0.36)
            and b.y1 >= base - 0.15 * char_h
            and b.y0 >= base - 0.75 * char_h)


def _alone(b: _Box, units: Sequence[_Box]) -> bool:
    """Nothing else is written above or below ``b``."""
    return all(u is b or min(u.x1, b.x1) - max(u.x0, b.x0) <= 0.15 * b.w
               for u in units)


def _quote(b: _Box, char_h: float, zone: _Zone) -> bool:
    """A pair of small marks above the midline (“ ”)."""
    return (len(b.comps) == 2 and b.w <= 0.6 * char_h
            and b.h <= 0.5 * char_h
            and b.y1 <= zone.mid_at(b.cx) + 0.1 * char_h)


def _pair_quotes(units: List[_Box], char_h: float, zone: _Zone
                 ) -> List[_Box]:
    """Join the two halves of “ or ” before characters are formed (the
    丷 on top of 总 has a body under it, a quote does not)."""
    def high(b: _Box) -> bool:
        return (len(b.comps) == 1 and max(b.w, b.h) <= 0.5 * char_h
                and b.y1 <= zone.mid_at(b.cx) + 0.1 * char_h)

    units = sorted(units, key=lambda b: b.x0)
    out: List[_Box] = []
    for u in units:
        prev = out[-1] if out else None
        if prev is not None and high(prev) and high(u) \
                and 0 <= u.x0 - prev.x1 <= 0.25 * char_h \
                and abs(u.h - prev.h) <= 0.3 * char_h:
            pair = prev.union(u)
            if _alone(pair, [v for v in units
                             if v is not prev and v is not u]):
                out[-1] = pair
                continue
        out.append(u)
    return out


def _dotty(b: _Box, stats: np.ndarray, char_h: float) -> bool:
    """Narrow stacks of dots: a colon/semicolon, or 冫/氵 before the rest
    of their character."""
    return _stack(b, stats, char_h, 0.25)


def _spaced_width(units: Sequence[_Box], char_h: float
                  ) -> Optional[float]:
    """Median width of the pieces standing clear of both neighbours, when
    at least five do: in spaced-out writing that is the writer's own
    character width (narrow in a line of digits)."""
    solid = sorted((u for u in units if max(u.w, u.h) >= 0.3 * char_h),
                   key=lambda b: b.x0)
    widths = []
    reach = -np.inf
    for k, u in enumerate(solid):
        left = u.x0 - reach
        reach = max(reach, u.x1)
        if u.h < 0.4 * char_h:
            continue
        right = min([v.x0 for v in solid[k + 1:]] or [np.inf]) - u.x1
        if left >= 0.3 * char_h and right >= 0.3 * char_h:
            widths.append(u.w)
    return float(np.median(widths)) if len(widths) >= 5 else None


def _latin_runs(units: List[_Box], stats: np.ndarray, lab: np.ndarray,
                char_h: float) -> List[_Box]:
    """Latin letters or digits written small among ideographs ("jieba"):
    two or more short pieces side by side sharing a top and a bottom
    line (x-height) make a run, which grows over neighbours with an
    ascender or descender. Each letter, with the dot of i or j, becomes
    one fixed unit; touching letters are cut apart."""
    units = sorted(units, key=lambda b: b.x0)
    core = [k for k, u in enumerate(units)
            if 0.28 * char_h <= u.h <= 0.62 * char_h
            and u.w <= 0.7 * char_h and not u.fixed]

    def letter(u: _Box, top: float, base: float, xh: float) -> bool:
        # b, d, l, j, p, y, digits: a top or a bottom on the run's lines
        return (not u.fixed and u.h <= 2.1 * xh and u.w <= 2.6 * xh
                and u.y0 >= top - 1.1 * xh and u.y1 <= base + 1.1 * xh
                and (abs(u.y0 - top) <= 0.35 * xh
                     or abs(u.y1 - base) <= 0.35 * xh))

    runs: List[List[int]] = []
    for k in core:
        u = units[k]
        if runs:
            last = runs[-1][-1]
            top = float(np.median([units[j].y0 for j in runs[-1]]))
            base = float(np.median([units[j].y1 for j in runs[-1]]))
            xh = max(base - top, 1.0)
            between = [v for v in units[last + 1:k]
                       if max(v.w, v.h) > 0.15 * char_h]
            reach = 0.6 * char_h if not between else 1.4 * char_h
            if (u.x0 - units[last].x1 <= reach
                    and all(letter(v, top, base, xh) for v in between)):
                if abs(u.y0 - top) <= 0.25 * xh \
                        and abs(u.y1 - base) <= 0.25 * xh:
                    runs[-1].append(k)
                    continue
                if letter(u, top, base, xh):
                    continue  # a short letter off the lines (b): between
        runs.append([k])
    out = list(units)
    taken: set = set()
    for run in runs:
        if len(run) < 2:
            continue
        top = float(np.median([units[j].y0 for j in run]))
        base = float(np.median([units[j].y1 for j in run]))
        xh = max(base - top, 1.0)
        members = set(run)
        members.update(j for j in range(min(run), max(run))
                       if max(units[j].w, units[j].h) > 0.35 * xh)
        for step in (-1, 1):  # grow over neighbours
            k = min(run) if step < 0 else max(run)
            while 0 <= k + step < len(units):
                nxt = units[k + step]
                cur = units[k]
                gap = nxt.x0 - cur.x1 if step > 0 else cur.x0 - nxt.x1
                if max(nxt.w, nxt.h) <= 0.35 * xh and nxt.y1 <= top + \
                        0.3 * xh:
                    k += step  # a dot: attached below
                    continue
                if gap > 0.6 * char_h or not letter(nxt, top, base, xh):
                    break
                members.add(k + step)
                k += step
        letters = sorted(members, key=lambda j: units[j].x0)
        # A pair of short parts inside an ideograph can share a baseline.
        if any(units[j].x0 < units[i].x1 - 0.15 * xh
               for i, j in zip(letters, letters[1:])):
            continue
        x0 = min(units[j].x0 for j in letters) - 0.2 * xh
        x1 = max(units[j].x1 for j in letters) + 0.2 * xh
        groups = {j: [units[j]] for j in letters}
        for j, u in enumerate(units):  # dots of i and j
            if j in members or max(u.w, u.h) > 0.35 * xh \
                    or not x0 <= u.cx <= x1 or u.y1 > top + 0.3 * xh:
                continue
            near = min(letters, key=lambda m: abs(units[m].cx - u.cx))
            groups[near].append(u)
            taken.add(j)
        for j in letters:
            box = groups[j][0]
            for extra in groups[j][1:]:
                box = box.union(extra)
            parts = [box]
            n = int(round(units[j].w / (0.95 * xh)))
            if n >= 2:  # touching letters
                parts = _split_wide([box], lab, char_h,
                                    units[j].w / (1.05 * n), force=n)
            for part in parts:
                part.fixed = True
            out[j] = parts
            taken.discard(j)
    flat: List[_Box] = []
    for j, item in enumerate(out):
        if j in taken:
            continue
        flat.extend(item if isinstance(item, list) else [item])
    return flat


def _digit_runs(units: List[_Box], lab: np.ndarray, char_h: float
                ) -> List[_Box]:
    """Numbers among ideographs ("2024", a phone number): four or more
    narrow pieces in a row, alike in height and standing on one line, are
    digits (no ideograph is made of four narrow strokes side by side);
    each becomes a fixed unit, a pair written together is cut apart."""
    units = sorted(units, key=lambda b: b.x0)
    solid = [k for k, u in enumerate(units)
             if max(u.w, u.h) > 0.15 * char_h]

    def digit(u: _Box) -> bool:  # taller than wide (0 included)
        return (not u.fixed and 0.45 * char_h <= u.h <= 1.15 * char_h
                and u.w <= 0.75 * u.h)

    runs: List[List[int]] = []
    for k in solid:
        u = units[k]
        if runs and runs[-1] and digit(u):
            run = runs[-1]
            last = units[run[-1]]
            hs = [units[j].h for j in run]
            bs = [units[j].y1 for j in run]
            # Overlapping tall components are often radicals (柳树).
            if (-0.02 * char_h <= u.x0 - last.x1 <= 0.5 * char_h
                    and abs(u.h - np.median(hs)) <= 0.15 * np.median(hs)
                    and abs(u.y1 - np.median(bs)) <= 0.18 * char_h):
                run.append(k)
                continue
        runs.append([k] if digit(u) else [])
    out: List[Any] = list(units)
    tall = float(np.percentile([units[k].h for k in solid], 90)) \
        if solid else char_h  # the ideographs around
    order = {k: n for n, k in enumerate(solid)}
    for run in runs:
        if len(run) < 2:
            continue
        # A chain beginning inside a neighbour is a sequence of radicals.
        start = order[run[0]]
        if (len(run) >= 4 and start
                and units[run[0]].x0 < units[solid[start - 1]].x1):
            continue
        if len(run) < 4:
            # the gaps to narrow pieces around (the rest of a char the
            # run may belong to): a number stands apart from those at
            # least as far as its digits from each other
            n0, n1 = order[run[0]], order[run[-1]]
            around = [np.inf]
            if n0 > 0 and units[solid[n0 - 1]].w < 0.5 * tall:
                around.append(units[run[0]].x0 - units[solid[n0 - 1]].x1)
            if n1 + 1 < len(solid) and units[solid[n1 + 1]].w < 0.5 * tall:
                around.append(units[solid[n1 + 1]].x0 - units[run[-1]].x1)
            if not _short_number([units[j] for j in run], lab,
                                 max(char_h, tall), min(around)):
                continue
        if (len(run) >= 4 and len(solid) > len(run)
                and all(units[j].h >= 0.82 * tall for j in run)
                and any(units[b].x0 <= units[a].x1 for a, b in
                        zip(run, run[1:]))):
            continue
        width = float(np.median([units[j].w for j in run]))
        for j in run:
            n = int(round(units[j].w / max(width, 1.0)))
            parts = [units[j]]
            if n >= 2:  # digits written together
                parts = _split_wide(parts, lab, char_h, units[j].w / n,
                                    force=n)
            for part in parts:
                part.fixed = True
            out[j] = parts
    flat: List[_Box] = []
    for item in out:
        flat.extend(item if isinstance(item, list) else [item])
    return flat


def _short_number(run: Sequence[_Box], lab: np.ndarray, tall: float,
                  around: float = np.inf) -> bool:
    """Whether two or three narrow pieces side by side are digits ("10月",
    "27日") rather than the parts of one ideograph (八, 儿, 们, whose
    parts stand as tall as the char; 项 written in pieces): written
    smaller than the ideographs around (``tall``), alike in height with
    level tops and bottoms, side by side but no further apart than from
    narrow pieces around them (``around``, the smaller gap), and either
    clearly smaller or with a 1 (one thin upright stroke) or a closed
    loop (0, 6, 8, 9) among them."""
    hs = [u.h for u in run]
    h = float(np.median(hs))
    if max(hs) > 0.8 * tall or min(hs) < 0.4 * tall \
            or max(hs) - min(hs) > 0.15 * h:
        return False
    if np.ptp([u.y0 for u in run]) > 0.14 * tall \
            or np.ptp([u.y1 for u in run]) > 0.14 * tall:
        return False
    gaps = [b.x0 - a.x1 for a, b in zip(run[:-1], run[1:])]
    if min(gaps) < 0 or around < max(gaps) - 0.02 * tall:
        return False
    ones = [u.w <= 0.3 * u.h for u in run]
    if all(ones):
        return len(run) == 2  # 11
    return max(hs) <= 0.74 * tall or any(ones) or any(
        _has_hole(u, lab) for u in run)


def _typical_width(boxes: Sequence[_Box], char_h: float) -> float:
    full = [b.w for b in boxes if b.w >= 0.6 * char_h
            and b.h >= 0.5 * char_h]
    ref = float(np.median(full)) if full else char_h
    return float(np.clip(ref, 0.85 * char_h, 1.3 * char_h))


def _mark(k: int, units: Sequence[_Box], stats: np.ndarray,
          lab: np.ndarray, char_h: float, zone: _Zone) -> bool:
    """Whether unit ``k`` is punctuation (or 一) that stands alone."""
    u = units[k]
    right = units[k + 1] if k + 1 < len(units) else None
    clear = right is None or right.x0 - u.x1 > 0.05 * char_h
    if (_bang(u, stats, char_h) and _alone(u, units)) \
            or (_colon(u, stats, char_h, zone) and clear):
        return True  # (冫 written against the rest of 决 is no colon)
    if _quote(u, char_h, zone) and _alone(u, units):
        return True
    if u.h <= 0.25 * char_h and u.w >= 0.35 * char_h and _alone(u, units):
        return True  # 一 or a dash
    left = None
    for v in units[:k]:  # the neighbour reaching furthest right
        if left is None or v.x1 > left.x1:
            left = v
    return _trailing_mark(u, left, right, lab, char_h, zone)


def _trailing_mark(u: _Box, left: Optional[_Box], right: Optional[_Box],
                   lab: np.ndarray, char_h: float, zone: _Zone) -> bool:
    """Whether a small low mark is punctuation (，。、) rather than a dot of
    a neighbouring character (去, 么, 心)."""
    if not _protected(u, char_h, zone):
        return _lone_dot(u, left, right, char_h, zone)
    hole = _has_hole(u, lab)
    gap_r = right.x0 - u.x1 if right is not None else np.inf
    if left is None:
        return hole or gap_r >= 0.1 * char_h
    gap_l = u.x0 - left.x1
    if min(u.x1, left.x1) - u.x0 > 0.3 * u.w:
        return False  # inside the previous character (去)
    if u.y1 >= zone.base_at(u.cx) + 0.1 * char_h and gap_r > 0:
        return True  # a comma's tail reaching below the baseline
    if (min(gap_l, gap_r) >= 0.10 * char_h
            and u.y1 >= zone.base_at(u.cx) - 0.08 * char_h):
        return True
    if gap_r < gap_l - 0.05 * char_h and not hole:
        return False  # hugs the next character (心's first dot)
    if not hole and gap_l <= 0.03 * char_h and max(u.w, u.h) < 0.22 * char_h:
        return False  # a tiny dot touching the character (忽)
    if hole or u.y1 >= zone.base_at(u.cx) - 0.08 * char_h:
        return True  # 。, or a comma reaching the baseline
    # hanging under the end of the previous character
    return (left.w >= 0.5 * char_h and u.y0 >= left.y1 - 0.05 * char_h
            and u.cx >= left.x1 - 0.2 * char_h) \
        or _lone_dot(u, left, right, char_h, zone)


def _lone_dot(u: _Box, left: Optional[_Box], right: Optional[_Box],
              char_h: float, zone: _Zone) -> bool:
    """A tiny compact mark in the lower part of the line with clear space
    on both sides: a period written a little above the baseline (the
    dots of 小 or 心 are longer strokes, or hug their character)."""
    if max(u.w, u.h) > 0.2 * char_h or len(u.comps) != 1:
        return False
    if u.y1 < zone.base_at(u.cx) - 0.25 * char_h:
        return False
    gap_l = u.x0 - left.x1 if left is not None else np.inf
    gap_r = right.x0 - u.x1 if right is not None else np.inf
    return gap_l >= 0.12 * char_h and gap_r >= 0.12 * char_h


def _dp_merge(units: List[_Box], stats: np.ndarray, lab: np.ndarray,
              char_h: float, zone: _Zone, ref: float, max_parts: int = 6,
              digits: bool = False) -> List[_Box]:
    """Group side-by-side pieces into characters: the cheapest split of
    the row into roughly square, internally tight characters. In a line
    of ``digits`` a dot in the lower half is a decimal point or period
    of its own."""
    units = sorted(units, key=lambda b: (b.x0, b.y0))
    n = len(units)
    if n < 2:
        return units
    # a mark overlapping its left neighbour is a dot of that character
    # (去), not a comma after it
    prot = [u.fixed or _mark(k, units, stats, lab, char_h, zone)
            or (digits and max(u.w, u.h) <= 0.2 * char_h
                and u.cy >= zone.mid_at(u.cx))
            for k, u in enumerate(units)]
    dots = [_dotty(u, stats, char_h) and not prot[k]
            for k, u in enumerate(units)]
    # small marks above the midline: halves of a quote written apart
    high = [max(u.w, u.h) <= 0.5 * char_h
            and u.y1 <= zone.mid_at(u.cx) + 0.1 * char_h for u in units]
    # clear of the pieces on both sides
    free = [(k == 0 or u.x0 - max(v.x1 for v in units[:k])
             >= 0.08 * char_h)
            and (k + 1 == n or units[k + 1].x0 - u.x1 >= 0.08 * char_h)
            for k, u in enumerate(units)]
    cap = 1.6 * ref
    gap_max = 0.4 * char_h
    # right edge of everything before unit i: the gap a cut there leaves
    edge = [-np.inf] + list(np.maximum.accumulate([u.x1 for u in units]))
    best = [0.0] + [float("inf")] * n
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, max(-1, j - 1 - max_parts), -1):
            seg = units[i:j]
            x0 = min(u.x0 for u in seg)
            width = max(u.x1 for u in seg) - x0
            if len(seg) > 1:
                if width > cap:
                    break
                if any(prot[i:j]) or dots[j - 1]:
                    continue
            gaps, right = [], seg[0].x1
            for u in seg[1:]:
                gaps.append(u.x0 - right)
                right = max(right, u.x1)
            if gaps and max(gaps) > gap_max:
                continue
            if any(dots[i + k] and gaps[k] > 0.15 * char_h
                   for k in range(len(gaps))):
                continue
            cost = 1.0 + 6.0 * max(0.0, width / ref - 1.0) ** 2
            cost += 5.0 * sum(max(0.0, g) for g in gaps) / char_h
            if len(seg) == 1 and not prot[i] and seg[0].h >= 0.4 * char_h \
                    and not (seg[0].h >= 1.1 * char_h and free[i]
                             and width >= 0.25 * ref):
                # A tall 中 can stand alone, a single upright of 川 cannot.
                cost += 3.0 * max(0.0, 0.65 - width / ref)
            elif len(seg) == 1 and not prot[i] and \
                    max(seg[0].w, seg[0].h) < 0.3 * char_h and \
                    not (i > 0 and high[i - 1]) and \
                    not (i + 1 < n and high[i + 1]) and \
                    (max(seg[0].w, seg[0].h) >= 0.2 * char_h
                     or seg[0].cy >= zone.mid_at(seg[0].cx) - 0.1 * char_h):
                # a dot that is no punctuation (小, 心), unless it is a
                # tiny one written high: a period at mid height
                cost += 1.0
            top = min(u.y0 for u in seg)
            bottom = max(u.y1 for u in seg)
            if not any(prot[i:j]) and width >= 0.4 * char_h and \
                    0.3 * char_h <= bottom - top <= 0.6 * char_h and \
                    bottom < zone.base_at((x0 + x0 + width) / 2.0) \
                    - 0.3 * char_h:
                cost += 1.0  # short and floating high: 日 of 明, 口 of 叫
            letters = [u for u in seg if u.h >= 0.25 * char_h]
            if len(letters) >= 2 and max(u.y1 for u in letters) - min(
                    u.y0 for u in letters) <= 0.65 * char_h:
                # side by side and all short: Latin letters or digits
                # (no ideograph is that flat), one box each
                cost += 2.0 * (len(letters) - 1)
            if i > 0 and not (prot[i] or prot[i - 1]):
                # characters rarely touch; parts of one often do
                cut = (seg[0].x0 - edge[i]) / char_h
                cost += min(1.0, 4.0 * max(0.0, 0.1 - cut))
            total = best[i] + cost
            if total < best[j]:
                best[j] = total
                back[j] = i
    out: List[_Box] = []
    j = n
    while j > 0:
        i = back[j]
        box = units[i]
        for u in units[i + 1:j]:
            box = box.union(u)
        out.append(box)
        j = i
    return out[::-1]


def _split_wide(boxes: List[_Box], lab: np.ndarray, char_h: float,
                ref: float, force: Optional[int] = None) -> List[_Box]:
    """Cut blobs of touching characters at vertical projection minima: a
    box wider than 1.55 ``ref`` always, one wider than 1.3 ``ref`` only
    when it is a single blob of ink with a clear neck (two characters
    written against each other, 退启); ``force`` cuts every box into that
    many parts."""
    out: List[_Box] = []
    for b in boxes:
        if force is None and (b.w <= 1.3 * ref or b.fixed):
            out.append(b)
            continue
        mask = _box_mask(b, lab)
        raw = mask.sum(axis=0).astype(np.float64)
        cols = _smooth(raw, max(1.0, char_h / 40.0))
        reach = 0.3
        if force is not None:
            # touching letters or digits: cut where a single stroke joins
            # them rather than through a loop (the bowl of a, b or 0)
            runs = ((np.diff(mask.astype(np.int8), axis=0) == 1).sum(axis=0)
                    + mask[0]).astype(np.float64)
            inked = raw > 0
            stroke = float(np.median(raw[inked] / np.maximum(runs[inked], 1))
                           ) if inked.any() else 0.0
            cols = cols + _smooth(stroke * np.maximum(runs - 1.0, 0.0), 1.0)
            reach = 0.45
            k = int(force)
        elif b.w > 1.55 * ref:
            k = max(2, int(round(b.w / (1.05 * ref))))
        else:
            lo, hi = int(0.3 * b.w), int(0.7 * b.w)
            inked = raw[raw > 0]
            if (raw == 0).any() or hi <= lo or not inked.size or \
                    cols[lo:hi].min() > 0.3 * float(np.median(inked)):
                out.append(b)  # separate pieces joined on purpose
                continue
            k = 2
        step = b.w / float(k)
        cuts = [b.x0]
        for i in range(1, k):
            c = i * step
            lo = int(max(cuts[-1] - b.x0 + 1, c - reach * step))
            hi = int(min(b.w - 1, c + reach * step))
            if hi <= lo:
                continue
            cuts.append(b.x0 + lo + int(np.argmin(cols[lo:hi])))
        cuts.append(b.x1)
        for xa, xb in zip(cuts[:-1], cuts[1:]):
            part = _shrink(_Box(b.comps, (xa, b.y0, xb, b.y1), 0, (xa, xb)),
                           lab)
            if part is not None:
                out.append(part)
    return out


def _split_period(b: _Box, lab: np.ndarray, char_h: float, zone: _Zone
                  ) -> List[_Box]:
    """Cut off a 。 written touching the end of the previous character:
    a small ring at the lower right with nothing above it."""
    if b.w < 0.7 * char_h:
        return [b]
    mask = _box_mask(b, lab)
    pad = np.pad(mask, 1).astype(np.uint8)
    cv2.floodFill(pad, None, (0, 0), 1)
    n, _, st, _ = cv2.connectedComponentsWithStats((pad == 0).astype(
        np.uint8), connectivity=4)
    base = zone.base_at(b.cx) - b.y0
    for i in range(1, n):
        hx, hy, hw, hh, _ = (int(v) for v in st[i])
        hx, hy = hx - 1, hy - 1
        if max(hw, hh) > 0.25 * char_h or hy + hh / 2.0 < base - 0.3 * char_h \
                or hx < 0.55 * b.w:
            continue
        row = hy + hh // 2
        t = 0
        while hx - t - 1 >= 0 and mask[row, hx - t - 1]:
            t += 1
        cut = hx - t - 1
        right = mask[:, max(cut, 0):]
        top = max(hy - t - 2, 0)
        bottom = hy + hh + t + 2
        stray = right[:top].sum() + right[bottom:].sum()
        if stray and 0 < cut < hx:
            # Keep the previous character's tail when it overlaps the ring.
            valley = cut + int(np.argmin(mask[:, cut:hx].sum(axis=0)))
            if valley > cut:
                cut = valley
                right = mask[:, cut:]
                stray = right[:top].sum() + right[bottom:].sum()
        if cut <= 0 or right.shape[1] > 0.45 * char_h \
                or stray > 0.1 * max(right.sum(), 1):
            continue
        parts = [_shrink(_Box(b.comps, (b.x0, b.y0, b.x0 + cut, b.y1), 0,
                              (b.x0, b.x0 + cut)), lab),
                 _shrink(_Box(b.comps, (b.x0 + cut, b.y0, b.x1, b.y1), 0,
                              (b.x0 + cut, b.x1)), lab)]
        return [p for p in parts if p is not None]
    return [b]


def _kind(b: _Box, char_h: float) -> str:
    if max(b.w, b.h) <= 0.4 * char_h:
        return "punct"
    if b.w < 0.55 * char_h:
        return "narrow"
    return "char"


def _robust_line(xs: Sequence[float], ys: Sequence[float], tol: float
                 ) -> Tuple[float, float]:
    """Fit y = a + b x, ignoring outliers; flat when there are few points."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    if xs.size < 3 or np.ptp(xs) < 1:
        return float(np.median(ys)), 0.0
    keep = np.ones(xs.size, bool)
    b, a = 0.0, float(np.median(ys))
    for _ in range(3):
        b, a = np.polyfit(xs[keep], ys[keep], 1)
        res = np.abs(ys - (a + b * xs))
        new = res <= max(tol, 2.0 * float(np.median(res)))
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    b = float(np.clip(b, -0.05, 0.05))
    a = float(np.median(ys[keep] - b * xs[keep]))
    return a, b


def _segment_line(comps: List[int], stats: np.ndarray, lab: np.ndarray,
                  global_h: Optional[float]) -> Tuple[List[_Box], dict]:
    boxes = [_comp_box(i, stats) for i in comps]
    heights = np.array([b.h for b in boxes], np.float64)
    guess = float(np.percentile(heights, 90)) if heights.size else 1.0
    # Remove isolated dust before it can form a false colon with another dot.
    boxes = [b for b in boxes if max(b.w, b.h) >= 0.08 * guess
             or b.area >= (0.07 * guess) ** 2]
    if not boxes:
        return [], {}
    groups = _overlap_merge(list(boxes), lab, guess,
                            _Zone(boxes, guess))
    gh = np.array([g.h for g in groups], np.float64)
    big = gh[gh >= 0.5 * float(np.percentile(gh, 90))]
    char_h = float(np.median(big))
    if global_h and len(big) < 4:
        char_h = 0.5 * (char_h + global_h)
    zone = _Zone(groups, char_h)
    groups = _overlap_merge(groups, lab, char_h, zone)
    groups = _pair_quotes(groups, char_h, zone)
    groups = _latin_runs(groups, stats, lab, char_h)
    groups = _digit_runs(groups, lab, char_h)
    first = _dp_merge(groups, stats, lab, char_h, zone,
                      _typical_width(groups, char_h))
    # re-measure on characters instead of pieces, then segment again
    full = [b for b in first if b.h >= 0.5 * char_h and b.w >= 0.5 * char_h]
    if len(full) >= 3:
        char_h = max(char_h, float(np.median([b.h for b in full])))
        zone = _Zone(first, char_h)
    ref = _typical_width(first, char_h)
    spaced = _spaced_width(groups, char_h)
    digits = spaced is not None and spaced < 0.72 * ref
    if digits:  # spaced-out narrow characters: digits or letters
        ref = max(spaced, 0.4 * char_h)
    groups = _dp_merge(groups, stats, lab, char_h, zone, ref,
                       digits=digits)
    groups = _split_wide(groups, lab, char_h, ref)
    groups = [p for g in groups for p in _split_period(g, lab, char_h, zone)]
    groups = _specks(groups, char_h, zone)
    groups.sort(key=lambda b: (b.cx, b.y0))
    return groups, {"char_height": char_h}


def _specks(boxes: List[_Box], char_h: float, zone: _Zone) -> List[_Box]:
    """Tiny marks that are no punctuation: dust smaller than any period,
    marks floating between lines (well below the baseline or above the
    characters) and dots high in the line that hug nothing are dropped;
    a dot hugging a character at mid height joins it (the pen touching
    down before 一). Low marks (，。) and marks standing clear (a period
    at mid height) stay."""
    boxes = sorted(boxes, key=lambda b: b.x0)
    gone = set()
    for k, b in enumerate(boxes):
        if max(b.w, b.h) > 0.15 * char_h or len(b.comps) != 1 or b.fixed:
            continue
        base = zone.base_at(b.cx)
        if b.y0 >= base + 0.25 * char_h or b.y1 <= base - 1.25 * char_h \
                or (min(b.w, b.h) < 0.06 * char_h
                    and max(b.w, b.h) < 0.12 * char_h):
            gone.add(k)  # floating, or dust thinner than a pen
            continue
        if b.y1 >= base - 0.25 * char_h:
            continue  # where 。，、 sit
        near = []
        for j in (k - 1, k + 1):
            if 0 <= j < len(boxes) and j not in gone:
                o = boxes[j]
                gap = max(o.x0 - b.x1, b.x0 - o.x1)
                near.append((gap, j, o))
        near.sort(key=lambda t: t[0])
        if not near:
            continue
        gap, j, o = near[0]
        other = near[1][0] if len(near) > 1 else np.inf
        if gap <= 0.12 * char_h and other >= max(0.2 * char_h, 3.0 * gap) \
                and max(o.w, o.h) >= 0.5 * char_h \
                and o.y0 - 0.1 * char_h <= b.cy <= o.y1 + 0.1 * char_h:
            boxes[j] = o.union(b)
            boxes[j].fixed = o.fixed
            gone.add(k)
        elif max(b.w, b.h) < 0.1 * char_h and b.cy < base - 0.5 * char_h:
            gone.add(k)  # a speck high up: no mark is written that small
    return [b for k, b in enumerate(boxes) if k not in gone]


#: A box whose strongest ink (90th percentile of its soft alpha) is under
#: this share of the page's typical character's is texture, not ink.
FAINT = 0.45


def _drop_faint(segmented: List[Tuple[List[_Box], dict]], lab: np.ndarray,
                alpha: np.ndarray) -> Tuple[List[Tuple[List[_Box], dict]],
                                            int]:
    """Leave out marks far fainter than the writing (wood grain or paper
    texture in a grayscale photo, the soft edge of a page, a shadow or
    the fill around a rotated photo: no pen stroke is that pale next to
    the others); lines left empty go too. Returns the lines and the
    number of marks left out."""
    strength = []
    for boxes, _ in segmented:
        row = []
        for b in boxes:
            v = alpha[b.y0:b.y1, b.x0:b.x1][_box_mask(b, lab)]
            row.append(float(np.percentile(v, 90)) if v.size else 0.0)
        strength.append(row)
    chars = [v for (boxes, info), row in zip(segmented, strength)
             for b, v in zip(boxes, row)
             if max(b.w, b.h) >= 0.5 * info["char_height"]]
    if len(chars) < 3:
        return segmented, 0
    floor = FAINT * float(np.median(chars))
    out, dropped = [], 0
    for (boxes, info), row in zip(segmented, strength):
        keep = [b for b, v in zip(boxes, row) if v >= floor]
        dropped += len(boxes) - len(keep)
        if keep:
            out.append((keep, info))
    return out, dropped


def _line_geometry(boxes: List[_Box], char_h: float) -> dict:
    """Em size and em-square top (a + b*x) of a line in work px."""
    full = [b for b in boxes if _kind(b, char_h) == "char"
            and b.h >= 0.5 * char_h] or boxes
    if len(full) >= 4:
        char_h = float(np.median([b.h for b in full]))
    em = char_h / INK_EM
    tol = 0.12 * char_h
    xs = [b.cx for b in full]
    base_a, base_b = _robust_line(xs, [b.y1 for b in full], tol)
    mid_a, mid_b = _robust_line(xs, [b.cy for b in full], tol)
    slope = 0.5 * (base_b + mid_b)
    top_a = 0.5 * ((base_a - BASELINE * em)
                   + (mid_a - (BASELINE - INK_EM / 2.0) * em))
    return {"char_height": round(char_h, 2), "em": round(em, 2),
            "em_top": [round(top_a, 2), round(slope, 5)],
            "base": [round(base_a, 2), round(base_b, 5)]}


# -- em placement -------------------------------------------------------------
def _char_class(char: str) -> str:
    from handright._template import DEFAULT_END_CHARS, DEFAULT_START_CHARS
    from handright._text import CJK_PUNCTUATION, is_cjk
    if char in DEFAULT_START_CHARS:
        return "open"
    if char in DEFAULT_END_CHARS:
        return "close"
    if char in CJK_PUNCTUATION:
        return "mark"
    if is_cjk(char):
        return "cjk"
    if char.isalnum():
        return "latin"
    return "mark"


def _em_box(line: dict, index: int, char: Optional[str]
            ) -> Tuple[int, int, int, int]:
    """Where box ``index`` of ``line`` sits in an EM px em square."""
    boxes = line["boxes"]
    x0, y0, x1, y1 = boxes[index]["bbox"]
    em = float(line["em"])
    scale = EM / em
    a, b = line["em_top"]
    top = a + b * (x0 + x1) / 2.0
    w = (x1 - x0) * scale
    h = (y1 - y0) * scale
    ey0 = (y0 - top) * scale
    cls = _char_class(char) if char else "cjk"
    if cls == "close":
        if index > 0:
            px0, _, px1, _ = boxes[index - 1]["bbox"]
            bearing = (EM - (px1 - px0) * scale) / 2.0
            pad = (x0 - px1) * scale - max(bearing, 0.0)
        else:
            pad = 0.1 * EM
        ex0 = float(np.clip(pad, 0.04 * EM, 0.35 * EM))
    elif cls == "open":
        if index + 1 < len(boxes):
            nx0, _, nx1, _ = boxes[index + 1]["bbox"]
            bearing = (EM - (nx1 - nx0) * scale) / 2.0
            pad = (nx0 - x1) * scale - max(bearing, 0.0)
        else:
            pad = 0.1 * EM
        ex0 = EM - w - float(np.clip(pad, 0.04 * EM, 0.35 * EM))
    elif cls == "latin":
        ex0 = 0.06 * EM
    else:
        ex0 = (EM - w) / 2.0
    # keep inside the em square
    fit = min(1.0, (EM - 2.0) / max(w, h, 1.0))
    if fit < 1.0:
        cx, cy = ex0 + w / 2.0, ey0 + h / 2.0
        w, h = w * fit, h * fit
        ex0, ey0 = cx - w / 2.0, cy - h / 2.0
    ex0 = float(np.clip(ex0, 1.0, EM - 1.0 - w))
    ey0 = float(np.clip(ey0, 1.0, EM - 1.0 - h))
    bx = [int(round(ex0)), int(round(ey0)),
          int(round(ex0 + w)), int(round(ey0 + h))]
    bx[2] = max(bx[2], bx[0] + 1)
    bx[3] = max(bx[3], bx[1] + 1)
    return tuple(bx)


# -- output images ------------------------------------------------------------
def _font(size: int, font: Optional[str] = None):
    if font:
        try:
            return PIL.ImageFont.truetype(font, size)
        except OSError:
            pass
    try:
        return PIL.ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return PIL.ImageFont.load_default()


def _text_box(draw, text: str, font) -> Tuple[int, int, int, int]:
    """Bounding box of ``text`` drawn at the origin (Pillow < 10.1 measures
    its bitmap default font only with getsize)."""
    try:
        return tuple(draw.textbbox((0, 0), text, font=font))
    except ValueError:
        w, h = font.getsize(text)
        return 0, 0, int(w), int(h)


def _crop_alpha(box: _Box, idx: int, boxmap: np.ndarray, alpha: np.ndarray
                ) -> Tuple[Optional[np.ndarray], Optional[List[int]]]:
    """Tight soft-ink crop of one box and its bbox in work px."""
    h, w = boxmap.shape
    x0, y0 = max(box.x0 - 2, 0), max(box.y0 - 2, 0)
    x1, y1 = min(box.x1 + 2, w), min(box.y1 + 2, h)
    region = boxmap[y0:y1, x0:x1]
    own = (region == idx).astype(np.uint8)
    if not own.any():
        return None, None
    grown = cv2.dilate(own, np.ones((3, 3), np.uint8)) > 0
    grown &= (region == 0) | (region == idx)
    crop = np.where(grown, alpha[y0:y1, x0:x1], 0).astype(np.uint8)
    crop[own > 0] = np.maximum(crop[own > 0], 128)
    ys = np.flatnonzero((crop > 24).any(axis=1))
    xs = np.flatnonzero((crop > 24).any(axis=0))
    if ys.size == 0:
        return None, None
    crop = crop[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    return crop, [x0 + int(xs[0]), y0 + int(ys[0]),
                  x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1]


def _cell_image(crop: np.ndarray, em_box: Sequence[int], cell: int
                ) -> PIL.Image.Image:
    em = PIL.Image.new("L", (EM, EM), 0)
    x0, y0, x1, y1 = em_box
    em.paste(PIL.Image.fromarray(crop).resize((x1 - x0, y1 - y0),
                                              PIL.Image.LANCZOS), (x0, y0))
    return em.resize((cell, cell), PIL.Image.LANCZOS)


def _contact_sheets(session: dict, work_dir: str, font: Optional[str] = None
                    ) -> List[str]:
    """Numbered sheets of every box, one block per line, ids under each
    crop, at most MAX_SHEET px per side."""
    longest = max([len(ln["boxes"]) for ln in session["lines"]] or [1])
    cols = max(1, min((MAX_SHEET - 2 * _PAD) // (_CELL + _PAD), longest))
    pitch_x = _CELL + _PAD
    pitch_y = _CELL + _LABEL_H + _PAD
    width = 2 * _PAD + cols * pitch_x
    label_font = _font(22, font)
    head_font = _font(20, font)
    hint = _HINT_H if width >= 900 else 0  # the hint needs the room
    pages: List[List[Tuple[str, Any]]] = [[]]
    used = _PAD + hint
    for line in session["lines"]:
        n = len(line["boxes"])
        rows = max(1, (n + cols - 1) // cols)
        # a line block can break across pages row by row
        chunks = [line["boxes"][r * cols:(r + 1) * cols] for r in range(rows)]
        need = _HEADER_H + pitch_y
        if used + need > MAX_SHEET - _PAD and pages[-1]:
            pages.append([])
            used = _PAD + hint
        pages[-1].append(("head", line))
        used += _HEADER_H
        for chunk in chunks:
            if used + pitch_y > MAX_SHEET - _PAD:
                pages.append([("head", line)])
                used = _PAD + hint + _HEADER_H
            pages[-1].append(("row", (line, chunk)))
            used += pitch_y
    names = []
    for p, items in enumerate(pages):
        height = _PAD + hint + sum(_HEADER_H if k == "head" else pitch_y
                                   for k, _ in items) + _PAD
        sheet = PIL.Image.new("RGB", (width, max(height, 64)), "white")
        draw = PIL.ImageDraw.Draw(sheet)
        if hint:
            draw.text((_PAD, _PAD), _HINT, fill=(110, 110, 110),
                      font=_font(17, font))
        y = _PAD + hint
        for kind, item in items:
            if kind == "head":
                draw.text((_PAD, y + 4), "{}  ({} boxes)".format(
                    item["id"], len(item["boxes"])), fill=(170, 40, 40),
                    font=head_font)
                draw.line([_PAD, y + _HEADER_H - 3, width - _PAD,
                           y + _HEADER_H - 3], fill=(230, 200, 200))
                y += _HEADER_H
                continue
            line, chunk = item
            index = {bx["id"]: i for i, bx in enumerate(line["boxes"])}
            for c, bx in enumerate(chunk):
                x = _PAD + c * pitch_x
                path = os.path.join(work_dir, bx["crop"])
                with PIL.Image.open(path) as im:
                    crop = np.asarray(im.convert("L"), dtype=np.uint8)
                cell = _cell_image(crop, _em_box(line, index[bx["id"]], None),
                                   _CELL)
                draw.rectangle([x - 1, y - 1, x + _CELL, y + _CELL],
                               outline=(215, 215, 215))
                base = y + int(BASELINE * _CELL)
                draw.line([x, base, x + _CELL - 1, base], fill=(255, 205, 205))
                sheet.paste(PIL.Image.new("RGB", cell.size, (15, 25, 70)),
                            (x, y), cell)
                tb = _text_box(draw, bx["id"], label_font)
                tx = x + (_CELL - (tb[2] - tb[0])) // 2 - tb[0]
                draw.text((tx, y + _CELL + 3), bx["id"], fill=(0, 0, 0),
                          font=label_font)
            y += pitch_y
        name = ("contact.png" if len(pages) == 1
                else "contact-{}.png".format(p + 1))
        sheet.save(os.path.join(work_dir, name))
        names.append(name)
    return names


def _overlay(session: dict, work_dir: str, font: Optional[str] = None
             ) -> str:
    with PIL.Image.open(os.path.join(work_dir, session["work_image"])) as im:
        page = im.convert("RGB")
    f = min(1.0, MAX_SHEET / float(max(page.size)))
    if f < 1.0:
        page = page.resize((max(1, int(page.width * f)),
                            max(1, int(page.height * f))), PIL.Image.LANCZOS)
    draw = PIL.ImageDraw.Draw(page)
    colours = ((220, 30, 30), (20, 90, 220), (0, 150, 60), (200, 0, 180))
    for li, line in enumerate(session["lines"]):
        colour = colours[li % len(colours)]
        size = int(np.clip(line["char_height"] * f * 0.32, 11, 28))
        small = _font(size, font)
        big = _font(int(size * 1.4), font)
        for bx in line["boxes"]:
            x0, y0, x1, y1 = (v * f for v in bx["bbox"])
            draw.rectangle([x0, y0, x1, y1], outline=colour, width=2)
            num = bx["id"].split("-", 1)[1]
            draw.text((x0 + 1, max(0, y0 - size - 1)), num, fill=colour,
                      font=small)
        x0, y0, x1, y1 = (v * f for v in line["bbox"])
        draw.text((max(2, x0 - 2.6 * size), (y0 + y1) / 2 - size), line["id"],
                  fill=colour, font=big)
    page.save(os.path.join(work_dir, "overlay.png"))
    return "overlay.png"


def _save_json(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _instructions(session: dict) -> str:
    """What the agent should do next, in one paragraph."""
    return (
        "Look at " + ", ".join(session["contact"]) + " (every box in reading "
        "order, one block per line, its id under it) and overlay.png (the "
        "boxes on the page). Compare each box with the character it should "
        "hold: a radical cut off into the neighbouring box (假 showing as "
        "段 because its 亻 went to the box before) or an extra stroke from "
        "a neighbour means the cut is wrong; fix it before labelling (move "
        "the ink with {\"move\": [\"L2-15>L2-16@x\"]}: the ink of L2-15 "
        "beyond work-image column x goes to L2-16). Then label: "
        "{\"lines\": {\"L1\": \"<one char per box of L1, punctuation "
        "included; ? for a box you cannot read>\"}}; in sentences put a "
        "space between words (spaces take no box; they teach the writer's "
        "word spacing). Fix single boxes with {\"boxes\": {\"L1-3\": "
        "\"天\"}} (\"?\" or \"\" skips a box), join the halves of a "
        "character with {\"merge\": [[\"L2-4\", \"L2-5\"]]}, cut a box "
        "holding n characters with {\"split\": {\"L3-6\": 2}} (or at a "
        "column, \"@x\"), or add \"force\": true to align a line whose "
        "count differs by shape. Labelling also checks each cut against the "
        "labels and lists doubtful ones under suspect_boundaries. If the "
        "crops are sideways or upside down, segment again with rotate=90, "
        "180 or 270.")


# -- public API ---------------------------------------------------------------
def segment_image(image_or_path, *, work_dir, expected_lines: Optional[int]
                  = None, font: Optional[str] = None,
                  rotate: Optional[int] = None) -> dict:
    """Find lines and characters in a photo/scan of handwriting.

    Writes into ``work_dir``: ``session.json`` (the returned dict),
    ``crops/<id>.png`` (soft ink crops, 255 = ink), ``contact.png`` (or
    ``contact-1.png``, ``contact-2.png``... when the boxes do not fit on
    one sheet; listed in ``session["contact"]``), ``overlay.png`` and the
    internal ``work.jpg``/``alpha.png``/``boxes.png`` used by
    :func:`edit_session`. ``expected_lines`` forces the number of lines;
    ``font`` is an optional TTF for the sheet labels. ``rotate`` turns the
    photo clockwise by 0/90/180/270 degrees first; by default sideways or
    upside-down writing is detected and turned upright (with a warning).
    """
    work_dir = os.path.abspath(os.fspath(work_dir))
    # check everything before an earlier session in work_dir is replaced
    if rotate is not None and int(rotate) % 90:
        raise ValueError("rotate must be 0, 90, 180 or 270 degrees")
    rgb, name, path = _load_rgb(image_or_path)
    digest = hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    size = [int(rgb.shape[1]), int(rgb.shape[0])]
    scale = min(1.0, MAX_WORK / float(max(size)))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(round(size[0] * scale)),
                               int(round(size[1] * scale))),
                         interpolation=cv2.INTER_AREA)
    warnings: List[str] = []
    orientation: Dict[str, Any] = {}
    if rotate is None:
        turn, orientation = _orientation(rgb)
        if turn and not orientation["sure"]:
            # a guess turns a level photo of a few lines sideways and
            # ruins it; an upright photo is far more likely
            orientation["guess"] = turn
            warnings.append(
                "the writing may be {} (a guess: the punctuation did not "
                "tell), but the photo was left as it is; if overlay.png is "
                "not upright, segment again with rotate={}".format(
                    "sideways" if turn in (90, 270) else "upside down",
                    turn))
            turn = 0
        elif turn:
            warnings.append(
                "the writing looked {}, so the photo was turned {} degrees "
                "clockwise; if overlay.png is not upright, segment again "
                "with rotate=0, 90, 180 or 270".format(
                    "sideways" if turn in (90, 270) else "upside down",
                    turn))
        elif orientation.get("upside_down"):
            warnings.append(
                "the writing may be upside down (its small marks sit high); "
                "if overlay.png shows it upside down, segment again with "
                "rotate=180")
    else:
        turn = int(rotate) % 360
    if turn:
        rgb = np.ascontiguousarray(np.rot90(rgb, -turn // 90))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    norm, gain = _flat_field(gray, gain=True)
    # the paper's noise level, raised in the shade where flat-fielding
    # amplified it
    floor = _paper_floor(norm, gain < 1.25) * gain
    angle = _estimate_skew(_binarize(norm, floor))
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    inside = np.ones(norm.shape, np.uint8)  # the photo, not the padding
    if angle:
        matrix, dsize = _rotation(norm.shape, angle)
        inside = cv2.warpAffine(inside, matrix, dsize,
                                flags=cv2.INTER_NEAREST, borderValue=0)
        norm = cv2.warpAffine(norm, matrix, dsize, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        floor = cv2.warpAffine(floor, matrix, dsize, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.warpAffine(rgb, matrix, dsize, flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))
    ink = _binarize(norm, floor)
    loose = norm < 255.0 - floor
    clean, removed, rules = _remove_rules(ink, loose, norm)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        clean.astype(np.uint8), connectivity=8)
    hh, ww = clean.shape
    alive = np.zeros(n, bool)
    alive[1:] = stats[1:, 4] >= 3
    for i in np.flatnonzero(alive):  # page edges and shadows
        x, y, w, h, _a = stats[i]
        if w > 0.6 * ww or h > 0.6 * hh:
            alive[i] = False
    # ink running into the edge of the photo is the desk, a page edge or
    # a character cut in half
    rim = cv2.erode(np.pad(inside, 1), np.ones((5, 5), np.uint8))[1:-1, 1:-1]
    edge = (rim == 0) & clean
    if edge.any():
        alive &= np.bincount(lab[edge], minlength=n) == 0
    desk = _background(rgb)
    if desk.any():  # ink found off the page
        off = np.bincount(lab[desk], minlength=n)
        alive &= off < 0.5 * np.maximum(stats[:, 4], 1)
    members = _find_lines(alive[lab], lab, stats, alive, expected_lines)
    segmented = []
    for comps in members:
        if comps:
            boxes, info = _segment_line(comps, stats, lab, None)
            if boxes:
                segmented.append((boxes, info))
    if segmented:
        global_h = float(np.median([info["char_height"]
                                    for _, info in segmented]))
        segmented = [
            (boxes, info) if len(boxes) >= 4 else
            _segment_line([c for b in boxes for c in b.comps], stats, lab,
                          global_h)
            for boxes, info in segmented]
        segmented = [s for s in segmented if s[0]]
    if len(segmented) >= 2:
        # a row of marks far smaller than the writing is no line: the
        # edge of a page or of the fill around a rotated photo, desk
        # texture, specks
        page_h = float(np.median([info["char_height"]
                                  for _, info in segmented]))
        junk = [s for s in segmented if s[1]["char_height"] < 0.5 * page_h
                and float(np.median([max(b.w, b.h) for b in s[0]]))
                < 0.35 * page_h]
        if junk:
            segmented = [s for s in segmented
                         if not any(s is j for j in junk)]
            warnings.append(
                "left out {} row{} of marks far smaller than the writing "
                "(a page or desk edge, texture or specks)".format(
                    len(junk), "" if len(junk) == 1 else "s"))
    alpha = _soft_alpha(norm, clean, removed, floor)
    segmented, faint = _drop_faint(segmented, lab, alpha)
    if faint:
        warnings.append("left out {} faint mark{} (paper or desk texture, "
                        "the edge of a page or shadow)".format(
                            faint, "" if faint == 1 else "s"))
    heights = [info["char_height"] for _, info in segmented]
    if heights and float(np.median(heights)) < MIN_CHAR_PX:
        warnings.append(
            "the characters are only about {:.0f} px tall{}, so samples cut "
            "from them are blurry and filed with lower quality (aim for {}+ "
            "px: move closer, crop the photo to the writing or use the "
            "camera's full resolution)".format(
                float(np.median(heights)) / scale,
                " in the photo" if scale >= 1.0 else
                " ({:.0f} px after reducing the photo to {} px)".format(
                    float(np.median(heights)), MAX_WORK), GOOD_CHAR_PX))
    if expected_lines and len(segmented) != expected_lines:
        warnings.append("found {} lines, expected {}".format(
            len(segmented), expected_lines))
    if not segmented:
        warnings.append("no handwriting found")

    boxmap = np.zeros(clean.shape, np.uint16)
    lines = []
    pending: List[Tuple[str, np.ndarray]] = []
    counter = 0
    if sum(len(b) for b, _ in segmented) > 60000:
        raise ValueError("too many boxes; is this a page of handwriting?")
    for li, (boxes, info) in enumerate(segmented, 1):
        entries = []
        kept: List[_Box] = []
        for b in boxes:
            counter += 1
            boxmap[b.y0:b.y1, b.x0:b.x1][_box_mask(b, lab)] = counter
            kept.append(b)
            entries.append(counter)
        line = {"id": "L{}".format(li), "boxes": []}
        geo = _line_geometry(kept, info["char_height"])
        line.update(geo)
        line["low_res"] = bool(info["char_height"] < MIN_CHAR_PX)
        n_in_line = 0
        for b, idx in zip(kept, entries):
            crop, bbox = _crop_alpha(b, idx, boxmap, alpha)
            if crop is None:
                boxmap[boxmap == idx] = 0
                continue
            n_in_line += 1
            bid = "{}-{}".format(line["id"], n_in_line)
            rel = "crops/{}.png".format(bid)
            pending.append((rel, crop))
            line["boxes"].append({"id": bid, "bbox": bbox, "index": idx,
                                  "kind": _kind(b, info["char_height"]),
                                  "crop": rel})
        xs = [v for bx in line["boxes"] for v in bx["bbox"][0::2]] or [0]
        a, slope = line["base"]
        line["baseline_y"] = round(a + slope * (min(xs) + max(xs)) / 2.0, 1)
        line["slope"] = slope
        del line["base"]
        lines.append(line)

    os.makedirs(os.path.join(work_dir, "crops"), exist_ok=True)
    for old in os.listdir(os.path.join(work_dir, "crops")):
        if old.endswith(".png"):
            os.remove(os.path.join(work_dir, "crops", old))
    for rel, crop in pending:
        PIL.Image.fromarray(crop).save(os.path.join(work_dir, rel))
    PIL.Image.fromarray(rgb).save(os.path.join(work_dir, "work.jpg"),
                                  quality=92)
    PIL.Image.fromarray(alpha).save(os.path.join(work_dir, "alpha.png"))
    PIL.Image.fromarray(boxmap).save(os.path.join(work_dir, "boxes.png"))
    session = {
        "format": FORMAT, "version": VERSION,
        "image": path or name, "source": name, "size": size,
        "image_sha1": digest,
        "work_image": "work.jpg", "work_size": [int(clean.shape[1]),
                                                int(clean.shape[0])],
        "scale": round(scale, 6), "rotation": turn,
        "scaled_size": [int(round(size[0] * scale)),
                        int(round(size[1] * scale))] if scale < 1.0
        else list(size),
        "orientation": orientation, "angle": angle,
        "transform": [[round(float(v), 6) for v in row] for row in matrix],
        "rules": rules, "lines": lines, "warnings": warnings,
        "char_height": round(float(np.median(
            [ln["char_height"] for ln in lines])), 2) if lines else None,
        "boxes": sum(len(ln["boxes"]) for ln in lines),
        "labels_template": {"lines": {ln["id"]: "" for ln in lines}},
    }
    return _finish(session, work_dir, font)


def _finish(session: dict, work_dir: str, font: Optional[str] = None
            ) -> dict:
    session["work_dir"] = work_dir
    for line in session["lines"]:
        xs = [v for bx in line["boxes"] for v in bx["bbox"][0::2]]
        ys = [v for bx in line["boxes"] for v in bx["bbox"][1::2]]
        line["bbox"] = [min(xs), min(ys), max(xs), max(ys)] if xs else [0] * 4
    session["boxes"] = sum(len(ln["boxes"]) for ln in session["lines"])
    for name in os.listdir(work_dir):
        if re.match(r"^contact(-\d+)?\.png$", name):
            os.remove(os.path.join(work_dir, name))
    session["contact"] = _contact_sheets(session, work_dir, font)
    session["overlay"] = _overlay(session, work_dir, font)
    session["instructions"] = _instructions(session)
    _save_json(os.path.join(work_dir, "session.json"), session)
    return session


def load_session(session_or_path) -> dict:
    """A session dict from a dict, a ``session.json`` path or a work dir."""
    if isinstance(session_or_path, dict):
        return session_or_path
    path = os.path.abspath(os.fspath(session_or_path))
    if os.path.isdir(path):
        path = os.path.join(path, "session.json")
    with open(path, encoding="utf-8") as f:
        session = json.load(f)
    if session.get("format") != FORMAT:
        raise ValueError("{} is not a segmentation session".format(path))
    session["work_dir"] = os.path.dirname(path)
    return session


def _find_box(session: dict, box_id: str) -> Tuple[dict, int]:
    for line in session["lines"]:
        for i, bx in enumerate(line["boxes"]):
            if bx["id"] == box_id:
                return line, i
    raise KeyError("no box {!r} in this session".format(box_id))


def _split_masks(own: np.ndarray, k: int, char_h: float
                 ) -> Optional[List[np.ndarray]]:
    """``k`` masks (left to right) splitting a box's ink at the widest
    gaps between its separate pieces, or None when the pieces overlap too
    much (touching characters are cut at ink minima instead)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(own.astype(np.uint8),
                                                     connectivity=8)
    total = float(st[1:, 4].sum()) if n > 1 else 0.0
    if n - 1 < k or total <= 0:
        return None
    groups = [sorted(range(1, n), key=lambda c: st[c, 0] + st[c, 2] / 2.0)]
    while len(groups) < k:
        best = None
        for gi, g in enumerate(groups):
            for b in range(1, len(g)):
                left, right = g[:b], g[b:]
                if min(sum(st[c, 4] for c in left),
                       sum(st[c, 4] for c in right)) < 0.015 * total:
                    continue  # a speck is not a character
                gap = min(st[c, 0] for c in right) - max(
                    st[c, 0] + st[c, 2] for c in left)
                if best is None or gap > best[0]:
                    best = (gap, gi, b)
        if best is None or best[0] < -0.12 * char_h:
            return None
        _, gi, b = best
        g = groups[gi]
        groups[gi:gi + 1] = [g[:b], g[b:]]
    return [np.isin(lab, g) for g in groups]


def _part_id(box_id: str, n: int) -> str:
    """Id of part ``n`` (0-based) of a split box: ``L3-6a`` ... ``L3-6z``,
    ``L3-6aa``, ``L3-6ab`` ..."""
    suffix = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        suffix = chr(97 + r) + suffix
    return box_id + suffix


def _max_parts(bx: dict, char_h: float) -> int:
    """The most characters a box can sensibly be cut into: none narrower
    than a quarter of the character height."""
    width = bx["bbox"][2] - bx["bbox"][0]
    return max(2, int(width / max(0.25 * char_h, 1.0)))


def _split_how(bx: dict, how: Any, char_h: float) -> Any:
    """A split request for one box as a number of parts (int) or a list of
    work-image columns. A single number is a column when it lies inside
    the box (``--split L2-15=1582`` cuts at x = 1582, it does not make
    1582 parts) unless it is a small count; ``"@x"`` is always a column."""
    box_id = bx["id"]
    x0, x1 = bx["bbox"][0], bx["bbox"][2]
    if isinstance(how, bool):
        raise ValueError("bad split {!r} for {}".format(how, box_id))
    if isinstance(how, float):
        how = int(how)
    if isinstance(how, str):
        how = _split_spec(how)
    if isinstance(how, int):
        cap = _max_parts(bx, char_h)
        if x0 < how < x1 and (how > 9 or how > cap):
            return [how]
        if how > cap:
            raise ValueError(
                "split {}: {} parts is more than a box {} px wide can hold "
                "(at most {}); to cut at a work-image column write "
                "{}=@x with x between {} and {}".format(
                    box_id, how, x1 - x0, cap, box_id, x0 + 1, x1 - 1))
        if how < 2:
            raise ValueError("split {}: give 2 or more parts".format(box_id))
        return how
    if not isinstance(how, (list, tuple)) or not how or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool)
            for c in how):
        raise ValueError("bad split {!r} for {}".format(how, box_id))
    cols = sorted({int(c) for c in how})
    if not any(x0 < c < x1 for c in cols):
        raise ValueError(
            "split {}: column{} {} outside the box (x {} to {})".format(
                box_id, "" if len(cols) == 1 else "s",
                ",".join(str(c) for c in cols), x0, x1))
    return cols


def _move_spec(value) -> Tuple[str, str, Any]:
    """A move of ink from one box to another of its line: from
    ``"L2-15>L2-16@1582"``, ``"L2-15>L2-16@1580,250,1610,340"``,
    ``["L2-15", "L2-16", 1582]`` or ``{"from": "L2-15", "to": "L2-16",
    "x": 1582}`` (or ``"box": [x0, y0, x1, y1]``). Returns (source,
    target, where): a work-image column (the source's ink beyond it, on
    the target's side, moves) or a rectangle (its ink inside moves)."""
    if isinstance(value, str):
        m = re.match(r"^\s*([^\s>@]+)\s*>\s*([^\s>@]+)\s*@\s*(.+?)\s*$",
                     unicodedata.normalize("NFKC", value))
        if not m:
            raise ValueError("bad move {!r}: use FROM>TO@x or "
                             "FROM>TO@x0,y0,x1,y1".format(value))
        src, dst, where = m.group(1), m.group(2), [
            v for v in re.split(r"[,\s]+", m.group(3)) if v]
    elif isinstance(value, dict):
        src, dst = value.get("from"), value.get("to")
        where = value.get("box", value.get("x"))
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        src, dst, where = value
    else:
        raise ValueError("bad move {!r}".format(value))
    if not isinstance(where, (list, tuple)):
        where = [where]
    try:
        if any(isinstance(v, bool) for v in where):
            raise ValueError
        where = [int(v) for v in where]
    except (TypeError, ValueError):
        where = []
    if not src or not dst or len(where) not in (1, 4) or (
            len(where) == 4 and (where[2] <= where[0]
                                 or where[3] <= where[1])):
        raise ValueError("bad move {!r}: give a column x or a rectangle "
                         "x0,y0,x1,y1".format(value))
    return _key(src), _key(dst), where[0] if len(where) == 1 else where


def _merge_plan(session: dict, merge: Iterable[Sequence[str]],
                split: Dict[str, Any], move: Sequence[tuple] = ()
                ) -> Tuple[List[List[str]], Dict[str, Any]]:
    """Check an edit before anything is changed: every box exists, each
    merge stays in one line, overlapping groups (``[[a, b], [b, c]]``)
    become one, no box is both merged and split, every split is possible
    and every move is between two boxes of one line. A merge or move may
    name a part of a box split in the same edit (``L2-15b``: splits are
    done first, then merges, then moves). Returns the merge groups (the
    first id of each is kept) and the splits (parts or columns)."""
    plans: Dict[str, Any] = {}
    parts: Dict[str, int] = {}  # part id -> id(line) it will be in
    for box_id, how in split.items():
        line, i = _find_box(session, box_id)
        plan = _split_how(line["boxes"][i], how, float(line["char_height"]))
        plans[box_id] = plan
        n = plan if isinstance(plan, int) else len(plan) + 1
        for k in range(n):
            parts[_part_id(box_id, k)] = id(line)

    def line_of(g: str) -> int:
        if g in parts:
            return parts[g]
        return id(_find_box(session, g)[0])

    groups: List[List[str]] = []
    for group in merge:
        ids = []
        for g in group:
            if g not in ids:
                ids.append(g)
        if len(ids) < 2:
            continue
        lines = {line_of(g) for g in ids}
        if len(lines) > 1:
            raise ValueError("can only merge boxes of one line: {}".format(
                ",".join(ids)))
        overlapping = [k for k, old in enumerate(groups)
                       if set(old) & set(ids)]
        for k in reversed(overlapping):
            old = groups.pop(k)
            ids = old + [g for g in ids if g not in old]
        groups.insert(overlapping[0] if overlapping else len(groups), ids)
    merged = {g for group in groups for g in group}
    for box_id in plans:
        if box_id in merged:
            raise ValueError("{} is merged and split in the same edit; "
                             "merge its parts ({}, {}...) instead".format(
                                 box_id, _part_id(box_id, 0),
                                 _part_id(box_id, 1)))
    gone = {g for group in groups for g in group[1:]} | set(plans)
    for src, dst, _ in move:
        for g in (src, dst):
            if g in gone:
                raise ValueError("move {}>{}: {} is merged or split away "
                                 "in the same edit".format(src, dst, g))
        if src == dst:
            raise ValueError("move {}>{}: name two boxes".format(src, dst))
        if line_of(src) != line_of(dst):
            raise ValueError("can only move ink between boxes of one line: "
                             "{}>{}".format(src, dst))
    return groups, plans


def _cut_columns(own: np.ndarray, k: int) -> List[int]:
    """``k - 1`` cut columns (box-relative) at ink minima near equal
    steps."""
    w = own.shape[1]
    cols = _smooth(own.sum(axis=0).astype(np.float64), 1.5)
    step = w / float(k)
    cuts: List[int] = []
    for j in range(1, k):
        lo = int(max((cuts[-1] + 1) if cuts else 1, j * step - 0.3 * step))
        hi = int(min(w - 1, j * step + 0.3 * step))
        if hi > lo:
            cuts.append(lo + int(np.argmin(cols[lo:hi])))
    return cuts


def edit_session(session_or_path, *, merge: Iterable[Sequence[str]] = (),
                 split: Optional[Dict[str, Any]] = None,
                 move: Iterable[Any] = (),
                 font: Optional[str] = None) -> dict:
    """Fix the segmentation, then rewrite crops, sheets and session.json.

    ``split``: ``{box_id: n}`` cuts a box into ``n`` characters at ink
    minima, ``{box_id: [x, ...]}`` or ``{box_id: "@x"}`` at work-image
    columns (a single number inside the box's x range is read as a
    column too); the parts get ids ``<id>a``, ``<id>b``... (``aa``, ``ab``
    after ``z``). ``merge``: groups of box ids of one line that form one
    character, done after the splits, so a group may name a part
    (``[["L2-15b", "L2-16"]]`` moves the right part of L2-15 into L2-16);
    the result keeps the first id (groups sharing a box are joined).
    ``move``: ink moved between two boxes of a line, both keeping their
    ids: ``"L2-15>L2-16@1582"`` gives L2-16 the ink of L2-15 beyond
    column 1582 (on L2-16's side), ``"L2-15>L2-16@x0,y0,x1,y1"`` the ink
    of L2-15 inside that rectangle (see :func:`_move_spec`); done last.
    The whole edit is checked first: a bad id raises KeyError and a bad
    plan ValueError with nothing changed.
    """
    session = copy.deepcopy(load_session(session_or_path))
    work_dir = session["work_dir"]
    moves = [_move_spec(m) for m in (move or ())]
    merge, split = _merge_plan(
        session, [[str(g) for g in group] for group in merge or ()],
        {str(k): v for k, v in (split or {}).items()}, moves)
    with PIL.Image.open(os.path.join(work_dir, "boxes.png")) as im:
        boxmap = np.asarray(im).astype(np.int32)
    with PIL.Image.open(os.path.join(work_dir, "alpha.png")) as im:
        alpha = np.asarray(im.convert("L"), dtype=np.uint8)
    touched = set()
    dropped: List[str] = []  # crop files to delete once all is written

    next_index = int(boxmap.max()) + 1
    for box_id, how in split.items():
        line, i = _find_box(session, box_id)
        bx = line["boxes"][i]
        x0, y0, x1, y1 = bx["bbox"]
        own = boxmap[y0:y1, x0:x1] == bx["index"]
        masks = None
        if isinstance(how, int):
            # separate pieces first (步 and the comma written against it)
            masks = _split_masks(own, how, float(line["char_height"]))
            cuts = [] if masks is not None else \
                [x0 + c for c in _cut_columns(own, how)]
        else:
            cuts = [c for c in how if x0 < c < x1]
        if masks is None:
            edges = [x0] + cuts + [x1]
            masks = []
            for xa, xb in zip(edges[:-1], edges[1:]):
                sub = np.zeros_like(own)
                sub[:, xa - x0:xb - x0] = own[:, xa - x0:xb - x0]
                masks.append(sub)
        masks = [m for m in masks if m.any()]
        if len(masks) < 2:
            continue  # nothing to cut: the box stays as it is
        parts = []
        for sub in masks:
            idx = next_index
            next_index += 1
            boxmap[y0:y1, x0:x1][sub] = idx
            ys = np.flatnonzero(sub.any(axis=1))
            xs = np.flatnonzero(sub.any(axis=0))
            parts.append({"id": _part_id(bx["id"], len(parts)),
                          "bbox": [x0 + int(xs[0]), y0 + int(ys[0]),
                                   x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1],
                          "index": idx, "kind": bx["kind"], "crop": ""})
        dropped.append(bx["crop"])
        line["boxes"][i:i + 1] = parts
        touched.update(p["id"] for p in parts)
    for group in merge:
        try:
            found = [_find_box(session, g) for g in group]
        except KeyError as e:
            raise ValueError("{} (a split left fewer parts than "
                             "planned)".format(e.args[0]))
        line = found[0][0]
        first = line["boxes"][found[0][1]]
        for _, i in found[1:]:
            other = line["boxes"][i]
            if other is first:
                continue
            boxmap[boxmap == other["index"]] = first["index"]
            b = first["bbox"]
            o = other["bbox"]
            first["bbox"] = [min(b[0], o[0]), min(b[1], o[1]),
                             max(b[2], o[2]), max(b[3], o[3])]
            other["dead"] = True
            dropped.append(other["crop"])
            touched.discard(other["id"])
        line["boxes"] = [bx for bx in line["boxes"] if not bx.get("dead")]
        touched.add(first["id"])
    for src_id, dst_id, where in moves:
        try:
            (line, i), (_, j) = (_find_box(session, src_id),
                                 _find_box(session, dst_id))
        except KeyError as e:
            raise ValueError("{} (a split left fewer parts than "
                             "planned)".format(e.args[0]))
        src, dst = line["boxes"][i], line["boxes"][j]
        x0, y0, x1, y1 = src["bbox"]
        own = boxmap[y0:y1, x0:x1] == src["index"]
        sel = np.zeros_like(own)
        if isinstance(where, int):  # beyond a column, on dst's side
            right = dst["bbox"][0] + dst["bbox"][2] > x0 + x1
            c = min(max(where - x0, 0), x1 - x0)
            if right:
                sel[:, c:] = True
            else:
                sel[:, :c] = True
        else:
            ra, rb = max(where[0], x0) - x0, min(where[2], x1) - x0
            rc, rd = max(where[1], y0) - y0, min(where[3], y1) - y0
            if ra < rb and rc < rd:
                sel[rc:rd, ra:rb] = True
        sel &= own
        what = "{}>{}@{}".format(src_id, dst_id, where if isinstance(
            where, int) else ",".join(str(v) for v in where))
        if not sel.any():
            raise ValueError("move {}: no ink of {} lies there (it spans x "
                             "{} to {})".format(what, src_id, x0, x1))
        if sel.sum() == own.sum():
            raise ValueError("move {}: that is all of {}; merge the boxes "
                             "instead".format(what, src_id))
        boxmap[y0:y1, x0:x1][sel] = dst["index"]
        ys, xs = np.flatnonzero(sel.any(axis=1)), np.flatnonzero(
            sel.any(axis=0))
        b = dst["bbox"]
        dst["bbox"] = [min(b[0], x0 + int(xs[0])), min(b[1], y0 + int(ys[0])),
                       max(b[2], x0 + int(xs[-1]) + 1),
                       max(b[3], y0 + int(ys[-1]) + 1)]
        touched.update((src_id, dst_id))
    if next_index > 65535:
        raise ValueError("too many boxes")
    crops: Dict[str, np.ndarray] = {}
    for line in session["lines"]:
        char_h = float(line["char_height"])
        for bx in line["boxes"]:
            if bx["id"] not in touched:
                continue
            x0, y0, x1, y1 = bx["bbox"]
            fake = _Box([], (x0, y0, x1, y1), 0)
            crop, bbox = _crop_alpha(fake, bx["index"], boxmap, alpha)
            if crop is None:
                bx["dead"] = True
                continue
            bx["bbox"] = bbox
            bx["kind"] = _kind(_Box([], bbox, 0), char_h)
            bx["crop"] = "crops/{}.png".format(bx["id"])
            crops[bx["crop"]] = crop
        line["boxes"] = sorted((bx for bx in line["boxes"]
                                if not bx.get("dead")),
                               key=lambda bx: (bx["bbox"][0] + bx["bbox"][2]))
    # nothing can fail any more: write, then drop the crops left unused
    for rel, crop in crops.items():
        PIL.Image.fromarray(crop).save(os.path.join(work_dir, rel))
    PIL.Image.fromarray(boxmap.astype(np.uint16)).save(
        os.path.join(work_dir, "boxes.png"))
    edit: Dict[str, Any] = {"merge": merge, "split": split}
    if moves:
        edit["move"] = ["{}>{}@{}".format(a, b, w if isinstance(w, int)
                                          else ",".join(str(v) for v in w))
                        for a, b, w in moves]
    session.setdefault("edits", []).append(edit)
    session = _finish(session, work_dir, font)
    used = {bx["crop"] for ln in session["lines"] for bx in ln["boxes"]}
    for rel in dropped:
        if rel and rel not in used:
            try:
                os.remove(os.path.join(work_dir, rel))
            except OSError:
                pass
    return session


# -- labelling ----------------------------------------------------------------
def _key(key) -> str:
    """A line or box id as an agent may type it: ``l1``, ``Ｌ１``, ``1``,
    `` L2-3 `` -> ``L1``, ``L1``, ``L1``, ``L2-3``."""
    k = unicodedata.normalize("NFKC", str(key)).strip()
    if k.isdigit():
        return "L" + k
    if k[:1] in ("l", "L"):
        k = "L" + k[1:].lower()  # split parts are L3-6a, L3-6b...
    return k


def _id_groups(value) -> List[List[str]]:
    """Merge groups from ``[["L1-1", "L1-2"]]``, ``["L1-1,L1-2"]`` or
    ``"L1-1,L1-2; L3-4+L3-5"``."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [g for g in re.split(r"[;|\n]", value) if g.strip()]
    groups = []
    for group in value:
        if isinstance(group, str):
            group = re.split(r"[,+\s]+", group)
        ids = [_key(g) for g in group if str(g).strip()]
        if ids:
            groups.append(ids)
    return groups


def _split_spec(value) -> Any:
    """``2``, ``"2"``, ``[120, 240]``, ``"120,240"`` or ``"@120"`` -> int
    (parts, or a column inside the box: see :func:`_split_how`) or list
    (columns)."""
    if isinstance(value, bool):
        raise ValueError("bad split {!r}".format(value))
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        value = unicodedata.normalize("NFKC", value).strip()
        if value.isdigit():
            return int(value)
        value = [v for v in re.split(r"[,\s]+", value.lstrip("@")) if v]
    try:
        out = [int(v) for v in value]
    except (TypeError, ValueError):
        out = []
    if not out:
        raise ValueError("bad split {!r}: use a number of characters, @x "
                         "or a list of x positions".format(value))
    return out


def _parse_labels(labels) -> dict:
    if isinstance(labels, (str, os.PathLike)):
        text = os.fspath(labels)
        if os.path.exists(text):
            with open(text, encoding="utf-8-sig") as f:
                labels = json.load(f)
        else:
            labels = json.loads(text)
    if isinstance(labels, (list, tuple)):
        labels = {"lines": list(labels)}
    if not isinstance(labels, dict):
        raise TypeError("labels must be a dict, a JSON string or a JSON file")
    out = {"lines": {}, "boxes": {}, "merge": [], "split": {}, "move": [],
           "force": False, "errors": []}
    for group in _id_groups(labels.get("merge")):
        if len(set(group)) >= 2:
            out["merge"].append(group)
        else:
            out["errors"].append("merge {}: name two or more boxes of one "
                                 "line".format(",".join(group)))
    for key, value in dict(labels.get("split") or {}).items():
        try:
            out["split"][_key(key)] = _split_spec(value)
        except ValueError as e:
            out["errors"].append("split {}: {}".format(key, e))
    moves = labels.get("move") or []
    if isinstance(moves, (str, dict)):
        moves = [moves]
    for value in moves:
        try:
            out["move"].append(_move_spec(value))
        except ValueError as e:
            out["errors"].append(str(e))
    force = labels.get("force", False)
    if isinstance(force, str) and force.lower() not in ("true", "false"):
        force = [force]
    out["force"] = ({_key(f) for f in force}
                    if isinstance(force, (list, tuple, set))
                    else force is True or str(force).lower() == "true")
    lines = labels.get("lines") or {}
    if isinstance(lines, (list, tuple)):
        lines = {"L{}".format(i): t for i, t in enumerate(lines, 1)}
    for key, text in lines.items():
        out["lines"][_key(key)] = "" if text is None else str(text)
    for key, char in (labels.get("boxes") or {}).items():
        out["boxes"][_key(key)] = "" if char is None else str(char)
    for key, value in labels.items():  # shorthand {"L1": "...", "L2-3": ..}
        if key in ("lines", "boxes", "merge", "split", "move", "force"):
            continue
        key = _key(key)
        value = "" if value is None else str(value)
        if _BOX_RE.match(key):
            out["boxes"][key] = value
        elif _ID_RE.match(key):
            out["lines"][key] = value
    return out


def _clean_text(text: str) -> str:
    """One char per box: NFC, no spaces, invisible characters, combining
    marks or variation selectors; a lone surrogate (broken JSON escape)
    becomes the unknown placeholder ``?``."""
    from handright._text import is_invisible
    out = []
    for c in unicodedata.normalize("NFC", str(text)):
        cat = unicodedata.category(c)
        if c.isspace() or is_invisible(c) or cat[0] == "M":
            continue
        out.append("?" if cat == "Cs" else c)
    return "".join(out)


def _compatible(char: str, kind: str) -> float:
    """Cost of giving ``char`` to a box of ``kind`` (0 fits, >= 1 bad)."""
    if char in UNKNOWN:
        return 0.3  # unreadable: any box
    cls = _char_class(char)
    if cls == "cjk":
        return {"char": 0.0, "narrow": 0.2, "punct": 1.2}[kind]
    if cls == "latin":
        return {"char": 0.4, "narrow": 0.0, "punct": 0.2}[kind]
    return {"char": 1.2, "narrow": 0.3, "punct": 0.0}[kind]


def _align(chars: str, boxes: List[dict]) -> List[Tuple[int, int]]:
    """Edit-distance alignment of a transcription to boxes by shape."""
    n, m = len(chars), len(boxes)
    cost = np.full((n + 1, m + 1), np.inf)
    move = np.zeros((n + 1, m + 1), np.int8)
    cost[0, :] = np.arange(m + 1)
    cost[:, 0] = np.arange(n + 1)
    move[0, 1:], move[1:, 0] = 2, 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                cost[i - 1, j - 1] + _compatible(chars[i - 1],
                                                 boxes[j - 1]["kind"]),
                cost[i - 1, j] + 1.0,  # char without a box
                cost[i, j - 1] + 1.0)  # box without a char
            k = int(np.argmin(options))
            cost[i, j] = options[k]
            move[i, j] = k
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        k = move[i, j]
        if i > 0 and j > 0 and k == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and (j == 0 or k == 1):
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _photo_bbox(session: dict, bbox: Sequence[int]) -> List[int]:
    """A work-image box in the pixels of the photo as loaded (EXIF
    applied): undo the deskew, the quarter turn and the downscaling, so
    every segmentation of one photo names the same ink the same way."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    m = np.asarray(session.get("transform") or [[1, 0, 0], [0, 1, 0]],
                   np.float64)
    inv = cv2.invertAffineTransform(m)
    pts = pts @ inv[:, :2].T + inv[:, 2]
    w, h = session.get("scaled_size") or [
        int(round(v * float(session.get("scale", 1.0))))
        for v in session.get("size", [0, 0])]
    turn = int(session.get("rotation", 0)) % 360
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    if turn == 90:  # the turned image is h wide: undo a clockwise turn
        x, y = y, h - x
    elif turn == 180:
        x, y = w - x, h - y
    elif turn == 270:
        x, y = w - y, x
    scale = float(session.get("scale", 1.0)) or 1.0
    x, y = x / scale, y / scale
    return [int(np.floor(x.min())), int(np.floor(y.min())),
            int(np.ceil(x.max())), int(np.ceil(y.max()))]


_SOURCE_RE = re.compile(r"#([^#@]+)(?:@(-?\d+),(-?\d+),(-?\d+),(-?\d+))?$")


def _same_ink(a: Sequence[int], b: Sequence[int]) -> bool:
    """Two boxes of one photo cover the same character: they overlap
    mostly and are of comparable size (a merge or split of it), unlike a
    comma tucked under a character."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1)
    small, big = sorted((area_a, area_b))
    return iw * ih >= 0.6 * small and small >= 0.25 * big


def _strong_conflict(char: str, box: dict, char_h: float) -> bool:
    if char in UNKNOWN:
        return False
    x0, y0, x1, y1 = box["bbox"]
    w, h = x1 - x0, y1 - y0
    if _char_class(char) == "cjk":
        return max(w, h) < 0.3 * char_h
    if char in "，。、．,.":
        return w >= 0.6 * char_h and h >= 0.6 * char_h
    return False


# -- label-guided boundary check ----------------------------------------------
#: How much better (soft-F shape match, 0..1) both chars of a pair must fit
#: their reference glyphs before a boundary is reported as misplaced.
BOUNDARY_GAIN = 0.02
_SHAPE_H = 30.0  # ideograph ink height on the comparison canvas, px
_SHAPE_C = 64  # comparison canvas, px
_SHAPE_PAD = 6  # room to shift a crop around on its canvas, px
_SHAPE_NEAR = 0.15  # ink this close (x height) to the other's ink matches
_SHAPE_SCALES = (0.85, 1.0, 1.15)  # per axis: writers' proportions vary
_SHAPE_SHIFTS = tuple((dx, dy) for dx in (-4, -2, 0, 2, 4)
                      for dy in (-3, 0, 3))
_shape_refs: Dict[tuple, Any] = {}
_shape_fonts: Dict[Tuple[str, int], Any] = {}


def _reference_fonts(reference=None) -> List[Tuple[str, int]]:
    """Fonts to compare crops with: ``reference`` (a path, ``path#index``
    or a list of them), else the best plain installed CJK font plus a
    Kai (regular script) one, the closest to handwriting, if installed."""
    if reference:
        specs = [reference] if isinstance(reference, (str, os.PathLike)) \
            else list(reference)
        out = []
        for spec in specs:
            path, idx = os.fspath(spec), 0
            if "#" in path and not os.path.exists(path):
                head, _, tail = path.rpartition("#")
                if tail.isdigit():
                    path, idx = head, int(tail)
            out.append((path, idx))
        return out
    try:
        from handright import fontfinder
        fonts = fontfinder.find_fonts(cjk_only=True)
    except Exception:  # no fonts, unreadable font dirs
        return []
    plain = fontfinder.rank_fonts([f for f in fonts if not f.handwriting],
                                  prefer_handwriting=False)
    kai = fontfinder.rank_fonts(
        [f for f in fonts if f.simplified and re.search(r"kai|楷", f.name,
                                                        re.I)],
        prefer_handwriting=False)
    return [(f.path, int(f.index)) for f in (plain[:1] + kai[:1])]


def _canvas(m: np.ndarray, size: int) -> np.ndarray:
    """``m`` (float ink) centred by its centroid on a ``size`` square."""
    ys, xs = np.nonzero(m > 0.2)
    if ys.size == 0:
        return np.zeros((size, size), bool)
    t = np.float32([[1, 0, size / 2.0 - xs.mean()],
                    [0, 1, size / 2.0 - ys.mean()]])
    return cv2.warpAffine(m, t, (size, size), flags=cv2.INTER_LINEAR) > 0.3


def _resized(m: np.ndarray, fx: float, fy: float) -> np.ndarray:
    return cv2.resize(m, (max(1, int(round(m.shape[1] * fx))),
                          max(1, int(round(m.shape[0] * fy)))),
                      interpolation=cv2.INTER_AREA)


def _near_score(mask: np.ndarray) -> np.ndarray:
    """Per pixel, how near (1 on the ink, 0 from :data:`_SHAPE_NEAR` x the
    height away) the ink of ``mask`` is."""
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    return np.clip(1.0 - dist / (_SHAPE_NEAR * _SHAPE_H), 0.0, 1.0)


def _shape_ref(char: str, font: Tuple[str, int]):
    """A reference glyph on the canvas: its ink pixels (rows, columns) and
    nearness map; None when the font lacks the char."""
    from handright import _fonts
    key = (char, font)
    if key not in _shape_refs:
        found = None
        try:
            if font not in _shape_fonts:
                _shape_fonts[font] = PIL.ImageFont.truetype(
                    font[0], 128, index=font[1])
            f = _shape_fonts[font]
            im = PIL.Image.new("L", (200, 200), 0)
            PIL.ImageDraw.Draw(im).text((30, 30), char, font=f, fill=255)
            g = np.asarray(im) > 127
            if g.any() and _fonts.has_glyph(
                    _fonts.FontState(font[0], 128, font[1], "", None), char):
                ys = np.flatnonzero(g.any(axis=1))
                xs = np.flatnonzero(g.any(axis=0))
                m = g[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
                k = _SHAPE_H / (INK_EM * 128.0)
                ref = _canvas(_resized(m, k, k), _SHAPE_C)
                found = (np.nonzero(ref), _near_score(ref))
        except (OSError, ValueError):
            pass
        if len(_shape_refs) > 4096:
            _shape_refs.clear()
        _shape_refs[key] = found
    return _shape_refs[key]


_SHIFT_X = np.array([dx for dx, _ in _SHAPE_SHIFTS])[:, None]
_SHIFT_Y = np.array([dy for _, dy in _SHAPE_SHIFTS])[:, None]


def _shape_match(mask: np.ndarray, char: str, char_h: float,
                 fonts: Sequence[Tuple[str, int]]) -> Optional[float]:
    """How well ink ``mask`` matches ``char`` (0..1, best over ``fonts``):
    both scaled by the line's character height, so a missing or extra
    radical shows, then registered (a little shift and stretch per axis)
    and scored as the soft F-measure of ink near the other's ink."""
    refs = [r for r in (_shape_ref(char, f) for f in fonts) if r is not None]
    if not refs:
        return None
    if not mask.any():
        return 0.0
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    k = _SHAPE_H / max(float(char_h), 1.0)
    m = _resized(mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32),
                 k, k)
    pad, size = _SHAPE_PAD, _SHAPE_C
    best = 0.0
    for sx in _SHAPE_SCALES:
        for sy in _SHAPE_SCALES:
            a = _canvas(_resized(m, sx, sy), size + 2 * pad)
            ay, ax = np.nonzero(a)
            if ay.size == 0:
                continue
            near = _near_score(a)
            # crop pixels shifted onto the reference canvas
            yy = ay[None, :] + _SHIFT_Y - pad
            xx = ax[None, :] + _SHIFT_X - pad
            out = (yy < 0) | (yy >= size) | (xx < 0) | (xx >= size)
            yy, xx = np.clip(yy, 0, size - 1), np.clip(xx, 0, size - 1)
            for (ry, rx), ref_near in refs:
                p = np.where(out, 0.0, ref_near[yy, xx]).mean(axis=1)
                q = near[ry[None, :] + pad - _SHIFT_Y,
                         rx[None, :] + pad - _SHIFT_X].mean(axis=1)
                f = 2.0 * p * q / np.maximum(p + q, 1e-9)
                best = max(best, float(f.max()))
    return best


def _boundary_moves(a_own: np.ndarray, b_own: np.ndarray, char_h: float
                    ) -> List[Tuple[bool, Any, np.ndarray]]:
    """Other ways to share the ink of two neighbouring boxes (masks in one
    region, ``a`` left of ``b``): move one box's ink beyond a column (at
    ink minima and at steps) or a whole separate piece near the boundary
    (as the rectangle around it) to the other box. Returns (from_a,
    column or region-relative rectangle, moved ink)."""
    out: List[Tuple[bool, Any, np.ndarray]] = []
    seen = set()
    xs = np.arange(a_own.shape[1])[None, :]
    union = a_own | b_own
    cols = _smooth(union.sum(axis=0).astype(np.float64), 1.5)
    minima = {c for c in range(1, cols.size - 1)
              if cols[c] <= cols[c - 1] and cols[c] <= cols[c + 1]}
    step = max(1, int(round(char_h / 14.0)))

    def add(from_a: bool, where: Any, moved: np.ndarray) -> None:
        own = a_own if from_a else b_own
        n = int(moved.sum())
        if n == 0 or n > 0.85 * own.sum():
            return
        key = (from_a, n, tuple(np.flatnonzero(moved.any(axis=0))[[0, -1]]))
        if key not in seen:
            seen.add(key)
            out.append((from_a, where, moved))

    for from_a, own in ((True, a_own), (False, b_own)):
        span = np.flatnonzero(own.any(axis=0))
        x0, x1 = int(span[0]), int(span[-1]) + 1
        w = x1 - x0
        if from_a:  # a's right part goes to b
            lo, hi = x0 + int(0.3 * w), x1
        else:  # b's left part goes to a
            lo, hi = x0 + 1, x0 + int(0.7 * w) + 1
        cands = set(range(lo, hi, step)) | {c for c in minima
                                            if lo <= c < hi}
        for c in sorted(cands):
            add(from_a, c, own & (xs >= c) if from_a else own & (xs < c))
        n, lab, st, _ = cv2.connectedComponentsWithStats(
            own.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            px, py, pw, ph = (int(v) for v in st[k, :4])
            mid = px + pw / 2.0
            if (from_a and mid < x0 + 0.5 * w) or (
                    not from_a and mid > x0 + 0.5 * w):
                continue  # pieces near the boundary only
            rect = [px, py, px + pw, py + ph]
            sel = np.zeros_like(own)
            sel[py:py + ph, px:px + pw] = True
            add(from_a, rect, own & sel)
    return out


def _boundary_picture(session: dict, drawn: Sequence[tuple],
                      fonts: Sequence[Tuple[str, int]], path: str) -> None:
    """One row per suspect boundary: the two boxes now, as proposed and
    their two chars in the reference font."""
    with PIL.Image.open(os.path.join(session["work_dir"], "alpha.png")) as im:
        alpha = np.asarray(im.convert("L"), dtype=np.uint8)
    cell, gap, head = 120, 24, 26
    font = _font(18)
    rows = []
    for (x0, y0), a_own, b_own, moved, from_a, chars, title, char_h \
            in drawn:
        a2 = a_own & ~moved if from_a else a_own | moved
        b2 = b_own | moved if from_a else b_own & ~moved
        ink = alpha[y0:y0 + a_own.shape[0], x0:x0 + a_own.shape[1]]
        ink = np.maximum(ink, 160)  # the box map marks the inked pixels
        masks = [np.where(m, ink, 0).astype(np.uint8)
                 for m in (a_own, b_own, a2, b2)]
        widest = max(int(m.any(axis=0).sum()) for m in masks)
        zoom = min(0.75 * cell / max(char_h, 1.0),
                   (cell - 8) / max(widest, 1))
        rows.append((title, chars, masks, zoom))
    width = 6 * cell + 3 * gap
    sheet = PIL.Image.new("RGB", (width, len(rows) * (cell + head) + 8),
                          "white")
    draw = PIL.ImageDraw.Draw(sheet)
    ref_font = None
    if fonts:
        try:
            ref_font = PIL.ImageFont.truetype(fonts[-1][0], int(cell * 0.8),
                                              index=fonts[-1][1])
        except OSError:
            pass
    for r, (title, chars, masks, zoom) in enumerate(rows):
        top = r * (cell + head)
        draw.text((4, top + 4), title, fill=(160, 0, 0), font=font)
        for k, mask in enumerate(masks):
            x = (k // 2) * (2 * cell + gap) + (k % 2) * cell
            ys = np.flatnonzero(mask.any(axis=1))
            xs = np.flatnonzero(mask.any(axis=0))
            if ys.size:
                im = PIL.Image.fromarray(
                    255 - mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1])
                im = im.resize((max(1, int(round(im.width * zoom))),
                                max(1, int(round(im.height * zoom)))),
                               PIL.Image.LANCZOS)
                im.thumbnail((cell - 4, cell - 4), PIL.Image.LANCZOS)
                sheet.paste(im, (x + (cell - im.width) // 2,
                                 top + head + (cell - im.height) // 2))
            draw.rectangle([x, top + head, x + cell - 1,
                            top + head + cell - 1], outline=(200, 200, 200))
        if ref_font is not None:
            for k, ch in enumerate(chars):
                x = 2 * (2 * cell + gap) + k * cell
                draw.text((x + cell // 2, top + head + cell // 2), ch,
                          fill=(90, 90, 90), font=ref_font, anchor="mm")
    sheet.save(path)


def check_boundaries(session_or_path, lines: Dict[str, str], *,
                     boxes: Optional[Dict[str, str]] = None, reference=None,
                     gain: float = BOUNDARY_GAIN,
                     picture: Optional[str] = None) -> dict:
    """Check the cuts between labelled neighbouring characters against the
    shapes of their labels.

    For each pair of neighbouring ideograph boxes of a line labelled in
    full (``lines``, one char per box; ``boxes`` corrects single boxes),
    other ways to share their ink are tried: moving the part of one box
    beyond an ink-minimum column, or a whole separate piece near the
    boundary, into the other. Each crop is compared with a reference-font
    rendering of its label (:func:`_shape_match`). A move that makes both
    crops match their chars better by ``gain`` is reported in
    ``suspects`` with the edit that applies it (``move``, as for
    :func:`edit_session`): the 亻 of 假 cut into the box of 放 before it.
    With ``picture`` (a png path) the suspects are drawn there, now and as
    proposed, beside the reference glyphs (``report["picture"]``).
    """
    session = load_session(session_or_path)
    fonts = _reference_fonts(reference)
    report: Dict[str, Any] = {"pairs": 0, "suspects": []}
    if not fonts:
        report["note"] = "no CJK reference font installed: boundaries " \
                         "were not checked"
        return report
    from handright import _text
    fixes = {_key(k): _clean_text(v) for k, v in (boxes or {}).items()}
    by_id = {ln["id"]: ln for ln in session["lines"]}
    boxmap = None
    drawn: List[tuple] = []
    for key, raw in lines.items():
        line = by_id.get(_key(key))
        text = _clean_text(raw)
        if line is None or len(text) != len(line["boxes"]):
            continue
        chars = [fixes.get(bx["id"], c) if len(fixes.get(bx["id"], c)) == 1
                 else "?" for bx, c in zip(line["boxes"], text)]
        char_h = float(line["char_height"])
        for i in range(len(chars) - 1):
            a, b = line["boxes"][i], line["boxes"][i + 1]
            ca, cb = chars[i], chars[i + 1]
            if not all(_text.is_cjk(c) and c not in _text.CJK_PUNCTUATION
                       for c in (ca, cb)):
                continue
            if b["bbox"][0] - a["bbox"][2] > 0.15 * char_h:
                continue  # a clear gap: nothing to share
            if boxmap is None:
                with PIL.Image.open(os.path.join(session["work_dir"],
                                                 "boxes.png")) as im:
                    boxmap = np.asarray(im).astype(np.int32)
            x0 = min(a["bbox"][0], b["bbox"][0])
            y0 = min(a["bbox"][1], b["bbox"][1])
            x1 = max(a["bbox"][2], b["bbox"][2])
            y1 = max(a["bbox"][3], b["bbox"][3])
            region = boxmap[y0:y1, x0:x1]
            a_own, b_own = region == a["index"], region == b["index"]
            if not a_own.any() or not b_own.any():
                continue
            now = (_shape_match(a_own, ca, char_h, fonts),
                   _shape_match(b_own, cb, char_h, fonts))
            if now[0] is None or now[1] is None:
                continue
            report["pairs"] += 1
            best = None
            for from_a, where, moved in _boundary_moves(a_own, b_own,
                                                        char_h):
                # the side giving ink up first: most moves fail there
                first = _shape_match(a_own & ~moved if from_a
                                     else a_own | moved, ca, char_h, fonts)
                if first - now[0] < gain:
                    continue
                second = _shape_match(b_own | moved if from_a
                                      else b_own & ~moved, cb, char_h, fonts)
                if second - now[1] < gain:
                    continue
                score = min(first - now[0], second - now[1])
                if best is None or score > best[0]:
                    best = (score, from_a, where, (first, second), moved)
            if best is None:
                continue
            _, from_a, where, after, moved = best
            src, dst = (a, b) if from_a else (b, a)
            if isinstance(where, list):
                where = [where[0] + x0, where[1] + y0, where[2] + x0,
                         where[3] + y0]
                spot = ",".join(str(v) for v in where)
                part = "piece in x0,y0,x1,y1 = " + spot
            else:
                where = int(where) + x0
                spot = str(where)
                part = "part {} of x = {}".format(
                    "right" if from_a else "left", spot)
            move = "{}>{}@{}".format(src["id"], dst["id"], spot)
            report["suspects"].append({
                "line": line["id"], "boxes": [a["id"], b["id"]],
                "chars": ca + cb,
                "match": [round(float(v), 3) for v in now],
                "proposed_match": [round(float(v), 3) for v in after],
                "move": move,
                "what": "move the {} of {} ({}) to {} ({})".format(
                    part, src["id"], ca if from_a else cb, dst["id"],
                    cb if from_a else ca)})
            drawn.append(((x0, y0), a_own, b_own, moved, from_a, ca + cb,
                          "{} {}: now | proposed ({}) | reference".format(
                              a["id"], b["id"], move), char_h))
    if picture and drawn:
        _boundary_picture(session, drawn, fonts, picture)
        report["picture"] = picture
    elif picture and os.path.exists(picture):
        os.remove(picture)  # an earlier check's
    return report


def apply_labels(profile, session_or_path, labels, *,
                 min_quality: float = 0.0, habits: bool = False,
                 boundaries: Optional[str] = "check",
                 reference=None) -> dict:
    """File labelled boxes of a segmentation session into a profile.

    ``labels`` (dict, JSON text or JSON file) may mix:
    ``{"lines": {"L1": "今天天气很好，"}}`` (one char per box in order,
    spaces between words allowed; a list of strings counts as L1, L2...),
    ``{"boxes": {"L1-3": "天"}}``
    (per box, overrides the line; ``"?"``/``""`` skips the box),
    ``{"merge": [["L3-4", "L3-5"]]}``, ``{"split": {"L2-6": 2}}`` (applied
    first, see :func:`edit_session`) and ``"force": true`` (or a list of
    line ids) to align lines whose char count differs from the box count
    by shape instead of skipping them. Re-applying is safe: a box filed
    with the same char is skipped, while labelling a box again with
    another char, or labelling a new segmentation of the same photo,
    replaces the sample of that ink (``report["relabelled"]``). A line
    whose transcription looks shifted (``suspect_lines``) files nothing
    unless forced. With ``habits`` the lines filed in full also teach the
    writer's spacing and layout habits (:func:`learn_habits`,
    ``report["habits"]``).

    ``boundaries="check"`` compares the boxes of each fully labelled line
    with their chars (:func:`check_boundaries`, against ``reference``
    fonts): a pair whose ink is better shared another way is listed in
    ``suspect_boundaries`` (with the ``move`` edit and a picture,
    ``boundaries.png``) and not filed, unless its boxes are labelled
    one by one under ``boxes``; ``"fix"`` applies the moves first and files
    the fixed boxes; ``"off"`` (or None) skips the check. Returns a
    JSON-serialisable report.
    """
    if not isinstance(profile, HandProfile):
        profile = HandProfile(profile)
    session = load_session(session_or_path)
    spec = _parse_labels(labels)
    report: Dict[str, Any] = {"added": 0, "skipped": 0, "replaced": 0,
                              "mismatched_lines": [], "suspect_lines": [],
                              "lines": {}, "samples": [], "skipped_boxes": [],
                              "relabelled": []}
    errors = list(spec["errors"])
    if spec["merge"] or spec["split"] or spec["move"]:
        try:
            session = edit_session(session, merge=spec["merge"],
                                   split=spec["split"], move=spec["move"])
        except (KeyError, ValueError, TypeError) as e:
            errors.append("merge/split/move not applied: {}".format(
                e.args[0] if e.args else e))
    held: Dict[str, str] = {}  # box id -> the box across a suspect cut
    if boundaries not in (None, "off", False) and spec["lines"]:
        if boundaries not in ("check", "fix", True):
            raise ValueError("boundaries must be 'check', 'fix' or 'off'")
        found = check_boundaries(
            session, spec["lines"], boxes=spec["boxes"], reference=reference,
            picture=os.path.join(session["work_dir"], "boundaries.png"))
        suspects = found["suspects"]
        report["boundary_check"] = {k: v for k, v in found.items()
                                    if k != "suspects"}
        if suspects and boundaries == "fix":
            try:
                session = edit_session(session,
                                       move=[m["move"] for m in suspects])
                for m in suspects:
                    m["fixed"] = True
            except (KeyError, ValueError) as e:
                errors.append("boundary fixes not applied: {}".format(
                    e.args[0] if e.args else e))
        for m in suspects:
            if not m.get("fixed"):
                a, b = m["boxes"]
                held[a], held[b] = b, a
        report["suspect_boundaries"] = suspects
    if errors:
        report["errors"] = errors
    work_dir = session["work_dir"]
    source_name = session.get("source") or os.path.basename(
        str(session.get("image", "image")))
    if session.get("image_sha1"):  # photos often share a name (photo.jpg)
        source_name += "@" + session["image_sha1"][:10]
    prefix = "photo:{}#".format(source_name)
    earlier: List[Tuple[str, str, Optional[List[int]]]] = []
    for ch in profile.chars():  # this photo's samples, from any session
        for smp in profile.samples(ch):
            if smp.source.startswith(prefix):
                m = _SOURCE_RE.search(smp.source)
                box = [int(v) for v in m.groups()[1:]] if m and m.group(2) \
                    else None
                earlier.append((ch, smp.source, box))
    by_id = {ln["id"]: ln for ln in session["lines"]}
    unknown = [k for k in spec["lines"] if k not in by_id]
    if unknown:
        report["unknown_lines"] = unknown
    wanted: Dict[str, Tuple[dict, int, str, float]] = {}
    for line_id, raw in spec["lines"].items():
        line = by_id.get(line_id)
        if line is None:
            continue
        text = _clean_text(raw)
        boxes = line["boxes"]
        status = {"boxes": len(boxes), "chars": len(text)}
        force = (spec["force"] is True or (isinstance(spec["force"], set)
                                           and line_id in spec["force"]))
        if not text:
            status["status"] = "empty"
        elif len(text) == len(boxes):
            status["status"] = "ok"
            conflicts = []
            filed = []
            for i, ch in enumerate(text):
                if ch in UNKNOWN:
                    report["skipped_boxes"].append(
                        {"id": boxes[i]["id"], "char": ch,
                         "reason": "marked unreadable"})
                    continue
                if _strong_conflict(ch, boxes[i], float(line["char_height"])):
                    conflicts.append(boxes[i]["id"])
                    report["skipped_boxes"].append(
                        {"id": boxes[i]["id"], "char": ch,
                         "reason": "shape does not fit the char"})
                    continue
                if boxes[i]["id"] in held:
                    report["skipped_boxes"].append(
                        {"id": boxes[i]["id"], "char": ch,
                         "reason": "the cut between it and {} looks wrong "
                                   "(see suspect_boundaries)".format(
                                       held[boxes[i]["id"]])})
                    continue
                filed.append((boxes[i]["id"], (line, i, ch, 1.0)))
            if conflicts and not force:
                status["status"] = "suspect"
                report["suspect_lines"].append(
                    {"line": line_id, "boxes": conflicts,
                     "hint": "nothing filed: the transcription may be "
                             "shifted against the boxes; fix it, label "
                             "boxes one by one, or force this line"})
                filed = []
            elif conflicts:
                status["status"] = "suspect"
            wanted.update(filed)
        elif force:
            status["status"] = "forced"
            for ci, bi in _align(text, boxes):
                ch = text[ci]
                if ch in UNKNOWN:
                    continue
                if _compatible(ch, boxes[bi]["kind"]) >= 1.0:
                    report["skipped_boxes"].append(
                        {"id": boxes[bi]["id"], "char": ch,
                         "reason": "forced alignment: shape does not fit"})
                    continue
                wanted[boxes[bi]["id"]] = (line, bi, ch, 0.85)
        else:
            status["status"] = "mismatch"
            report["mismatched_lines"].append(
                {"line": line_id, "boxes": len(boxes), "chars": len(text),
                 "text": text,
                 "hint": "give exactly one char per box (see the contact "
                         "sheet), merge/split boxes, label boxes one by one,"
                         " or pass force=true to align by shape"})
        report["lines"][line_id] = status
    for box_id, raw in spec["boxes"].items():
        char = _clean_text(raw)
        try:
            line, i = _find_box(session, box_id)
        except KeyError:
            report["skipped_boxes"].append({"id": box_id, "char": char,
                                            "reason": "no such box"})
            continue
        if char == "" or char in UNKNOWN:
            wanted.pop(box_id, None)
            continue
        if len(char) != 1:
            report["skipped_boxes"].append({"id": box_id, "char": char,
                                            "reason": "label must be one "
                                                      "char"})
            continue
        wanted[box_id] = (line, i, char, 1.0)

    added: set = set()  # sources filed by this call
    for box_id, (line, i, char, confidence) in wanted.items():
        bx = line["boxes"][i]
        where = _photo_bbox(session, bx["bbox"])
        source = "{}{}@{},{},{},{}".format(prefix, box_id, *where)
        legacy = prefix + box_id  # sources written before photo boxes
        same = [e for e in earlier if e[1] in (source, legacy)]
        if same and all(e[0] == char for e in same):
            report["skipped_boxes"].append({"id": box_id, "char": char,
                                            "reason": "already in profile"})
            continue
        try:
            with PIL.Image.open(os.path.join(work_dir, bx["crop"])) as im:
                crop = np.asarray(im.convert("L"), dtype=np.uint8)
        except OSError:
            report["skipped_boxes"].append(
                {"id": box_id, "char": char,
                 "reason": "crop missing: segment the photo again"})
            continue
        box = _em_box(line, i, char)
        sized = np.asarray(PIL.Image.fromarray(crop).resize(
            (box[2] - box[0], box[3] - box[1]), PIL.Image.LANCZOS))
        quality = estimate_quality(sized, box, EM)
        if _char_class(char) != "cjk" and not char.isalnum() and max(
                box[2] - box[0], box[3] - box[1]) < 0.25 * EM:
            quality = min(1.0, quality + 0.3)  # 。，、 are small by nature
        quality *= confidence
        if line.get("low_res"):
            quality = max(0.0, quality - LOW_RES_PENALTY)
        if quality < min_quality:
            report["skipped_boxes"].append(
                {"id": box_id, "char": char, "quality": round(quality, 3),
                 "reason": "quality below min_quality"})
            continue
        # the same ink filed before (this box, or a box of another
        # segmentation covering it) is replaced by this label
        old = [e for e in earlier if e[1] not in added and (
            e[1] in (source, legacy)
            or (e[2] is not None and _same_ink(e[2], where)))]
        for ch_old, src_old, _ in old:
            for k, smp in enumerate(profile.samples(ch_old)):
                if smp.source == src_old:
                    profile.remove(ch_old, k, save=False)
                    break
            report["replaced"] += 1
            if ch_old != char:
                report["relabelled"].append({"box": box_id, "was": ch_old,
                                             "char": char})
        earlier = [e for e in earlier if e not in old]
        sample = profile.add_glyph(char, crop, box, source=source,
                                   quality=quality, save=False)
        added.add(source)
        report["samples"].append({"char": char, "box": box_id,
                                  "file": sample.file,
                                  "em_box": list(sample.box),
                                  "quality": sample.quality})
    learned = False
    if habits:
        ok = {k: v for k, v in spec["lines"].items()
              if report["lines"].get(k, {}).get("status") == "ok"}
        why = {"mismatch": "{chars} chars for {boxes} boxes",
               "forced": "forced: {chars} chars for {boxes} boxes",
               "suspect": "the transcription looks shifted"}
        not_filed = [{"line": k, "reason": why[st["status"]].format(**st)}
                     for k, st in report["lines"].items()
                     if st.get("status") in why]
        report["habits"] = learn_habits(profile, session, ok,
                                        boxes=spec["boxes"], save=False,
                                        skipped=not_filed)
        learned = bool(report["habits"].get("learned"))
    if report["samples"] or report["replaced"] or learned:
        profile.save()
    report["added"] = len(report["samples"])
    if any(ln.get("low_res") for ln in session["lines"]):
        report["warning"] = ("low resolution: the characters are under {} "
                             "px tall, so their samples were filed with "
                             "lower quality".format(MIN_CHAR_PX))
    report["skipped"] = len(report["skipped_boxes"])
    labelled = set(wanted)
    report["unlabelled_boxes"] = sum(
        1 for ln in session["lines"] for bx in ln["boxes"]
        if bx["id"] not in labelled)
    report["profile"] = {"chars": len(profile.chars()),
                         "samples": len(profile)}
    return report


# -- writing habits -----------------------------------------------------------
#: Median gap between the ideographs of a line, x their height, above which
#: the line is a list of characters (a practice page), not running text,
#: and teaches no spacing habits.
LIST_GAP = 0.4
_WORD_MARK = "​"  # a word boundary in Handright text, like a space


def _habit_text(raw) -> str:
    """A line transcription for habits: as :func:`_clean_text`, but a run
    of spaces (or a U+200B word mark) stays as one space, a word
    boundary."""
    from handright._text import is_invisible
    out: List[str] = []
    for c in unicodedata.normalize("NFC", str(raw)):
        if c.isspace() or c == _WORD_MARK:
            if out and out[-1] != " ":
                out.append(" ")
            continue
        cat = unicodedata.category(c)
        if is_invisible(c) or cat[0] == "M":
            continue
        out.append("?" if cat == "Cs" else c)
    return "".join(out).strip()


def _line_gap(line: dict, text: str) -> Optional[float]:
    """Median ink gap between neighbouring ideographs of a word (of the
    whole line when ``text`` marks fewer than two such pairs), x their
    height; None with fewer than three ideographs."""
    from handright import _text
    boxes = [b["bbox"] for b in line["boxes"]]
    chars, starts = [], set()
    for c in text:
        if c == " ":
            starts.add(len(chars))
        else:
            chars.append(c)
    cjk = [_text.is_cjk(c) and c not in _text.CJK_PUNCTUATION
           for c in chars]
    heights = [b[3] - b[1] for b, k in zip(boxes, cjk) if k]
    if len(heights) < 3:
        return None
    h = max(float(np.median(heights)), 1.0)
    pairs = [i for i in range(1, len(chars)) if cjk[i] and cjk[i - 1]]
    inner = [i for i in pairs if i not in starts]
    gaps = [(boxes[i][0] - boxes[i - 1][2]) / h
            for i in (inner if len(inner) >= 2 else pairs)]
    return float(np.median(gaps)) if gaps else None


def _overlap(a: Optional[Sequence[int]], b: Sequence[int]) -> float:
    """Intersection over union of two boxes."""
    if not a:
        return 0.0
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
             - iw * ih)
    return iw * ih / float(max(union, 1))


def _line_order(line_id: str) -> Tuple[int, str]:
    m = _ID_RE.match(line_id)
    return (int(m.group(1)) if m else 1 << 30, line_id)


def combine_habits(pages: Dict[str, dict]) -> Tuple[dict, int]:
    """Habits of all photos (``profile.habits()["pages"]``) and their total
    weight: each value averaged over the photos that measured it, weighted
    by the gaps (spacing) or characters (the rest) it came from; the
    alignment most characters had."""
    from handright.hand.habits import _KEYS
    basis = {"gap": "gaps", "gap_sd": "gaps", "word_gap": "word_gaps",
             "word_gap_sd": "word_gaps"}
    out: Dict[str, Any] = {}
    for k in _KEYS:
        num = den = 0.0
        votes: Dict[str, float] = {}
        for key in sorted(pages):
            page = pages[key]
            v = (page.get("habits") or {}).get(k)
            w = float(page.get(basis.get(k, "chars"))
                      or page.get("chars") or 0)
            if isinstance(v, str):
                votes[v] = votes.get(v, 0.0) + max(w, 1.0)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and w > 0:
                num += v * w
                den += w
        if votes:
            out[k] = max(sorted(votes), key=lambda s: votes[s])
        else:
            out[k] = round(num / den, 4) if den else None
    return out, int(sum(int(p.get("chars") or 0) for p in pages.values()))


def _habit_pages(profile: HandProfile) -> Dict[str, dict]:
    """The photos habits were learned from; habits learned some other way
    (:func:`handright.hand.habits.learn`) count as one page."""
    from handright.hand.habits import _KEYS
    stored = profile.habits()
    pages = {k: dict(v) for k, v in (stored.get("pages") or {}).items()}
    if not pages and any(stored.get(k) is not None for k in _KEYS):
        pages["earlier"] = {"source": "learned earlier", "lines": {},
                            "chars": profile.raw_habits_weight(),
                            "habits": {k: stored.get(k) for k in _KEYS}}
    return pages


def _store_habits(profile: HandProfile, pages: Dict[str, dict],
                  save: bool) -> dict:
    if not pages:
        profile.set_habits(None, save=save)
        return {}
    combined, weight = combine_habits(pages)
    profile.set_habits(dict(combined, pages=pages), weight, save=save)
    return combined


def forget_habits(profile, source: Optional[str] = None, *,
                  save: bool = True) -> List[str]:
    """Drop learned habits: all of them, or those of the photos whose
    source (``name@sha``, as listed by the ``habits`` command) contains
    ``source``. Returns the sources dropped."""
    if not isinstance(profile, HandProfile):
        profile = HandProfile(profile)
    pages = _habit_pages(profile)
    gone = [k for k in sorted(pages) if source is None
            or source in str(pages[k].get("source", "")) or source == k]
    sources = [str(pages.pop(k).get("source") or k) for k in gone]
    if gone or source is None:
        _store_habits(profile, pages, save)
    return sources


def learn_habits(profile, session_or_path, lines: Dict[str, str], *,
                 boxes: Optional[Dict[str, str]] = None, save: bool = True,
                 skipped: Sequence[dict] = ()) -> dict:
    """Learn the writer's habits (:mod:`handright.hand.habits`) from
    transcribed lines of a session: how far apart they write characters
    and, where ``lines`` put a space between words, words; how much their
    characters vary in size, how their baseline wanders and how far apart
    their lines are.

    Each photo is measured as a whole and kept apart in
    ``profile.habits()["pages"]``, so labelling it again re-measures it
    (with its lines labelled before; a line labelled again without spaces
    keeps its earlier word breaks) instead of counting it twice; the
    stored habits combine all photos (:func:`combine_habits`). Lines whose
    ideographs stand apart like a list (median gap inside words over
    :data:`LIST_GAP` of their height) are skipped. ``boxes`` are per-box
    corrections (``{"L1-3": "天"}``); ``skipped`` lists lines the caller
    already left out, with reasons. Returns a JSON-serialisable report.
    """
    from handright.hand import habits as _habits
    if not isinstance(profile, HandProfile):
        profile = HandProfile(profile)
    session = load_session(session_or_path)
    by_id = {ln["id"]: ln for ln in session["lines"]}
    fixes = {_key(k): v for k, v in (boxes or {}).items()}
    skip = [dict(s) for s in skipped]
    texts: Dict[str, str] = {}
    for key, raw in lines.items():
        line_id = _key(key)
        line = by_id.get(line_id)
        text = _habit_text(raw)
        if not text:
            continue
        if line is None:
            skip.append({"line": line_id, "reason": "no such line"})
            continue
        spots = [i for i, c in enumerate(text) if c != " "]
        if len(spots) != len(line["boxes"]):
            skip.append({"line": line_id, "reason": "{} chars for {} boxes"
                         .format(len(spots), len(line["boxes"]))})
            continue
        chars = list(text)
        for i, bx in enumerate(line["boxes"]):
            if bx["id"] in fixes:
                ch = _clean_text(fixes[bx["id"]])
                chars[spots[i]] = ch if len(ch) == 1 and ch not in UNKNOWN \
                    else "?"
        text = "".join(chars)
        gap = _line_gap(line, text)
        if gap is None:
            skip.append({"line": line_id,
                         "reason": "fewer than 3 Chinese characters"})
        elif gap > LIST_GAP:
            skip.append({"line": line_id, "reason": "characters spaced out "
                         "like a list (median gap {:.2f} of their height), "
                         "not running text".format(gap)})
        else:
            texts[line_id] = text
    name = session.get("source") or os.path.basename(
        str(session.get("image", "image")))
    sha = (session.get("image_sha1") or "")[:10]
    key, source = (sha or name), name + ("@" + sha if sha else "")
    report: Dict[str, Any] = {"learned": False, "source": source,
                              "skipped": skip}
    if not texts:
        report["reason"] = "no labelled line of running text to learn from"
        return report
    pages = _habit_pages(profile)
    old = pages.get(key) or {}
    entries: Dict[str, dict] = {}
    for line_id, e in (old.get("lines") or {}).items():
        line = by_id.get(line_id)  # still the same line of this photo?
        if line is not None and line_id not in texts and _overlap(
                e.get("bbox"), _photo_bbox(session, line["bbox"])) >= 0.7:
            entries[line_id] = dict(e)
    for line_id, text in texts.items():
        bbox = _photo_bbox(session, by_id[line_id]["bbox"])
        was = (old.get("lines") or {}).get(line_id) or {}
        if " " not in text and " " in was.get("text", "") \
                and was["text"].replace(" ", "") == text \
                and _overlap(was.get("bbox"), bbox) >= 0.7:
            text = was["text"]  # relabelled without the word breaks
        entries[line_id] = {"text": text, "bbox": bbox}
    rep = _habits.measure(session, {k: e["text"]
                                    for k, e in entries.items()})
    if not rep.get("ok"):
        report["reason"] = rep.get("error", "nothing measured")
        return report
    used = sorted(rep["lines"], key=_line_order)
    pages[key] = {"source": source,
                  "lines": {k: entries[k] for k in used},
                  "chars": rep["samples"]["chars"],
                  "gaps": rep["samples"]["gaps"],
                  "word_gaps": rep["samples"]["word_gaps"],
                  "habits": rep["habits"]}
    combined = _store_habits(profile, pages, save)
    notes = []
    if old:
        notes.append("this photo was learned before: it was measured again "
                     "with all its labelled lines, not counted twice")
    if not rep["samples"]["word_gaps"]:
        notes.append("no spaces between words: word spacing was not "
                     "measured (label the lines again with a space between "
                     "words to learn it)")
    report.update({
        "learned": True, "lines": used,
        "new_lines": sorted(texts, key=_line_order),
        "measured": rep["samples"], "photo": rep["habits"],
        "habits": combined, "photos": len(pages),
        "weight": profile.raw_habits_weight(), "notes": notes})
    return report

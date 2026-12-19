# coding: utf-8
"""Glyph analysis: distance fields, skeletons, groups and font calibration.

Everything here is derived once per unique glyph (or once per font) and
cached, so per-occurrence rendering only samples precomputed fields.

* Pen fields: the signed distance to the outline ``S``, the distance to the
  skeleton ``d_sk`` and the local stroke half-width ``hw`` of every
  component. They let the renderer redraw a font glyph with a physical pen
  of constant width instead of warping its coverage mask.
* Adjacency groups: components whose dilated masks overlap move together,
  so the corners of 口 do not fall apart.
* Font calibration: ink height, the font's own rise of horizontal strokes,
  its own size-versus-complexity slope and its native stroke width, so the
  writer model only adds the residual on top of what the font already does.
"""
import math
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageFilter

from handright import _fonts

try:  # OpenCV comes with Augraphy; keep a numpy fallback all the same
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class PenField(NamedTuple):
    sdf: np.ndarray  # signed distance to the outline, > 0 inside (px)
    hw: np.ndarray  # local half-width of the nearest stroke (px)
    dsk: np.ndarray  # distance to the skeleton (px)
    x0: float  # crop origin relative to the glyph anchor (hi-res px)
    y0: float
    dend: np.ndarray  # distance to the nearest stroke END tip (px)


def _stroke_ends(skel: np.ndarray, reach: float) -> np.ndarray:
    """Skeleton endpoints where the pen *arrives* (spec IC3).

    The inward direction v from an endpoint along its stroke tells the
    writing direction: Chinese strokes run left to right and top to bottom,
    so an endpoint is a START when v points right/down (v . (1, 1.5) > 0)
    and an END otherwise: the right end of 横, the bottom of 竖, the tails
    of 撇 and 捺. (提 is misclassified, which is acceptable.)
    """
    pad = np.pad(skel, 1)
    neighbours = sum(np.roll(np.roll(pad, dy, 0), dx, 1)
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                     if dy or dx)[1:-1, 1:-1]
    ends = np.zeros_like(skel)
    ys, xs = np.nonzero(skel & (neighbours == 1))
    if ys.size == 0:
        return ends
    sy, sx = np.nonzero(skel)
    r2 = reach * reach
    for y, x in zip(ys.tolist(), xs.tolist()):
        d2 = (sy - y) ** 2 + (sx - x) ** 2
        near = (d2 <= r2) & (d2 > 0)
        if near.sum() < 3:
            continue  # a dot or a tiny spur: leave it alone
        vx = float(sx[near].mean() - x)
        vy = float(sy[near].mean() - y)
        if vx + 1.5 * vy <= 0:
            ends[y, x] = True
    return ends


def _edt(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance of every True pixel to the nearest False one."""
    if cv2 is not None:
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)
    return _edt_numpy(mask)


def _edt_numpy(mask: np.ndarray) -> np.ndarray:  # pragma: no cover
    h, w = mask.shape
    big = float(h + w)
    idx = np.arange(w, dtype=np.float32)
    f = np.full(mask.shape, big, dtype=np.float32)
    for y in range(h):
        row = mask[y]
        if not row.any():
            f[y] = 0
            continue
        last = np.maximum.accumulate(np.where(~row, idx, -big))
        nxt = np.minimum.accumulate(np.where(~row, idx, 2 * big)[::-1])[::-1]
        f[y] = np.minimum(idx - last, nxt - idx)
    f2 = f * f
    best = f2.copy()
    for dy in range(1, h):
        best[dy:] = np.minimum(best[dy:], f2[:-dy] + dy * dy)
        best[:-dy] = np.minimum(best[:-dy], f2[dy:] + dy * dy)
    return np.sqrt(best)


def _skeleton(mask: np.ndarray) -> np.ndarray:
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask)
    except ImportError:  # pragma: no cover
        return _zhang_suen(mask)


def _zhang_suen(mask: np.ndarray) -> np.ndarray:  # pragma: no cover
    img = np.pad(mask.astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in range(2):
            p = img
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],
                 p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            b = sum(x.astype(np.int32) for x in n)
            ring = n + [n[0]]
            a = sum(((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.int32)
                    for i in range(8))
            c = p[1:-1, 1:-1] == 1
            if step == 0:
                cond = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                cond = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            kill = c & (b >= 2) & (b <= 6) & (a == 1) & cond
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


def principal_angles(bitmap: _fonts.GlyphBitmap) -> Tuple[float, ...]:
    """Principal axis of each connected stroke, weighted by ink coverage."""
    if "angles" not in bitmap.cache:
        angles = []
        for comp in bitmap.components:
            y, x = np.nonzero(comp.mask)
            weights = comp.mask[y, x].astype(float)
            x = x - np.average(x, weights=weights)
            y = y - np.average(y, weights=weights)
            xy = weights @ (x * y)
            diff = weights @ (x * x - y * y)
            angles.append(0.5 * math.atan2(2 * xy, diff))
        bitmap.cache["angles"] = tuple(angles)
    return bitmap.cache["angles"]


def pen_fields(bitmap: _fonts.GlyphBitmap, band: int
               ) -> Tuple[PenField, ...]:
    """Distance fields of every component, padded by ``band`` pixels so a
    thicker pen can grow beyond the original ink."""
    cache = bitmap.cache
    key = ("pen", band)
    found = cache.get(key)
    if found is not None:
        return found
    out = []
    for comp in bitmap.components:
        mask = np.pad(comp.mask, band)
        alpha = mask.astype(np.float32) / 255.0
        inside = mask >= 128
        if not inside.any():
            inside = mask == mask.max()
        edt_in = _edt(inside)
        edt_out = _edt(~inside)
        sdf = np.where(inside, edt_in - 0.5, 0.5 - edt_out)
        edge = (alpha > 0) & (alpha < 1)
        sdf = np.where(edge, sdf + (alpha - 0.5), sdf).astype(np.float32)
        skel = _skeleton(inside) & (edt_in > 0.5)
        if not skel.any():
            skel = edt_in >= edt_in.max()
        if cv2 is not None:
            dsk, labels = cv2.distanceTransformWithLabels(
                (~skel).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5,
                labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(skel)
            # labels count zero pixels in row-major order starting at 1
            values = np.zeros(int(labels.max()) + 1, dtype=np.float32)
            order = np.argsort(ys * skel.shape[1] + xs)
            values[1:len(order) + 1] = edt_in[ys[order], xs[order]]
            hw = values[labels]
        else:  # pragma: no cover
            dsk = _edt(~skel)
            hw = np.full(mask.shape, float(np.median(edt_in[skel])),
                         dtype=np.float32)
        reach = max(3.0, 2.5 * float(np.median(edt_in[skel])))
        ends = _stroke_ends(skel, reach)
        dend = (_edt(~ends) if ends.any()
                else np.full(mask.shape, 1e4, dtype=np.float32))
        out.append(PenField(sdf, np.maximum(hw, 0.5).astype(np.float32),
                            dsk.astype(np.float32), comp.x0 - band,
                            comp.y0 - band, dend.astype(np.float32)))
    found = tuple(out)
    cache[key] = found
    return found


def groups(bitmap: _fonts.GlyphBitmap, stroke: float
           ) -> Tuple[Tuple[int, ...], Tuple[Tuple[float, float], ...]]:
    """Adjacency groups of components and the pivot of every group.

    Two components are adjacent when their masks, dilated by about 0.6 of
    the stroke width, overlap; a group pivots on the centroid of those
    contact areas (or on its own centre when it has a single member).
    """
    cache = bitmap.cache
    found = cache.get("groups")
    if found is not None:
        return found
    comps = bitmap.components
    n = len(comps)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    radius = max(int(round(0.6 * stroke)), 1)
    contacts: Dict[int, List[Tuple[float, float, float]]] = {}
    boxes = [(c.x0, c.y0, c.x0 + c.mask.shape[1], c.y0 + c.mask.shape[0])
             for c in comps]
    dilated: Dict[int, Tuple[np.ndarray, float, float]] = {}

    def grown(i):
        if i not in dilated:
            padded = np.pad(comps[i].mask, radius)
            if cv2 is not None:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
                m = cv2.dilate(padded, kernel)
            else:  # pragma: no cover
                m = np.asarray(PIL.Image.fromarray(padded).filter(
                    PIL.ImageFilter.MaxFilter(2 * radius + 1)))
            # whole pixels: fractional origins (hand samples) would slice
            # the two masks to sizes one pixel apart
            dilated[i] = (m > 64, int(round(comps[i].x0)) - radius,
                          int(round(comps[i].y0)) - radius)
        return dilated[i]

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if (a[0] - 2 * radius > b[2] or b[0] - 2 * radius > a[2]
                    or a[1] - 2 * radius > b[3] or b[1] - 2 * radius > a[3]):
                continue
            mi, xi, yi = grown(i)
            mj, xj, yj = grown(j)
            x0 = max(xi, xj)
            y0 = max(yi, yj)
            x1 = min(xi + mi.shape[1], xj + mj.shape[1])
            y1 = min(yi + mi.shape[0], yj + mj.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            si = mi[int(y0 - yi):int(y1 - yi), int(x0 - xi):int(x1 - xi)]
            sj = mj[int(y0 - yj):int(y1 - yj), int(x0 - xj):int(x1 - xj)]
            both = si & sj
            if not both.any():
                continue
            ys, xs = np.nonzero(both)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
            contacts.setdefault(i, []).append(
                (x0 + xs.mean(), y0 + ys.mean(), float(ys.size)))
    ids = [find(i) for i in range(n)]
    remap: Dict[int, int] = {}
    group_ids = tuple(remap.setdefault(g, len(remap)) for g in ids)
    pivots = []
    for g in range(len(remap)):
        members = [i for i in range(n) if group_ids[i] == g]
        pts = [p for i in members for p in contacts.get(i, ())]
        if pts:
            w = np.array([p[2] for p in pts])
            px = float(np.dot([p[0] for p in pts], w) / w.sum())
            py = float(np.dot([p[1] for p in pts], w) / w.sum())
        else:
            px = float(np.mean([comps[i].cx for i in members]))
            py = float(np.mean([comps[i].cy for i in members]))
        pivots.append((px, py))
    found = (group_ids, tuple(pivots))
    cache["groups"] = found
    return found


class Calibration(NamedTuple):
    """What a glyph source already does on its own, in page px at the
    template's font size (``supersample`` removed)."""
    h: float  # median CJK ink height
    bottom: float  # median CJK ink bottom relative to the baseline
    center: float  # median CJK ink centre relative to the baseline
    hw: float  # median stroke half-width
    rise: float  # built-in rise of horizontal strokes, rad (uphill > 0)
    slant: float  # built-in slant, shear factor
    k: float  # slope of log(size) against log(complexity)
    c_med: float  # median complexity
    size_cv: float


_REFERENCE = ("的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得"
              "就那要下以生会自着去之过家学对可里后小么心多天而能好都然没日于起"
              "还发成事只作当想看文无开手十用主行方又如前所本见经头面公同三已老"
              "从动两长知民样现分将外但身些与高意进把法此实回二理美点月明")
_calibrations: Dict[tuple, Optional[Calibration]] = {}


def complexity(bitmap: _fonts.GlyphBitmap, hw: float, em: float) -> float:
    """Stroke length per em: ink area over pen width."""
    return bitmap.ink / max(2.0 * hw, 1e-6) / max(em, 1e-6)


def _box(field: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    c = np.cumsum(np.pad(field, ((r + 1, r), (0, 0))), axis=0)
    field = (c[k:] - c[:-k]) / k
    c = np.cumsum(np.pad(field, ((0, 0), (r + 1, r))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


def _rise(alpha: np.ndarray) -> Optional[Tuple[float, float]]:
    """Angle of near-horizontal strokes, uphill > 0, from the smoothed
    structure tensor (per-pixel gradients of a slightly sloped edge are
    mostly exactly vertical, so they must be pooled over a window)."""
    a = alpha.astype(np.float32) / 255.0
    gy, gx = np.gradient(a)
    r = 3
    jxx = _box(gx * gx, r)
    jyy = _box(gy * gy, r)
    jxy = _box(gx * gy, r)
    phi = 0.5 * np.arctan2(2.0 * jxy, jyy - jxx)
    energy = jxx + jyy
    coherence = np.sqrt((jyy - jxx) ** 2 + 4 * jxy ** 2) / np.maximum(
        energy, 1e-6)
    sel = (np.abs(phi) < math.radians(20)) & (energy > 0.01) & (
        coherence > 0.6)
    if sel.sum() < 20:
        return None
    weight = (energy * coherence)[sel]
    # gradients point into the ink on one edge and out on the other; the
    # tensor is sign-free, so phi is the stroke angle itself
    return float(np.average(phi[sel], weights=weight)), float(weight.sum())


def calibrate(state, supersample: int) -> Optional[Calibration]:
    key = (state.key, state.size, supersample)
    if key in _calibrations:
        return _calibrations[key]
    from handright.hand.profile import _slant, _stroke_width
    ss = float(supersample)
    heights, bottoms, centers, widths, rises, slants = [], [], [], [], [], []
    logc, logd = [], []
    bitmaps = []
    for ch in _REFERENCE:
        if not _fonts.has_glyph(state, ch):
            continue
        bm = _fonts.glyph(state, ch, supersample)
        if bm.empty or bm.height < 4:
            continue
        bitmaps.append(bm)
        heights.append(bm.height / ss)
        bottoms.append((bm.oy + bm.height) / ss)
        centers.append((bm.oy + bm.height / 2.0) / ss)
        alpha = _alpha(bm)
        sw = _stroke_width(alpha)
        if sw is not None:
            widths.append(sw / 2.0 / ss)
        r = _rise(alpha)
        if r is not None:
            rises.append(r[0])
        sl = _slant(alpha)
        if sl is not None:
            slants.append(sl)
        if len(bitmaps) >= 60:
            break
    if len(heights) < 5 or not widths:
        _calibrations[key] = None
        return None
    hw = float(np.median(widths))
    em = state.size
    for bm in bitmaps:
        c = complexity(bm, hw * ss, em * ss)
        if c > 0:
            logc.append(math.log(c))
            logd.append(math.log(math.hypot(bm.width, bm.height)))
    k = float(np.polyfit(logc, logd, 1)[0]) if len(logc) >= 5 else 0.0
    result = Calibration(
        h=float(np.median(heights)), bottom=float(np.median(bottoms)),
        center=float(np.median(centers)), hw=hw,
        rise=float(np.clip(np.median(rises), math.radians(-2),
                           math.radians(8))) if rises else 0.0,
        slant=float(np.median(slants)) if slants else 0.0,
        k=k, c_med=float(math.exp(np.median(logc))) if logc else 1.0,
        size_cv=float(np.std(heights) / max(np.mean(heights), 1e-6)))
    _calibrations[key] = result
    return result


def _alpha(bitmap: _fonts.GlyphBitmap) -> np.ndarray:
    """Reassemble a glyph's coverage from its components."""
    out = np.zeros((bitmap.height, bitmap.width), dtype=np.uint8)
    for c in bitmap.components:
        y0 = int(round(c.y0 - bitmap.oy))
        x0 = int(round(c.x0 - bitmap.ox))
        h, w = c.mask.shape
        region = out[y0:y0 + h, x0:x0 + w]
        np.maximum(region, c.mask[:region.shape[0], :region.shape[1]],
                   out=region)
    return out

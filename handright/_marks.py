# coding: utf-8
"""Procedural pen marks: punctuation, dashes, strike-outs and carets.

Font punctuation is a tell. The same 。 is a closed, perfect circle every
eight characters, ——/…… made from two glyphs leave a gap in the middle, and
strikes drawn with ``ImageDraw`` stair-step and ignore the ink model. These
marks are drawn with the same physical pen as the glyphs instead (IC5): a
round nib swept along a polyline whose half-width and ink density change
per vertex, so a mark has a pressed start, a lifted end and darker ink where
the pen passes over the same paper twice.

Every renderer returns ``(coverage, depth, x0, y0)``: float32 arrays for a
tight box whose top-left pixel is at integer page coordinates ``(x0, y0)``,
coverage in 0..1 and depth = coverage x density, summed where the path
crosses itself. That is what ``_render._accumulate`` consumes. Coordinates
are page pixels, y down; pixel ``(i, j)`` covers ``[i, i+1) x [j, j+1)``.
Angles in the shape code are degrees, counter-clockwise from +x as seen on
the page (90 = up). All randomness comes from the generator passed in.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Layers = Tuple[np.ndarray, np.ndarray, int, int]
# points (n, 2), half-widths (n,), densities (n,)
Stroke = Tuple[np.ndarray, np.ndarray, np.ndarray]

MARKS = frozenset(("。", "，", "、", "．", "：", "；", "“", "”", "‘", "’",
                   "—", "——", "…", "……"))
STRIKES = ("line", "double", "scribble", "cross", "slash")
_STRIKE_WEIGHTS = {"line": 0.35, "double": 0.2, "scribble": 0.25,
                   "cross": 0.1, "slash": 0.1}

_SUPERSAMPLE = 4
_BUDGET = 1 << 15  # pixel-segment pairs evaluated in one numpy call
_MAX_GROUP = 16  # segments per call
_SMALL = 1 << 12  # runs this cheap are never split
_SLACK = 3.0  # allowed union-box waste of a run
_STROKE_GAP = 1e3  # arc length between pen lifts (> any overlap gap)
_MIN_HW = 0.6  # hairline floor, px (golden rule 4)
_HW_KNEE = 1.05  # mark half-widths ease into the cap above this x pen_hw
_HW_CAP = 1.15  # and never exceed it (IC5, golden rule 4)
_RHO_MIN = 0.85  # lightest lift, x density (glyph strokes go as low)
_SCRIBBLE_SS = 1  # the distance-field ramp already antialiases the legs
_FLAT = 0.35  # boxes flatter than this x h get a taller strike frame
_THIN = 0.2  # boxes this flat are one stroke: a strike must cross it
_NONE = np.float32(-1e9)

# anchors as fractions of the slot, by mark class (LY9)
_ANCHORS = {
    "zh-CN": {"stop": (0.25, 0.82), "colon": (0.30, 0.55),
              "open": (0.72, 0.15), "close": (0.28, 0.15),
              "line": (0.5, 0.5)},
    "zh-TW": {"stop": (0.5, 0.5), "colon": (0.5, 0.5),
              "open": (0.72, 0.15), "close": (0.28, 0.15),
              "line": (0.5, 0.5)},
}
_CLASS = {"。": "stop", "，": "stop", "、": "stop", "．": "stop",
          "：": "colon", "；": "colon", "“": "open", "‘": "open",
          "”": "close", "’": "close", "—": "line", "——": "line",
          "…": "line", "……": "line"}


# -- the pen ----------------------------------------------------------------

def pen_path(points, half_widths, density=None, *,
             supersample: int = _SUPERSAMPLE, edge: float = 1.0) -> Layers:
    """Sweep a round nib along a polyline.

    ``points`` is (N, 2) page px (N == 1 draws a dot); ``half_widths`` and
    ``density`` are scalars or one value per point, interpolated along the
    path. The stroke is the union of capsules, evaluated as a signed
    distance field and antialiased over about ``edge`` output px
    (``supersample`` sub-samples per axis refine the edge pixels). Where the
    path comes back over itself depth adds, so a 。 that closes on itself or
    a scribble gets darker, like real ink.
    """
    return _render([_stroke(points, half_widths, density)], supersample,
                   edge)


def _stroke(points, half_widths, density=None) -> Stroke:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1 and pts.size == 2:
        pts = pts[None]
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("pen path points must be (N, 2), got shape {}"
                         .format(pts.shape))
    n = len(pts)
    if n == 0:
        raise ValueError("a pen path needs at least one point")
    if not np.all(np.isfinite(pts)):
        raise ValueError("pen path points must be finite")
    hw = np.asarray(half_widths, dtype=np.float64)
    if not np.all(np.isfinite(hw)):
        raise ValueError("pen half-widths must be finite")
    hw = np.maximum(np.broadcast_to(hw, (n,)), 0.0)
    if density is None:
        rho = np.ones(n)
    else:
        rho = np.asarray(density, dtype=np.float64)
        if not np.all(np.isfinite(rho)) or np.any(rho < 0.0):
            raise ValueError("ink density must be finite and >= 0")
        rho = np.broadcast_to(rho, (n,))
    return pts, hw, rho


def _real(name: str, value, lo: Optional[float] = None) -> float:
    """``value`` as a float, which must be finite (and >= ``lo``)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a number, got {!r}".format(name, value))
    if not math.isfinite(v) or (lo is not None and v < lo):
        raise ValueError("{} must be finite{}, got {!r}".format(
            name, "" if lo is None else " and >= {:g}".format(lo), value))
    return v


def _quad(name: str, box) -> Tuple[float, float, float, float]:
    """A finite ``(x0, y0, x1, y1)`` box with x0 <= x1 and y0 <= y1."""
    try:
        values = [float(v) for v in box]
    except (TypeError, ValueError):
        raise ValueError("{} must be (x0, y0, x1, y1), got {!r}".format(
            name, box))
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("{} must be 4 finite numbers, got {!r}".format(
            name, box))
    x0, y0, x1, y1 = values
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _field(seg, X, Y):
    """Signed distance (> 0 inside) and segment parameter of every segment
    in ``seg`` at sample positions ``X``/``Y`` (broadcastable)."""
    ax, ay, dx, dy, inv, ha, dh = seg
    px = X - ax
    py = Y - ay
    t = px * dx + py * dy
    t *= inv
    np.clip(t, 0.0, 1.0, out=t)
    ex = px - t * dx
    ey = py - t * dy
    ex *= ex
    ey *= ey
    ex += ey
    np.sqrt(ex, out=ex)
    s = t * dh
    s += ha
    s -= ex
    return s, t


def _groups(bx0, by0, bx1, by1) -> List[Tuple[int, int, int, int, int, int]]:
    """Runs of consecutive segments evaluated together over their union box.

    A run grows while the work stays under ``_BUDGET`` pixel-segment pairs
    and the union box is not much larger than the segments' own boxes (a
    loop or a long zig-zag would otherwise evaluate mostly empty pairs);
    small runs are always allowed, since numpy call overhead dominates.
    """
    out = []
    n = len(bx0)
    i = 0
    while i < n:
        gx0, gy0, gx1, gy1 = bx0[i], by0[i], bx1[i], by1[i]
        own = (gx1 - gx0) * (gy1 - gy0)
        j = i + 1
        while j < n and j - i < _MAX_GROUP:
            nx0 = min(gx0, bx0[j])
            ny0 = min(gy0, by0[j])
            nx1 = max(gx1, bx1[j])
            ny1 = max(gy1, by1[j])
            area = (nx1 - nx0) * (ny1 - ny0)
            cost = (j - i + 1) * area
            own_j = own + (bx1[j] - bx0[j]) * (by1[j] - by0[j])
            if cost > _BUDGET or (cost > _SMALL and cost > _SLACK * own_j):
                break
            gx0, gy0, gx1, gy1, own = nx0, ny0, nx1, ny1, own_j
            j += 1
        out.append((i, j, gx0, gy0, gx1, gy1))
        i = j
    return out


def _render(strokes: Sequence[Stroke], supersample: int = _SUPERSAMPLE,
            edge: float = 1.0) -> Layers:
    """Coverage and depth of several pen strokes (pen lifted in between)."""
    a_list, b_list, ha_list, hb_list = [], [], [], []
    ra_list, rb_list, arc_list = [], [], []
    offset = 0.0
    for pts, hw, rho in strokes:
        if len(pts) == 1:
            pts = np.repeat(pts, 2, axis=0)
            hw = np.repeat(hw, 2)
            rho = np.repeat(rho, 2)
        step = np.hypot(*(pts[1:] - pts[:-1]).T)
        arc = offset + np.concatenate(([0.0], np.cumsum(step)))
        a_list.append(pts[:-1])
        b_list.append(pts[1:])
        ha_list.append(hw[:-1])
        hb_list.append(hw[1:])
        ra_list.append(rho[:-1])
        rb_list.append(rho[1:])
        arc_list.append(arc[:-1])
        offset = arc[-1] + _STROKE_GAP
    a = np.concatenate(a_list)
    b = np.concatenate(b_list)
    ha = np.concatenate(ha_list)
    hb = np.concatenate(hb_list)
    ra = np.concatenate(ra_list)
    rb = np.concatenate(rb_list)
    arc0 = np.concatenate(arc_list)
    edge = max(float(edge), 1e-3)
    ss = max(int(supersample), 1)
    # sub-sample ramp: box filtering already spreads an edge over ~1 px
    ramp = edge if ss == 1 else max(edge - 1.0, 0.0) + 1.0 / ss
    # a pixel whose centre is more than ``band`` px inside (outside) the
    # stroke has every sub-sample fully in (out); S is Lipschitz <= 1.25
    band = 0.5 * ramp + (0.5 - 0.5 / ss) * math.sqrt(2.0) * 1.25
    hw_max = float(max(ha.max(), hb.max()))
    margin = hw_max + band + 1.0
    both = np.concatenate((a, b))
    x0 = int(math.floor(both[:, 0].min() - margin))
    y0 = int(math.floor(both[:, 1].min() - margin))
    width = int(math.ceil(both[:, 0].max() + margin)) - x0 + 1
    height = int(math.ceil(both[:, 1].max() + margin)) - y0 + 1
    # canvas-relative float32 geometry
    f32 = np.float32
    d = b - a
    l2 = (d * d).sum(axis=1)
    seglen = np.sqrt(l2)
    inv = np.where(l2 > 1e-12, 1.0 / np.maximum(l2, 1e-12), 0.0)
    ax = a[:, 0] - x0
    ay = a[:, 1] - y0
    geo = np.stack([ax, ay, d[:, 0], d[:, 1], inv, ha, hb - ha]).astype(f32)
    reach = np.maximum(ha, hb) + band + 1.0
    lo_x = np.minimum(ax, ax + d[:, 0]) - reach
    hi_x = np.maximum(ax, ax + d[:, 0]) + reach
    lo_y = np.minimum(ay, ay + d[:, 1]) - reach
    hi_y = np.maximum(ay, ay + d[:, 1]) + reach
    bx0 = np.clip(np.floor(lo_x), 0, width).astype(int).tolist()
    bx1 = np.clip(np.ceil(hi_x) + 1, 0, width).astype(int).tolist()
    by0 = np.clip(np.floor(lo_y), 0, height).astype(int).tolist()
    by1 = np.clip(np.ceil(hi_y) + 1, 0, height).astype(int).tolist()
    groups = _groups(bx0, by0, bx1, by1)
    xs = np.arange(width, dtype=f32) + f32(0.5)
    ys = np.arange(height, dtype=f32) + f32(0.5)

    def seg_of(i, j):
        return tuple(geo[k, i:j, None, None] for k in range(7))

    def param(idx):
        # segment parameter of every pixel centre on its segment ``idx``
        # (gathered once per canvas, not per group: numpy call overhead
        # dominates a scribble's many small groups)
        ax, ay, dx, dy, inv = (geo[k][idx] for k in range(5))
        t = (xs[None, :] - ax) * dx
        t += (ys[:, None] - ay) * dy
        t *= inv
        return np.clip(t, 0.0, 1.0, out=t)

    best = np.full((height, width), _NONE, dtype=f32)
    best_i = np.zeros((height, width), dtype=np.intp)
    cache = []
    for i, j, gx0, gy0, gx1, gy1 in groups:
        if gx1 <= gx0 or gy1 <= gy0:
            continue
        seg = seg_of(i, j)
        s, t = _field(seg, xs[None, gx0:gx1], ys[gy0:gy1, None])
        sm = s.max(axis=0)
        view = best[gy0:gy1, gx0:gx1]
        upd = sm > view
        np.copyto(view, sm, where=upd)
        np.copyto(best_i[gy0:gy1, gx0:gx1], s.argmax(axis=0) + i, where=upd)
        cache.append((i, j, gx0, gy0, gx1, gy1, seg, s, t))
    best_t = param(best_i)
    seglen32 = seglen.astype(f32)
    arc32 = arc0.astype(f32)
    dr = rb - ra
    rho_best = (ra[best_i] + best_t * dr[best_i]).astype(f32)

    # second pass: where the path comes back over itself (a later stroke,
    # or a part of the same stroke far away along it), depth adds
    far_c = None
    total = offset - _STROKE_GAP
    gap = 3.0 * hw_max + 1.0
    if len(strokes) > 1 or total > gap:
        arc_best = arc32[best_i] + best_t * seglen32[best_i]
        far = np.full((height, width), _NONE, dtype=f32)
        far_i = np.zeros((height, width), dtype=np.intp)
        for i, j, gx0, gy0, gx1, gy1, seg, s, t in cache:
            arc = arc32[i:j, None, None] + t * seglen32[i:j, None, None]
            mask = np.abs(arc - arc_best[None, gy0:gy1, gx0:gx1]) > gap
            if not mask.any():
                continue
            sf = np.where(mask, s, _NONE)
            sm = sf.max(axis=0)
            view = far[gy0:gy1, gx0:gx1]
            upd = sm > view
            if not upd.any():
                continue
            np.copyto(view, sm, where=upd)
            np.copyto(far_i[gy0:gy1, gx0:gx1], sf.argmax(axis=0) + i,
                      where=upd)
        if (far > -band).any():
            far_c = np.clip(far * f32(1.0 / edge) + f32(0.5), 0.0, 1.0)
            rho_far = (ra[far_i] + param(far_i) * dr[far_i]).astype(f32)

    if ss == 1:
        coverage = np.clip(best * f32(1.0 / edge) + f32(0.5), 0.0, 1.0)
    else:
        coverage = (best >= band).astype(f32)
        jj, ii = np.nonzero((best > -band) & (best < band))
        if ii.size:
            off = (np.arange(ss, dtype=f32) + f32(0.5)) / f32(ss) - f32(0.5)
            ox = np.tile(off, ss)[None, :]
            oy = np.repeat(off, ss)[None, :]
            sub = np.full((ii.size, ss * ss), _NONE, dtype=f32)
            px = ii.astype(f32)[:, None] + f32(0.5) + ox
            py = jj.astype(f32)[:, None] + f32(0.5) + oy
            for i, j, gx0, gy0, gx1, gy1, seg, _, _ in cache:
                idx = np.flatnonzero((ii >= gx0) & (ii < gx1)
                                     & (jj >= gy0) & (jj < gy1))
                if not idx.size:
                    continue
                s, _ = _field(seg, px[idx][None], py[idx][None])
                sub[idx] = np.maximum(sub[idx], s.max(axis=0))
            sub *= f32(1.0 / ramp)
            sub += f32(0.5)
            np.clip(sub, 0.0, 1.0, out=sub)
            coverage[jj, ii] = sub.mean(axis=1)
    depth = coverage * rho_best
    if far_c is not None:
        np.minimum(far_c, coverage, out=far_c)
        depth += far_c * rho_far
    return _crop(coverage, depth, x0, y0)


def _crop(coverage: np.ndarray, depth: np.ndarray, x0: int, y0: int
          ) -> Layers:
    rows = np.flatnonzero(coverage.any(axis=1))
    if not rows.size:
        return (np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32),
                x0, y0)
    cols = np.flatnonzero(coverage.any(axis=0))
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    return (np.ascontiguousarray(coverage[r0:r1, c0:c1]),
            np.ascontiguousarray(depth[r0:r1, c0:c1]), x0 + int(c0),
            y0 + int(r0))


def merge(*layers: Layers) -> Layers:
    """Union several ``(coverage, depth, x0, y0)`` results into one (an
    empty 1 x 1 patch at the origin when there are none)."""
    layers = [layer for layer in layers if layer is not None]
    if not layers:
        return (np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32),
                0, 0)
    if len(layers) == 1:
        return layers[0]
    x0 = min(layer[2] for layer in layers)
    y0 = min(layer[3] for layer in layers)
    x1 = max(layer[2] + layer[0].shape[1] for layer in layers)
    y1 = max(layer[3] + layer[0].shape[0] for layer in layers)
    cov = np.zeros((y1 - y0, x1 - x0), np.float32)
    dep = np.zeros_like(cov)
    for c, q, x, y in layers:
        h, w = c.shape
        dst = cov[y - y0:y - y0 + h, x - x0:x - x0 + w]
        dst += c - dst * c
        dep[y - y0:y - y0 + h, x - x0:x - x0 + w] += q
    return cov, dep, x0, y0


# -- shape helpers ----------------------------------------------------------

def _vec(deg: float) -> np.ndarray:
    """Unit vector on the page for an angle counter-clockwise from +x."""
    r = math.radians(deg)
    return np.array([math.cos(r), -math.sin(r)])


def _rotate(pts: np.ndarray, deg: float, center=(0.0, 0.0)) -> np.ndarray:
    """Rotate page points counter-clockwise (as seen) about ``center``."""
    if not deg:
        return pts
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    cx, cy = center
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy
    return np.stack([cx + c * x + s * y, cy - s * x + c * y], axis=1)


def _bezier(p0, p1, p2, p3, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    m = 1.0 - t
    return (m * m * m * p0 + 3 * m * m * t * p1 + 3 * m * t * t * p2
            + t * t * t * p3)


def _arc_u(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Normalized arc length of every vertex and the total length."""
    step = np.hypot(*(pts[1:] - pts[:-1]).T)
    arc = np.concatenate(([0.0], np.cumsum(step)))
    total = float(arc[-1])
    return (arc / total if total > 0 else np.zeros(len(pts))), total


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ends(u: np.ndarray, start: float, a: float, end: float, b: float
          ) -> np.ndarray:
    """1 along the stroke, easing from ``start`` over the first ``a`` of
    it and to ``end`` over the last ``b`` (fractions of its length)."""
    out = np.ones_like(u)
    if a > 0:
        out *= start + (1.0 - start) * _smooth(u / a)
    if b > 0:
        out *= end + (1.0 - end) * _smooth((1.0 - u) / b)
    return out


def _noise(rng: np.random.Generator, u: np.ndarray,
           cycles: Sequence[float] = (1.0, 2.3)) -> np.ndarray:
    """Smooth zero-mean noise over ``u`` in 0..1 with sd about 1."""
    out = np.zeros_like(u)
    for c in cycles:
        f = c * rng.uniform(0.75, 1.3)
        out += rng.normal() * np.sin(2 * math.pi * f * u
                                     + rng.uniform(0.0, 2 * math.pi))
    return out / math.sqrt(len(cycles) / 2.0)


def _clipped(rng: np.random.Generator, mu: float, sd: float, lo: float,
             hi: float) -> float:
    return float(np.clip(rng.normal(mu, sd), lo, hi))


def _floor(hw: np.ndarray) -> np.ndarray:
    return np.maximum(hw, _MIN_HW)


# -- writer habits ----------------------------------------------------------

def writer_marks(rng: np.random.Generator) -> Dict[str, float]:
    """Per-document punctuation habits (LY1), as plain floats.

    Sizes are in units of the CJK ink height ``h``, angles in degrees
    counter-clockwise from +x on the page.
    """
    r = rng
    roll = r.random()
    if roll < 0.55:
        dot = r.normal(-50.0, 15.0)  # dragged down-right like 、
    elif roll < 0.75:
        dot = r.normal(-125.0, 15.0)  # dragged down-left
    else:
        dot = r.uniform(-180.0, 180.0)
    return {
        "period_r": _clipped(r, 0.11, 0.015, 0.08, 0.15),
        "period_aspect": _clipped(r, 0.92, 0.06, 0.78, 1.06),
        "period_ccw": bool(r.random() < 0.8),
        "period_start": float(r.normal(95.0, 15.0)),
        "period_sweep": float(r.uniform(318.0, 368.0)),
        "period_tilt": float(r.normal(0.0, 12.0)),
        "period_shrink": _clipped(r, 0.10, 0.025, 0.04, 0.16),
        "period_drift": float(r.normal(-0.03, 0.06)),
        "period_tick": float(r.uniform(0.05, 0.5)),
        "comma_tail": float(r.uniform(0.16, 0.22)),
        "comma_heading": float(r.uniform(205.0, 232.0)),
        "comma_curl": float(r.uniform(0.2, 1.0)),
        "comma_dab": _clipped(r, 1.45, 0.12, 1.2, 1.75),
        "comma_dab_dir": float(r.normal(-60.0, 15.0)),
        "dun_len": float(r.uniform(0.23, 0.29)),
        "dun_angle": float(r.uniform(36.0, 49.0)),
        "dun_bow": _clipped(r, 0.07, 0.03, 0.0, 0.14),
        "dot_angle": float(dot),
        "dot_len": float(r.uniform(0.02, 0.04)),
        "quote_len": float(r.uniform(0.08, 0.10)),
        "quote_gap": float(r.uniform(0.06, 0.09)),
        "quote_angle": float(r.normal(250.0, 7.0)),
        "quote_curl": float(r.uniform(0.4, 1.1)),
        "dash_slope": float(r.normal(0.2, 0.5)),
        "dash_span": float(r.uniform(0.86, 0.95)),
        "ellipsis_split": 0.85 if r.random() < 0.4 else 0.1,
        "start_press": _clipped(r, 1.12, 0.04, 1.02, 1.22),
    }


# -- punctuation shapes (local coordinates, y down) ------------------------

def _period(h, hw, w, wr, rng, k) -> List[Stroke]:
    """。: an elliptical arc from the top, shrinking as it goes round, so it
    either stops short of the start or runs past it and curls inside. The
    loop is a little lopsided and its end drifts in or out, like a quick
    pen loop, never a printed ring."""
    r = wr["period_r"] * h * k
    d_ink = float(np.clip(2 * r + w, 0.20 * h, 0.30 * h))
    r = max((d_ink - w) / 2.0, 0.6 * w)
    aspect = float(np.clip(wr["period_aspect"] * rng.normal(1.0, 0.04),
                           0.75, 1.1))
    rx = r / math.sqrt(aspect)
    ry = r * math.sqrt(aspect)
    tilt = wr["period_tilt"] + rng.normal(0.0, 8.0)
    ccw = wr["period_ccw"] if rng.random() < 0.95 else not wr["period_ccw"]
    sweep = _clipped(rng, wr["period_sweep"], 14.0, 300.0, 380.0)
    start = wr["period_start"] + rng.normal(0.0, 12.0)
    shrink = _clipped(rng, wr["period_shrink"], 0.02, 0.03, 0.18)
    u = np.linspace(0.0, 1.0, 24)
    deg = start + (1.0 if ccw else -1.0) * sweep * u
    theta = np.radians(deg)
    lop = (abs(rng.normal(0.0, 0.035)) * np.cos(2.0 * (theta - rng.uniform(
        0.0, math.pi))) + rng.normal(0.0, 0.015) * np.cos(
        3.0 * theta + rng.uniform(0.0, 2 * math.pi)))
    drift = rng.normal(wr["period_drift"], 0.05)
    if abs(drift - shrink) < 0.06:  # never lands back exactly on the start
        drift = shrink + math.copysign(0.06, drift - shrink)
    rad = (1.0 - shrink * u + lop + drift * _smooth((u - 0.7) / 0.3)
           + 0.012 * _noise(rng, u, (2.5,)))
    pts = np.stack([rx * rad * np.cos(theta), -ry * rad * np.sin(theta)],
                   axis=1)
    pts = _rotate(pts, tilt)
    press = wr["start_press"]
    width = (hw * rng.uniform(0.96, 1.04) * _ends(u, press, 0.15, 0.8, 0.2)
             * (1.0 + 0.04 * _noise(rng, u, (1.5,))))
    rho = _ends(u, press, 0.15, 0.85, 0.2)
    if rng.random() < wr["period_tick"]:
        # the pen lands just outside the loop and swings into it
        t0 = pts[1] - pts[0]
        t0 /= max(float(np.hypot(*t0)), 1e-9)
        out = pts[0] / max(float(np.hypot(*pts[0])), 1e-9)
        tick = pts[0] + (0.45 * out - 0.35 * t0) * w
        pts = np.vstack([tick, pts])
        width = np.concatenate(([width[0] * 0.9], width))
        rho = np.concatenate(([rho[0]], rho))
    return [(pts, _floor(width), _down(pts, rho))]


def _down(pts: np.ndarray, rho: np.ndarray, gain: float = 0.06
          ) -> np.ndarray:
    """Heavier ink where the pen travels down (IC3 direction term)."""
    if len(pts) < 2:
        return rho
    d = np.gradient(pts, axis=0)
    n = np.hypot(d[:, 0], d[:, 1])
    cos = (d[:, 0] * 0.287 + d[:, 1] * 0.958) / np.maximum(n, 1e-9)
    return rho * (1.0 + gain * cos)


def _comma(h, hw, w, wr, rng, k, scale=1.0) -> Tuple[List[Stroke],
                                                     np.ndarray]:
    """，: a pressed dab, then a tail that drops almost straight down and
    flicks off down-left (200-235° at the tip), tapering.

    Returns the strokes and the dab centre (the comma's reference point)."""
    tip = _clipped(rng, wr["comma_heading"], 6.0, 200.0, 235.0)
    curl = wr["comma_curl"] * rng.normal(1.0, 0.15)
    bend = 30.0 + 25.0 * float(np.clip(curl, 0.0, 1.3))
    start_dir, chord = tip + bend, tip + 0.5 * bend
    dab = max(wr["comma_dab"] * rng.normal(1.0, 0.08) - 1.0, 0.1) * w
    p0 = np.zeros(2)
    p1 = p0 + dab * _vec(wr["comma_dab_dir"] + rng.normal(0.0, 10.0))
    head_hw = hw * rng.uniform(1.06, 1.14)
    thin = min(1.0, 0.75 + 0.25 * scale)
    end_taper = rng.uniform(0.3, 0.4)

    def build(tail):
        p4 = p1 + tail * _vec(chord)
        c1 = p1 + 0.38 * tail * _vec(start_dir)
        c2 = p4 - 0.38 * tail * _vec(tip)
        pts = np.vstack([p0, (p0 + p1) / 2.0, _bezier(p1, c1, c2, p4, 12)])
        u, _ = _arc_u(pts)
        ud = float(u[2])
        fall = _smooth((u - ud) / max(1.0 - ud, 1e-6)) ** 1.4
        width = np.where(u <= ud, head_hw, hw * (1.0 - (1.0 - end_taper)
                                                 * fall))
        width = _floor(width * thin)
        height = float((pts[:, 1] + width).max() - (pts[:, 1] - width).min())
        return pts, u, width, height

    # height clamped to [0.25, 0.35] h: the tail scales, the dab does not
    tail = wr["comma_tail"] * h * k * scale
    pts, u, width, height = build(tail)
    lo, hi = 0.25 * h * scale, 0.35 * h * scale
    if not lo <= height <= hi:
        target = (lo * rng.uniform(1.0, 1.1) if height < lo
                  else hi * rng.uniform(0.95, 1.0))
        h2 = build(2.0 * tail)[3]
        slope = max((h2 - height) / tail, 1e-3)
        tail = max(tail + (target - height) / slope, 0.5 * w)
        pts, u, width, height = build(tail)
    rho = _ends(u, wr["start_press"], 0.2, 0.78, 0.35)
    return [(pts, width, _down(pts, rho))], (p0 + p1) / 2.0


def _dun(h, hw, w, wr, rng, k) -> List[Stroke]:
    """、: a short slanted stroke, light at the start and pressed at the
    end, bowed slightly up."""
    length = float(np.clip(wr["dun_len"] * rng.normal(1.0, 0.08) * k,
                           0.22, 0.30)) * h
    angle = _clipped(rng, wr["dun_angle"], 6.0, 35.0, 50.0)
    core = max(length - 0.95 * w, 0.3 * w)
    d = _vec(-angle)
    nrm = _vec(90.0 - angle)
    bow = wr["dun_bow"] * rng.normal(1.0, 0.3) * core
    p0 = -d * core / 2.0
    p3 = d * core / 2.0
    pts = _bezier(p0, p0 + d * core / 3.0 + nrm * bow * 1.33,
                  p3 - d * core / 3.0 + nrm * bow * 1.33, p3, 9)
    u, _ = _arc_u(pts)
    width = hw * (0.8 + 0.3 * _smooth(u * 1.15) ** 0.9)
    rho = 0.92 + 0.2 * _smooth(u)
    return [(pts, _floor(width), _down(pts, rho))]


def _dot(h, hw, w, wr, rng, k, diameter=None) -> Stroke:
    """A dot: a tiny dash in the writer's habitual direction."""
    dhw = hw * rng.uniform(1.0, 1.1)
    target = max(w * rng.uniform(1.25, 1.45), diameter or 0.0)
    length = max(wr["dot_len"] * h * k * rng.normal(1.0, 0.15),
                 target - 2.0 * dhw, 0.3)
    d = _vec(wr["dot_angle"] + rng.normal(0.0, 25.0))
    pts = np.stack([-d * length / 2.0, d * length / 2.0])
    rho = np.array([1.15, 1.05]) * rng.normal(1.0, 0.04)
    return pts, np.array([dhw * 1.03, dhw * 0.97]), rho


def _tick(h, hw, w, wr, rng, k, opening: bool) -> Stroke:
    """One stroke of a quotation mark: “ is a 6 (light start, pressed
    end), ” is a 9 (pressed start, tapering tail)."""
    length = wr["quote_len"] * h * k * rng.normal(1.0, 0.07)
    angle = wr["quote_angle"] + rng.normal(0.0, 8.0)
    curl = wr["quote_curl"] * rng.normal(1.0, 0.15)
    if opening:
        a0, a1 = angle - 22.0 * curl, angle + 18.0 * curl
    else:
        a0, a1 = angle + 22.0 * curl, angle - 18.0 * curl
    p0 = -length / 2.0 * _vec(angle)
    p3 = length / 2.0 * _vec(angle)
    pts = _bezier(p0, p0 + length / 3.0 * _vec(a0),
                  p3 - length / 3.0 * _vec(a1), p3, 7)
    u, _ = _arc_u(pts)
    if opening:
        width = hw * (0.72 + 0.36 * _smooth(u))
        rho = 0.9 + 0.2 * _smooth(u)
    else:
        width = hw * (1.1 - 0.5 * _smooth(u))
        rho = 1.1 - 0.25 * _smooth(u)
    return pts, _floor(width), _down(pts, rho)


def _quote(h, hw, w, wr, rng, k, opening: bool, double: bool
           ) -> List[Stroke]:
    first = _tick(h, hw, w, wr, rng, k, opening)
    if not double:
        return [first]
    gap = max(wr["quote_gap"] * h * rng.normal(1.0, 0.08), 1.9 * w)
    second = _tick(h, hw, w, wr, rng, k, opening)
    shift = np.array([gap, rng.normal(0.0, 0.012 * h)])
    return [(first[0] - shift / 2.0, first[1], first[2]),
            (second[0] + shift / 2.0, second[1], second[2])]


def _dash(span_w, h, hw, w, wr, rng) -> List[Stroke]:
    """——: one wobbly line across the whole two-cell slot."""
    span = span_w * float(np.clip(wr["dash_span"] + rng.normal(0.0, 0.02),
                                  0.82, 0.97))
    n = max(12, int(span / max(0.07 * h, 2.0)) + 2)
    u = np.linspace(0.0, 1.0, n)
    slope = math.tan(math.radians(wr["dash_slope"] + rng.normal(0.0, 0.6)))
    x = (u - 0.5) * span
    y = -slope * x
    y += 0.008 * h * _noise(rng, u, (0.6, 1.4))
    y += rng.normal(0.0, 0.01 * h) * 4.0 * u * (1.0 - u)
    pts = np.stack([x, y], axis=1)
    a = min(0.05 * h / span, 0.3)
    b = min(0.05 * h / span, 0.3)
    width = hw * rng.uniform(0.95, 1.05) * _ends(u, 1.12, a, 0.82, b)
    rho = _ends(u, wr["start_press"], a * 1.5, 0.86, b * 1.5)
    rho *= 1.0 + 0.04 * _noise(rng, u, (1.5, 3.5))
    if rng.random() < 0.25:  # the pen lands from above-left: a tiny hook
        hook = pts[0] + np.array([-0.35 * w, -0.45 * w])
        pts = np.vstack([hook, pts])
        width = np.concatenate(([width[0] * 0.8], width))
        rho = np.concatenate(([rho[0]], rho))
    return [(pts, _floor(width), _down(pts, rho, 0.04))]


def _ellipsis(span_w, dots, h, hw, w, wr, rng, k) -> List[Stroke]:
    """……: tiny dash-dots spread across the slot, at p ~0.4 split 3+3.

    The dots never merge: their pitch is at least 1.6 dot widths (a
    squeezed slot is overflowed, the mark is atomic) and the position
    jitter always leaves paper between neighbours."""
    span = span_w * (rng.uniform(0.78, 0.9) if dots > 3
                     else rng.uniform(0.6, 0.78))
    gaps = np.ones(dots - 1)
    if dots == 6 and rng.random() < wr["ellipsis_split"]:
        gaps[2] = rng.uniform(1.6, 2.2)
    diameter = max(1.2 * w, 0.05 * h) * k
    marks = [_dot(h, hw, w, wr, rng, k, diameter * rng.uniform(0.92, 1.08))
             for _ in range(dots)]
    # half the ink width of each (locally centred) dot
    half = np.array([float((np.abs(p[:, 0]) + r).max()) for p, r, _ in marks])
    clear = max(0.35 * diameter, 1.5)  # paper between two dots
    pitch = max(span / gaps.sum(), 1.6 * diameter,
                2.0 * half.mean() + clear)
    xs = np.concatenate(([0.0], np.cumsum(gaps))) * pitch
    xs += np.clip(rng.normal(0.0, 0.025 * h, dots), -0.3 * pitch,
                  0.3 * pitch)
    for i in range(1, dots):
        xs[i] = max(xs[i], xs[i - 1] + half[i - 1] + half[i] + clear)
    xs -= (xs[0] + xs[-1]) / 2.0
    slope = math.tan(math.radians(rng.normal(0.0, 1.0)))
    ys = -slope * xs + rng.normal(0.0, 0.012 * h, dots)
    return [(pts + (x, y), width, rho)
            for (pts, width, rho), x, y in zip(marks, xs, ys)]


# -- placing a mark in its slot ---------------------------------------------

def _capped(hw: np.ndarray, pen_hw: float) -> np.ndarray:
    """Half-widths eased into the 1.15 x pen cap: a mark is never wider
    than the pen that writes the glyphs (presses show in the density)."""
    knee = _HW_KNEE * pen_hw
    room = (_HW_CAP - _HW_KNEE) * pen_hw
    over = np.maximum(hw - knee, 0.0)
    return np.where(hw > knee, knee + room * np.tanh(over / room), hw)


def _inked(strokes: Sequence[Stroke], density: float,
           pen_hw: Optional[float] = None) -> List[Stroke]:
    """Final strokes: widths capped at 1.15 ``pen_hw`` (when given, with
    the hairline floor) and per-vertex densities floored at 0.85, the
    lightest lift a glyph stroke shows too, then scaled by the glyph
    ``density``."""
    out = []
    for p, hw, rho in strokes:
        if pen_hw is not None:
            hw = np.maximum(_capped(hw, pen_hw), _MIN_HW)
        out.append((p, hw, np.maximum(rho, _RHO_MIN) * density))
    return out


def _bbox(strokes: Sequence[Stroke]) -> Tuple[float, float, float, float]:
    x0 = min(float((p[:, 0] - hw).min()) for p, hw, _ in strokes)
    y0 = min(float((p[:, 1] - hw).min()) for p, hw, _ in strokes)
    x1 = max(float((p[:, 0] + hw).max()) for p, hw, _ in strokes)
    y1 = max(float((p[:, 1] + hw).max()) for p, hw, _ in strokes)
    return x0, y0, x1, y1


def _shift(lo: float, hi: float, a: float, b: float) -> float:
    """Offset moving the interval [a, b] inside [lo, hi] (centred if it
    does not fit)."""
    if b - a > hi - lo:
        return (lo + hi) / 2.0 - (a + b) / 2.0
    if a < lo:
        return lo - a
    if b > hi:
        return hi - b
    return 0.0


def _reflect(v: float, lo: float, hi: float) -> float:
    """``v`` folded back into [lo, hi] at its ends (no pile-up at a bound
    as with clipping); the middle when the interval is empty."""
    if hi <= lo:
        return 0.5 * (lo + hi)
    span = hi - lo
    t = (v - lo) % (2.0 * span)
    return lo + (t if t <= span else 2.0 * span - t)


def _place(strokes: List[Stroke], ref, anchor, jitter, rotation: float,
           slot, below: float, slack: float) -> List[Stroke]:
    """Move local ``strokes`` so ``ref`` lands on ``anchor``, tilt them with
    the baseline and fit them in the slot, then add the ``jitter``.

    Jittering after the fit keeps the variation of a mark that the slot
    pushes flush against an edge (a 。 in a narrow slot); the jitter may
    carry the ink up to ``slack`` past the slot and is reflected there."""
    sx0, sy0, sx1, sy1 = slot
    deg = math.degrees(rotation)
    center = ((sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0)
    anchor = _rotate(np.array([anchor], dtype=np.float64), deg, center)[0]
    jitter = _rotate(np.array([jitter], dtype=np.float64), deg)[0]
    ref = np.asarray(ref, dtype=np.float64)
    out = [(_rotate(p - ref, deg) + anchor, hw, rho)
           for p, hw, rho in strokes]
    x0, y0, x1, y1 = _bbox(out)
    d = np.zeros(2)
    for axis, (lo, hi, a, b) in enumerate(((sx0, sx1, x0, x1),
                                           (sy0, sy1 + below, y0, y1))):
        fit = _shift(lo, hi, a, b)
        d[axis] = fit + _reflect(jitter[axis], lo - slack - (a + fit),
                                 hi + slack - (b + fit))
    return [(p + d, hw, rho) for p, hw, rho in out]


def _centre(strokes: Sequence[Stroke]) -> np.ndarray:
    x0, y0, x1, y1 = _bbox(strokes)
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])


def _locale(locale: str) -> str:
    key = (locale or "zh-CN").replace("_", "-").lower()
    if key.startswith(("zh-tw", "zh-hk", "zh-mo", "zh-hant")):
        return "zh-TW"
    return "zh-CN"


def render_mark(char: str, slot, h: float, pen_hw: float, writer: dict,
                rng: np.random.Generator, *, rotation: float = 0.0,
                locale: str = "zh-CN", density: float = 1.0,
                size_sigma: float = 0.10, edge: float = 1.0) -> Layers:
    """Draw punctuation mark ``char`` (one of :data:`MARKS`) in ``slot``.

    ``slot`` is ``(x0, y0, x1, y1)`` in page px: the box the mark owns on
    the line, whose vertical extent is the line's virtual square. ``h`` is
    the CJK ink height and ``pen_hw`` the pen half-width, both in px;
    ``writer`` comes from :func:`writer_marks`. ``rotation`` (radians,
    > 0 counter-clockwise) tilts the mark with the local baseline;
    ``size_sigma`` is the instance size spread (0.08 neat, 0.10 casual,
    0.13 messy; >= 0.125 also counts as a messy writer, who sometimes
    writes …… as three dots). ——/…… given as one character fill a slot
    wider than 1.25 h as the two-cell pair. The anchor jitter may carry
    the ink up to 0.03 h past the slot. Non-finite or negative inputs
    raise ``ValueError``.
    """
    if char not in MARKS:
        raise ValueError("not a procedural mark: {!r}".format(char))
    sx0, sy0, sx1, sy1 = _quad("slot", slot)
    sw = max(sx1 - sx0, 1.0)
    sh = max(sy1 - sy0, 1.0)
    hw = max(_real("pen_hw", pen_hw, 0.0), _MIN_HW)
    h = max(_real("h", h, 0.0), 8.0 * hw)
    rotation = _real("rotation", rotation)
    density = _real("density", density, 0.0)
    size_sigma = _real("size_sigma", size_sigma, 0.0)
    edge = _real("edge", edge, 0.0)
    w = 2.0 * hw
    wr = writer
    k = float(np.clip(rng.normal(1.0, size_sigma),
                      max(1.0 - 2.5 * size_sigma, 0.5),
                      1.0 + 2.5 * size_sigma))
    fx, fy = _ANCHORS[_locale(locale)][_CLASS[char]]
    below = 0.0
    if char in ("—", "——"):
        strokes = _dash(sw, h, hw, w, wr, rng)
        ref = np.array([0.0, 0.0])
        jitter = rng.normal(0.0, [0.01 * sw, 0.02 * h])
    elif char in ("…", "……"):
        dots = 6 if (char == "……" or sw >= 1.25 * h) else 3
        if dots == 6 and size_sigma >= 0.125 and rng.random() < 0.2:
            dots = 3  # a hurried writer's three dots across both cells
        strokes = _ellipsis(sw, dots, h, hw, w, wr, rng, k)
        ref = np.array([0.0, 0.0])
        jitter = rng.normal(0.0, [0.01 * sw, 0.02 * h])
    else:
        jitter = rng.normal(0.0, 0.03 * h, 2)
        if char == "。":
            strokes = _period(h, hw, w, wr, rng, k)
            ref = _centre(strokes)
        elif char == "，":
            strokes, head = _comma(h, hw, w, wr, rng, k)
            ref = _centre(strokes)
            if fy > 0.6:  # sitting low: the dab on the anchor, tail below
                ref[1] = head[1]
                below = 0.15 * h
        elif char == "、":
            strokes = _dun(h, hw, w, wr, rng, k)
            ref = _centre(strokes)
        elif char == "．":
            strokes = [_dot(h, hw, w, wr, rng, k)]
            ref = _centre(strokes)
        elif char in ("：", "；"):
            lean = rng.normal(-0.012 * h, 0.015 * h)
            top = _dot(h, hw, w, wr, rng, k)
            top = (top[0] + (-lean / 2.0, (0.35 - fy) * sh
                             + rng.normal(0.0, 0.02 * h)), top[1], top[2])
            if char == "：":
                low = _dot(h, hw, w, wr, rng, k)
                low = (low[0] + (lean / 2.0, (0.75 - fy) * sh
                                 + rng.normal(0.0, 0.02 * h)), low[1],
                       low[2])
                strokes = [top, low]
            else:
                tail, head = _comma(h, hw, w, wr, rng, k, scale=0.82)
                p, width, rho = tail[0]
                strokes = [top, (p - head + (lean / 2.0, (0.72 - fy) * sh),
                                 width, rho)]
                below = 0.15 * h
            ref = np.array([_centre(strokes)[0], 0.0])
        else:
            opening = char in ("“", "‘")
            strokes = _quote(h, hw, w, wr, rng, k, opening,
                             double=char in ("“", "”"))
            ref = _centre(strokes)
    anchor = (sx0 + fx * sw, sy0 + fy * sh)
    strokes = _place(strokes, ref, anchor, jitter, rotation,
                     (sx0, sy0, sx1, sy1), below, 0.03 * h)
    return _render(_inked(strokes, density, hw), _SUPERSAMPLE, edge)


# -- corrections (FX5) ------------------------------------------------------

def pick_strike(rng: np.random.Generator,
                style_weights: Optional[Dict[str, float]] = None) -> str:
    """Pick a crossing-out kind with a realistic mix."""
    weights = _STRIKE_WEIGHTS if style_weights is None else style_weights
    kinds = [k for k in weights if weights[k] > 0]
    if not kinds:
        raise ValueError("style_weights needs a positive weight")
    p = np.array([weights[k] for k in kinds], dtype=np.float64)
    cum = np.cumsum(p / p.sum())
    return kinds[min(int(np.searchsorted(cum, rng.random(), "right")),
                     len(kinds) - 1)]


def _line(p0, p1, h, hw, rng, *, sag=0.0, wobble=0.008, press=1.12,
          taper=0.6) -> Stroke:
    """A fast hand-drawn line from ``p0`` to ``p1``: start dab, slight
    curvature and wobble, a lift taper over the last 0.05 h. ``sag`` bows
    the middle to the left of the direction of travel."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    length = float(np.hypot(*d))
    n = max(8, int(length / max(0.06 * h, 2.5)) + 2)
    u = np.linspace(0.0, 1.0, n)
    nrm = np.array([d[1], -d[0]]) / max(length, 1e-9)  # left of travel
    lam = rng.uniform(0.6, 1.2) * h
    phase = rng.uniform(0.0, 2 * math.pi)
    wob = wobble * h * (np.sin(2 * math.pi * u * length / lam + phase)
                        + 0.4 * _noise(rng, u, (2.7,)))
    off = wob + sag * 4.0 * u * (1.0 - u)
    pts = p0 + u[:, None] * d + off[:, None] * nrm
    a = min(0.05 * h / max(length, 1e-9), 0.3)
    width = hw * rng.uniform(0.9, 1.1) * _ends(u, press, a, taper, a)
    rho = _ends(u, press, a * 1.5, 0.82, a * 2.0) * rng.uniform(0.92, 1.0)
    if rng.random() < 0.35:  # landing hook: the pen comes in from aside
        hook = pts[0] + rng.normal(0.0, 0.35, 2) * hw * 2.0 - d / max(
            length, 1e-9) * hw * 0.6
        pts = np.vstack([hook, pts])
        width = np.concatenate(([width[0] * 0.85], width))
        rho = np.concatenate(([rho[0]], rho))
    return pts, _floor(width), _down(pts, rho)


def _frame(box, h: float, least: float) -> Tuple[float, float, float, float]:
    """``box`` grown about its centre to at least ``least`` h each way: a
    strike over 一 (or a one-stroke partial glyph) is sized like one over
    a whole character, not squashed into the stroke."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx = max(x1 - x0, least * h) / 2.0
    hy = max(y1 - y0, least * h) / 2.0
    return cx - hx, cy - hy, cx + hx, cy + hy


_SLANT_MIN = 10.0  # degrees: the flattest strike over a flat stroke (一)
_SLANT_MAX = 35.0  # and the steepest, over a short one


def _y_at(pts: np.ndarray, x: float) -> float:
    """The polyline's y where it passes ``x`` (its mean y if it never
    does)."""
    d = pts[:, 0] - x
    k = np.flatnonzero(d[:-1] * d[1:] <= 0.0)
    if k.size == 0:
        return float(pts[:, 1].mean())
    k = int(k[k.size // 2])
    f = d[k] / (d[k] - d[k + 1]) if d[k] != d[k + 1] else 0.0
    return float(pts[k, 1] + f * (pts[k + 1, 1] - pts[k, 1]))


def _thin_crossings(box, h, hw, rng, double: bool, spacing: float,
                    angle: float) -> Tuple[List[float], float]:
    """Where the strike lines cross a single flat stroke, and their slant.

    Each line passes through its own point on the middle 60 % of the
    stroke, 10° or more off level. The two lines of a double strike are
    ``spacing`` apart vertically (no closer than a pen-width gap); a short
    stroke gets a steeper slant (up to 35°) and, at the limit, a narrower
    spacing, so both points still fit on it."""
    bx0, _, bx1, _ = box
    bw = bx1 - bx0
    mid = (bx0 + bx1) / 2.0
    reach = 0.6 * bw
    angle = math.copysign(max(abs(angle), _SLANT_MIN), angle)
    if not double:
        return [mid + float(np.clip(rng.normal(0.0, 0.1), -0.3, 0.3)) * bw
                ], angle
    sign = 1.0 if angle >= 0.0 else -1.0
    top = math.radians(_SLANT_MAX)
    gap = (2.2 * hw + max(1.5 * hw, 2.0)) / math.cos(top)  # centre to centre
    need = max(min(spacing, math.tan(top) * reach), gap)
    a = math.radians(abs(angle))
    if need > math.tan(a) * reach:
        a = min(math.atan(need / max(reach, 1e-9)), top)
    dx = need / math.tan(a)
    mid += rng.uniform(-0.5, 0.5) * max(reach - dx, 0.0)
    # uphill lines: the one through the left point is the upper, first one
    first = mid - sign * dx / 2.0
    return [first, first + sign * dx], sign * math.degrees(a)


def _ink_columns(ink, box) -> Optional[Tuple[np.ndarray, np.ndarray,
                                              np.ndarray]]:
    """Page x, ink mass and coverage-weighted centre y of every column of
    the struck glyph's ``ink`` inside ``box`` (None when there is none)."""
    if ink is None:
        return None
    cov, ix, iy = ink
    bx0, _, bx1, _ = box
    c0 = max(int(math.floor(bx0)) - ix, 0)
    c1 = min(int(math.ceil(bx1)) - ix, cov.shape[1])
    if c1 <= c0:
        return None
    part = cov[:, c0:c1]
    mass = part.sum(axis=0)
    if not mass.max() > 0.0:
        return None
    rows = np.arange(cov.shape[0]) + iy + 0.5
    ys = (part * rows[:, None]).sum(axis=0) / np.maximum(mass, 1e-9)
    return np.arange(c0, c1) + ix + 0.5, mass, ys


def _onto_ink(pts: np.ndarray, ink, box, hw: float,
              avoid: Optional[np.ndarray]) -> np.ndarray:
    """``pts`` re-aimed when the line would miss the struck glyph's ink:
    through the ink nearest to it on the middle 60 % of the ``box``,
    turned 12° further from level so it crosses that stroke rather than
    lying along it, and a pen-width gap clear of the line ``avoid``. A
    strike between the strokes of 二 reads as 三, and two lines over it
    must not land on one stroke."""
    cov, ix, iy = ink
    seg = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    u = np.linspace(0.0, arc[-1], max(int(arc[-1]), 2))
    centre = np.array([np.interp(arc[-1] / 2.0, arc, pts[:, 0]),
                       np.interp(arc[-1] / 2.0, arc, pts[:, 1])])
    need = max(2, int(math.ceil(hw)))  # px of the path on ink: no graze
    gap = 2.0 * hw + max(1.5 * hw, 2.0)

    def apart(q: np.ndarray) -> bool:
        return avoid is None or abs(_y_at(avoid, centre[0])
                                    - _y_at(q, centre[0])) >= gap

    def crosses(path: np.ndarray) -> bool:
        col = np.floor(np.interp(u, arc, path[:, 0])).astype(int) - ix
        row = np.floor(np.interp(u, arc, path[:, 1])).astype(int) - iy
        ok = ((col >= 0) & (col < cov.shape[1]) & (row >= 0)
              & (row < cov.shape[0]))
        return int((cov[row[ok], col[ok]] >= 0.5).sum()) >= need

    if crosses(pts):
        return pts
    bx0, _, bx1, _ = box
    c0 = max(int(math.floor(bx0 + 0.2 * (bx1 - bx0))) - ix, 0)
    c1 = min(int(math.ceil(bx1 - 0.2 * (bx1 - bx0))) - ix, cov.shape[1])
    rows, cols = np.nonzero(cov[:, c0:max(c1, c0)] >= 0.5)
    if not rows.size:
        return pts
    px = cols + c0 + ix + 0.5
    py = rows + iy + 0.5
    order = np.argsort(pts[:, 0], kind="stable")
    line_y = np.interp(px, pts[order, 0], pts[order, 1])
    d = pts[-1] - pts[0]
    slant = math.degrees(math.atan2(-d[1], abs(d[0]) + 1e-9))
    q0 = _rotate(pts, math.copysign(12.0, slant) if abs(slant) > 0.5
                 else 12.0, centre)
    for k in np.argsort(np.abs(py - line_y), kind="stable")[:400]:
        q = q0 + (0.0, py[k] - _y_at(q0, px[k]))
        if apart(q) and crosses(q):
            return q
    return pts


def _strike_line(box, h, hw, rng, double: bool, ink=None) -> List[Stroke]:
    """One or two fast lines (FX5): ink centre + N(0, 0.06 h), N(2°, 2°)
    uphill, overshooting U(0.05, 0.15) h each side, the second 0.10-0.16 h
    lower. Over a single flat stroke (一) the lines slant 13-23° more
    (up to 35° over a short one) and each passes through its own point on
    the stroke, so they neither hide in it nor read as 三. With the
    struck glyph's ``ink`` ((coverage, x0, y0), page px) every line is
    moved onto it if it would miss it (the gap of 二)."""
    bx0, by0, bx1, by1 = box
    x0, y0, x1, y1 = _frame(box, h, _FLAT)
    fh = y1 - y0
    lines = 2 if double else 1
    spacing = rng.uniform(0.10, 0.16) * h
    angle = rng.normal(2.0, 2.0)
    thin = by1 - by0 < _THIN * h
    if thin:
        cy = (by0 + by1) / 2.0
        angle += rng.uniform(13.0, 23.0) * (1 if rng.random() < 0.75
                                            else -1)
        through, angle = _thin_crossings(box, h, hw, rng, double, spacing,
                                         angle)
    else:
        cy = (y0 + y1) / 2.0 + rng.normal(0.0, 0.06 * h)
        cy = float(np.clip(cy, y0 + 0.25 * fh, y1 - 0.25 * fh))
    # quadratic sag, page-down positive: mostly a droop, sometimes the
    # wrist pivot arches it up instead
    sag = abs(rng.normal(0.02, 0.008)) * h * (1 if rng.random() < 0.7
                                              else -1)
    cols = _ink_columns(ink, box) if thin else None
    out = []
    for i in range(lines):
        turn = rng.normal(0.0, 2.0) if i else 0.0
        a = angle + (float(np.clip(turn, -3.0, 3.0)) if thin else turn)
        left = x0 - rng.uniform(0.05, 0.15) * h
        right = x1 + rng.uniform(0.05, 0.15) * h
        if i:
            shift = rng.normal(0.0, 0.04 * h)
            left += shift
            right += shift
        # the straight line through (px, py)
        if thin:
            px, py = through[i], cy
            if cols is not None:  # on the stroke itself, wherever it runs
                xs, mass, ys = cols
                j = np.flatnonzero(mass >= 0.3 * mass.max())
                j = j[np.argmin(np.abs(xs[j] - px))]
                px, py = float(xs[j]), float(ys[j])
        else:
            px, py = (left + right) / 2.0, cy + (i - (lines - 1) / 2.0
                                                 ) * spacing
        t = math.tan(math.radians(a))
        p0 = (left, py - t * (left - px))
        p1 = (right, py - t * (right - px))
        if i and rng.random() < 0.3:  # second line drawn back right to left
            p0, p1 = p1, p0
        pts, width, rho = _line(p0, p1, h, hw, rng,
                                sag=-sag if p1[0] > p0[0] else sag)
        if thin:  # sag and wobble must not lift it off the stroke
            pts = pts + (0.0, py - _y_at(pts, px))
        out.append((pts, width, rho))
    if ink is not None:
        for i, (pts, width, rho) in enumerate(out):
            other = out[1 - i][0] if lines == 2 else None
            out[i] = (_onto_ink(pts, ink, box, hw, other), width, rho)
    return out


def _strike_diagonal(box, h, hw, rng, cross: bool) -> List[Stroke]:
    x0, y0, x1, y1 = _frame(box, h, _FLAT)
    o = lambda: rng.uniform(0.03, 0.09) * h  # noqa: E731
    j = lambda: rng.normal(0.0, 0.03 * h)  # noqa: E731
    out = []
    if cross:
        a = (x0 - o() + j(), y0 - o() + j())
        b = (x1 + o() + j(), y1 + o() + j())
        out.append((a, b))
        c = (x1 + o() + j(), y0 - o() + j())
        d = (x0 - o() + j(), y1 + o() + j())
        out.append((c, d) if rng.random() < 0.6 else (d, c))
    else:
        c = (x1 + o() + j(), y0 - o() + j())
        d = (x0 - o() + j(), y1 + o() + j())
        out.append((c, d) if rng.random() < 0.7 else (d, c))
    strokes = []
    for p, q in out:
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        strokes.append(_line(p, q, h, hw, rng, wobble=0.006,
                             sag=rng.normal(0.0, 0.025) * length))
    return strokes


def _scribble_frame(box, h, hw, rng) -> Tuple[float, float, float, float]:
    """The patch a scribble blots out: the struck ink (at least 0.5 h wide,
    0.4 h tall and six pen widths each way), reaching 0.02-0.07 h past its
    sides but stopping a little short of its top and bottom, so over one
    char the patch is wider than tall and the char may peek out."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hx = (max(x1 - x0, 0.5 * h, 6.0 * hw) / 2.0
          + rng.uniform(0.02, 0.07) * h)
    hy = max(y1 - y0, 0.4 * h, 6.0 * hw) / 2.0 * rng.uniform(0.78, 0.92)
    return cx - hx, cy - hy, cx + hx, cy + hy


def _ar1(rng: np.random.Generator, n: int, rho: float, sd: float
         ) -> np.ndarray:
    """A stationary AR(1) series of ``n`` values with sd ``sd``."""
    e = rng.normal(0.0, sd * math.sqrt(1.0 - rho * rho), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return out


def _turn(u: np.ndarray, kappa: float) -> np.ndarray:
    """0 -> 1 over a leg that slows to a stop at both ends (a turnaround):
    ``kappa`` near 1 gives straight legs and tight turns, near 0 a sine
    (round loops)."""
    k = min(max(kappa, 1e-3), 0.999)
    return 0.5 - np.arcsin(k * np.cos(np.pi * u)) / (2.0 * math.asin(k))


def _fold(s: np.ndarray, way: np.ndarray, cum: np.ndarray
          ) -> Tuple[np.ndarray, np.ndarray]:
    """Position and direction (+1/-1) after travelling ``s`` along the
    back-and-forth waypoints ``way`` (cumulative distances ``cum``)."""
    i = np.clip(np.searchsorted(cum, s, "right") - 1, 0, len(way) - 2)
    d = np.sign(way[i + 1] - way[i])
    return way[i] + d * (s - cum[i]), d


def _oscillate(rng, h, way, half, mid, pitch, kappa, loop, over, sd,
               flick, bow=0.0, back=0.35) -> Tuple[np.ndarray, np.ndarray]:
    """The path of a hand sawing across a patch, in a local frame: X along
    the travel, Y along the legs (page-y-like, so "top" is smaller Y).

    The travel runs through the waypoints ``way`` (back and forth); the
    legs reach ``mid(X) -/+ half(X)``, every tip overshooting that
    outline by its own AR(1) ``over`` (h units) so the edge is ragged.
    Tips advance ``pitch`` px apart along the travel (AR(1) spread
    ``sd``, at least ``back`` pitches: a negative ``back`` lets a leg
    fall back across the one before); a leg is straight-ish with a rounded turn (``kappa``), and
    ``loop`` px of backward swing at the top turns makes loops; each leg
    bows sideways by an AR(1) ``bow`` px. With ``flick`` the last leg
    runs out past the outline as the pen lifts.
    Returns the points and a time per point (legs take equal time)."""
    way = np.asarray(way, dtype=np.float64)
    cum = np.concatenate(([0.0], np.cumsum(np.abs(np.diff(way)))))
    total = float(cum[-1])
    n = max(int(math.ceil(total / max(pitch, 1e-6))), 3)
    steps = np.clip(1.0 + _ar1(rng, n, 0.4, sd), back, 2.2)
    s_tip = np.concatenate(([0.0], np.cumsum(steps))) * (total / steps.sum())
    x_tip, _ = _fold(s_tip, way, cum)
    ov = np.clip(over[0] + _ar1(rng, n + 1, 0.45, over[1]), over[2],
                 over[3]) * h
    top = rng.random() < 0.5
    sides = np.where((np.arange(n + 1) % 2 == 0) == top, -1.0, 1.0)
    y_tip = mid(x_tip) + sides * (half(x_tip) + ov)
    if flick:
        y_tip[-1] += sides[-1] * rng.uniform(0.04, 0.12) * h
    kap = np.clip(kappa + rng.normal(0.0, 0.05, n), 0.05, 0.99)
    # every leg bows its own way a little: no comb of parallel legs
    bows = np.clip(_ar1(rng, n, 0.3, bow), -2.5 * bow, 2.5 * bow)
    pts, times = [], []
    for k in range(n):
        dy = abs(y_tip[k + 1] - y_tip[k])
        m = int(np.clip(dy / 2.5 + 8, 10, 44))
        v = np.linspace(0.0, 1.0, m + 1)[:-1] if k < n - 1 else \
            np.linspace(0.0, 1.0, m + 1)
        u = 0.5 - 0.5 * np.cos(np.pi * v)  # denser at the turns
        last = flick and k == n - 1
        shape = u if last else _turn(u, kap[k])
        y = y_tip[k] + (y_tip[k + 1] - y_tip[k]) * shape
        x, d = _fold(s_tip[k] + (s_tip[k + 1] - s_tip[k]) * u, way, cum)
        theta = (0.5 if sides[k] < 0 else -0.5) * math.pi + math.pi * u
        # one swing direction per leg: the travel may turn round mid-leg,
        # and the swing is zero at the leg ends, so the path never jumps
        x = (x + d[len(d) // 2] * loop * np.cos(theta)
             + bows[k] * np.sin(np.pi * u))
        pts.append(np.stack([x, y], axis=1))
        times.append(k + v)
    return np.concatenate(pts), np.concatenate(times)


def _pen_trace(pts: np.ndarray, t: np.ndarray, hw: float, h: float,
               rng: np.random.Generator) -> Stroke:
    """Width and ink along a fast scribble: the nib presses and pools at
    the slow turns and thins on the fast legs, the pressure drifts, the
    pen lands with a dab and lifts with a taper."""
    n = len(pts)
    d = np.gradient(pts, axis=0)
    dt = np.maximum(np.gradient(t), 1e-6)
    speed = np.hypot(d[:, 0], d[:, 1]) / dt
    v = speed / max(float(np.median(speed)), 1e-6)
    knots = max(int(t[-1] / 3.0) + 2, 3)
    press = 1.0 + np.interp(t, np.linspace(t[0], t[-1], knots),
                            np.clip(_ar1(rng, knots, 0.6, 0.07), -0.15,
                                    0.15))
    uu, total = _arc_u(pts)
    a = min(0.06 * h / max(total, 1e-6), 0.2)
    b = min(0.12 * h / max(total, 1e-6), 0.3)
    width = (hw * rng.uniform(0.98, 1.1) * press
             * np.clip(1.12 - 0.16 * v, 0.86, 1.12)
             * _ends(uu, 1.08, a, 0.55, b))
    rho = (np.clip(1.14 - 0.2 * v, 0.86, 1.14) * rng.uniform(0.92, 1.0)
           * (1.0 + 0.04 * _noise(rng, uu, (5.0, 13.0)))
           * _ends(uu, 1.05, a, 0.8, b))
    return pts, _floor(width), np.maximum(rho, 0.0) * np.ones(n)


def _scrawl(frame, h, hw, rng, vertical: bool, loops: bool,
            traversals: int, pitch: float, mess: float) -> Stroke:
    """One pen-down of a scribble over ``frame``: legs along y (or along
    x for a ``vertical`` False hatch) sawing back and forth
    ``traversals`` times across the patch, leaning like the writing.

    The outline is the frame's (squarish) superellipse, ragged by every
    tip's own overshoot, so the patch follows the struck char's extent;
    gaps between the legs leave paper showing, most near the edges where
    fewer legs reach. ``loops`` swings the turns into overlapping loops."""
    x0, y0, x1, y1 = frame
    if not vertical:  # build a hatch in the transposed frame
        x0, y0, x1, y1 = y0, x0, y1, x1
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ha = (x1 - x0) / 2.0  # half travel
    hb = (y1 - y0) / 2.0  # half leg
    if vertical:
        lean = float(np.clip(rng.normal(14.0, 8.0), -6.0, 28.0))
    else:
        lean = float(np.clip(rng.normal(6.0, 6.0), -8.0, 18.0))
    lean *= min(1.0, ha / max(hb, 1e-6))  # a narrow patch leans less
    t_lean = math.tan(math.radians(lean))
    inset = 0.4 * hb * abs(t_lean)  # the leaning legs reach past the travel
    expo = rng.uniform(2.2, 3.6)
    reach = ha + 0.06 * h

    def half(x):
        r = np.clip(np.abs(x - cx) / reach, 0.0, 1.0)
        return hb * (1.0 - r ** expo) ** (1.0 / expo)

    wander = 0.02 * h * _noise(rng, np.linspace(0.0, 1.0, 9), (0.7,))
    xs_w = np.linspace(cx - reach, cx + reach, 9)

    def mid(x):
        return cy + np.interp(x, xs_w, wander)

    way = []
    for i in range(traversals + 1):
        out = rng.uniform(-0.04, 0.03) * h - inset
        way.append(cx + (1 if i % 2 else -1) * max(ha + out, 0.3 * ha))
    if rng.random() < 0.5:
        way = way[::-1]
    if loops:
        kappa = rng.uniform(0.25, 0.6)
        loop = rng.uniform(0.06, 0.12) * h
        over = (0.0, 0.04, -0.06, 0.09)
        sd, back = 0.18 + 0.15 * mess, 0.35
    else:
        kappa = rng.uniform(0.7, 0.92)
        loop = rng.uniform(0.1, 0.6) * pitch / math.pi
        over = (0.01, 0.04 + 0.015 * mess, -0.07, 0.11)
        # a hurried hand: some legs fall back across the last one
        sd, back = 0.3 + 0.25 * mess, -0.3
    pts, t = _oscillate(rng, h, way, half, mid, pitch, kappa, loop, over,
                        sd, rng.random() < 0.6,
                        rng.uniform(0.015, 0.035) * h, back)
    # the lean drifts a little from leg to leg
    knots = max(int(t[-1] / 4.0) + 2, 3)
    drift = np.interp(t, np.linspace(t[0], t[-1], knots), np.clip(_ar1(
        rng, knots, 0.6, 2.5 + 3.0 * mess), -9.0, 9.0))
    shear = np.tan(np.radians(lean + drift))
    pts[:, 0] -= (pts[:, 1] - cy) * shear
    pts = _rotate(pts, rng.normal(0.0, 2.0), (cx, cy))
    if not vertical:
        pts = pts[:, ::-1].copy()
    return _pen_trace(pts, t, hw * rng.uniform(1.0, 1.1), h, rng)


def _traversals(rng, mess: float) -> int:
    """How many times the pen crosses the patch: 2-4, more when messy."""
    roll = rng.random()
    if roll < 0.45 - 0.2 * mess:
        return 2
    return 3 if roll < 0.85 - 0.1 * mess else 4


def _zigzag(box, h, hw, rng, mess: float = 0.5) -> List[List[Stroke]]:
    """Scribble (涂改): one pen-down sawing back and forth over the char
    two to four times, legs 1.15-1.7 pen widths apart (some falling back
    across the last), across the short side of the patch (steep legs
    over a wide one, a flat hatch down a tall narrow one), and at times
    a second pass over the middle in another direction. Dense where the
    passes overlap, paper showing between the legs near the ragged edge,
    the char peeking out where a turn falls short."""
    frame = _scribble_frame(box, h, hw, rng)
    aspect = (frame[2] - frame[0]) / max(frame[3] - frame[1], 1e-6)
    # legs across the short side: a wide patch is sawn across, a tall
    # narrow one hatched on the way down
    vertical = rng.random() < float(np.clip(0.75 * aspect - 0.1, 0.25, 0.9))
    w = 2.0 * hw
    passes = [[_scrawl(frame, h, hw, rng, vertical, False,
                       _traversals(rng, mess), w * rng.uniform(1.15, 1.7),
                       mess)]]
    if rng.random() < 0.2 + 0.35 * mess:
        fx0, fy0, fx1, fy1 = frame
        cx, cy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        kx = rng.uniform(0.55, 0.85) * (fx1 - fx0) / 2.0
        ky = rng.uniform(0.6, 0.9) * (fy1 - fy0) / 2.0
        inner = (cx + rng.normal(0.0, 0.04 * h) - kx, cy - ky,
                 cx + rng.normal(0.0, 0.04 * h) + kx, cy + ky)
        passes.append([_scrawl(inner, h, hw, rng,
                               vertical != (rng.random() < 0.65), False,
                               1 + int(rng.random() < 0.5),
                               w * rng.uniform(1.6, 2.6), mess)])
    return passes


def _coil(box, h, hw, rng, mess: float = 0.5) -> List[List[Stroke]]:
    """Messy scribble: overlapping loops run across the char and back two
    to four times in one pen-down, leaning like the writing, their size,
    height and advance drifting loop to loop, plus at times a hatch over
    it (p 0.25 x mess)."""
    frame = _scribble_frame(box, h, hw, rng)
    passes = [[_scrawl(frame, h, hw, rng, True, True, _traversals(rng, 0.5),
                       rng.uniform(0.055, 0.085) * h, mess)]]
    if rng.random() < 0.25 * mess:
        passes.extend(_zigzag(box, h, hw, rng, mess)[:1])
    return passes


def _guess_h(bw: float, bh: float, hw: float) -> float:
    """The line height a box without ``h`` stands for: one stroke's
    thickness tall (一, a one-stroke partial glyph) means a character about
    bw / 0.85 tall; any other box (a glyph, a word) is its own height. A
    speck still stands for a character: never under 16 pen half-widths
    (a CJK char at 10 pt is some 25)."""
    if bh <= max(6.0 * hw, min(0.25 * bw, 12.0 * hw)):
        return max(bw / 0.85, 16.0 * hw)
    return max(bh, 16.0 * hw)


def _ink_arg(ink):
    """``ink`` checked: None, or (2-D finite coverage, int x0, int y0)."""
    if ink is None:
        return None
    try:
        cov, x0, y0 = ink
        cov = np.asarray(cov, dtype=np.float32)
        x0, y0 = int(x0), int(y0)
    except (TypeError, ValueError):
        raise ValueError("ink must be (coverage, x0, y0), got {!r}".format(
            type(ink)))
    if cov.ndim != 2 or not cov.size or not np.all(np.isfinite(cov)):
        raise ValueError("ink coverage must be a finite 2-D array")
    return cov, x0, y0


def render_strike(kind: str, box, pen_hw: float, rng: np.random.Generator,
                  *, density: float = 1.0, edge: float = 1.0,
                  h: Optional[float] = None, mess: float = 0.5,
                  ink=None) -> Layers:
    """Cross out the ink box ``box`` = ``(x0, y0, x1, y1)`` (page px).

    ``kind`` is one of :data:`STRIKES`: "line" (one stroke overshooting the
    box), "double", "cross" (two diagonals), "slash" (one diagonal) or
    "scribble" (涂改: a dense back-and-forth scrawl or overlapping loops
    over the char, paper showing between the legs near its ragged edge;
    "zigzag" or "coil" pick the variant). ``h`` is the line's CJK ink
    height in px, which sizes overshoot, spacing, wobble and sag; without
    it, h is the box height, or width / 0.85 for a box one stroke thick
    (一), and at least 16 pen half-widths. Boxes
    flatter than 0.35 h (一, a one-stroke partial glyph) get a taller
    frame, and strikes cross a single stroke. ``mess`` (0 neat, 0.5
    casual, 1 messy) makes the messy looping scribble more likely.
    ``ink`` is the struck glyph's ``(coverage, x0, y0)`` (2-D array, page
    px of its top-left pixel): line strikes then run over its ink.

    Any finite box draws something, down to a zero-size one; non-finite or
    negative inputs and unknown kinds raise ``ValueError``.
    """
    if kind not in STRIKES + ("zigzag", "coil"):
        raise ValueError("unknown strike kind: {!r}".format(kind))
    x0, y0, x1, y1 = _quad("box", box)
    hw = max(_real("pen_hw", pen_hw, 0.0), _MIN_HW)
    density = _real("density", density, 0.0)
    edge = _real("edge", edge, 0.0)
    mess = min(max(_real("mess", mess), 0.0), 1.0)
    if h is None:
        h = _guess_h(x1 - x0, y1 - y0, hw)
    h = max(_real("h", h, 0.0), 8.0 * hw)
    ink = _ink_arg(ink)
    box = (x0, y0, x1, y1)
    ss = _SUPERSAMPLE
    if kind in ("line", "double"):
        passes = [_strike_line(box, h, hw, rng, kind == "double", ink)]
    elif kind in ("cross", "slash"):
        passes = [_strike_diagonal(box, h, hw, rng, kind == "cross")]
    else:
        if kind == "scribble":
            p_coil = 0.6 * float(_smooth(np.array((mess - 0.3) / 0.7)))
            kind = "coil" if rng.random() < p_coil else "zigzag"
        # each pass is its own call so the passes' depths add on top of the
        # within-pass overlaps
        passes = (_zigzag if kind == "zigzag" else _coil)(box, h, hw, rng,
                                                           mess)
        ss = _SCRIBBLE_SS
    layers = [_render(_inked(p, density, hw), ss, edge) for p in passes if p]
    if not layers:  # never abort a page over a correction
        layers = [_render(_inked(_strike_line(box, h, hw, rng, False),
                                 density, hw), _SUPERSAMPLE, edge)]
    return merge(*layers)


def render_caret(x: float, y_base: float, h: float, pen_hw: float,
                 rng: np.random.Generator, *, density: float = 1.0,
                 edge: float = 1.0) -> Layers:
    """An insertion mark ∧ with its apex at the baseline ``y_base`` between
    two characters (centred on ``x``), legs reaching down 0.25 h."""
    x = _real("x", x)
    y_base = _real("y_base", y_base)
    hw = max(_real("pen_hw", pen_hw, 0.0), _MIN_HW)
    h = max(_real("h", h, 0.0), 8.0 * hw)
    density = _real("density", density, 0.0)
    edge = _real("edge", edge, 0.0)
    height = 0.25 * h * _clipped(rng, 1.0, 0.08, 0.85, 1.15)
    half = 0.12 * h * _clipped(rng, 1.0, 0.1, 0.8, 1.2)
    lean = rng.normal(0.0, 5.0)
    apex = np.array([x + rng.normal(0.0, 0.02 * h),
                     y_base + rng.uniform(0.0, 0.04) * h])
    left = apex + np.array([-half, height])
    right = apex + np.array([half, height * _clipped(rng, 1.05, 0.04, 0.98,
                                                     1.12)])
    # slightly bowed legs and a rounded apex
    up = _bezier(left, left + (apex - left) * 0.4 + (-0.03 * h, 0.0),
                 apex + (left - apex) * 0.25, apex + (-0.012 * h, 0.006 * h),
                 7)
    down = _bezier(apex + (0.012 * h, 0.006 * h),
                   apex + (right - apex) * 0.3,
                   right + (apex - right) * 0.4 + (0.02 * h, 0.0), right, 7)
    pts = np.vstack([up, down])
    pts = _rotate(pts, lean, apex)
    u, _ = _arc_u(pts)
    width = hw * rng.uniform(0.95, 1.05) * _ends(u, 1.1, 0.1, 0.65, 0.2)
    rho = _down(pts, _ends(u, 1.1, 0.12, 1.0, 0.25))
    return _render(_inked([(pts, _floor(width), rho)], density, hw),
                   _SUPERSAMPLE, edge)

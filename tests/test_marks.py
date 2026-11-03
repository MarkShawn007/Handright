# coding: utf-8
"""Procedural pen marks: the polyline pen, punctuation, strikes, carets."""
import math
import pickle
import time

import numpy as np
import PIL.Image
import PIL.ImageDraw
import pytest

from handright import _marks
from handright._marks import (MARKS, pen_path, pick_strike, render_caret,
                              render_mark, render_strike, writer_marks)
from tests.util import get_default_font

H = 80.0  # CJK ink height, px
HW = 2.0  # pen half-width, px (0.34 mm at 300 dpi)
NARROW = (100.0, 200.0, 100.0 + 0.45 * H, 200.0 + H)
WIDE = (100.0, 200.0, 100.0 + 2.2 * H, 200.0 + H)
LONG = ("—", "——", "…", "……")


def rng(seed=0):
    return np.random.default_rng(seed)


def writer(seed=0):
    return writer_marks(rng(1000 + seed))


def slot_for(char):
    return WIDE if char in LONG else NARROW


def ink_box(layers, level=0.02):
    """Page-space (x0, y0, x1, y1) of the pixels with coverage > level."""
    cov, _, x, y = layers
    ys, xs = np.nonzero(cov > level)
    return x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1


def centroid(layers):
    cov, _, x, y = layers
    ys, xs = np.mgrid[0:cov.shape[0], 0:cov.shape[1]]
    total = cov.sum()
    return (x + 0.5 + (xs * cov).sum() / total,
            y + 0.5 + (ys * cov).sum() / total)


def components(mask):
    """Number of 8-connected components of a boolean image."""
    seen = np.zeros_like(mask, dtype=bool)
    count = 0
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        count += 1
        stack = [start]
        seen[start] = True
        while stack:
            j, i = stack.pop()
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    a, b = j + dj, i + di
                    if (0 <= a < mask.shape[0] and 0 <= b < mask.shape[1]
                            and mask[a, b] and not seen[a, b]):
                        seen[a, b] = True
                        stack.append((a, b))
    return count


def timing(fn, seeds, repeats=3):
    """CPU seconds of ``fn(seed)``: the median over ``seeds`` of the
    fastest of ``repeats`` calls each.

    Other tests running in parallel only add time: CPU time leaves out
    the waits while descheduled, and the per-seed minimum drops most of
    the rest, while the median over seeds still reflects typical inputs.
    The budgets are ~5x the idle figures and ~2.5x those at load 16
    (on efficiency cores): they catch a blow-up, not a few per cent."""
    fn(0)  # warm-up
    best = []
    for seed in range(seeds):
        times = []
        for _ in range(repeats):
            t = time.process_time()
            fn(seed)
            times.append(time.process_time() - t)
        best.append(min(times))
    return float(np.median(best))


def check_layers(layers):
    cov, dep, x, y = layers
    assert cov.dtype == np.float32 and dep.dtype == np.float32
    assert cov.shape == dep.shape and cov.ndim == 2
    assert isinstance(x, int) and isinstance(y, int)
    assert cov.min() >= 0.0 and cov.max() <= 1.0
    assert dep.min() >= 0.0
    assert np.all(np.isfinite(dep))
    # tight box: every border row and column holds some ink
    assert cov[0].any() and cov[-1].any()
    assert cov[:, 0].any() and cov[:, -1].any()


# -- pen_path ---------------------------------------------------------------

def circle(cx, cy, r, sweep=340.0, n=24, start=90.0):
    t = np.radians(start + np.linspace(0.0, sweep, n))
    return np.stack([cx + r * np.cos(t), cy - r * np.sin(t)], axis=1)


def test_pen_path_line_geometry():
    layers = pen_path([(10.0, 20.0), (50.0, 20.0)], HW)
    check_layers(layers)
    cov, dep, x, y = layers
    # round caps: the box is the segment grown by the half-width
    x0, y0, x1, y1 = ink_box(layers, 0.5)
    assert abs(x0 - (10 - HW)) <= 1 and abs(x1 - (50 + HW)) <= 1
    assert abs(y0 - (20 - HW)) <= 1 and abs(y1 - (20 + HW)) <= 1
    # area of a capsule: 2*hw*L + pi*hw^2
    area = 2 * HW * 40 + math.pi * HW * HW
    assert cov.sum() == pytest.approx(area, rel=0.03)
    # a single pass never darkens itself
    np.testing.assert_allclose(dep, cov, atol=1e-5)


def test_pen_path_depth_not_below_coverage():
    for points in (circle(40, 40, 10), circle(40, 40, 10, sweep=400),
                   [(0, 0), (30, 4), (2, 9), (33, 13)]):
        cov, dep, _, _ = pen_path(points, HW)
        assert np.all(dep >= cov - 1e-6)


def test_pen_path_antialiased_edges():
    for points in ([(10.3, 20.2), (60.7, 31.9)], circle(40, 40, 9)):
        cov = pen_path(points, HW)[0]
        mid = (cov > 0.05) & (cov < 0.95)
        assert mid.sum() >= 10
        # the ramp is about one pixel wide: few partial pixels per edge px
        assert mid.sum() < 1.6 * (cov > 0.5).sum()
    # a horizontal edge at a half pixel gives half coverage
    cov, _, x, y = pen_path([(10.0, 20.5), (40.0, 20.5)], 1.0,
                            supersample=4)
    assert cov[19 - y, 25 - x] == pytest.approx(0.5, abs=0.02)
    assert cov[20 - y, 25 - x] == pytest.approx(1.0, abs=0.02)


def test_pen_path_edge_softness():
    pts = [(10.0, 20.3), (60.0, 31.7)]
    for ss in (1, 4):
        hard = pen_path(pts, HW, supersample=ss)[0]
        soft = pen_path(pts, HW, supersample=ss, edge=2.0)[0]
        part = lambda c: ((c > 0.02) & (c < 0.98)).sum()  # noqa: E731
        assert part(soft) > 1.4 * part(hard)
        assert soft.sum() == pytest.approx(hard.sum(), rel=0.02)


def test_pen_path_supersample_levels_agree():
    points = circle(40, 40, 9)
    a = pen_path(points, HW, supersample=1)
    b = pen_path(points, HW, supersample=4)
    assert a[2:] == b[2:] and a[0].shape == b[0].shape
    assert a[0].sum() == pytest.approx(b[0].sum(), rel=0.03)
    assert np.abs(a[0] - b[0]).max() < 0.2


def test_pen_path_dot_and_zero_length():
    dot = pen_path([(20.0, 30.0)], 3.0)
    check_layers(dot)
    assert dot[0].sum() == pytest.approx(math.pi * 9.0, rel=0.04)
    same = pen_path([(20.0, 30.0)] * 4, 3.0)
    np.testing.assert_allclose(same[0], dot[0], atol=1e-6)
    assert same[2:] == dot[2:]
    # a zero-length stretch inside a path changes nothing
    a = pen_path([(0, 0), (10, 0), (10, 0), (20, 5)], HW)
    b = pen_path([(0, 0), (10, 0), (20, 5)], HW)
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)


def test_pen_path_variable_width_and_density():
    pts = [(0.0, 0.0), (60.0, 0.0)]
    cov, dep, x, y = pen_path(pts, [3.0, 1.0], [1.4, 0.6])
    col = lambda px: cov[:, int(px) - x]  # noqa: E731
    assert col(5).sum() > col(55).sum() * 2.0
    ratio = dep / np.maximum(cov, 1e-6)
    r = int(-y)
    assert ratio[r, 2 - x] == pytest.approx(1.4 - 0.8 * 2 / 60, abs=0.03)
    assert ratio[r, 58 - x] == pytest.approx(0.6 + 0.8 * 2 / 60, abs=0.03)


def test_pen_path_overlap_darkens():
    # a hairpin: out and back over the same paper
    cov, dep, _, _ = pen_path([(0, 0), (40, 0), (40, 1.5), (0, 1.5)], HW)
    ratio = dep / np.maximum(cov, 1e-6)
    assert ratio.max() == pytest.approx(2.0, abs=0.02)
    assert (ratio > 1.9).sum() > 60
    # a 。 that runs past its start is darker where it overlaps
    cov, dep, _, _ = pen_path(circle(30, 30, 9, sweep=390), HW)
    assert (dep > 1.5 * cov + 0.1).sum() > 5
    # one that stops 60° short never darkens
    cov, dep, _, _ = pen_path(circle(30, 30, 9, sweep=300), HW)
    np.testing.assert_allclose(dep, cov, atol=1e-5)
    # a smooth curve does not darken its own inner side
    cov, dep, _, _ = pen_path(circle(30, 30, 6, sweep=200, n=40), HW)
    np.testing.assert_allclose(dep, cov, atol=1e-5)


def test_pen_path_separate_strokes_add():
    one = pen_path([(0, 0), (30, 0)], HW)
    cross = _marks._render([_marks._stroke([(0, 0), (30, 0)], HW),
                            _marks._stroke([(15, -15), (15, 15)], HW)])
    assert one[1].max() <= 1.0 + 1e-5
    assert cross[1].max() == pytest.approx(2.0, abs=0.02)


def test_pen_path_page_coordinates():
    cov, _, x, y = pen_path([(1000.25, 2000.75)], 2.5)
    assert (x, y) == (997, 1998)
    cx, cy = centroid((cov, None, x, y))
    assert cx == pytest.approx(1000.25, abs=0.05)
    assert cy == pytest.approx(2000.75, abs=0.05)


def test_pen_path_rejects_bad_input():
    nan, inf = float("nan"), float("inf")
    line = [(0.0, 0.0), (20.0, 5.0)]
    for args in ((np.zeros((0, 2)), HW), ([(0.0, nan)], HW),
                 ([(5, 5, 1), (20, 5, 1)], HW),  # (N, 3) is not (N, 2)
                 (np.zeros((2, 2, 2)), HW), (line, nan), (line, inf),
                 (line, [HW, nan]), (line, HW, nan), (line, HW, -1.0),
                 (line, HW, [1.0, inf])):
        with pytest.raises(ValueError):
            pen_path(*args)
    # a single point may come as a flat pair
    check_layers(pen_path((20.0, 30.0), HW))


def test_pen_path_performance():
    """A typical 24-point mark at h ~ 80 px renders in <= 0.5 ms (0.3-1.0
    ms measured, idle to load 16)."""
    points = circle(500.3, 300.6, 0.11 * H)
    widths = np.linspace(2.2, 1.6, 24)
    assert timing(lambda seed: pen_path(points, widths), 5, 8) < 2.5e-3


# -- writer habits ----------------------------------------------------------

def test_writer_marks_plain_and_deterministic():
    a = writer_marks(rng(7))
    b = writer_marks(rng(7))
    assert a == b
    assert pickle.loads(pickle.dumps(a)) == a
    for value in a.values():
        assert type(value) in (float, bool)
    assert writer_marks(rng(8)) != a


def test_writer_marks_ranges():
    ws = [writer_marks(rng(i)) for i in range(400)]
    r = np.array([w["period_r"] for w in ws])
    assert r.min() >= 0.08 and r.max() <= 0.15
    assert r.mean() == pytest.approx(0.11, abs=0.004)
    aspect = np.array([w["period_aspect"] for w in ws])
    assert aspect.mean() == pytest.approx(0.92, abs=0.01)
    ccw = np.mean([w["period_ccw"] for w in ws])
    assert ccw == pytest.approx(0.8, abs=0.06)
    tail = np.array([w["comma_tail"] for w in ws])
    assert tail.min() >= 0.15 and tail.max() <= 0.22


# -- punctuation --------------------------------------------------------------

@pytest.mark.parametrize("char", sorted(MARKS))
def test_every_mark_renders_inside_its_slot(char):
    slot = slot_for(char)
    for seed in range(12):
        layers = render_mark(char, slot, H, HW, writer(seed), rng(seed))
        check_layers(layers)
        cov, dep, _, _ = layers
        assert cov.sum() > 10
        assert ((cov > 0.05) & (cov < 0.95)).any()  # antialiased
        # presses and overlaps darker; lifts at most as light as a
        # glyph stroke's
        assert np.all(dep <= 2.6 * cov + 1e-6)
        assert np.all(dep >= 0.8 * cov - 1e-6)
        x0, y0, x1, y1 = ink_box(layers)
        below = 0.15 * H if char in ("，", "；") else 0.0
        slack = 0.03 * H + 1  # the anchor jitter may overhang a little
        assert x0 >= slot[0] - slack and x1 <= slot[2] + slack
        assert y0 >= slot[1] - slack and y1 <= slot[3] + below + slack


def test_mark_deterministic():
    for char in sorted(MARKS):
        a = render_mark(char, slot_for(char), H, HW, writer(), rng(5))
        b = render_mark(char, slot_for(char), H, HW, writer(), rng(5))
        assert a[2:] == b[2:]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    a = render_mark("。", NARROW, H, HW, writer(), rng(5))
    c = render_mark("。", NARROW, H, HW, writer(), rng(6))
    assert a[0].shape != c[0].shape or not np.array_equal(a[0], c[0])


def test_mark_rejects_other_chars():
    with pytest.raises(ValueError):
        render_mark("！", NARROW, H, HW, writer(), rng())


def test_mark_anchors_zh_cn():
    for seed in range(10):
        w = writer(seed)
        sw = NARROW[2] - NARROW[0]
        cx, cy = centroid(render_mark("。", NARROW, H, HW, w, rng(seed)))
        assert cy > NARROW[1] + 0.65 * H  # sits low
        assert cx < NARROW[0] + 0.5 * sw  # and to the left
        qx, qy = centroid(render_mark("“", NARROW, H, HW, w, rng(seed)))
        assert qy < NARROW[1] + 0.3 * H  # at the top
        assert qx > NARROW[0] + 0.5 * sw  # opening quote: top right
        qx, qy = centroid(render_mark("”", NARROW, H, HW, w, rng(seed)))
        assert qy < NARROW[1] + 0.3 * H
        assert qx < NARROW[0] + 0.5 * sw  # closing quote: top left
        _, cy = centroid(render_mark("：", NARROW, H, HW, w, rng(seed)))
        assert abs(cy - (NARROW[1] + 0.55 * H)) < 0.1 * H


def test_mark_zh_tw_anchor_differs():
    slot = (100.0, 200.0, 100.0 + 0.9 * H, 200.0 + H)
    for char in ("。", "，", "、"):
        for seed in range(6):
            cn = centroid(render_mark(char, slot, H, HW, writer(seed),
                                      rng(seed), locale="zh-CN"))
            tw = centroid(render_mark(char, slot, H, HW, writer(seed),
                                      rng(seed), locale="zh-TW"))
            assert cn[0] < tw[0] - 0.1 * H
            assert cn[1] > tw[1] + 0.15 * H
            # zh-TW centres the mark in its slot
            assert abs(tw[0] - 0.5 * (slot[0] + slot[2])) < 0.12 * H
            assert abs(tw[1] - 0.5 * (slot[1] + slot[3])) < 0.12 * H


def test_period_is_not_a_closed_circle():
    """Sweeps 300-380° with a shrinking radius: a gap or an overlap."""
    gaps = 0
    for seed in range(60):
        w = writer(seed % 15)
        (pts, hw, _), = _marks._period(H, HW, 2 * HW, w, rng(seed), 1.0)
        if len(pts) == 25:  # drop the landing tick
            pts = pts[1:]
        c = pts.mean(axis=0)
        ang = np.unwrap(np.arctan2(-(pts[:, 1] - c[1]), pts[:, 0] - c[0]))
        sweep = abs(math.degrees(ang[-1] - ang[0]))
        assert 290.0 <= sweep <= 390.0
        assert abs(sweep - 360.0) > 0.5 or np.hypot(
            *(pts[-1] - pts[0])) > 0.5
        rad = np.hypot(*(pts - c).T)
        assert (rad.max() - rad.min()) / rad.mean() > 0.04
        gaps += sweep < 355.0
        # diameter clamp: ink 0.20-0.30 h (plus the shape noise)
        span = (pts[:, 0].max() - pts[:, 0].min() + 2 * hw.max())
        assert 0.17 * H < span < 0.36 * H
    assert 5 < gaps < 55  # both gaps and overlaps occur


def test_period_direction_follows_writer():
    for ccw in (True, False):
        agree = 0
        for seed in range(40):
            w = dict(writer(seed), period_ccw=ccw)
            (pts, _, _), = _marks._period(H, HW, 2 * HW, w, rng(seed), 1.0)
            c = pts.mean(axis=0)
            ang = np.unwrap(np.arctan2(-(pts[:, 1] - c[1]),
                                       pts[:, 0] - c[0]))
            agree += (ang[-1] > ang[0]) == ccw
        assert agree >= 36  # 5 % of instances may go the other way


def test_comma_tail_points_down_left():
    for seed in range(40):
        w = writer(seed)
        strokes, head = _marks._comma(H, HW, 2 * HW, w, rng(seed), 1.0)
        (pts, width, _), = strokes
        tip = pts[-1] - pts[-3]
        assert tip[0] < 0 and tip[1] > 0  # heading down-left
        heading = math.degrees(math.atan2(-tip[1], tip[0])) % 360
        assert 190 <= heading <= 245
        assert pts[-1][1] > head[1] + 0.1 * H  # tail below the head
        assert pts[-1][0] < head[0]
        assert width[-1] < 0.6 * width[0]  # tapers
        height = (pts[:, 1] + width).max() - (pts[:, 1] - width).min()
        assert 0.24 * H <= height <= 0.37 * H
        # and through the renderer: the lower part of the ink is left
        cov, _, x, y = render_mark("，", NARROW, H, HW, w, rng(seed))
        rows = np.flatnonzero(cov.max(axis=1) > 0.3)
        top = cov[rows[0]:rows[0] + 4]
        low = cov[rows[-1] - 3:rows[-1] + 1]
        cols = np.arange(cov.shape[1])
        assert ((low * cols).sum() / low.sum()
                < (top * cols).sum() / top.sum())


def test_dun_and_dots():
    for seed in range(20):
        w = writer(seed)
        (pts, width, _), = _marks._dun(H, HW, 2 * HW, w, rng(seed), 1.0)
        d = pts[-1] - pts[0]
        angle = math.degrees(math.atan2(d[1], d[0]))  # below horizontal
        assert 30 <= angle <= 55 and d[0] > 0
        assert width[-1] > width[0]  # widens into the press
        layers = render_mark("：", NARROW, H, HW, w, rng(seed))
        cov = layers[0]
        rows = np.flatnonzero(cov.max(axis=1) > 0.3)
        assert np.diff(rows).max() > 0.25 * H  # two separate dots
        for char in ("．", "："):
            cov = render_mark(char, NARROW, H, HW, w, rng(seed))[0]
            assert (cov > 0.5).any(axis=0).sum() >= 1.2 * 2 * HW - 1


def test_quote_pairs_and_singles():
    for seed in range(10):
        for char, strokes in (("“", 2), ("”", 2), ("‘", 1), ("’", 1)):
            cov = render_mark(char, NARROW, H, HW, writer(seed),
                              rng(seed))[0]
            assert components(cov > 0.5) == strokes


def test_dash_spans_the_slot():
    for seed in range(10):
        layers = render_mark("——", WIDE, H, HW, writer(seed), rng(seed))
        x0, y0, x1, y1 = ink_box(layers, 0.3)
        sw = WIDE[2] - WIDE[0]
        assert x1 - x0 > 0.8 * sw
        assert y1 - y0 < 0.18 * H  # nearly straight
        _, cy = centroid(layers)
        assert abs(cy - (WIDE[1] + 0.5 * H)) < 0.08 * H
        cols = (layers[0] > 0.3).any(axis=0)
        assert cols[np.flatnonzero(cols)[0]:np.flatnonzero(cols)[-1]].all()
        single = render_mark("—", WIDE, H, HW, writer(seed), rng(seed))
        np.testing.assert_array_equal(single[0], layers[0])


def test_dash_follows_rotation():
    up = render_mark("——", WIDE, H, HW, writer(), rng(3), rotation=0.06)
    cov, _, x, y = up
    half = cov.shape[1] // 2
    left = centroid((cov[:, :half], None, x, y))
    right = centroid((cov[:, half:], None, x + half, y))
    assert right[1] < left[1] - 0.04 * half  # counter-clockwise: right up


def test_ellipsis_dots():
    for seed in range(20):
        w = writer(seed)
        for char, slot, n in (("……", WIDE, 6), ("…", WIDE, 6),
                              ("…", (0.0, 0.0, 0.95 * H, H), 3)):
            cov = render_mark(char, slot, H, HW, w, rng(seed))[0]
            cols = (cov > 0.3).any(axis=0).astype(int)
            runs = np.count_nonzero(np.diff(np.r_[0, cols]) == 1)
            assert runs == n
    split = 0
    for seed in range(200):
        w = dict(writer(seed), ellipsis_split=0.5)
        cov = render_mark("……", WIDE, H, HW, w, rng(seed))[0]
        cols = (cov > 0.3).any(axis=0).astype(int)
        starts = np.flatnonzero(np.diff(np.r_[0, cols]) == 1)
        gaps = np.diff(starts)
        split += gaps[2] > 1.35 * np.median(gaps)
    assert 60 < split < 140


def test_mark_density_and_size_sigma():
    a = render_mark("。", NARROW, H, HW, writer(), rng(2))
    b = render_mark("。", NARROW, H, HW, writer(), rng(2), density=0.5)
    np.testing.assert_allclose(b[1], 0.5 * a[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(a[0], b[0])
    w = dict(writer(), period_r=0.09)  # clear of the diameter clamp
    def spread(sigma):
        widths = [render_mark("。", NARROW, H, HW, w, rng(s),
                              size_sigma=sigma)[0].shape[1]
                  for s in range(30)]
        return np.std(widths)
    assert spread(0.0) < 0.7 * spread(0.13)


def test_mark_performance():
    """LY9: about 0.3 ms per mark (0.2-1.7 ms measured, idle to load 16)."""
    w = writer()
    for char in ("。", "，", "——", "……"):
        assert timing(lambda seed: render_mark(
            char, slot_for(char), H, HW, w, rng(seed)), 10) < 4e-3, char


# -- corrections --------------------------------------------------------------

BOX = (300.0, 100.0, 378.0, 178.0)


@pytest.mark.parametrize("kind", _marks.STRIKES + ("zigzag", "coil"))
def test_strike_kinds(kind):
    for seed in range(6):
        layers = render_strike(kind, BOX, HW, rng(seed))
        check_layers(layers)
        cov, dep, _, _ = layers
        assert ((cov > 0.05) & (cov < 0.95)).any()
        assert np.all(dep >= 0.8 * cov - 1e-6)
        x0, y0, x1, y1 = ink_box(layers)
        bw = BOX[2] - BOX[0]
        bh = BOX[3] - BOX[1]
        # crosses the box and overshoots it a little, never wildly
        assert x0 < BOX[0] + 0.1 * bw and x1 > BOX[2] - 0.1 * bw
        assert x0 > BOX[0] - 0.3 * bw and x1 < BOX[2] + 0.3 * bw
        assert y0 > BOX[1] - 0.35 * bh and y1 < BOX[3] + 0.35 * bh


def test_strike_line_shapes():
    for seed in range(10):
        cov, dep, x, y = render_strike("line", BOX, HW, rng(seed))
        x0, y0, x1, y1 = ink_box((cov, dep, x, y), 0.3)
        assert x0 < BOX[0] - 0.03 * H and x1 > BOX[2] + 0.03 * H
        assert y1 - y0 < 0.3 * H  # near horizontal
        cy = centroid((cov, dep, x, y))[1]
        assert abs(cy - 0.5 * (BOX[1] + BOX[3])) < 0.25 * H
        assert dep.max() < 1.4  # a single stroke does not pile up
        cov2 = render_strike("double", BOX, HW, rng(seed))[0]
        rows = (cov2 > 0.5).any(axis=1)
        assert rows.sum() > (cov > 0.5).any(axis=1).sum()


def test_strike_cross_darkens_where_it_crosses():
    for seed in range(5):
        cov, dep, _, _ = render_strike("cross", BOX, HW, rng(seed))
        assert (dep > 1.6 * cov + 0.2).any()


def test_scribble_is_a_dense_scrawl_not_a_blob():
    """涂改 (FX5): the char's core is blotted out and the ink pools where
    the legs overlap, but paper shows between the legs, most near the
    ragged edge, and over one char the patch is wider than tall."""
    for kind in ("zigzag", "coil"):
        core_cov, core_paper, edge_paper, wide = [], [], [], 0
        for seed in range(12):
            cov, dep, x, y = render_strike(kind, BOX, HW, rng(seed), h=H)
            core = np.zeros(cov.shape, bool)
            core[int(BOX[1] + 0.25 * H) - y:int(BOX[3] - 0.25 * H) - y,
                 int(BOX[0] + 0.25 * H) - x:int(BOX[2] - 0.25 * H) - x] = True
            x0, y0, x1, y1 = ink_box((cov, dep, x, y), 0.3)
            patch = np.zeros(cov.shape, bool)
            patch[y0 - y:y1 - y, x0 - x:x1 - x] = True
            core_cov.append(cov[core].mean())
            core_paper.append((cov[core] < 0.2).mean())
            edge_paper.append((cov[patch & ~core] < 0.2).mean())
            assert dep.max() > 1.8  # pooled where legs cross
            wide += x1 - x0 > y1 - y0
        assert min(core_cov) > 0.6 and np.median(core_cov) > 0.85, kind
        assert min(edge_paper) > 0.12, kind  # not a solid sticker
        assert np.median(edge_paper) > np.median(core_paper) + 0.15, kind
        assert wide >= 10, kind


def test_strike_density_and_errors():
    a = render_strike("slash", BOX, HW, rng(1))
    b = render_strike("slash", BOX, HW, rng(1), density=0.8)
    np.testing.assert_allclose(b[1], 0.8 * a[1], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        render_strike("wave", BOX, HW, rng())
    # a flipped box is fine
    flipped = render_strike("line", (BOX[2], BOX[3], BOX[0], BOX[1]), HW,
                            rng(1))
    check_layers(flipped)


def test_strike_deterministic():
    for kind in _marks.STRIKES:
        a = render_strike(kind, BOX, HW, rng(9))
        b = render_strike(kind, BOX, HW, rng(9))
        assert a[2:] == b[2:]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_strike_performance():
    """FX5: 2-6 ms per correction (measured, idle to load 16: line
    0.4-1.3, zigzag 3.0-7.4, coil 6.3-17 ms)."""
    for kind, budget in (("line", 4e-3), ("zigzag", 25e-3),
                         ("coil", 50e-3)):
        assert timing(lambda seed: render_strike(
            kind, BOX, HW, rng(seed), h=H), 7) < budget, kind


def test_pick_strike_mix():
    r = rng(4)
    draws = [pick_strike(r) for _ in range(5000)]
    for kind, p in (("line", 0.35), ("double", 0.2), ("scribble", 0.25),
                    ("cross", 0.1), ("slash", 0.1)):
        assert draws.count(kind) / 5000.0 == pytest.approx(p, abs=0.025)
    r = rng(4)
    assert {pick_strike(r, {"slash": 1.0, "line": 0.0})
            for _ in range(50)} == {"slash"}
    with pytest.raises(ValueError):
        pick_strike(r, {"line": 0.0})
    assert pick_strike(rng(3)) == pick_strike(rng(3))


def test_caret():
    for seed in range(10):
        layers = render_caret(400.0, 300.0, H, HW, rng(seed))
        check_layers(layers)
        cov, dep, x, y = layers
        x0, y0, x1, y1 = ink_box(layers, 0.3)
        assert y0 >= 300.0 - HW - 1  # apex at or below the baseline
        assert 0.18 * H < y1 - y0 < 0.4 * H  # 0.25 h + the pen
        assert 0.16 * H < x1 - x0 < 0.4 * H
        assert abs(0.5 * (x0 + x1) - 400.0) < 0.08 * H
        # ∧: the top rows hold the apex only, the bottom rows two legs
        top = (cov[y0 - y + 2] > 0.5).astype(int)
        bottom = (cov[int(y0 + 0.65 * (y1 - y0)) - y] > 0.5).astype(int)
        assert np.count_nonzero(np.diff(np.r_[0, top]) == 1) == 1
        assert np.count_nonzero(np.diff(np.r_[0, bottom]) == 1) == 2
    a = render_caret(400.0, 300.0, H, HW, rng(3))
    b = render_caret(400.0, 300.0, H, HW, rng(3))
    np.testing.assert_array_equal(a[0], b[0])


def test_merge():
    a = pen_path([(0, 0), (20, 0)], HW)
    b = pen_path([(10, -10), (10, 10)], HW)
    cov, dep, x, y = _marks.merge(a, b)
    assert (x, y) == (min(a[2], b[2]), min(a[3], b[3]))
    assert cov.max() <= 1.0
    assert dep.max() == pytest.approx(2.0, abs=0.02)
    assert dep.sum() == pytest.approx(a[1].sum() + b[1].sum(), rel=1e-5)


# -- input validation, placement and the pen cap ----------------------------

NAN = float("nan")
INF = float("inf")
GEL = 0.35 * 300 / 25.4 / 2.0  # gel pen half-width at 300 dpi, 2.07 px
BALL = 0.30 * 300 / 25.4 / 2.0  # ballpoint, 1.77 px


def test_merge_of_nothing():
    cov, dep, x, y = _marks.merge()
    assert cov.shape == dep.shape == (1, 1) and not cov.any()
    assert _marks.merge(None, None)[0].shape == (1, 1)


def test_mark_rejects_bad_input():
    w = writer()
    for kwargs in ({"slot": (0.0, NAN, 36.0, 80.0)}, {"slot": (0, 0, 1)},
                   {"h": NAN}, {"h": INF}, {"pen_hw": NAN},
                   {"pen_hw": -1.0}, {"rotation": NAN}, {"density": NAN},
                   {"density": -0.5}, {"size_sigma": -0.1},
                   {"size_sigma": NAN}, {"edge": INF}):
        args = dict(slot=NARROW, h=H, pen_hw=HW)
        args.update(kwargs)
        with pytest.raises(ValueError):
            render_mark("。", args.pop("slot"), args.pop("h"),
                        args.pop("pen_hw"), w, rng(), **args)


def test_strike_and_caret_reject_bad_input():
    for kwargs in ({"box": (0.0, 0.0, NAN, 10.0)}, {"box": (1, 2)},
                   {"pen_hw": NAN}, {"pen_hw": -2.0}, {"h": NAN},
                   {"h": -5.0}, {"density": NAN}, {"density": -1.0},
                   {"edge": NAN}, {"mess": NAN}):
        args = dict(box=BOX, pen_hw=HW)
        args.update(kwargs)
        with pytest.raises(ValueError):
            render_strike("line", args.pop("box"), args.pop("pen_hw"),
                          rng(), **args)
    for args in ((NAN, 300.0, H, HW), (400.0, INF, H, HW),
                 (400.0, 300.0, NAN, HW), (400.0, 300.0, H, NAN)):
        with pytest.raises(ValueError):
            render_caret(*args, rng())
    with pytest.raises(ValueError):
        render_caret(400.0, 300.0, H, HW, rng(), density=NAN)


def test_extreme_size_sigma_never_flips_a_mark():
    for seed in range(20):
        layers = render_mark("，", NARROW, H, HW, writer(seed), rng(seed),
                             size_sigma=0.6)
        check_layers(layers)
        assert layers[0].sum() > 10


def spy_strokes(monkeypatch):
    """Record every stroke list handed to the renderer."""
    seen = []
    real = _marks._render

    def spy(strokes, *args, **kwargs):
        seen.append([(p.copy(), np.array(hw), np.array(rho))
                     for p, hw, rho in strokes])
        return real(strokes, *args, **kwargs)

    monkeypatch.setattr(_marks, "_render", spy)
    return seen


@pytest.mark.parametrize("pen", [0.6, BALL, GEL])
def test_marks_never_wider_than_the_pen(monkeypatch, pen):
    """IC5 / golden rule 4: start presses show in the ink, not as a mark
    fatter than 1.15 x the pen; lifts are never lighter than 0.85."""
    seen = spy_strokes(monkeypatch)
    density = 0.9
    for seed in range(6):
        w = dict(writer(seed), start_press=1.22)  # the heaviest presser
        for char in sorted(MARKS):
            render_mark(char, slot_for(char), H, pen, w, rng(seed),
                        density=density)
        for kind in _marks.STRIKES + ("zigzag", "coil"):
            render_strike(kind, BOX, pen, rng(seed), density=density, h=H)
        render_caret(400.0, 300.0, H, pen, rng(seed), density=density)
    hw = np.concatenate([s[1] for call in seen for s in call])
    rho = np.concatenate([s[2] for call in seen for s in call])
    pen_hw = max(pen, _marks._MIN_HW)
    assert hw.max() <= 1.15 * pen_hw + 1e-9
    assert hw.min() >= min(_marks._MIN_HW, pen_hw) - 1e-9
    assert (hw > 1.04 * pen_hw).any()  # the presses are still there
    assert rho.min() >= 0.85 * density - 1e-9
    assert (rho < 0.97 * density).any()  # and so are the lifts


def test_mark_jitter_survives_a_narrow_slot():
    """A 。 that the slot pushes against its left edge still varies in
    position (anchor jitter 0.03 h, LY9) and overhangs at most ~0.03 h."""
    slot = (100.0, 200.0, 100.0 + 0.42 * H, 200.0 + H)
    gaps = []
    for seed in range(120):
        cov, _, x, _ = render_mark("。", slot, H, HW, writer(seed % 30),
                                   rng(seed))
        cols = np.flatnonzero((cov > 0.02).any(axis=0))
        gaps.append(x + cols[0] - slot[0])
    gaps = np.array(gaps)
    assert np.mean(np.abs(gaps) < 0.5) < 0.4
    assert gaps.std() > 0.015 * H
    assert gaps.min() >= -0.03 * H - 1.5


def test_mark_in_negative_slot_is_a_pure_shift():
    for char in ("。", "，", "“", "……"):
        slot = slot_for(char)
        moved = (slot[0] - 437.0, slot[1] - 251.0, slot[2] - 437.0,
                 slot[3] - 251.0)
        a = render_mark(char, slot, H, HW, writer(2), rng(8))
        b = render_mark(char, moved, H, HW, writer(2), rng(8))
        assert (b[2], b[3]) == (a[2] - 437, a[3] - 251)
        np.testing.assert_allclose(b[0], a[0], atol=1e-3)
        np.testing.assert_allclose(b[1], a[1], atol=1e-3)


def orientation(cov):
    """Principal axis angle of the ink, radians, as seen on the page
    (counter-clockwise positive)."""
    ys, xs = np.mgrid[0:cov.shape[0], 0:cov.shape[1]]
    m = cov.sum()
    cx, cy = (xs * cov).sum() / m, (ys * cov).sum() / m
    mu20 = ((xs - cx) ** 2 * cov).sum()
    mu02 = ((ys - cy) ** 2 * cov).sum()
    mu11 = ((xs - cx) * (ys - cy) * cov).sum()
    return -0.5 * math.atan2(2 * mu11, mu20 - mu02)


def test_marks_follow_rotation():
    slot = (100.0, 200.0, 100.0 + 1.0 * H, 200.0 + H)  # room to turn
    r = 0.2
    for seed in range(6):
        w = writer(seed)
        for char in ("，", "“"):
            flat = render_mark(char, slot, H, HW, w, rng(seed))[0]
            turned = render_mark(char, slot, H, HW, w, rng(seed),
                                 rotation=r)[0]
            d = orientation(turned) - orientation(flat)
            d = (d + math.pi / 2) % math.pi - math.pi / 2
            assert d == pytest.approx(r, abs=0.07)
        # 。 turns about the slot centre with the baseline
        a = centroid(render_mark("。", slot, H, HW, w, rng(seed)))
        b = centroid(render_mark("。", slot, H, HW, w, rng(seed),
                                 rotation=r))
        c = np.array([(slot[0] + slot[2]) / 2, (slot[1] + slot[3]) / 2])
        v = np.array(a) - c
        expect = c + np.array([math.cos(r) * v[0] + math.sin(r) * v[1],
                               -math.sin(r) * v[0] + math.cos(r) * v[1]])
        assert np.hypot(*(np.array(b) - expect)) < 0.04 * H


def dot_runs(cov):
    cols = (cov > 0.3).any(axis=0).astype(int)
    return np.count_nonzero(np.diff(np.r_[0, cols]) == 1)


@pytest.mark.parametrize("pen", [BALL, GEL])
def test_ellipsis_dots_never_merge(pen):
    """A … squeezed at a line end keeps three separate dots, overflowing
    its slot a little rather than turning into ‥ or a dash."""
    for sw in (12.0, 18.0, 24.0, 30.0, 36.0, 48.0):
        slot = (0.0, 0.0, sw, H)
        for seed in range(15):
            layers = render_mark("…", slot, H, pen, writer(seed), rng(seed))
            assert dot_runs(layers[0]) == 3
            x0, _, x1, _ = ink_box(layers)
            assert x1 - x0 < max(sw + 0.06 * H, 0.4 * H) + 2


def test_messy_ellipsis_sometimes_three_dots():
    def three(sigma):
        return np.mean([dot_runs(render_mark(
            "……", WIDE, H, HW, writer(s % 20), rng(s),
            size_sigma=sigma)[0]) == 3 for s in range(200)])
    assert three(0.10) == 0.0
    assert 0.1 < three(0.13) < 0.3


# -- strikes over small, flat and odd boxes -----------------------------------

@pytest.mark.parametrize("pen", [BALL, GEL])
@pytest.mark.parametrize("kind", _marks.STRIKES + ("zigzag", "coil"))
def test_strike_never_fails_on_tiny_boxes(kind, pen):
    """一, a one-stroke partial glyph or a speck: every kind draws a
    plausible strike over 0-6 px tall boxes and never aborts the page."""
    for bh in range(7):
        for bw in (0.0, 4.0, 20.0, 70.0):
            box = (50.3, 50.6, 50.3 + bw, 50.6 + bh)
            for h in (None, H):
                for seed in range(4):
                    layers = render_strike(kind, box, pen, rng(seed), h=h)
                    check_layers(layers)
                    x0, y0, x1, y1 = ink_box(layers)
                    assert layers[0].sum() > 20
                    # the strike covers the box centre, not some other spot
                    assert x0 <= box[0] + bw / 2 <= x1
                    assert y0 - 2 <= box[1] + bh / 2 <= y1 + 2


def test_strike_sizes_come_from_h_on_flat_boxes():
    """Over 一 (70 x 6 px at h 80) the strikes keep their FX5 sizes: two
    distinct lines, a real overshoot, a slant that crosses the stroke and
    a scribble at least 0.3 h tall."""
    box = (100.0, 100.0, 170.0, 106.0)
    cx = int((box[0] + box[2]) / 2)
    for seed in range(12):
        cov, dep, x, y = render_strike("line", box, BALL, rng(seed), h=H)
        x0, y0, x1, y1 = ink_box((cov, dep, x, y), 0.3)
        assert x0 <= box[0] - 0.04 * H and x1 >= box[2] + 0.04 * H
        assert y1 - y0 > (box[3] - box[1]) + 2 * BALL + 2  # crosses it
        cov = render_strike("double", box, BALL, rng(seed), h=H)[0]
        x = render_strike("double", box, BALL, rng(seed), h=H)[2]
        col = (cov[:, cx - x] > 0.5).astype(int)
        runs = np.flatnonzero(np.diff(np.r_[0, col, 0]) != 0).reshape(-1, 2)
        assert len(runs) == 2  # never one fused bar
        assert (runs[:, 1] - runs[:, 0]).max() <= 2 * 1.15 * BALL + 2
        for kind in ("zigzag", "coil"):
            layers = render_strike(kind, box, BALL, rng(seed), h=H)
            _, y0, _, y1 = ink_box(layers, 0.3)
            assert y1 - y0 >= 0.3 * H


def crossings(pts, y):
    """x positions where the polyline ``pts`` crosses the row ``y``."""
    d = pts[:, 1] - y
    return [pts[i, 0] + (pts[i + 1, 0] - pts[i, 0]) * d[i] / (d[i] - d[i + 1])
            for i in np.flatnonzero(d[:-1] * d[1:] <= 0) if d[i] != d[i + 1]]


@pytest.mark.parametrize("pen", [BALL, GEL])
@pytest.mark.parametrize("size", [(64, 10), (40, 5), (20, 4)])
def test_strike_lines_cross_a_flat_stroke(size, pen):
    """Over 一 or a short first 横 every strike line passes over the
    stroke itself (two lines that only sandwich it read as a slanted 三
    or ≥), and the two lines of a double stay apart where they cross."""
    bw, bh = size
    box = (100.0, 100.0, 100.0 + bw, 100.0 + bh)
    cy = 100.0 + bh / 2.0
    for seed in range(150):
        for double in (False, True):
            lines = [p[0] for p in _marks._strike_line(box, H, pen,
                                                       rng(seed), double)]
            assert len(lines) == (2 if double else 1)
            on = []
            for pts in lines:
                xs = [x for x in crossings(pts, cy) if box[0] <= x <= box[2]]
                assert xs, (seed, double)
                on.append(xs[0])
            if double:
                for x, other in zip(on, lines[::-1]):
                    assert abs(_marks._y_at(other, x) - cy) > 2 * pen + 1


def test_strike_without_h_guesses_it_from_the_box():
    """Callers that omit h: a box one stroke thick (一) stands for a
    character about bw / 0.85 tall, so the strike shows clear of the
    stroke; a glyph, word or 丨 box keeps its own height."""
    flat = (100.0, 100.0, 164.0, 110.0)
    for box, h in ((flat, 64.0 / 0.85), ((100.0, 100.0, 500.0, 180.0), 80.0),
                   ((100.0, 100.0, 106.0, 180.0), 80.0), (BOX, 78.0)):
        for kind in ("line", "double", "zigzag"):
            a = render_strike(kind, box, BALL, rng(3))
            b = render_strike(kind, box, BALL, rng(3), h=h)
            assert a[2:] == b[2:]
            np.testing.assert_array_equal(a[0], b[0])
    shares = []
    for seed in range(40):
        cov, _, _, y = render_strike("line", flat, BALL, rng(seed))
        rows = np.arange(cov.shape[0]) + y + 0.5
        off = (rows < flat[1] - BALL) | (rows > flat[3] + BALL)
        shares.append(cov[off].sum() / cov.sum())
    assert min(shares) > 0.08 and np.median(shares) > 0.35  # was 0.07


def font_ink(char, size=100, at=(100, 100)):
    """The test font's ``char`` as strike ``ink`` (coverage, x0, y0) and its
    ink box, plus the font's CJK ink height."""
    font = get_default_font(size)

    def draw(ch):
        im = PIL.Image.new("L", (2 * size, 2 * size), 0)
        PIL.ImageDraw.Draw(im).text((size // 2, size // 2), ch, font=font,
                                    fill=255)
        return np.asarray(im, np.float32) / 255.0

    cov = draw(char)
    ys, xs = np.nonzero(cov > 0.3)
    box = (at[0] + xs.min(), at[1] + ys.min(), at[0] + xs.max() + 1,
           at[1] + ys.max() + 1)
    ref = np.nonzero(draw("国") > 0.3)[0]
    return (cov, at[0], at[1]), box, float(ref.max() - ref.min() + 1)


def on_ink(pts, ink):
    """Pixels of the line's path lying on the glyph's ink."""
    cov, x0, y0 = ink
    arc = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts,
                                                             axis=0).T))))
    u = np.linspace(0.0, arc[-1], int(arc[-1]))
    col = np.floor(np.interp(u, arc, pts[:, 0])).astype(int) - x0
    row = np.floor(np.interp(u, arc, pts[:, 1])).astype(int) - y0
    ok = ((col >= 0) & (col < cov.shape[1]) & (row >= 0)
          & (row < cov.shape[0]))
    return int((cov[row[ok], col[ok]] >= 0.5).sum())


@pytest.mark.parametrize("pen", [BALL, GEL])
@pytest.mark.parametrize("char", ["一", "二", "三"])
def test_strike_lines_run_over_the_struck_ink(char, pen):
    """Without the glyph a line through the middle of 二 or 三 passes
    between the strokes (83-93 % / 53-58 % of lines with the test font),
    which reads as 三 or 四. Given the ink, every line runs over it, the
    two lines of a double stay two lines, and a char the lines already
    cross keeps its strike unchanged."""
    ink, box, h = font_ink(char)
    for seed in range(80):
        for double in (False, True):
            lines = [p[0] for p in _marks._strike_line(box, h, pen,
                                                       rng(seed), double,
                                                       ink)]
            assert len(lines) == (2 if double else 1)
            for pts in lines:
                assert on_ink(pts, ink) >= 2, (seed, double)
            if double:  # two lines, never fused into one bar
                xs = np.linspace(box[0] + 0.2 * (box[2] - box[0]),
                                 box[2] - 0.2 * (box[2] - box[0]), 9)
                assert max(abs(_marks._y_at(lines[0], x)
                               - _marks._y_at(lines[1], x))
                           for x in xs) > 2 * pen + 1
    ink, box, h = font_ink("国")
    for seed in range(20):
        plain = _marks._strike_line(box, h, pen, rng(seed), True)
        aimed = _marks._strike_line(box, h, pen, rng(seed), True, ink)
        for a, b in zip(plain, aimed):
            np.testing.assert_array_equal(a[0], b[0])


def test_strike_ink_argument():
    ink, box, h = font_ink("二")
    a = render_strike("double", box, BALL, rng(2), h=h, ink=ink)
    b = render_strike("double", box, BALL, rng(2), h=h, ink=ink)
    np.testing.assert_array_equal(a[0], b[0])
    check_layers(a)
    for bad in ((ink[0], 1), (np.zeros((0, 4)), 0, 0),
                (np.full((4, 4), NAN), 0, 0), (np.zeros(5), 0, 0), "ink"):
        with pytest.raises(ValueError):
            render_strike("line", box, BALL, rng(), h=h, ink=bad)


def test_strike_without_h_over_a_speck_is_char_sized():
    """A dot-sized box (丶, a one-dot partial glyph) still stands for a
    character: at least 16 pen half-widths, not a strike the size of the
    dot."""
    for box in ((100.0, 100.0, 108.0, 108.0), (100.0, 100.0, 100.0, 100.0)):
        for kind in ("line", "zigzag"):
            x0, _, x1, _ = ink_box(render_strike(kind, box, BALL, rng(1)))
            assert x1 - x0 > 0.35 * 16 * BALL
    assert _marks._guess_h(8.0, 8.0, BALL) == pytest.approx(16 * BALL)
    assert _marks._guess_h(64.0, 10.0, BALL) == pytest.approx(64.0 / 0.85)


def test_strike_sizes_scale_with_h():
    def overshoot(h):
        out = []
        for seed in range(20):
            x0, _, x1, _ = ink_box(render_strike("line", BOX, HW, rng(seed),
                                                 h=h), 0.3)
            out.append((BOX[0] - x0) + (x1 - BOX[2]))
        return np.mean(out)
    assert overshoot(2 * H) > 1.6 * overshoot(H)
    # FX5: U(0.05, 0.15) h each side
    assert 0.12 * H < overshoot(H) < 0.32 * H


def test_strike_line_mostly_droops():
    """The quadratic sag of a strike is mostly a droop (FX5), sometimes
    an arch, never always the same way."""
    down = 0
    for seed in range(300):
        (pts, _, _), = _marks._strike_line(BOX, H, HW, rng(seed), False)
        pts = pts[np.argsort(pts[:, 0])]
        c = np.polyfit(pts[:, 0] - pts[:, 0].mean(), pts[:, 1], 2)[0]
        down += c < 0  # y down: the middle lower than the chord
    assert 0.55 < down / 300.0 < 0.85


def test_scribble_variant_follows_mess(monkeypatch):
    calls = {"zigzag": 0, "coil": 0}

    def stub(name):
        def f(*args):
            calls[name] += 1
            return []  # draws nothing: render_strike falls back to a line
        return f

    for name in calls:
        monkeypatch.setattr(_marks, "_" + name, stub(name))
    for seed in range(60):
        check_layers(render_strike("scribble", BOX, HW, rng(seed),
                                   mess=0.0))
    assert calls["coil"] == 0  # neat writers hatch
    for seed in range(200):
        render_strike("scribble", BOX, HW, rng(seed), mess=1.0)
    assert 0.45 < calls["coil"] / 200.0 < 0.75


def test_coil_is_round_and_irregular():
    """No polygon facets or jumps at 300 % and no drawn-spring regularity:
    the loop tops wander and the advance per loop varies."""
    wander, spread = [], []
    for seed in range(10):
        passes = _marks._coil(BOX, H, HW, rng(seed))
        assert 1 <= len(passes) <= 2  # one pen-down, at times a hatch
        (pts, _, _), = passes[0]
        y = pts[:, 1]
        tops = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:]))
        assert tops.size >= 6
        wander.append(y[tops + 1].std())
        adv = np.abs(np.diff(pts[tops + 1, 0]))
        spread.append(adv.std() / adv.mean())
    assert np.median(wander) > 0.03 * H
    assert np.median(spread) > 0.15


@pytest.mark.parametrize("kind", ["zigzag", "coil"])
def test_scribble_is_one_smooth_pen_path(kind):
    """Every pass is a continuous pen path: no facets (the old 12-gon
    loops: 4-9 px), no jumps where the travel turns round, and drawn with
    the pen's own width."""
    fn = _marks._zigzag if kind == "zigzag" else _marks._coil
    for seed in range(20):
        for stroke in fn(BOX, H, HW, rng(seed)):
            (pts, hw, rho), = _marks._inked(stroke, 1.0, HW)
            corner = np.hypot(*(pts[1:-1] - (pts[:-2] + pts[2:]) / 2).T)
            assert corner.max() < 1.5
            assert np.hypot(*np.diff(pts, axis=0).T).max() < 0.1 * H
            assert hw.max() <= 1.15 * HW + 1e-9
            assert np.median(hw) > 0.9 * HW
            assert 0.85 <= rho.min() and rho.max() < 1.3

# coding: utf-8
"""Page rendering: perturb every placed glyph and put the ink on paper.

The layout owns each glyph's global transform (size, aspect, rotation,
slant, rise) and ink density. The renderer adds what happens *inside* a
glyph: coupled jitter of its components (35% of it a persistent habit of
that character), a gentle elastic bend, the pen that draws it and the
density of each stroke. Every glyph draws from its own generator keyed by
(page, index), so pages come out identical whatever the worker pool.
"""
import math
from typing import Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw

from handright import _analysis
from handright import _fonts
from handright import _glyph
from handright import _ink
from handright import styles as _styles
from handright._layout import (CARET, MARK, OVERLAY, PARTIAL, SCRIBBLE,
                               STRUCK, PageDraft, Placement)
from handright._rng import RENDER_STREAM, generator
from handright._writer import habit_entropy, pen as _pen

try:
    from handright import _marks
except ImportError:  # pragma: no cover - module built separately
    _marks = None

_STRIKE_ARGS = (frozenset(__import__("inspect").signature(
    _marks.render_strike).parameters) if _marks is not None else frozenset())
_WARP_GRID = 4
_PRESSURE_GRID = 3
_HABIT_STREAM = 3
_HABIT_SHARE = math.sqrt(0.35)
_OCCURRENCE_SHARE = math.sqrt(0.65)


class Renderer(object):
    """Picklable callable turning a :class:`PageDraft` into an image."""

    def __init__(self, templates, entropy: int, effect=None) -> None:
        self._templates = tuple(templates)
        self._entropy = entropy
        self._effect = effect

    def __call__(self, draft: PageDraft) -> PIL.Image.Image:
        tpl = self._templates[draft.template]
        coverage, depth = render_layers(draft, tpl, self._entropy)
        saturation, grain = _pen_ink(tpl)
        page = _ink.composite(tpl.background, coverage, depth, tpl.fill,
                              tpl.antialias, tpl.blend, saturation, grain)
        if self._effect is not None:
            return self._effect.apply(page, coverage, self._entropy,
                                      draft.num)
        return page


def _pen_ink(tpl) -> Tuple[Optional[float], float]:
    name = tpl.pen if tpl.pen != "font" else "ballpoint"
    p = _pen(name, tpl.pen_width, tpl.dpi)
    return p.saturation, p.grain


class _Context(object):
    """Per-page constants derived from the template."""

    def __init__(self, tpl, entropy: int) -> None:
        self.tpl = tpl
        self.ss = tpl.supersample
        self.habit = habit_entropy(tpl, entropy)
        self.states = tpl.font_states
        self.adjust = tpl.font_adjust
        self.pen = None if tpl.pen == "font" else _pen(tpl.pen, tpl.pen_width,
                                                       tpl.dpi)
        marks_pen = _pen(tpl.pen if tpl.pen != "font" else "ballpoint",
                         tpl.pen_width, tpl.dpi)
        self.pen_hw = marks_pen.width / 2.0
        self.pen_edge = marks_pen.edge
        self.mark_size_sigma = {"neat": 0.08, "messy": 0.13,
                                "rushed": 0.13}.get(tpl.style, 0.10)
        self.line_h = None
        self.strike_mess = {"neat": 0.0, "messy": 1.0,
                            "rushed": 1.0}.get(tpl.style, 0.5)
        self.branch_sigma = _styles.value(tpl.style, "branch_density_sigma")
        self.allograph_strength = _styles.value(tpl.style,
                                                "allograph_strength")
        self.taper_p = _styles.value(tpl.style, "taper_p")
        self._allographs = {}
        self.writer_marks = None
        if _marks is not None:
            self.writer_marks = _marks.writer_marks(
                generator(self.habit, 12))
        self._cal = {}
        self._ref_h = None

    def allograph(self, p: Placement, bitmap: _fonts.GlyphBitmap):
        key = (p.font, p.char, p.form)
        if key not in self._allographs:
            cal = self.calibration(p.font)
            h = (cal.h if cal is not None else 0.75 * self.tpl.font_size)
            rng = generator(self.habit, 13, p.font, ord(p.char[0]), p.form)
            self._allographs[key] = _glyph.make_allograph(
                rng, bitmap.ox, bitmap.oy, bitmap.width, bitmap.height,
                self.allograph_strength * h * self.ss)
        return self._allographs[key]

    def calibration(self, font: int):
        if font not in self._cal:
            self._cal[font] = _analysis.calibrate(self.states[font], self.ss)
        return self._cal[font]

    def source_radius(self, font: int) -> int:
        radius = self.adjust[font][0]
        if (self.tpl.stroke_width and self.pen is not None
                and not isinstance(self.states[font], _fonts.HandState)
                and self.calibration(font) is not None):
            # RC3 adds width after inking, keeping the skeleton unchanged.
            radius -= round(self.tpl.stroke_width * self.ss)
        return radius

    def ink_height(self, p: Placement) -> float:
        """CJK ink height (page px) of the line glyph ``p`` was written in,
        at its own size: the font's calibrated height, else the layout's
        reference height over the size factor matching this source to it
        (a hand without reference chars), times the glyph's scale."""
        cal = self.calibration(p.font)
        if cal is not None:
            base = cal.h
        else:
            if self._ref_h is None:
                self._ref_h = next(
                    (c.h for c in map(self.calibration,
                                      range(len(self.states)))
                     if c is not None), 0.75 * self.tpl.font_size)
            base = self._ref_h / max(self.adjust[p.font][1], 1e-6)
        return base * p.scale * p.stretch


def render_layers(draft: PageDraft, tpl, entropy: int
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Ink coverage and ink depth of a page (float32 arrays)."""
    width, height = tpl.size
    coverage = np.zeros((height, width), dtype=np.float32)
    depth = np.zeros((height, width), dtype=np.float32)
    ctx = _Context(tpl, entropy)
    for index, p in enumerate(draft.glyphs):
        rng = generator(entropy, RENDER_STREAM, draft.num, index)
        if p.flags & CARET:
            cov, dep, x, y = _caret(p, ctx, rng)
            if cov is not None:
                _accumulate(coverage, depth, cov, dep, x, y)
            continue
        if p.flags & MARK and _marks is not None:
            slot = (p.x, p.y, p.x + p.scale * p.stretch, p.y + p.scale)
            cov, dep, x, y = _marks.render_mark(
                p.char[0], slot, p.scale, ctx.pen_hw, ctx.writer_marks, rng,
                rotation=p.rotation, locale=tpl.punctuation_locale,
                density=p.density, size_sigma=ctx.mark_size_sigma,
                edge=ctx.pen_edge)
            if cov is not None:
                _accumulate(coverage, depth, cov, dep, x, y)
            continue
        bitmap = _fonts.glyph(ctx.states[p.font], p.char, ctx.ss,
                              ctx.source_radius(p.font), p.variant)
        if bitmap.empty:
            continue
        if p.flags & PARTIAL:
            bitmap = _partial(bitmap, p.flags >> 8)
        if p.flags & OVERLAY:
            bitmap, p = _retrace(bitmap, p, ctx, rng)
        cov, dep, x, y = _draw(bitmap, p, ctx, rng)
        if cov is None:
            continue
        if p.density != 1.0:
            dep *= p.density
        if p.flags & STRUCK:
            cov, dep, x, y = _strike(cov, dep, x, y, bitmap, ctx, rng,
                                     bool(p.flags & SCRIBBLE), p)
        _accumulate(coverage, depth, cov, dep, x, y)
    return coverage, depth


def render_alpha(glyphs, tpl, rng=None) -> np.ndarray:
    """Ink coverage of a page (kept for tests and tools)."""
    return render_layers(PageDraft(0, 0, tuple(glyphs)), tpl, 0)[0]


class _Quirks(object):
    """Persistent per-character habits of a persona.

    Drawn from a generator seeded by (persona, source, char, variant), so a
    character is deformed the same way every time it is written, like a
    person's own way of writing it, before the per-instance jitter.
    """
    __slots__ = ("rotation", "slant", "offsets", "warp", "warp_amplitude")

    def __init__(self, tpl, p: Placement, bitmap: _fonts.GlyphBitmap) -> None:
        strength = tpl.persona_strength
        size = tpl.font_size * tpl.supersample
        q = generator(tpl.persona_entropy, 11, p.font, ord(p.char[0]),
                      p.variant)
        self.rotation = float(q.normal(0.0, 0.02 * strength))
        self.slant = float(q.normal(0.0, 0.04 * strength))
        n = len(bitmap.components)
        self.offsets = q.normal(0.0, 1.0, size=(n, 3)) * np.array(
            [size / 40.0, size / 40.0, 0.04]) * strength
        self.warp = q.standard_normal((_WARP_GRID, _WARP_GRID, 2))
        self.warp_amplitude = size / 90.0 * strength


def _normal(rng, habit, shape=()):
    """Habit share from the character's own stream, the rest fresh."""
    return (_HABIT_SHARE * habit.standard_normal(shape)
            + _OCCURRENCE_SHARE * rng.standard_normal(shape))


def _draw(bitmap: _fonts.GlyphBitmap, p: Placement, ctx: _Context,
          rng: np.random.Generator):
    tpl = ctx.tpl
    ss = ctx.ss
    mess = p.mess
    sx_g = p.scale
    sy_g = p.scale * p.stretch
    state = ctx.states[p.font]
    hand = isinstance(state, _fonts.HandState)
    quirks = (_Quirks(tpl, p, bitmap) if tpl.persona_entropy is not None
              else None)
    gcx = (bitmap.ox + bitmap.width / 2.0) * sx_g
    gcy = (bitmap.oy + bitmap.height / 2.0) * sy_g
    rotation = p.rotation
    slant = p.slant + ctx.adjust[p.font][2]
    if quirks is not None:
        rotation += quirks.rotation
        slant += quirks.slant
    glob = (_glyph.rotate(rotation, gcx, gcy) @ _glyph.shear(slant, gcy)
            @ _glyph.rise(p.rise, gcx) @ _glyph.scale(sx_g, sy_g))
    # coupled component jitter (GT2)
    habit = generator(ctx.habit, _HABIT_STREAM, p.font, ord(p.char[0]),
                      p.variant)
    comps = bitmap.components
    stroke = _stroke_width(bitmap, ss) * ss
    group_ids, pivots = _analysis.groups(bitmap, stroke)
    n_groups = len(pivots)
    sizes = np.bincount(group_ids, minlength=n_groups)
    area_ref = float(np.median([c.area for c in comps]))
    scale = max(p.scale, 1e-6)
    base_t = tpl.perturb_x_sigma * mess * ss / scale
    base_ty = tpl.perturb_y_sigma * mess * ss / scale
    base_r = tpl.perturb_theta_sigma * mess
    group_draw = _normal(rng, habit, (n_groups, 4))
    own_draw = _normal(rng, habit, (len(comps), 4))
    norm = 1.0 / math.sqrt(0.75 ** 2 + 0.25 ** 2)
    angles = (_analysis.principal_angles(bitmap)
              if tpl.perturb_stretch_sigma else ())
    locals_ = []
    densities = []
    for i, comp in enumerate(comps):
        g = group_ids[i]
        d = (0.75 * group_draw[g] + 0.25 * own_draw[i]) * norm
        f = min(max((area_ref / max(comp.area, 1)) ** 0.25, 0.6), 2.5)
        dx = d[0] * base_t * f
        dy = d[1] * base_ty * f
        theta = d[2] * base_r * f
        if base_r > 0:
            limit = math.radians(8.0)
            theta = min(max(theta, -limit), limit)
        grow = 1.0 + 0.03 * mess * d[3]
        if quirks is not None:
            qx, qy, qt = quirks.offsets[i]
            dx += qx
            dy += qy
            theta += qt
        px, py = pivots[g] if sizes[g] > 1 else (comp.cx, comp.cy)
        local = (_glyph.translate(dx, dy) @ _glyph.rotate(theta, px, py)
                 @ _glyph.scale(grow, cx=px, cy=py))
        if angles:
            # GT3: length changes along the ink axis only. Keep it invertible.
            delta = rng.normal(0.0, tpl.perturb_stretch_sigma)
            factor = 1.0 + min(0.15, max(-0.15, delta))
            cx, cy = comp.cx, comp.cy
            local = (local @ _glyph.rotate(-angles[i], cx, cy)
                     @ _glyph.scale(factor, 1.0, cx, cy)
                     @ _glyph.rotate(angles[i], cx, cy))
        locals_.append(local)
        if ctx.branch_sigma > 0:
            densities.append(float(np.clip(math.exp(
                rng.normal(0.0, ctx.branch_sigma * math.sqrt(mess))),
                0.5, 1.6)))
        else:
            densities.append(1.0)
    warp = rng.standard_normal((_WARP_GRID, _WARP_GRID, 2))
    amplitude = tpl.warp_sigma * mess * ss
    if quirks is not None:
        qa = quirks.warp_amplitude
        total = math.hypot(amplitude, qa)
        if total > 0:
            warp = (warp * amplitude + quirks.warp * qa) / total
        amplitude = total
    if tpl.perturb_thickness_sigma:
        jitter = rng.normal(0.0, tpl.perturb_thickness_sigma, len(comps))
        radii = np.clip(jitter, -max(tpl.stroke_width, 0),
                        min(8, tpl.font_size / 4))
        bitmap = _fonts.vary_radius(bitmap, np.rint(radii * ss).astype(int))
    shader = None
    if ctx.pen is not None and not hand:
        cal = ctx.calibration(p.font)
        if cal is not None:
            hw_font = cal.hw * ss + ctx.source_radius(p.font)
            offset = tpl.stroke_width * ss
            band = math.ceil(0.5 * hw_font + 2 * ss + 2 + max(offset, 0))
            pen = ctx.pen
            fields = _analysis.pen_fields(bitmap, band)
            p_taper = min(ctx.taper_p * mess, 0.95)
            tapers = tuple(float(rng.uniform(0.6, 1.0))
                           if rng.random() < p_taper else 0.0
                           for _ in fields)
            shader = _glyph.PenShader(
                fields, max(hw_font, 0.5),
                pen.width / 2.0 * ss, pen.gamma, pen.mono, pen.edge * ss,
                offset, True, rng.standard_normal(
                    (_PRESSURE_GRID, _PRESSURE_GRID)),
                pen.pressure * math.sqrt(mess), tapers,
                0.07 * cal.h * ss)
    allograph = None
    if not hand and ctx.allograph_strength > 0 and not p.flags & PARTIAL:
        allograph = ctx.allograph(p, bitmap)
    return _glyph.draw_glyph(bitmap, ss, (p.x, p.y), glob, locals_,
                             densities, warp, amplitude, shader, allograph)


def _stroke_width(bitmap: _fonts.GlyphBitmap, ss: int) -> float:
    """Rough pen width of a glyph in page px: ink area / skeleton length."""
    area = bitmap.ink
    if area <= 0:
        return 2.0
    # a glyph's strokes are ~ (width + height) * 1.5 long on average
    length = (bitmap.width + bitmap.height) * 1.5
    return max(area / max(length, 1.0) / ss, 1.0)


def _partial(bitmap: _fonts.GlyphBitmap, k: int) -> _fonts.GlyphBitmap:
    """The first ``k`` components in rough writing order (top to bottom,
    left to right): a character abandoned half way."""
    comps = sorted(bitmap.components,
                   key=lambda c: (round(c.y0 / max(bitmap.height / 4.0, 1)),
                                  c.x0))
    keep = tuple(comps[:max(k, 1)])
    return bitmap._replace(components=keep, cache={})


def _retrace(bitmap: _fonts.GlyphBitmap, p: Placement, ctx: _Context,
             rng: np.random.Generator):
    """A glyph gone over again: some of its strokes (connected parts, each
    at p 0.6), the second pass a little off the first (N(0, 0.5) pen
    half-widths, N(0, 1°)), never a uniformly bolder copy."""
    comps = bitmap.components
    if len(comps) > 1:
        keep = rng.random(len(comps)) < 0.6
        if not keep.any():
            keep[int(rng.integers(len(comps)))] = True
        bitmap = bitmap._replace(components=tuple(
            c for c, k in zip(comps, keep) if k), cache={})
    hw = ctx.pen_hw
    return bitmap, p._replace(
        x=p.x + float(rng.normal(0.0, 0.5 * hw)),
        y=p.y + float(rng.normal(0.0, 0.5 * hw)),
        rotation=p.rotation + float(rng.normal(0.0, math.radians(1.0))))


def _caret(p: Placement, ctx: _Context, rng: np.random.Generator):
    """An insertion mark ∧ at the gap (x, baseline y)."""
    if _marks is not None and hasattr(_marks, "render_caret"):
        return _marks.render_caret(p.x, p.y, p.scale, ctx.pen_hw, rng,
                                   edge=ctx.pen_edge)
    h = p.scale
    ss = 4
    w = int(math.ceil(0.3 * h)) + 4
    t = int(math.ceil(0.3 * h)) + 4
    image = PIL.Image.new("L", (w * ss, t * ss), 0)
    pts = [(2, t - 2), (w / 2.0, 2), (w - 2, t - 2)]
    PIL.ImageDraw.Draw(image).line(
        [(x * ss, y * ss) for x, y in pts], fill=255,
        width=max(int(round(ctx.pen_hw * 2 * ss)), 1), joint="curve")
    cov = np.asarray(image, dtype=np.float32).reshape(
        t, ss, w, ss).mean(axis=(1, 3)) / 255.0
    return cov, cov.copy(), int(round(p.x - w / 2.0)), int(round(p.y - 2))


def _strike(alpha: np.ndarray, depth: np.ndarray, x: int, y: int,
            bitmap: _fonts.GlyphBitmap, ctx: _Context,
            rng: np.random.Generator, scribble: bool = False,
            p: Optional[Placement] = None):
    """Cross out a glyph (a slip of the pen), sized by the ink height of
    the char as written and with line strikes running over its ink."""
    ys, xs = np.nonzero(alpha > 0.3)
    if ys.size == 0:
        return alpha, depth, x, y
    box = (x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1)
    tpl = ctx.tpl
    if _marks is not None and tpl.strikethrough_probability:
        # The 8.7 diagonal uses page pixels and degrees, not pen millimetres.
        size = tpl.font_size
        length = rng.normal(size * math.sqrt(2), tpl.strikethrough_length_sigma)
        angle = math.radians(rng.normal(45, tpl.strikethrough_angle_sigma))
        width = rng.normal(tpl.strikethrough_width, tpl.strikethrough_width_sigma)
        radius = min(max(length, 1.0), 2 * size) * 5 / 14
        center = (np.array(box[:2]) + box[2:]) / 2
        offset = radius * np.array([math.cos(angle), math.sin(angle)])
        stroke = _marks.pen_path([center - offset, center + offset],
                                 min(max(width, 1.0), size) / 2)
        return _merge(alpha, depth, x, y, *stroke)
    if _marks is not None:
        if scribble:
            kind = "scribble"
        else:
            kind = "double" if rng.random() < 0.35 else "line"
            if rng.random() < 0.15:
                kind = "slash"
        kwargs = {"edge": ctx.pen_edge, "mess": ctx.strike_mess}
        if "h" in _STRIKE_ARGS and p is not None:
            kwargs["h"] = ctx.ink_height(p)
        if "ink" in _STRIKE_ARGS:
            kwargs["ink"] = (alpha, x, y)
        cov, dep, sx, sy = _marks.render_strike(kind, box, ctx.pen_hw, rng,
                                                **kwargs)
        if cov is not None:
            return _merge(alpha, depth, x, y, cov, dep, sx, sy)
    return _crude_strike(alpha, depth, x, y, box, ctx, rng)


def _merge(a_cov, a_dep, ax, ay, b_cov, b_dep, bx, by):
    """Union of two coverage/depth patches on a common canvas."""
    x0 = min(ax, bx)
    y0 = min(ay, by)
    x1 = max(ax + a_cov.shape[1], bx + b_cov.shape[1])
    y1 = max(ay + a_cov.shape[0], by + b_cov.shape[0])
    cov = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    dep = np.zeros_like(cov)
    _accumulate(cov, dep, a_cov, a_dep, ax - x0, ay - y0)
    _accumulate(cov, dep, b_cov, b_dep, bx - x0, by - y0)
    return cov, dep, x0, y0


def _crude_strike(alpha, depth, x, y, box, ctx, rng):
    h, w = alpha.shape
    x0, y0, x1, y1 = (box[0] - x, box[1] - y, box[2] - x, box[3] - y)
    ss = 4
    pen = max(ctx.pen_hw * 2.0, 1.0)
    image = PIL.Image.new("L", (w * ss, h * ss), 0)
    draw = PIL.ImageDraw.Draw(image)
    cy = (y0 + y1) / 2.0
    pad = 0.12 * (x1 - x0 + 1)
    pts = []
    for i in range(9):
        t = i / 8.0
        pts.append(((x0 - pad + (x1 - x0 + 2 * pad) * t) * ss,
                    (cy + math.sin(t * math.pi) * rng.normal(0, pen * 0.5))
                    * ss))
    draw.line(pts, fill=255, width=max(int(round(pen * ss)), 1),
              joint="curve")
    stroke = np.asarray(image, dtype=np.float32).reshape(
        h, ss, w, ss).mean(axis=(1, 3)) / 255.0
    return alpha + stroke - alpha * stroke, depth + stroke, x, y


def _accumulate(coverage: np.ndarray, depth: np.ndarray, cov: np.ndarray,
                dep: np.ndarray, x: int, y: int) -> None:
    height, width = coverage.shape
    h, w = cov.shape
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + w, width)
    y1 = min(y + h, height)
    if x1 <= x0 or y1 <= y0:
        return
    src = cov[y0 - y:y1 - y, x0 - x:x1 - x]
    dst = coverage[y0:y1, x0:x1]
    dst += src - dst * src
    depth[y0:y1, x0:x1] += dep[y0 - y:y1 - y, x0 - x:x1 - x]


composite = _ink.composite

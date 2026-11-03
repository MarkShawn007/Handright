# coding: utf-8
"""Per-glyph geometric perturbation.

Every component of a glyph gets its own affine transform (on top of a global
per-glyph transform) and the whole glyph can be bent by a smooth displacement
field. All of that is folded into one inverse mapping per component and
sampled with bilinear interpolation on a supersampled canvas, so rotated
strokes stay solid and edges stay smooth.
"""
import math
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np
import PIL.Image

from handright._fonts import GlyphBitmap

Matrix = np.ndarray  # 3x3 homogeneous 2D transform


def identity() -> Matrix:
    return np.eye(3)


def translate(dx: float, dy: float) -> Matrix:
    m = np.eye(3)
    m[0, 2] = dx
    m[1, 2] = dy
    return m


def rotate(theta: float, cx: float = 0.0, cy: float = 0.0) -> Matrix:
    """Counter-clockwise on screen (y axis pointing down) for theta > 0."""
    c = math.cos(theta)
    s = math.sin(theta)
    m = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    if cx or cy:
        return translate(cx, cy) @ m @ translate(-cx, -cy)
    return m


def scale(sx: float, sy: Optional[float] = None, cx: float = 0.0,
          cy: float = 0.0) -> Matrix:
    sy = sx if sy is None else sy
    m = np.diag([sx, sy, 1.0])
    if cx or cy:
        return translate(cx, cy) @ m @ translate(-cx, -cy)
    return m


def shear(k: float, cy: float = 0.0) -> Matrix:
    """Slant: points above ``cy`` move right for k > 0 (forward lean)."""
    m = np.eye(3)
    m[0, 1] = -k
    m[0, 2] = k * cy
    return m


def rise(k: float, cx: float = 0.0) -> Matrix:
    """Vertical shear: horizontal strokes climb to the right for k > 0
    while vertical strokes stay vertical (横画上扬)."""
    m = np.eye(3)
    m[1, 0] = -k
    m[1, 2] = k * cx
    return m


def _bilinear(src: np.ndarray, x: np.ndarray, y: np.ndarray,
              fill: float = 0.0) -> np.ndarray:
    """Sample ``src`` at fractional index coordinates (``fill`` outside)."""
    h, w = src.shape
    padded = np.full((h + 2, w + 2), fill, dtype=np.float32)
    padded[1:-1, 1:-1] = src
    x = x + 1.0
    y = y + 1.0
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    x0 = x0.astype(np.intp)
    y0 = y0.astype(np.intp)
    inside = (x0 >= 0) & (x0 <= w) & (y0 >= 0) & (y0 <= h)
    np.clip(x0, 0, w, out=x0)
    np.clip(y0, 0, h, out=y0)
    top = padded[y0, x0] * (1 - fx) + padded[y0, x0 + 1] * fx
    bottom = padded[y0 + 1, x0] * (1 - fx) + padded[y0 + 1, x0 + 1] * fx
    out = top * (1 - fy) + bottom * fy
    out[~inside] = fill
    return out


_MAX_STRAIN = 0.12


def warp_field(grid: np.ndarray, width: int, height: int, amplitude: float
               ) -> Tuple[np.ndarray, np.ndarray]:
    """A smooth displacement field over a ``height x width`` canvas.

    ``grid`` is a (g, g, 2) array of standard normal draws, upsampled with
    bicubic interpolation (smoothstep has zero slope at the nodes and so
    concentrates strain in bands: the rubber look), normalised to unit
    spread, scaled by ``amplitude`` and capped so that no part of the glyph
    is stretched by more than 12%.
    """
    fields = []
    for k in range(2):
        f = PIL.Image.fromarray(grid[:, :, k].astype(np.float32), "F")
        f = np.asarray(f.resize((width, height), PIL.Image.BICUBIC),
                       dtype=np.float32)
        sd = float(f.std())
        fields.append(f * (amplitude / sd) if sd > 1e-6 else f * 0)
    strain = 0.0
    for f in fields:
        gy, gx = np.gradient(f)
        strain = max(strain, float(np.abs(gx).max()), float(np.abs(gy).max()))
    if strain > _MAX_STRAIN:
        k = _MAX_STRAIN / strain
        fields = [f * k for f in fields]
    return fields[0], fields[1]


def _bilinear3(src: np.ndarray, x: np.ndarray, y: np.ndarray,
               fill: np.ndarray) -> np.ndarray:
    """Sample a (h, w, k) stack of fields with one gather."""
    h, w, k = src.shape
    padded = np.empty((h + 2, w + 2, k), dtype=np.float32)
    padded[...] = fill
    padded[1:-1, 1:-1] = src
    x = x + 1.0
    y = y + 1.0
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = (x - x0).astype(np.float32)[..., None]
    fy = (y - y0).astype(np.float32)[..., None]
    x0 = np.clip(x0.astype(np.intp), 0, w)
    y0 = np.clip(y0.astype(np.intp), 0, h)
    inside = ((x >= 1.0) & (x < w + 1.0) & (y >= 1.0) & (y < h + 1.0))
    flat = padded.reshape(-1, k)
    stride = w + 2
    i00 = y0 * stride + x0
    top = flat[i00] * (1 - fx) + flat[i00 + 1] * fx
    bottom = flat[i00 + stride] * (1 - fx) + flat[i00 + stride + 1] * fx
    out = top * (1 - fy) + bottom * fy
    out[~inside] = fill
    return out


class Allograph(NamedTuple):
    """A writer's personal form of a character: a smooth non-affine
    displacement over the glyph's ink box, in source pixels (GT7)."""
    ox: float  # ink box of the glyph in source coordinates
    oy: float
    width: float
    height: float
    amps: np.ndarray  # (2 axes, 4 terms)
    phases: np.ndarray  # (2 axes, 4 terms, 2)
    affine: np.ndarray  # (2 axes, 3): least-squares affine part removed
    scale: float


_TERMS = ((1, 1), (1, 2), (2, 1), (2, 2))


def _allograph_raw(amps, phases, u, v):
    out = []
    for axis in range(2):
        d = 0.0
        for k, (i, j) in enumerate(_TERMS):
            d = d + amps[axis, k] * np.sin(math.pi * i * u
                                           + phases[axis, k, 0]) \
                * np.sin(math.pi * j * v + phases[axis, k, 1])
        out.append(d)
    return out


def make_allograph(rng: np.random.Generator, ox: float, oy: float,
                   width: float, height: float, rms: float
                   ) -> Optional[Allograph]:
    if rms <= 0 or width < 2 or height < 2:
        return None
    amps = rng.standard_normal((2, 4))
    phases = rng.uniform(0.0, 2 * math.pi, size=(2, 4, 2))
    n = 17
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    raw = _allograph_raw(amps, phases, u, v)
    design = np.stack([np.ones(u.size), u.ravel(), v.ravel()], axis=1)
    affine = np.zeros((2, 3))
    resid = []
    for axis in range(2):
        coef, *_ = np.linalg.lstsq(design, raw[axis].ravel(), rcond=None)
        affine[axis] = coef
        resid.append(raw[axis] - (design @ coef).reshape(n, n))
    spread = math.sqrt(float(np.mean(resid[0] ** 2 + resid[1] ** 2)))
    if spread < 1e-9:
        return None
    scale = rms / spread
    strain = 0.0
    for r in resid:
        gy, gx = np.gradient(r * scale)
        strain = max(strain, float(np.abs(gx).max()) * (n - 1) / width,
                     float(np.abs(gy).max()) * (n - 1) / height)
    if strain > _MAX_STRAIN:
        scale *= _MAX_STRAIN / strain
    return Allograph(ox, oy, width, height, amps, phases, affine, scale)


def allograph_offset(a: Allograph, x: np.ndarray, y: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray]:
    u = (x - a.ox) / a.width
    v = (y - a.oy) / a.height
    raw = _allograph_raw(a.amps, a.phases, u, v)
    dx = (raw[0] - (a.affine[0, 0] + a.affine[0, 1] * u
                    + a.affine[0, 2] * v)) * a.scale
    dy = (raw[1] - (a.affine[1, 0] + a.affine[1, 1] * u
                    + a.affine[1, 2] * v)) * a.scale
    return dx, dy


class PenShader(NamedTuple):
    """Redraw a component with a physical pen from its distance fields."""
    fields: tuple  # handright._analysis.PenField per component
    hw_font: float  # font's median stroke half-width (supersampled px)
    hw_pen: float  # pen half-width (supersampled px)
    gamma: float  # keeps this share of the font's width contrast
    mono: float  # mix towards a monoline tube around the skeleton
    edge: float  # edge ramp width (supersampled px)
    offset: float  # extra thickening (supersampled px)
    auto: bool  # keep the font's weight when within 20% of the pen
    pressure: Optional[np.ndarray]  # (g, g) normal draws for width pressure
    pressure_sd: float
    tapers: tuple = ()  # per component: how much stroke ends lift (0..1)
    taper_length: float = 0.0  # supersampled px over which an end tapers


def _stack(field, hw_font: float) -> np.ndarray:
    return np.stack([field.sdf, field.hw, field.dsk, field.dend], axis=-1)


def _pen_coverage(shader: PenShader, stack: np.ndarray, sx, sy,
                  scale: float, pressure: Optional[np.ndarray],
                  taper: float = 0.0) -> np.ndarray:
    fill = np.array([-1e3, shader.hw_font, 1e3, 1e4], dtype=np.float32)
    sampled = _bilinear3(stack, sx, sy, fill)
    sdf = sampled[..., 0]
    hw = sampled[..., 1]
    dsk = sampled[..., 2]
    if taper > 0 and shader.taper_length > 0:
        t = np.clip(sampled[..., 3] * scale / shader.taper_length, 0.0, 1.0)
        lift = np.maximum(0.55, t * t * (3.0 - 2.0 * t))
        pressure = (1.0 - taper * (1.0 - lift)) * (
            1.0 if pressure is None else pressure)
    s_o = sdf * scale
    hw_o = np.maximum(hw * scale, 1e-3)
    d_o = dsk * scale
    base = scale * shader.hw_font
    rho = min(max(shader.hw_pen / max(base, 1e-6), 0.6), 1.4)
    if shader.auto and abs(rho - 1.0) <= 0.2:
        rho = 1.0
    hw_t = rho * base * np.power(hw_o / base, shader.gamma)
    if pressure is not None:
        hw_t = hw_t * pressure
    floor = max(0.6 * shader.edge, 0.55 * shader.hw_pen)
    hw_t = np.maximum(hw_t, floor)
    mono = max(shader.mono, 0.7) if rho < 0.8 else shader.mono
    s_font = s_o - (hw_o - hw_t)
    s_tube = hw_t - d_o
    s_new = (1.0 - mono) * s_font + mono * s_tube + shader.offset
    return np.clip(0.5 + s_new / shader.edge, 0.0, 1.0)


def draw_glyph(
        bitmap: GlyphBitmap,
        supersample: int,
        anchor: Tuple[float, float],
        global_matrix: Matrix,
        local_matrices: Sequence[Matrix],
        densities: Sequence[float],
        warp: Optional[np.ndarray] = None,
        warp_amplitude: float = 0.0,
        pen: Optional[PenShader] = None,
        allograph: Optional[Allograph] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """Render a perturbed glyph.

    ``anchor`` is the pen position on the baseline in page pixels.
    ``global_matrix`` and ``local_matrices`` (one per component) act in
    supersampled pixels relative to the anchor; the component transform is
    applied first. ``warp`` is a (g, g, 2) grid of standard normal draws
    turned into a smooth displacement of ``warp_amplitude`` supersampled px.
    With ``pen`` the glyph is redrawn from its distance fields with a pen of
    physical width instead of resampling its coverage.

    Returns the ink coverage (float32, 0..1) and ink depth (coverage times
    density, summed over overlapping components) in page pixels, plus the
    page coordinates of their top-left corner, or ``(None, None, 0, 0)`` for
    blank glyphs.
    """
    if bitmap.empty:
        return None, None, 0, 0
    ss = supersample
    axh = anchor[0] * ss
    ayh = anchor[1] * ss
    matrices = [global_matrix @ m for m in local_matrices]
    sources = []
    for i, comp in enumerate(bitmap.components):
        if pen is not None:
            f = pen.fields[i]
            sources.append((f.x0, f.y0, f.sdf.shape[1], f.sdf.shape[0]))
        else:
            sources.append((comp.x0, comp.y0, comp.mask.shape[1],
                            comp.mask.shape[0]))
    boxes = []
    for (sx0, sy0, w, h), m in zip(sources, matrices):
        xs = np.array([sx0, sx0 + w, sx0, sx0 + w])
        ys = np.array([sy0, sy0, sy0 + h, sy0 + h])
        tx = m[0, 0] * xs + m[0, 1] * ys + m[0, 2]
        ty = m[1, 0] * xs + m[1, 1] * ys + m[1, 2]
        boxes.append((tx.min(), ty.min(), tx.max(), ty.max()))
    margin = 2.0
    if warp is not None and warp_amplitude > 0:
        margin += 3.0 * warp_amplitude
    if allograph is not None:
        margin += 3.0 * allograph.scale * 2.0
    xmin = min(b[0] for b in boxes) - margin
    ymin = min(b[1] for b in boxes) - margin
    xmax = max(b[2] for b in boxes) + margin
    ymax = max(b[3] for b in boxes) + margin
    x0p = int(math.floor((axh + xmin) / ss)) * ss
    y0p = int(math.floor((ayh + ymin) / ss)) * ss
    x1p = int(math.ceil((axh + xmax) / ss)) * ss
    y1p = int(math.ceil((ayh + ymax) / ss)) * ss
    # distance fields give analytic coverage: sample them straight at
    # output pixel centres; coverage masks need the supersampled canvas
    step = ss if pen is not None else 1
    width = (x1p - x0p) // step
    height = (y1p - y0p) // step
    canvas = np.zeros((height, width), dtype=np.float32)
    depth = np.zeros((height, width), dtype=np.float32)
    qx = (np.arange(width, dtype=np.float32) + 0.5) * step + np.float32(
        x0p - axh)
    qy = (np.arange(height, dtype=np.float32) + 0.5) * step + np.float32(
        y0p - ayh)
    warped = warp is not None and warp_amplitude > 0
    if warped:
        dx, dy = warp_field(warp, width, height, warp_amplitude)
        if step != 1:  # the field is in supersampled px per output px
            gy, gx = np.gradient(dx)
            strain = max(float(np.abs(gx).max()), float(np.abs(gy).max()))
            limit = _MAX_STRAIN * step
            if strain > limit:
                dx *= limit / strain
                dy *= limit / strain
    stacks = ([_stack(f, pen.hw_font) for f in pen.fields]
              if pen is not None else None)
    pressure = None
    if pen is not None and pen.pressure is not None and pen.pressure_sd > 0:
        f = PIL.Image.fromarray(pen.pressure.astype(np.float32), "F")
        f = np.asarray(f.resize((width, height), PIL.Image.BICUBIC),
                       dtype=np.float32)
        pressure = np.exp(f * pen.pressure_sd)
    for i, ((sx0, sy0, _, _), m, density, box) in enumerate(
            zip(sources, matrices, densities, boxes)):
        i0 = max(int(math.floor((axh + box[0] - margin - x0p) / step)), 0)
        i1 = min(int(math.ceil((axh + box[2] + margin - x0p) / step)) + 1,
                 width)
        j0 = max(int(math.floor((ayh + box[1] - margin - y0p) / step)), 0)
        j1 = min(int(math.ceil((ayh + box[3] + margin - y0p) / step)) + 1,
                 height)
        if i1 <= i0 or j1 <= j0:
            continue
        ux = qx[None, i0:i1]
        uy = qy[j0:j1, None]
        if warped:
            ux = ux - dx[j0:j1, i0:i1]
            uy = uy - dy[j0:j1, i0:i1]
        inv = np.linalg.inv(m).astype(np.float32)
        sx = inv[0, 0] * ux + inv[0, 1] * uy + (inv[0, 2] - np.float32(
            sx0 + 0.5))
        sy = inv[1, 0] * ux + inv[1, 1] * uy + (inv[1, 2] - np.float32(
            sy0 + 0.5))
        sx, sy = np.broadcast_arrays(sx, sy)
        if allograph is not None:
            # p' = p + A(p): one fixed-point step inverts the small field
            px = sx + np.float32(sx0 + 0.5)
            py = sy + np.float32(sy0 + 0.5)
            ax, ay = allograph_offset(allograph, px, py)
            ax, ay = allograph_offset(allograph, px - ax, py - ay)
            sx = (px - ax - np.float32(sx0 + 0.5)).astype(np.float32)
            sy = (py - ay - np.float32(sy0 + 0.5)).astype(np.float32)
        if pen is not None:
            scale = math.sqrt(abs(np.linalg.det(m[:2, :2])))
            value = _pen_coverage(
                pen, stacks[i], sx, sy, scale,
                None if pressure is None else pressure[j0:j1, i0:i1],
                pen.tapers[i] if i < len(pen.tapers) else 0.0)
        else:
            comp = bitmap.components[i]
            value = _bilinear(comp.mask.astype(np.float32) * (1 / 255.0),
                              sx, sy)
        sub = canvas[j0:j1, i0:i1]
        sub += value - sub * value  # union of coverage
        if density != 1.0:
            value *= density
        depth[j0:j1, i0:i1] += value
    if step == 1 and ss > 1:
        shape = (height // ss, ss, width // ss, ss)
        canvas = canvas.reshape(shape).mean(axis=(1, 3))
        depth = depth.reshape(shape).mean(axis=(1, 3))
    return canvas, depth, x0p // ss, y0p // ss

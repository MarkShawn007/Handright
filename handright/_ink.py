# coding: utf-8
"""Ink on paper: coverage-correct Beer–Lambert compositing.

The renderer accumulates two page layers: coverage ``C`` (the union of all
strokes) and depth ``Q`` (coverage times ink density, summed where strokes
overlap). In linear light every channel is attenuated by

    T = (1 - C) + C * exp(-k * d_sat)

with ``d = Q / C``. Anti-aliased edges therefore mix linearly with the
paper, while crossings, which add depth, come out darker, and printed rules
and paper grain stay visible through the ink instead of being painted over.
"""
from typing import Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageColor

# sRGB colour of a normal 3-4 px stroke at density 1 on white paper. Names
# never shadow CSS colour names, so fill="red" still means #ff0000.
INKS = {
    "blue-ballpoint": (32, 50, 130),
    "black-ballpoint": (40, 38, 55),
    "black-gel": (24, 24, 30),
    "blue-black": (34, 44, 84),
    "royal-blue": (30, 60, 165),
    "red-pen": (190, 30, 40),
    "red-ballpoint": (175, 40, 50),
    "green-pen": (30, 110, 60),
    "pencil": (90, 90, 95),
}

_WHITE_REFERENCE = (245.0, 245.0, 243.0)
_SATURATION = 1.6  # Tmax: ballpoint-like overlap saturation
_GRAIN = 0.15  # how strongly paper tooth thins the ink


def resolve_ink(value, mode: str):
    """Turn an ink name / colour spec into a pixel value for ``mode``."""
    if value is None:
        value = "black"
    if isinstance(value, str):
        key = value.lower().replace("_", "-").replace(" ", "-")
        if key in INKS:
            rgb = INKS[key]
            value = "#{:02x}{:02x}{:02x}".format(*rgb)
        if mode == "P":
            raise ValueError("give fill as a palette index for P images")
        if mode in ("I", "F", "I;16"):
            return PIL.ImageColor.getcolor(value, "L")
        if mode in ("CMYK", "YCbCr", "LAB", "HSV"):
            # getcolor() answers these with RGB; convert a real pixel
            rgb = PIL.ImageColor.getrgb(value)[:3]
            return PIL.Image.new("RGB", (1, 1), rgb).convert(mode).getpixel(
                (0, 0))
        return PIL.ImageColor.getcolor(value, mode)
    return value


_LUT = None


def _srgb_to_linear_lut() -> np.ndarray:
    global _LUT
    if _LUT is None:
        v = np.arange(256, dtype=np.float32) / 255.0
        _LUT = np.where(v <= 0.04045, v / 12.92,
                        ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _LUT


def to_linear(values) -> np.ndarray:
    return _srgb_to_linear_lut()[np.asarray(values, dtype=np.uint8)]


def to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    out = np.where(linear <= 0.0031308, linear * 12.92,
                   1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def absorption(ink: Tuple[float, ...], bands: int) -> np.ndarray:
    """Per-channel absorption k such that full coverage at density 1 on
    the white reference gives the ink colour."""
    ink = tuple(ink)[:bands]
    ref = _WHITE_REFERENCE[:bands] if bands == 3 else (
        sum(_WHITE_REFERENCE) / 3.0,)
    ink_lin = to_linear(np.array(ink, dtype=np.float32).clip(0, 255))
    ref_lin = to_linear(np.array(ref, dtype=np.float32).clip(0, 255))
    ratio = np.clip(ink_lin / np.maximum(ref_lin, 1e-6), 1e-3, 1.0)
    return (-np.log(ratio)).astype(np.float32)


def tooth(gray: np.ndarray) -> np.ndarray:
    """Paper height map in 0..1 (0.5 on average) from the background's
    high-pass luminance: valleys of the grain hold less ink."""
    g = gray.astype(np.float32)
    h, w = g.shape
    small = PIL.Image.fromarray(g, "F").resize(
        (max(w // 8, 1), max(h // 8, 1)), PIL.Image.BOX)
    blur = np.asarray(small.resize((w, h), PIL.Image.BICUBIC),
                      dtype=np.float32)
    detail = g - blur
    # printed rules and specks are strong outliers; measure the grain on
    # the rest and treat outliers as neutral paper
    mad = float(np.median(np.abs(detail))) * 1.4826
    if mad <= 1e-6:
        return np.full(g.shape, 0.5, dtype=np.float32)
    detail = np.where(np.abs(detail) > 4.0 * mad, 0.0, detail)
    return np.clip(0.5 + 0.25 * detail / mad, 0.0, 1.0).astype(np.float32)


def composite(background: PIL.Image.Image, coverage: np.ndarray,
              depth: np.ndarray, ink, antialias: bool = True,
              blend: str = "subtractive", saturation: float = _SATURATION,
              grain: float = _GRAIN) -> PIL.Image.Image:
    """Lay ink with ``coverage``/``depth`` layers over ``background``."""
    mode = background.mode
    if not antialias or mode in ("1", "P"):
        canvas = background.copy()
        mask = PIL.Image.fromarray(((coverage >= 0.5) * 255).astype(np.uint8))
        canvas.paste(ink, (0, 0), mask)
        return canvas
    if blend == "subtractive" and mode in ("RGB", "L", "RGBA", "RGBX"):
        return _subtractive(background, coverage, depth, ink, saturation,
                            grain)
    return _normal(background, coverage, depth, ink)


def _optical_depth(coverage: np.ndarray, depth: np.ndarray,
                   saturation: Optional[float]) -> np.ndarray:
    d = depth / np.maximum(coverage, 1e-4)
    if saturation:
        # overlaps saturate, but a single stroke (d = 1) keeps the ink's
        # designed colour
        unit = saturation * (1.0 - np.exp(-1.0 / saturation))
        d = saturation * (1.0 - np.exp(-d / saturation)) / unit
    return d


def _subtractive(background, coverage, depth, ink, saturation, grain):
    mode = background.mode
    color = background.convert("RGB") if mode != "L" else background
    bands = 1 if mode == "L" else 3
    ink_px = (ink,) if isinstance(ink, (int, float)) else tuple(ink)
    if bands == 1 and len(ink_px) >= 3:
        ink_px = (0.299 * ink_px[0] + 0.587 * ink_px[1]
                  + 0.114 * ink_px[2],)
    opacity = 1.0
    if mode == "RGBA" and len(ink_px) == 4:
        opacity = ink_px[3] / 255.0  # the fill's alpha is ink opacity
    k = absorption(ink_px, bands)
    paper = np.asarray(color, dtype=np.uint8)
    if bands == 1:
        paper = paper[..., None]
    out = paper.copy()
    ys, xs = np.nonzero(coverage > 1.0 / 512)
    if ys.size and opacity > 0:
        c = coverage[ys, xs] * opacity
        d = _optical_depth(c, depth[ys, xs], saturation)
        if grain:
            gray = paper.mean(axis=2) if bands == 3 else paper[..., 0]
            h = tooth(gray)[ys, xs]
            d = d * (1.0 + grain * (2.0 * h - 1.0))  # zero-mean grain
        lin = to_linear(paper[ys, xs])
        trans = (1.0 - c)[:, None] + c[:, None] * np.exp(
            -k[None, :] * d[:, None])
        out[ys, xs] = to_srgb(lin * trans)
    if bands == 1:
        result = PIL.Image.fromarray(out[..., 0], "L")
        result.info.update(background.info)
        return result
    result = PIL.Image.fromarray(out, "RGB")
    if mode == "RGBA":
        alpha = np.asarray(background.getchannel("A"), dtype=np.float32)
        if alpha.min() < 255:
            # transparent paper (a torn notch, a sticker sheet): ink there
            # is laid as over-compositing; its colour is the ink over white
            a = alpha / 255.0
            ink_alpha = np.clip(coverage * opacity, 0.0, 1.0)
            out_a = a + ink_alpha * (1.0 - a)
            lin = to_linear(out)
            ink_lin = to_linear(np.array(ink_px[:3], dtype=np.float32).clip(
                0, 255))
            mix = np.where(out_a[..., None] > 0,
                           (lin * a[..., None] + ink_lin * (ink_alpha * (
                               1.0 - a))[..., None])
                           / np.maximum(out_a[..., None], 1e-6), lin)
            alpha = np.clip(out_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
            rgb = to_srgb(mix)
            # where nothing ends up visible the page keeps its own colour
            clear = alpha == 0
            rgb[clear] = np.asarray(color, dtype=np.uint8)[clear]
            result = PIL.Image.fromarray(rgb, "RGB")
        result.putalpha(PIL.Image.fromarray(
            np.clip(alpha + 0.5, 0, 255).astype(np.uint8)
            if alpha.dtype != np.uint8 else alpha))
    elif mode != "RGB":
        result = result.convert(mode)
    result.info.update(background.info)
    return result


def _normal(background, coverage, depth, ink):
    """Plain alpha blending, for modes without a meaningful light model."""
    canvas = background.copy()
    mode = canvas.mode
    alpha = coverage  # density needs a light model; plain blending is flat
    if mode in ("I", "F", "I;16"):
        # paste() blends these byte by byte; do it in numpy instead
        arr = np.asarray(canvas, dtype=np.float64)
        value = float(ink if not isinstance(ink, tuple) else ink[0])
        out = arr * (1.0 - alpha) + value * alpha
        if mode != "F":
            out = np.round(out)
        result = PIL.Image.fromarray(out.astype(
            np.float32 if mode == "F" else np.int32), mode
            if mode != "I;16" else "I").convert(mode)
        result.info.update(background.info)
        return result
    mask = PIL.Image.fromarray(
        np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if mode in ("RGBA", "LA", "PA", "RGBa", "La"):
        rgba = canvas.convert("RGBA")
        if isinstance(ink, int):
            color = (ink, ink, ink, 255)
        elif len(ink) == 2:
            color = (ink[0], ink[0], ink[0], ink[1])
        else:
            color = tuple(ink) + (255,) * (4 - len(ink))
        layer = PIL.Image.new("RGBA", canvas.size, color[:3] + (0,))
        layer_alpha = np.asarray(mask, dtype=np.float32) * (color[3] / 255.0)
        layer.putalpha(PIL.Image.fromarray(
            np.clip(layer_alpha + 0.5, 0, 255).astype(np.uint8)))
        out = PIL.Image.alpha_composite(rgba, layer)
        return out if mode == "RGBA" else out.convert(mode)
    canvas.paste(ink, (0, 0), mask)
    return canvas

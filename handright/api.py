# coding: utf-8
"""One-call front end: text in, handwritten pages out.

Built for scripts and AI agents: every option has a sane default, every
value is validated up front with an actionable message, the random seed is
always reported back, and results are plain JSON-safe dicts::

    from handright import api

    result = api.write("床前明月光，疑是地上霜。", paper="manuscript-400")
    result.pages            # list of PIL images
    result.seed             # pass it back as seed=... to reproduce
    result.save("out/")     # {"pages": [...], "pdf": None, ...}

    api.write_files("正文……", out="out/", pdf=True)   # JSON-safe dict
    api.options()           # fonts, papers, styles, inks, pens, effects
    api.doctor()            # environment check with suggestions

Agent defaults: the page is captured the way real handwritten documents
travel. ``effect="auto"`` (the default) is ``"print-scan"`` (a printed
template, written on in pen, flatbed-scanned) on generated paper and no
capture on a ``background`` image, which already is a photo or scan;
``effect=None`` gives the clean digital page. ``fmt="auto"`` saves JPEG
when the capture ends in a JPEG (as scanners and phones do), else PNG.

The same functions back the ``handright`` command line and the MCP server
(``python -m handright mcp``).
"""
import difflib
import os
import random
import re
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import PIL.Image
import PIL.ImageColor
import PIL.ImageFont

from handright._exceptions import Error, LayoutError

__all__ = (
    "write",
    "write_files",
    "options",
    "doctor",
    "WriteResult",
    "OptionError",
    "SetupError",
    "hint_for",
    "PAPER_NONE",
    "EFFECT_AUTO",
    "AUTO_EFFECT",
    "FORMAT_AUTO",
    "DEFAULTS",
)

#: ``paper`` value for a plain white page with sensible margins.
PAPER_NONE = "none"
#: ``effect`` value: :data:`AUTO_EFFECT` on generated paper, none on a
#: background image.
EFFECT_AUTO = "auto"
#: The capture ``effect="auto"`` picks for generated paper.
AUTO_EFFECT = "print-scan"
#: ``fmt`` value: JPEG when the capture ends in a JPEG, else PNG.
FORMAT_AUTO = "auto"
_NO_EFFECT = ("", "none", "off", "false", "no")

#: Every default of :func:`write` / :func:`write_files` worth telling an
#: agent about (``options()["defaults"]``, ``handright schema``).
DEFAULTS = {
    "paper": "lined", "size": "A4", "dpi": 300, "orientation": "portrait",
    "style": "casual", "ink": "blue-black", "pen": "ballpoint",
    "effect": EFFECT_AUTO, "effect_auto": AUTO_EFFECT,
    "effect_strength": 1.0, "format": FORMAT_AUTO, "typo_rate": 0.0,
    "font": "best installed handwriting font ($HANDRIGHT_FONT wins)",
    "seed": "random, reported back",
}

_LAYOUTS = ("flow", "grid")
_ORIENTATIONS = ("portrait", "landscape")
_MAX_SHEETS = 12  # distinct generated sheets per document, then cycled
_SEED_RANGE = 2 ** 31

STYLE_DESCRIPTIONS = {
    "default": "casual randomness with Handright 8.x spacing",
    "neat": "careful, tidy writing (homework handed in, a clean copy)",
    "casual": "everyday notes; the recommended default",
    "messy": "hurried and uneven",
    "rushed": "messy, faster, tiring over long texts",
}

PEN_DESCRIPTIONS = {
    "ballpoint": "0.30 mm ballpoint, slight skips and blobs (default)",
    "gel": "0.35 mm gel pen, dark and even",
    "fountain": "0.38 mm fountain pen with stroke contrast",
    "pencil": "0.45 mm graphite, grainy",
    "font": "keep the font's own outlines (no pen redraw)",
}


# -- errors -------------------------------------------------------------------
class OptionError(Error, ValueError):
    """An option has an invalid value (the CLI exits with code 2)."""

    def __init__(self, message: str, hint: Optional[str] = None) -> None:
        super().__init__(message)
        self.hint = hint


class SetupError(Error):
    """The environment lacks something (a font, an optional module)."""

    def __init__(self, message: str, hint: Optional[str] = None) -> None:
        super().__init__(message)
        self.hint = hint


def hint_for(exc: BaseException) -> str:
    """A one-line suggestion for fixing ``exc``."""
    hint = getattr(exc, "hint", None)
    if hint:
        return hint
    if isinstance(exc, LayoutError):
        return ("the page leaves no room for the text: lower font_size, "
                "margins or line_spacing, or use a larger size")
    if isinstance(exc, FileNotFoundError):
        return "check the path; relative paths resolve against the cwd"
    if isinstance(exc, MemoryError):
        return "lower dpi, or render fewer pages at a time"
    if isinstance(exc, Error):
        return "run 'handright doctor' to check the installation"
    return ("unexpected error; run 'handright doctor' and report it with "
            "the seed and settings")


def _did_you_mean(value, choices: Sequence[str]) -> str:
    close = difflib.get_close_matches(str(value), list(choices), n=1)
    return " (did you mean {!r}?)".format(close[0]) if close else ""


def _check_choice(name: str, value, choices: Sequence[str]) -> None:
    if value not in choices:
        raise OptionError(
            "unknown {} {!r}{}".format(name, value,
                                       _did_you_mean(value, choices)),
            "choose one of: {}".format(", ".join(map(str, choices))))


# -- small helpers ------------------------------------------------------------
def _jsonable(value):
    """Best-effort conversion of ``value`` to JSON-safe data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return round(value, 6) if value == value else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(
            value, (set, frozenset)) else value
        return [_jsonable(v) for v in items]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if hasattr(value, "item") and callable(value.item):  # numpy scalars
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, PIL.Image.Image):
        return "<image {}x{} {}>".format(value.width, value.height,
                                         value.mode)
    if isinstance(value, PIL.ImageFont.FreeTypeFont):
        return _font_path(value) or repr(value)
    return repr(value)


def _font_path(font) -> Optional[str]:
    path = getattr(font, "path", None)
    if isinstance(path, (str, os.PathLike)):
        return os.path.abspath(os.fspath(path))
    return None


def _template_parameters() -> Dict[str, Dict[str, Any]]:
    from handright._template import Template
    return Template.parameters()


def _style_names() -> Tuple[str, ...]:
    from handright import styles
    return tuple(styles.STYLES)


def _pen_names() -> Tuple[str, ...]:
    try:
        from handright._template import _PENS
        return tuple(_PENS)
    except ImportError:  # pragma: no cover - defensive
        from handright._writer import PENS
        return tuple(PENS) + ("font",)


def _ink_table() -> Dict[str, Tuple[int, int, int]]:
    from handright._ink import INKS
    return dict(INKS)


def _new_seed() -> int:
    return random.SystemRandom().randrange(1, _SEED_RANGE)


def _check_text(text) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    if not isinstance(text, str):
        raise OptionError("text must be a string, got {}".format(
            type(text).__name__))
    if not text.strip():
        raise OptionError("text is empty",
                          "pass the text to write (or a file / stdin)")
    return text


def _check_seed(seed):
    if seed is None:
        return _new_seed()
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise OptionError("seed must be an integer or a string, got "
                          "{!r}".format(seed))
    return seed


# Plain colour words mean "a pen of that colour", not the pure screen
# colour: no pen writes #0000ff or #000000.
_PEN_COLOURS = {
    "blue": "blue-ballpoint", "蓝": "blue-ballpoint", "蓝色": "blue-ballpoint",
    "black": "black-ballpoint", "黑": "black-ballpoint",
    "黑色": "black-ballpoint", "red": "red-pen", "红": "red-pen",
    "红色": "red-pen", "green": "green-pen", "绿": "green-pen",
    "绿色": "green-pen", "蓝黑": "blue-black", "纯蓝": "royal-blue",
    "铅笔": "pencil",
}


def _plausible(rgb) -> tuple:
    """Pull a custom colour into the gamut of real inks: never pure black,
    never a fully saturated screen primary."""
    r, g, b = (float(v) for v in rgb[:3])
    mean = (r + g + b) / 3.0
    spread = max(r, g, b) - min(r, g, b)
    if spread > 190:
        k = 190.0 / spread
        r, g, b = (mean + (v - mean) * k for v in (r, g, b))
    out = tuple(int(round(min(max(v, 15.0), 250.0))) for v in (r, g, b))
    return out + tuple(int(v) for v in rgb[3:4])


def _check_ink(ink, pen: str = "ballpoint"):
    if ink is None:
        return None
    if isinstance(ink, (list, tuple)):
        if len(ink) not in (3, 4) or not all(
                isinstance(v, (int, float)) and 0 <= v <= 255 for v in ink):
            raise OptionError("ink as a colour must be [r, g, b] with "
                              "values 0..255, got {!r}".format(ink))
        return _plausible(ink)
    if not isinstance(ink, str):
        raise OptionError("ink must be a name or a colour, got {!r}".format(
            ink))
    inks = _ink_table()
    key = ink.strip().lower().replace("_", "-").replace(" ", "-")
    if key in inks:
        return key
    if key in _PEN_COLOURS:
        name = _PEN_COLOURS[key]
        if name == "black-ballpoint" and pen == "gel":
            name = "black-gel"
        return name
    try:
        rgb = PIL.ImageColor.getrgb(ink)
    except ValueError:
        raise OptionError(
            "unknown ink {!r}{}".format(ink, _did_you_mean(key, inks)),
            "use a named ink ({}) or a colour such as '#223355'".format(
                ", ".join(inks))) from None
    return _plausible(rgb)


def _parse_size(size):
    """"A4", "a5", (148, 210), [148, 210] or "148x210" (mm)."""
    if isinstance(size, (list, tuple)):
        if len(size) != 2:
            raise OptionError("size must be a name or [width_mm, "
                              "height_mm], got {!r}".format(size))
        return tuple(float(v) for v in size)
    if isinstance(size, str):
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[x×*,]\s*(\d+(?:\.\d+)?)\s*"
                     r"(?:mm)?\s*$", size, re.IGNORECASE)
        if m:
            return float(m.group(1)), float(m.group(2))
        from handright import paper as _paper
        lookup = {k.lower(): k for k in _paper.SIZES}
        key = lookup.get(size.strip().lower())
        if key is None:
            raise OptionError(
                "unknown size {!r}{}".format(
                    size, _did_you_mean(size, list(_paper.SIZES))),
                "use {} or WIDTHxHEIGHT in mm such as 148x210".format(
                    ", ".join(_paper.SIZES)))
        return key
    raise OptionError("size must be a name or [width_mm, height_mm]")


def _page_pixels(size, dpi: float, orientation: str) -> Tuple[int, int]:
    from handright import paper as _paper
    w_mm, h_mm = (_paper.SIZES[size] if isinstance(size, str) else size)
    if (orientation == "landscape") == (w_mm < h_mm):
        w_mm, h_mm = h_mm, w_mm
    return (int(round(w_mm * dpi / 25.4)), int(round(h_mm * dpi / 25.4)))


#: Names an agent learns from the CLI / MCP schema -> what write() takes.
_SAVE_OPTIONS = ("fmt", "format", "out", "output_dir", "pdf", "preview")
_CLI_NAMES = {"paper_opt": "paper_options", "effect_opt": "effect_options",
              "fallback_font": "fallback_fonts", "template": "keyword "
              "arguments (slant=0.1, ...)", "set": "keyword arguments "
              "(slant=0.1, ...)", "augraphy": "effect_options={'augraphy': "
              "['InkBleed', ...]}"}


def _check_overrides(overrides: Dict[str, Any]) -> Dict[str, Any]:
    params = _template_parameters()
    out = {}
    for name, value in overrides.items():
        if name in _SAVE_OPTIONS:
            raise OptionError(
                "{!r} is a saving option, not a write() option".format(name),
                "use write_files(text, out=DIR, fmt='jpg', pdf=True) or "
                "write(text).save(DIR, fmt='jpg', pdf=True)")
        if name in _CLI_NAMES:
            raise OptionError(
                "unknown option {!r}: in Python it is {}".format(
                    name, _CLI_NAMES[name]),
                "write() keywords: 'handright schema' (python section)")
        if name not in params:
            raise OptionError(
                "unknown option {!r}{}".format(name,
                                               _did_you_mean(name, params)),
                "Template parameters are listed by 'handright schema' or "
                "handright.Template.parameters()")
        out[name] = value
    return out


# -- fonts --------------------------------------------------------------------
def _load_face(path: str, index: int, size: int):
    return PIL.ImageFont.truetype(path, size, index=index)


def _face_name(path: str, index: int) -> str:
    try:
        font = _load_face(path, index, 32)
        family, style = font.getname()
        return "{} {}".format(family, style).strip() if style and \
            style.lower() not in ("regular", "normal") else (family or "")
    except Exception:
        return os.path.splitext(os.path.basename(path))[0]


def _resolve_font(spec, size: int) -> Tuple[Any, Dict[str, Any]]:
    """(value for Template, info dict) for one font spec."""
    from handright import fontfinder
    if isinstance(spec, PIL.ImageFont.FreeTypeFont):
        path = _font_path(spec)
        family, style = spec.getname()
        return spec, {"path": path, "index": int(getattr(spec, "index", 0)),
                      "name": family or "", "style": style or ""}
    if not isinstance(spec, (str, os.PathLike)):
        raise OptionError("font must be a path, a family name or a "
                          "PIL.ImageFont.truetype font, got {!r}".format(
                              type(spec).__name__))
    text = os.path.expanduser(os.fspath(spec))
    index = None
    if not os.path.isfile(text):
        m = re.match(r"^(.*)[#:](\d+)$", text)
        if m and os.path.isfile(m.group(1)):
            text, index = m.group(1), int(m.group(2))
    if index is not None:
        path = os.path.abspath(text)
        try:
            _load_face(path, index, 32)
        except OSError as e:
            raise OptionError("can not open face {} of {}: {}".format(
                index, path, e)) from None
        info = {"path": path, "index": index, "name": _face_name(path, index),
                "style": ""}
    else:
        try:
            found = fontfinder.find_font(text)
        except Error as e:
            raise OptionError(str(e), "run 'handright fonts' for installed "
                              "fonts or pass a .ttf/.otf/.ttc path") from None
        info = {"path": os.path.abspath(found.path), "index": found.index,
                "name": found.name, "style": found.style}
    if info["index"]:
        return _load_face(info["path"], info["index"], size), info
    return info["path"], info


def _default_font(size: int) -> Tuple[Any, Dict[str, Any]]:
    from handright import fontfinder
    try:
        found = fontfinder.default_font_info(prefer_handwriting=True)
    except Error as e:
        raise SetupError(str(e), "set HANDRIGHT_FONT to a font file, pass "
                         "font=..., or run 'handright fonts --fetch "
                         "lxgw-wenkai'") from None
    info = {"path": os.path.abspath(found.path), "index": found.index,
            "name": found.name, "style": found.style, "auto": True}
    if found.index:
        return _load_face(found.path, found.index, size), info
    return found.path, info


_NOTDEF = "\U0010FFFD"


def _ink_key(font, char: str) -> Optional[bytes]:
    """Box and pixels of ``char``; None when it draws nothing."""
    import PIL.ImageDraw
    box = font.getbbox(char, anchor="ls")
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    image = PIL.Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
    PIL.ImageDraw.Draw(image).text((-box[0], -box[1]), char, font=font,
                                   fill=255, anchor="ls")
    if image.getbbox() is None:
        return None
    return repr(box).encode() + image.tobytes()


def _drawn(path: str, index: int, chars: str) -> str:
    """The subset of ``chars`` the face draws (not as .notdef or blank)."""
    try:
        font = _load_face(path, index, 32)
        notdef = _ink_key(font, _NOTDEF)
    except Exception:
        return ""
    out = []
    for ch in chars:
        try:
            key = _ink_key(font, ch)
        except Exception:
            continue
        if key is not None and key != notdef:
            out.append(ch)
    return "".join(out)


_MISSING_RE = re.compile(r"glyph for (.+?); ")


def _missing_chars(messages: Sequence[str]) -> str:
    out = []
    for msg in messages:
        m = _MISSING_RE.search(msg)
        if m:
            out.extend(c for c in m.group(1) if c not in out)
    return "".join(out)


def _auto_fallback(missing: str, exclude: Sequence[str], size: int,
                   limit: int = 3) -> List[Tuple[Any, Dict[str, Any]]]:
    """Installed CJK faces, best-ranked (handwriting) first, that together
    draw as much of ``missing`` as possible."""
    from handright import fontfinder
    try:
        fonts = fontfinder.rank_fonts(fontfinder.find_fonts(cjk_only=True),
                                      prefer_handwriting=True)
    except Exception:
        return []
    skip = {os.path.realpath(p) for p in exclude if p}
    todo = "".join(dict.fromkeys(missing))
    chosen: List[Tuple[Any, Dict[str, Any]]] = []
    for face in fonts[:60]:
        if not todo or len(chosen) >= limit:
            break
        real = os.path.realpath(face.path)
        if real in skip:
            continue
        drawn = _drawn(face.path, face.index, todo)
        if not drawn:
            continue
        skip.add(real)
        todo = "".join(c for c in todo if c not in drawn)
        info = {"path": os.path.abspath(face.path), "index": face.index,
                "name": face.name, "style": face.style, "auto": True,
                "chars": drawn}
        value = (_load_face(face.path, face.index, size) if face.index
                 else face.path)
        chosen.append((value, info))
    return chosen


# -- effects ------------------------------------------------------------------
def _effects_module():
    try:
        from handright import effects
    except Exception as e:
        raise SetupError(
            "scan/photo effects are unavailable: handright.effects could "
            "not be imported ({}: {})".format(type(e).__name__, e),
            "run 'handright doctor'; or leave effect unset") from None
    return effects


def _effect_presets(fx, details: bool = False) -> List[Dict[str, Any]]:
    """``[{name, description, description_zh}]`` (+ ``defaults``)."""
    presets = fx.presets() if hasattr(fx, "presets") else ()
    out = []
    if isinstance(presets, dict):
        for name, value in presets.items():
            entry: Dict[str, Any] = {"name": str(name)}
            if isinstance(value, dict):
                entry["description"] = (value.get("description_en")
                                        or value.get("description")
                                        or value.get("en") or "")
                entry["description_zh"] = (value.get("description_zh")
                                           or value.get("zh") or "")
                if details and "defaults" in value:
                    entry["defaults"] = _jsonable(value["defaults"])
            else:
                entry["description"] = str(value or "")
            out.append(entry)
    else:
        for item in presets or ():
            if isinstance(item, dict):
                out.append(_jsonable(item))
            else:
                out.append({"name": str(item), "description": ""})
    return out


def _resolve_effect(effect, background) -> Tuple[Any, List[str]]:
    """``effect`` with ``"auto"`` replaced, plus warnings."""
    if not (isinstance(effect, str)
            and effect.strip().lower() == EFFECT_AUTO):
        return effect, []
    if background is not None:  # already a photo or scan of real paper
        return None, []
    try:
        _effects_module()
    except SetupError as e:
        return None, ["effect 'auto' skipped the scan look: {}".format(e)]
    return AUTO_EFFECT, []


#: The two ``effect`` values that are not presets, as listed to agents.
_EFFECT_CHOICES = [
    {"name": EFFECT_AUTO,
     "description": "The default: {} on generated paper (printed, written "
                    "on, flatbed-scanned), nothing on a background image."
                    .format(AUTO_EFFECT),
     "description_zh": "默认：生成的纸张用 {}（打印的格纸手写后平板扫描），"
                       "自带背景图则不加效果。".format(AUTO_EFFECT)},
    {"name": "none",
     "description": "No capture: the clean digital page.",
     "description_zh": "不加采集效果，输出干净的数字页面。"},
]


def _make_effect(effect, strength: float, extra: Optional[Dict[str, Any]]):
    if effect is None or effect is False or (
            isinstance(effect, str) and effect.strip().lower() in
            _NO_EFFECT):
        if extra:
            raise OptionError("effect options were given without an effect",
                              "pass effect='scan' (see 'handright effects')")
        return None, None
    if isinstance(effect, str):
        effect = effect.strip().lower()
    fx = _effects_module()
    if not isinstance(effect, str):
        name = getattr(effect, "preset", None) or type(effect).__name__
        return effect, str(name)
    names = [p["name"] for p in _effect_presets(fx)]
    if names and effect not in names:
        raise OptionError(
            "unknown effect {!r}{}".format(effect,
                                           _did_you_mean(effect, names)),
            "choose one of: {}, or none for a clean page".format(
                ", ".join([EFFECT_AUTO] + names)))
    try:
        strength = float(strength)
    except (TypeError, ValueError):
        raise OptionError("effect_strength must be a number") from None
    try:
        return fx.Effect(effect, strength=strength, **(extra or {})), effect
    except ImportError as e:  # the optional Augraphy steps
        raise SetupError(str(e), "pip install augraphy, or leave the "
                                 "augraphy effect option out") from None
    except (TypeError, ValueError) as e:
        raise OptionError("invalid effect settings: {}".format(e),
                          "see 'handright effects --json' for presets and "
                          "options") from None


# -- JPEG like the capture ----------------------------------------------------
# Saving a captured page at a fixed quality would compress it twice (the
# effect already JPEG-compressed it): different tables, 4:4:4 chroma. The
# page is saved again with the capture's own quality and 4:2:0 chroma,
# which reproduces its coefficients almost exactly.
_IJG_LUMA = (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
             14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
             18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
             92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112,
             100, 103, 99)


def _table_quality(table: Sequence[int]) -> int:
    """The IJG quality whose luminance table is closest to ``table``."""
    def ijg(q: int) -> List[int]:
        scale = 5000 // q if q < 50 else 200 - 2 * q
        return [min(max((v * scale + 50) // 100, 1), 255) for v in _IJG_LUMA]
    return min(range(1, 101), key=lambda q: sum(
        abs(a - b) for a, b in zip(ijg(q), table)))


def _estimate_jpeg_quality(page: PIL.Image.Image) -> Optional[int]:
    """The quality ``page`` was last JPEG-compressed at (None: unsure).

    Re-encoding a decoded JPEG at its own quality changes it least (a
    "JPEG ghost"). Only 8x8 luma blocks with detail and at most 3 clipped
    pixels are tested (clipping breaks the round trip), packed into one
    small image: ~0.15 s for an A4 page at 300 dpi.
    """
    import io
    import numpy as np
    a = np.asarray(page)
    if a.ndim not in (2, 3) or a.dtype != np.uint8:
        return None
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    if not h or not w:
        return None
    keep = 4096
    found_blocks, found_std = [], []
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    for top in range(0, h, 256):  # strips: little memory at 300 dpi
        strip = a[top:min(top + 256, h), :w]
        clipped = (strip == 0) | (strip == 255)
        if strip.ndim == 3:
            clipped = clipped.any(axis=2)
            strip = np.rint(strip[..., :3].astype(np.float32) @ luma)
        n8 = strip.shape[0] // 8
        blocks = strip.astype(np.float32).reshape(n8, 8, w // 8, 8)
        blocks = blocks.transpose(0, 2, 1, 3).reshape(-1, 64)
        usable = clipped.reshape(n8, 8, w // 8, 8).sum(axis=(1, 3)) <= 3
        std = blocks.std(axis=1)
        idx = np.nonzero(usable.reshape(-1) & (std >= 0.5))[0]
        idx = idx[np.argsort(-std[idx], kind="stable")[:keep]]
        found_blocks.append(blocks[idx])
        found_std.append(std[idx])
    blocks = np.concatenate(found_blocks)
    std = np.concatenate(found_std)
    order = np.argsort(-std, kind="stable")[:keep]
    blocks, std = blocks[order], std[order]
    if np.count_nonzero(std >= 2.0) >= 64:  # detail is more telling
        blocks = blocks[std >= 2.0]
    n = len(blocks)
    if n < 8:
        return None
    cols = int(np.ceil(np.sqrt(n)))
    rows = -(-n // cols)
    tiles = np.full((rows * cols, 64), 128.0)
    tiles[:n] = blocks
    mosaic = tiles.reshape(rows, cols, 8, 8).transpose(0, 2, 1, 3).reshape(
        rows * 8, cols * 8)
    used = np.zeros(rows * cols, bool)
    used[:n] = True
    used = np.repeat(np.repeat(used.reshape(rows, cols), 8, 0), 8, 1)
    image = PIL.Image.fromarray(mosaic.astype(np.uint8), "L")
    ref = mosaic[used]
    diff = {}
    for q in range(50, 100):
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=q)
        buf.seek(0)
        with PIL.Image.open(buf) as im:
            diff[q] = float(np.abs(np.asarray(im, np.float64)[used]
                                   - ref).mean())

    def dip(q: int) -> float:  # small: much closer than both neighbours
        return (diff[q] + 1e-3) / (min(diff[q - 1], diff[q + 1]) + 1e-3)
    dips = [q for q in range(51, 99)
            if diff[q] <= diff[q - 1] and diff[q] <= diff[q + 1]]
    if dips:
        best = min(dips, key=dip)
        if dip(best) <= 0.7:
            return best
    return None  # no clear dip: better the preset's range than a guess


def _save_jpeg(page: PIL.Image.Image, path: str, dpi: float,
               params: Dict[str, Any]) -> None:
    """Write ``page`` as a baseline JPEG with ``params`` (quality or
    qtables, subsampling) like a scanner or camera would."""
    image = page
    if image.mode not in ("RGB", "L"):
        rgba = image.convert("RGBA")
        image = PIL.Image.new("RGB", image.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    kwargs = dict(params)
    tables = kwargs.get("qtables")
    if tables:
        kwargs.pop("quality", None)
        if image.mode == "L":
            kwargs["qtables"] = tables[:1]
        elif len(tables) == 1:  # grey photo, coloured ink
            kwargs["qtables"] = [tables[0], tables[0]]
    if image.mode == "L":
        kwargs.pop("subsampling", None)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    image.save(path, "JPEG", dpi=(dpi, dpi), **kwargs)


# -- result -------------------------------------------------------------------
class WriteResult(object):
    """Pages plus everything needed to reproduce and report them."""

    def __init__(self, pages: List[PIL.Image.Image], seed, font: str,
                 font_index: int, paper: str, settings: Dict[str, Any],
                 warnings: List[str], timing: Dict[str, float],
                 effect=None, source: Optional[Dict[str, Any]] = None
                 ) -> None:
        self.pages = pages
        self.seed = seed
        self.font = font
        self.font_index = font_index
        self.paper = paper
        self.settings = settings
        self.warnings = warnings
        self.timing = timing
        self.effect = effect
        #: how a JPEG background photo was encoded (tables, chroma, dpi)
        self.source = source
        self._jpeg: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        return ("WriteResult(pages={}, seed={!r}, font={!r}, paper={!r}, "
                "warnings={})".format(len(self.pages), self.seed, self.font,
                                      self.paper, len(self.warnings)))

    def __len__(self) -> int:
        return len(self.pages)

    def __iter__(self):
        return iter(self.pages)

    def _effect_param(self, name: str):
        params = getattr(self.effect, "params", None)
        return params.get(name) if isinstance(params, dict) else None

    def _captured(self) -> bool:
        return self._effect_param("device") not in (None, "none")

    @property
    def format(self) -> str:
        """What ``fmt="auto"`` saves: ``"jpg"`` when the capture ends in a
        JPEG (scanners, phones, scan apps) or the page was written on a
        JPEG photo (``background``), else ``"png"``."""
        if self._captured():
            return "jpg" if self._effect_param("jpeg_quality") is not None \
                else "png"
        return "jpg" if self.source else "png"

    def jpeg_params(self) -> Dict[str, Any]:
        """PIL JPEG options that save the pages the way they were captured:
        the effect's own quality with 4:2:0 chroma (so the page is not
        compressed twice with other tables), or a background photo's own
        tables and chroma subsampling; ``{}`` for a clean page."""
        if self._jpeg is None:
            params: Dict[str, Any] = {}
            if self._captured():
                if self._effect_param("jpeg_quality") is not None:
                    params["quality"] = self._capture_quality()
                    params["subsampling"] = 2  # 4:2:0, as the capture
            elif self.source:
                params = {"qtables": self.source["qtables"],
                          "subsampling": self.source["subsampling"],
                          "quality": self.source["quality"]}
            self._jpeg = params
        return dict(self._jpeg)

    def _capture_quality(self) -> int:
        for page in self.pages[:3]:
            q = page.info.get("jpeg_quality")  # recorded by the effect
            if isinstance(q, int) and 1 <= q <= 100:
                return q
            q = _estimate_jpeg_quality(page)
            if q is not None:
                return q
        # the middle of the preset's range, scaled like the effect does
        span = self._effect_param("jpeg_quality")
        try:
            span = [float(v) for v in (span if isinstance(
                span, (list, tuple)) else [span])]
            mid = sum(span) / len(span)
            strength = float(getattr(self.effect, "strength", 1.0))
        except (TypeError, ValueError, ZeroDivisionError):
            return 90
        return int(round(min(max(100 - (100 - mid) * strength, 55), 98)))

    def _page_dpi(self, page: PIL.Image.Image) -> Tuple[float, float]:
        """The page's own dpi (set by the renderer or the capture), else
        the dpi that keeps the paper's physical width."""
        meta = page.info.get("dpi")
        try:
            x, y = float(meta[0]), float(meta[1])
            if x > 0 and y > 0:
                return x, y
        except (TypeError, ValueError, IndexError):
            pass
        dpi = float(self.settings.get("dpi") or 300)
        paper_w = (self.settings.get("paper_size_px") or [0])[0]
        if paper_w and page.width != paper_w:
            dpi = round(dpi * page.width / float(paper_w), 2)
        return dpi, dpi

    def save(self, out="handwriting", fmt: str = FORMAT_AUTO, pdf=False,
             quality: Optional[int] = None) -> Dict[str, Any]:
        """Save the pages; returns ``{"pages": [paths], "pdf": path|None,
        "format", "dpi"}``.

        ``out`` is a directory (``page001.jpg``...), a pattern with ``{n}``
        or a file name (see :func:`handright.io.save_images`); a ``.pdf``
        name writes only the PDF. ``fmt`` ``"auto"`` is :attr:`format`;
        a file extension in ``out`` wins. ``pdf`` is True
        (``handwriting.pdf`` next to the pages) or a PDF path. Files carry
        the capture's resolution, so PDF pages keep the paper size even
        after a 200 dpi scan or a phone photo. JPEGs are written the way
        the capture wrote them (:meth:`jpeg_params`) unless ``quality``
        is given. Paths are absolute.
        """
        from handright import io as hio
        out = os.fspath(out)
        if fmt is None or str(fmt).lower() == FORMAT_AUTO:
            fmt = self.format
        fmt = "jpg" if str(fmt).lower() == "jpeg" else str(fmt).lower()
        for page in self.pages:  # PDF pages are sized from this
            page.info["dpi"] = self._page_dpi(page)
        dpi = (self.pages[0].info["dpi"][0] if self.pages
               else self.settings.get("dpi") or 300)
        if self._effect_param("device") == "phone":
            dpi = 72  # what phone cameras write; the size means nothing
        elif not self._captured() and self.source:
            dpi = self.source.get("dpi", (72, 72))[0]  # the photo's own
        jpeg = self.jpeg_params() if quality is None else {}
        default_q = int(getattr(hio, "QUALITY", 95))
        pdf_q = int(quality or jpeg.get("quality") or default_q)
        pages: List[str] = []
        pdf_path = None
        if out.lower().endswith(".pdf"):
            pdf_path = hio.save_pdf(self.pages, out, dpi=None, quality=pdf_q)
        elif jpeg and self.pages:
            # io names the files (directory, pattern or file name); every
            # JPEG is then written with the capture's own encoding
            blank = [PIL.Image.new("L", (1, 1), 255) for _ in self.pages]
            pages = hio.save_images(blank, out, fmt=fmt, dpi=dpi)
            for page, path in zip(self.pages, pages):
                ext = os.path.splitext(path)[1].lower()
                if ext in (".jpg", ".jpeg"):
                    _save_jpeg(page, path, dpi, jpeg)
                elif ext == ".pdf":
                    hio.save_pdf([page], path, dpi=None, quality=pdf_q)
                else:
                    hio.save_images([page], path, dpi=dpi,
                                    quality=default_q)
        else:
            pages = hio.save_images(self.pages, out, fmt=fmt, dpi=dpi,
                                    quality=quality or default_q)
        if pdf and pdf_path is None:
            if isinstance(pdf, (str, os.PathLike)):
                target = os.fspath(pdf)
            else:
                base = (os.path.dirname(pages[0]) if pages
                        else out) or "."
                target = os.path.join(base, "handwriting.pdf")
            pdf_path = hio.save_pdf(self.pages, target, dpi=None,
                                    quality=pdf_q)
        if pages:
            fmt = os.path.splitext(pages[0])[1].lstrip(".").lower() or fmt
        return {"pages": [os.path.abspath(p) for p in pages],
                "pdf": os.path.abspath(pdf_path) if pdf_path else None,
                "format": fmt if pages else None,
                "dpi": round(float(dpi), 2)}

    def to_dict(self, saved: Optional[Dict[str, Any]] = None
                ) -> Dict[str, Any]:
        """JSON-safe summary (``saved`` is what :meth:`save` returned)."""
        saved = saved or {"pages": [], "pdf": None}
        out = {
            "pages": list(saved.get("pages") or []),
            "pdf": saved.get("pdf"),
            "page_count": len(self.pages),
            "format": saved.get("format"),
            "seed": self.seed,
            "font": self.font,
            "font_index": self.font_index,
            "font_name": self.settings.get("font_name"),
            "paper": self.paper,
            "style": self.settings.get("style"),
            "effect": self.settings.get("effect"),
            "warnings": list(self.warnings),
        }
        sources = self.settings.get("hand_sources")
        if sources:
            out["hand_coverage"] = {
                "own_share": sources.get("own_share"),
                "hand_share": sources.get("hand_share"),
                "font_chars": (sources.get("chars") or {}).get("font", ""),
            }
        out["settings"] = self.settings
        out["timing"] = dict(self.timing)
        return out


# -- previews -----------------------------------------------------------------
def _preview(page: PIL.Image.Image, max_side: int = 1024) -> PIL.Image.Image:
    """``page`` as RGB/L, shrunk to fit ``max_side`` (a quick look)."""
    image = page if page.mode in ("RGB", "L") else page.convert("RGB")
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), PIL.Image.Resampling.LANCZOS)
    return image


def _detail_box(page: PIL.Image.Image, width: int = 1024,
                height: int = 768) -> Tuple[int, int, int, int]:
    """The ``width`` x ``height`` window of ``page`` holding the most ink
    (for checking the writing at 100 %)."""
    import numpy as np
    import PIL.ImageFilter
    w, h = page.size
    width, height = min(width, w), min(height, h)
    k = 8 if min(w, h) >= 800 else 1
    small = page.convert("L").reduce(k)
    paper = small.filter(PIL.ImageFilter.MaxFilter(7)).filter(
        PIL.ImageFilter.BoxBlur(2))
    dark = np.asarray(small, np.float32) < \
        0.72 * np.asarray(paper, np.float32)
    # strokes are thin at 1/8 scale; a desk or a shadow survives erosion
    mask = PIL.Image.fromarray((dark * 255).astype(np.uint8))
    blob = np.asarray(mask.filter(PIL.ImageFilter.MinFilter(3)).filter(
        PIL.ImageFilter.MaxFilter(9))) > 0
    ink = (dark & ~blob).astype(np.float64)
    sh, sw = ink.shape
    by, bx = int(0.04 * sh), int(0.04 * sw)  # capture edges, desk, lid
    ink[:by] = ink[sh - by:] = 0
    ink[:, :bx] = ink[:, sw - bx:] = 0
    ww, wh = max(width // k, 1), max(height // k, 1)
    if sh <= wh or sw <= ww or not ink.any():
        x, y = 0, 0
    else:
        ii = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        sums = (ii[wh:, ww:] - ii[:-wh, ww:] - ii[wh:, :-ww]
                + ii[:-wh, :-ww])
        y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
        ys, xs = np.nonzero(ink[y:y + wh, x:x + ww])
        if ys.size:  # centre the window on that ink
            y += int(ys.mean()) - wh // 2
            x += int(xs.mean()) - ww // 2
        x, y = max(int(x), 0) * k, max(int(y), 0) * k
    x, y = min(x, w - width), min(y, h - height)
    return x, y, x + width, y + height


def _detail(page: PIL.Image.Image, width: int = 1024,
            height: int = 768) -> PIL.Image.Image:
    """A 100 % crop of the inkiest part of ``page``."""
    crop = page.crop(_detail_box(page, width, height))
    return crop if crop.mode in ("RGB", "L") else crop.convert("RGB")


# -- rendering helpers --------------------------------------------------------
def _collect(fn, items):
    """A handwrite() mapper that only runs the layout."""
    return list(items)


_WORKER_RENDERER = None


def _init_worker(renderer) -> None:
    global _WORKER_RENDERER
    _WORKER_RENDERER = renderer


def _render_in_worker(draft):
    return _WORKER_RENDERER(draft)


def _mapper(jobs: int, progress: Optional[Callable[[int, int], None]]):
    def report(done: int, total: int) -> None:
        if progress is not None:
            try:
                progress(done, total)
            except Exception:
                pass

    def serial(fn, items):
        items = list(items)
        out = []
        for draft in items:
            out.append(fn(draft))
            report(len(out), len(items))
        return out

    def parallel(fn, items):
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        items = list(items)
        if len(items) < 2:
            return serial(fn, items)
        out = []
        n = min(jobs, len(items))
        # The renderer (holding every page background) goes to each worker
        # once instead of being pickled with every page. A broken pool
        # (e.g. a script without the __main__ guard under "spawn") raises
        # instead of hanging like multiprocessing.Pool; render serially.
        try:
            with ProcessPoolExecutor(n, initializer=_init_worker,
                                     initargs=(fn,)) as pool:
                for page in pool.map(_render_in_worker, items):
                    out.append(page)
                    report(len(out), len(items))
        except (BrokenProcessPool, OSError, RuntimeError) as e:
            warnings.warn("parallel rendering failed ({}: {}); rendered "
                          "serially. Scripts using jobs > 1 need an "
                          "'if __name__ == \"__main__\":' guard".format(
                              type(e).__name__, e), RuntimeWarning)
            return serial(fn, items)
        return out

    return parallel if jobs > 1 else serial


class _Capture(object):
    """Record warnings; keep user-facing ones, re-emit the rest."""

    def __enter__(self):
        self._cm = warnings.catch_warnings(record=True)
        self.records = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc) -> None:
        records = list(self.records)
        self._cm.__exit__(*exc)
        self.messages: List[str] = []
        for w in records:
            if issubclass(w.category, (DeprecationWarning, ResourceWarning,
                                       PendingDeprecationWarning,
                                       ImportWarning)):
                warnings.warn_explicit(w.message, w.category, w.filename,
                                       w.lineno)
                continue
            msg = str(w.message)
            if msg not in self.messages:
                self.messages.append(msg)


# -- the main entry point -----------------------------------------------------
def write(text: str, *, font=None, font_size: Optional[int] = None,
          fallback_fonts=None, paper="lined",
          size="A4", dpi: float = 300, orientation: str = "portrait",
          background=None, style: str = "casual", ink="blue-black",
          pen: str = "ballpoint", effect=EFFECT_AUTO,
          effect_strength: float = 1.0,
          seed=None, layout: Optional[str] = None, vertical: bool = False,
          hand=None, persona: Optional[str] = None, typo_rate: float = 0.0,
          jobs: int = 1, paper_options: Optional[Dict[str, Any]] = None,
          effect_options: Optional[Dict[str, Any]] = None,
          progress: Optional[Callable[[int, int], None]] = None,
          **template_overrides) -> WriteResult:
    """Handwrite ``text`` and return a :class:`WriteResult`.

    font
        path (``.ttc`` faces: ``"x.ttc#1"``), installed family name,
        PIL font, or a list of them (mixed per character). None picks the
        most handwriting-like installed Chinese font (``$HANDRIGHT_FONT``
        wins). Characters no font has are drawn with an automatically
        chosen installed font unless ``fallback_fonts`` is given.
    paper
        a kind from :func:`handright.paper.kinds` (``"lined"``,
        ``"grid"``, ``"manuscript-400"``...), a
        :class:`handright.paper.Paper`, or ``"none"``/None for a plain
        white page. Every page gets its own sheet (texture, ruling jitter).
        ``background`` (image or path) replaces the paper.
    size, dpi, orientation, paper_options
        paper size (``"A4"``, ``"A5"``, ``"148x210"`` mm...), resolution
        and extra :func:`handright.paper.make` options (edge, fold, color,
        texture...).
    style, ink, pen, persona, typo_rate, layout, vertical, hand, font_size
        writing options, see :class:`handright.Template`. With ``hand``
        (a personal handwriting profile) ``settings["hand_sources"]`` says
        which characters came from it, and a warning lists those drawn
        with the font instead.
    effect, effect_strength, effect_options
        how the page reached its reader (see :func:`options`): ``"auto"``
        (default) is ``"print-scan"`` on generated paper and nothing on a
        ``background`` image; ``"scan"``, ``"phone"``, ``"scan-app"``...;
        None or ``"none"`` for the clean digital page.
    seed
        None draws a random seed; it is reported as ``result.seed``.
    jobs
        render pages in this many processes (0: one per CPU).
    progress
        ``progress(done, total)`` is called after every page.
    template_overrides
        any other :class:`handright.Template` parameter.

    Raises :class:`OptionError` for invalid options, :class:`SetupError`
    when something is missing (no font, no effects module) and
    :class:`handright.LayoutError` when the text can not be laid out.
    """
    from handright._core import handwrite
    from handright._template import Template

    t_start = time.perf_counter()
    timing: Dict[str, float] = {}
    text = _check_text(text)
    _check_choice("style", style, _style_names())
    _check_choice("pen", pen, _pen_names())
    _check_choice("orientation", orientation, _ORIENTATIONS)
    if layout is not None:
        _check_choice("layout", layout, _LAYOUTS)
    if font_size is not None:
        if isinstance(font_size, bool) or not isinstance(
                font_size, (int, float)) or font_size < 4:
            raise OptionError("font_size must be a number of pixels >= 4, "
                              "got {!r}".format(font_size))
        font_size = int(round(font_size))
    try:
        typo_rate = float(typo_rate or 0.0)
        dpi = float(dpi)
    except (TypeError, ValueError):
        raise OptionError("typo_rate and dpi must be numbers") from None
    if not 0.0 <= typo_rate <= 1.0:
        raise OptionError("typo_rate must be within 0..1",
                          "0.005-0.02 looks natural")
    if not 50 <= dpi <= 1200:
        raise OptionError("dpi must be within 50..1200",
                          "300 is print quality, 150 is fast")
    try:
        jobs = int(jobs)
    except (TypeError, ValueError):
        raise OptionError("jobs must be an integer") from None
    if jobs <= 0:
        jobs = os.cpu_count() or 1
    seed = _check_seed(seed)
    overrides = _check_overrides(template_overrides)
    if "fill" in overrides:
        ink = overrides.pop("fill")
    ink = _check_ink(ink, pen if isinstance(pen, str) else "ballpoint")
    size_value = _parse_size(size)
    if isinstance(hand, (str, os.PathLike)):
        hand = os.path.expanduser(os.fspath(hand))
    effect_auto = isinstance(effect, str) and \
        effect.strip().lower() == EFFECT_AUTO
    effect, effect_notes = _resolve_effect(effect, background)
    if effect_auto and effect is None and background is not None:
        if effect_options:
            raise OptionError(
                "effect 'auto' captures nothing on a background image (it "
                "already is a photo or scan), so effect_options have "
                "nothing to act on",
                "name the capture to apply on top, e.g. effect='phone' or "
                "'scan', or leave effect_options out")
        if effect_strength not in (None, 1, 1.0):
            effect_notes.append(
                "effect_strength is ignored: effect 'auto' adds no capture "
                "to a background image; name one (e.g. effect='phone') to "
                "capture it again")
    effect_obj, effect_name = _make_effect(effect, effect_strength,
                                           effect_options)

    # -- paper ----------------------------------------------------------------
    t = time.perf_counter()
    paper_kind, sheet_factory, page_px, base_kwargs, source = _paper_plan(
        paper, background, size_value, dpi, orientation, seed,
        paper_options)
    first = sheet_factory(0) if sheet_factory else None
    if first is not None:
        page_px = tuple(first.image.size)
    timing["paper_s"] = time.perf_counter() - t

    # -- fonts ----------------------------------------------------------------
    t = time.perf_counter()
    if font_size is not None:
        size_px = font_size
    elif first is not None:
        size_px = int(first.layout.get("font_size") or 96)
    else:
        size_px = int(base_kwargs.get("font_size") or 96)
    if font is None:
        primary, info = _default_font(size_px)
        primaries = [info]
    elif isinstance(font, (list, tuple)):
        if not font:
            raise OptionError("font list is empty")
        resolved = [_resolve_font(f, size_px) for f in font]
        primary = [v for v, _ in resolved]
        primaries = [i for _, i in resolved]
    else:
        primary, info = _resolve_font(font, size_px)
        primaries = [info]
    fallbacks: List[Any] = []
    fallback_infos: List[Dict[str, Any]] = []
    if fallback_fonts is not None:
        specs = ([fallback_fonts] if isinstance(
            fallback_fonts, (str, os.PathLike, PIL.ImageFont.FreeTypeFont))
            else list(fallback_fonts))
        for spec in specs:
            value, info = _resolve_font(spec, size_px)
            fallbacks.append(value)
            fallback_infos.append(info)
    timing["fonts_s"] = time.perf_counter() - t

    # -- templates ------------------------------------------------------------
    kwargs: Dict[str, Any] = dict(base_kwargs)
    kwargs.update(style=style, pen=pen, typo_rate=typo_rate,
                  vertical=bool(vertical))
    if ink is not None:
        kwargs["ink"] = ink
    if font_size is not None:
        kwargs["font_size"] = font_size
        if sheet_factory is None:  # no printed rules: space for the size
            kwargs["line_spacing"] = int(round(font_size * 1.4))
    if layout is not None:
        kwargs["layout"] = layout
    if hand is not None:
        kwargs["hand"] = hand
    if persona is not None:
        kwargs["persona"] = str(persona)
    kwargs.update(overrides)

    def build(sheet, fallback_list) -> Template:
        kw = dict(kwargs)
        if fallback_list:
            kw["fallback_fonts"] = list(fallback_list)
        try:
            if sheet is not None:
                return Template.from_paper(sheet, primary, **kw)
            return Template(font=primary, **kw)
        except FileNotFoundError as e:
            hint = ("create a profile with 'handright hand init DIR'"
                    if "handwriting profile" in str(e) else None)
            raise OptionError(str(e), hint) from None
        except (TypeError, ValueError) as e:
            raise OptionError("invalid option: {}".format(e),
                              "see 'handright schema' for valid values"
                              ) from None

    def count(tpls) -> Tuple[int, List[str]]:
        # layout-only pass: pages needed (one sheet per page) and
        # characters no font has
        with _Capture() as cap:
            drafts = handwrite(text, tpls, seed, mapper=_collect)
        return len(drafts), cap.messages

    sheets = [first] if first is not None else []
    templates = [build(first, fallbacks)]
    auto: List[Dict[str, Any]] = []
    t = time.perf_counter()
    n_pages, layout_messages = count(templates)
    missing = _missing_chars(layout_messages)
    if missing and fallback_fonts is None:
        exclude = [i.get("path") for i in primaries]
        found = _auto_fallback(missing, exclude, size_px)
        if found:
            fallbacks = [v for v, _ in found]
            auto = [i for _, i in found]
            fallback_infos = list(auto)
            templates = [build(first, fallbacks)]
            n_pages, _ = count(templates)
    timing["layout_s"] = time.perf_counter() - t
    if sheet_factory is not None:
        t = time.perf_counter()
        for _ in range(4):
            want = min(n_pages, _MAX_SHEETS)
            if want <= len(sheets):
                break
            while len(sheets) < want:
                sheet = sheet_factory(len(sheets))
                sheets.append(sheet)
                templates.append(build(sheet, fallbacks))
            n_pages, _ = count(templates)
        timing["paper_s"] += time.perf_counter() - t

    # -- render ---------------------------------------------------------------
    t = time.perf_counter()
    with _Capture() as cap:
        pages = list(handwrite(text, templates, seed,
                               mapper=_mapper(jobs, progress),
                               effect=effect_obj))
    timing["render_s"] = time.perf_counter() - t
    messages = effect_notes + list(cap.messages)
    sources = _hand_sources(templates[0], text) if hand is not None \
        else None
    if sources:
        font_chars = (sources.get("chars") or {}).get("font", "")
        if font_chars:
            occ = sources.get("occurrences") or {}
            messages.insert(0, "{} of {} characters are not in the "
                            "handwriting profile and use the font {}: {}; "
                            "write them next ({} plan PROFILE "
                            "--target-text TEXT, or the MCP tool "
                            "hand_plan)".format(
                                occ.get("font", len(font_chars)),
                                sources.get("total"),
                                primaries[0].get("name") or "", font_chars
                                if len(font_chars) <= 60
                                else font_chars[:60] + "…",
                                _hand_command()))
    for info in reversed(auto):
        chars = info.get("chars", "")
        messages.insert(0, "{} has no glyph for {}; drew {} with {} "
                        "(pass fallback_fonts to choose the font)".format(
                            primaries[0].get("name") or "the font", chars,
                            "it" if len(chars) == 1 else "them",
                            info.get("name")))
    if not pages:
        messages.append("the text produced no pages")
    timing["total_s"] = time.perf_counter() - t_start
    timing = {k: round(v, 3) for k, v in timing.items()}

    tpl = templates[0]
    main = primaries[0]
    settings = {
        "text_length": len(text),
        "font": main.get("path"),
        "font_index": main.get("index", 0),
        "font_name": main.get("name"),
        "font_auto": bool(main.get("auto")),
        "fonts": [_jsonable(i) for i in primaries],
        "fallback_fonts": [_jsonable(i) for i in fallback_infos],
        "fallback_auto": bool(auto),
        "font_size": int(tpl.font_size),
        "line_spacing": _jsonable(tpl.line_spacing),
        "paper": paper_kind,
        "paper_options": _jsonable(paper_options or {}),
        "size": _jsonable(size_value),
        "dpi": int(dpi) if float(dpi).is_integer() else dpi,
        "orientation": orientation,
        "page_size_px": list(pages[0].size if pages else page_px),
        "paper_size_px": list(page_px),
        "background": (os.path.abspath(os.fspath(background))
                       if isinstance(background, (str, os.PathLike))
                       else (None if background is None else "<image>")),
        "style": style,
        "ink": _jsonable(ink),
        "pen": pen,
        "effect": effect_name,
        "effect_auto": effect_auto,
        "effect_strength": float(effect_strength) if effect_name else None,
        "effect_options": _jsonable(effect_options or {}),
        "seed": seed,
        "layout": tpl.layout,
        "vertical": bool(vertical),
        "hand": _jsonable(tpl.hand),
        "hand_sources": _jsonable(sources),
        "persona": None if persona is None else str(persona),
        "typo_rate": typo_rate,
        "jobs": jobs,
        "template_overrides": _jsonable(overrides),
        "pages": len(pages),
        "distinct_sheets": len(sheets),
    }
    return WriteResult(pages, seed, main.get("path"), main.get("index", 0),
                       paper_kind, settings, messages, timing,
                       effect=effect_obj, source=source)


def _hand_command() -> str:
    """``handright hand`` as the user can run it (it may not be on PATH)."""
    try:
        from handright.cli import _hand_prog
        return _hand_prog()
    except Exception:  # pragma: no cover - a partial install
        return "handright hand"


def _hand_sources(template, text: str) -> Optional[Dict[str, Any]]:
    """Which characters the hand profile wrote (None when unknown)."""
    try:
        from handright.hand.cli import text_sources
        return text_sources(template, text)
    except Exception:  # an optional report: never fail the render
        return None


def _jpeg_source(image: PIL.Image.Image) -> Optional[Dict[str, Any]]:
    """How a JPEG ``image`` was encoded (its tables, chroma subsampling,
    dpi), to save the page drawn on it the same way; None otherwise."""
    if getattr(image, "format", None) != "JPEG":
        return None
    tables = getattr(image, "quantization", None)
    if not tables:
        return None
    from PIL import JpegImagePlugin
    try:
        sampling = JpegImagePlugin.get_sampling(image)
    except Exception:
        sampling = -1
    tables = [list(tables[k]) for k in sorted(tables)]
    out: Dict[str, Any] = {"qtables": tables,
                           "subsampling": sampling if sampling in (0, 1, 2)
                           else 2,
                           "quality": _table_quality(tables[0])}
    dpi = image.info.get("dpi")
    try:
        if dpi and float(dpi[0]) > 1 and float(dpi[1]) > 1:
            out["dpi"] = (float(dpi[0]), float(dpi[1]))
    except (TypeError, ValueError, IndexError):
        pass
    return out


def _paper_plan(paper, background, size, dpi: float, orientation: str,
                seed, paper_options):
    """(kind label, sheet factory or None, page px, base Template kwargs,
    JPEG encoding of a background photo or None)."""
    options = dict(paper_options or {})
    if background is not None:
        if options:
            raise OptionError("paper_options do not apply to a background "
                              "image")
        if isinstance(background, (str, os.PathLike)):
            path = os.path.expanduser(os.fspath(background))
            if not os.path.isfile(path):
                raise OptionError("background image not found: {}".format(
                    path))
            try:
                with PIL.Image.open(path) as im:
                    im.load()
                    source = _jpeg_source(im)
                    image = im.copy()
            except OSError as e:
                raise OptionError("can not read background {}: {}".format(
                    path, e)) from None
        elif isinstance(background, PIL.Image.Image):
            image = background
            source = _jpeg_source(background)
        else:
            raise OptionError("background must be an image or a path")
        w, h = image.size
        fs = max(12, int(round(min(w, h) / 26.0)))
        base = {"background": image, "font_size": fs,
                "line_spacing": int(round(fs * 1.4)),
                "left_margin": int(round(0.08 * w)),
                "right_margin": int(round(0.07 * w)),
                "top_margin": int(round(0.07 * h)),
                "bottom_margin": int(round(0.06 * h)),
                "dpi": int(dpi) if float(dpi).is_integer() else dpi}
        return "background", None, (w, h), base, source
    if paper is not None and not isinstance(paper, str):
        if not (hasattr(paper, "image") and hasattr(paper, "layout")):
            raise OptionError("paper must be a kind name, a "
                              "handright.paper.Paper or 'none'")
        if options:
            raise OptionError("paper_options do not apply to a Paper "
                              "object")
        return (getattr(paper, "kind", "custom"), lambda i: paper,
                tuple(paper.image.size), {}, None)
    from handright import paper as _paper
    plain = paper is None or paper.strip().lower() in (PAPER_NONE, "white",
                                                      "plain", "")
    if plain:
        kind = "blank"
        options.setdefault("color", (255, 255, 255))
        options.setdefault("texture", 0.0)
        options.setdefault("template_details", False)
        label = PAPER_NONE
    else:
        kind = paper.strip()
        _check_choice("paper", kind, _paper.kinds() + [PAPER_NONE])
        label = kind
    allowed = set(_paper.parameters()) - {"kind", "size", "dpi",
                                          "orientation", "seed"}
    for key in options:
        if key not in allowed:
            raise OptionError(
                "unknown paper option {!r}{}".format(
                    key, _did_you_mean(key, sorted(allowed))),
                "paper options: {}".format(", ".join(sorted(allowed))))
    cache: Dict[int, Any] = {}

    def factory(i: int):
        if i not in cache:
            try:
                cache[i] = _paper.make(kind, size=size, dpi=dpi,
                                       orientation=orientation,
                                       seed=(seed, "paper", i), **options)
            except (TypeError, ValueError) as e:
                if isinstance(e, TypeError) and not paper_options:
                    raise  # not the caller's fault: a bug to report
                raise OptionError("invalid paper settings: {}".format(e),
                                  "see 'handright papers --json'") from None
        return cache[i]

    return label, factory, _page_pixels(size, dpi, orientation), {}, None


def write_files(text: str, out="handwriting", *, fmt: str = FORMAT_AUTO,
                pdf=False, preview: bool = False,
                **write_kwargs) -> Dict[str, Any]:
    """:func:`write` then save; returns a JSON-safe dict.

    Keys: ``pages`` (absolute paths), ``pdf`` (path or None),
    ``page_count``, ``format``, ``seed``, ``font``, ``font_name``,
    ``paper``, ``style``, ``effect``, ``warnings``, ``hand_coverage`` (with
    ``hand``), ``settings`` (everything resolved), ``timing`` and
    ``elapsed_s``. ``fmt`` ``"auto"``: JPEG after a JPEG capture, else PNG.
    ``preview`` also writes, to a new temp folder, page 1 shrunk to 1600 px
    and a 100 % crop of the writing: ``preview`` is ``{"page", "detail",
    "detail_box"}`` (paths), for an agent to look at. The CLI/MCP names
    ``format`` and ``output_dir`` are accepted for ``fmt`` and ``out``.
    """
    t = time.perf_counter()
    for alias, name in (("format", "fmt"), ("output_dir", "out")):
        if alias not in write_kwargs:
            continue
        value = write_kwargs.pop(alias)
        current, default = ((fmt, FORMAT_AUTO) if name == "fmt"
                            else (out, "handwriting"))
        if current != default and current != value:
            raise OptionError("{} and {} are the same option; pass one"
                              .format(name, alias))
        if name == "fmt":
            fmt = value
        else:
            out = value
    result = write(text, **write_kwargs)
    try:
        saved = result.save(out, fmt=fmt, pdf=pdf)
    except ValueError as e:
        raise OptionError(str(e), "use fmt auto, png, jpg or webp and a "
                          "directory, a name such as out/page.png, or a "
                          "pattern such as out/p{n:02d}.png") from None
    data = result.to_dict(saved)
    if preview and result.pages:
        data["preview"] = _save_previews(result.pages[0])
    data["elapsed_s"] = round(time.perf_counter() - t, 3)
    return data


def _save_previews(page: PIL.Image.Image) -> Dict[str, Any]:
    """Preview and 100 % detail of ``page`` in a new temp folder."""
    import tempfile
    folder = tempfile.mkdtemp(prefix="handright-preview-")
    small = os.path.join(folder, "page1-preview.jpg")
    _preview(page, 1600).save(small, "JPEG", quality=85)
    box = _detail_box(page)
    detail = os.path.join(folder, "page1-detail-100pct.png")
    crop = page.crop(box)
    (crop if crop.mode in ("RGB", "L") else crop.convert("RGB")).save(detail)
    return {"page": small, "detail": detail, "detail_box": list(box)}


# -- discovery ----------------------------------------------------------------
_options_cache: Dict[str, Any] = {}


def _font_entries() -> Tuple[List[Dict[str, Any]], Optional[str],
                             Optional[Dict[str, Any]]]:
    from handright import fontfinder
    try:
        fonts = fontfinder.rank_fonts(fontfinder.find_fonts(cjk_only=True))
    except Exception as e:
        return [], "{}: {}".format(type(e).__name__, e), None
    default = None
    try:
        d = fontfinder.default_font_info()
        default = {"name": d.name, "style": d.style, "path": d.path,
                   "index": d.index, "handwriting": d.handwriting}
    except Exception:
        pass
    out = [{
        "name": f.name, "style": f.style, "path": f.path,
        "index": f.index, "use": _font_use(f.name, f.style),
        "handwriting": bool(f.handwriting),
        "score": f.score, "simplified": bool(f.simplified),
        "source": f.source,
        "default": bool(default and default["path"] == f.path
                        and default["index"] == f.index),
    } for f in fonts]
    _unique_uses(out)
    if default is not None:
        default["use"] = next((e["use"] for e in out if e["default"]),
                              default["path"])
    return out, None, default


def _font_use(name: str, style: str) -> str:
    """The ``font=`` value that picks this face by name."""
    name = (name or "").strip()
    style = (style or "").strip()
    if style and style.lower() not in ("regular", "normal", "book"):
        return "{} {}".format(name, style).strip()
    return name


def _unique_uses(entries: List[Dict[str, Any]]) -> None:
    """Replace a ``use`` name that several faces share (it would pick
    either one) by the face's ``path`` or ``path#index``."""
    names: Dict[str, int] = {}
    for entry in entries:
        names[entry["use"]] = names.get(entry["use"], 0) + 1
    for entry in entries:
        if not entry["use"] or names[entry["use"]] > 1:
            entry["use"] = ("{}#{}".format(entry["path"], entry["index"])
                            if entry["index"] else entry["path"])


def _fetchable() -> Dict[str, Dict[str, Any]]:
    from handright import fontfinder
    out = {}
    for key, spec in fontfinder.FETCHABLE.items():
        try:
            dest = os.path.join(fontfinder.fonts_dir(), spec["filename"])
            downloaded = os.path.isfile(dest)
        except Exception:
            downloaded = False
        desc = spec.get("description")
        out[key] = {"name": spec.get("name"),
                    "description": (desc.get("en") if isinstance(desc, dict)
                                    else desc),
                    "description_zh": (desc.get("zh")
                                       if isinstance(desc, dict) else None),
                    "license": spec.get("license"),
                    "size_mb": spec.get("size_mb"),
                    "homepage": spec.get("homepage"),
                    "downloaded": downloaded}
    return out


def options(refresh: bool = False) -> Dict[str, Any]:
    """Everything an agent can choose from, as JSON-safe data (cached).

    Keys: ``defaults`` (of :func:`write`), ``fonts`` (installed Chinese
    fonts, best first, with a ``handwriting`` flag and ``use``, the value
    to pass as ``font``), ``default_font``, ``papers``, ``sizes``,
    ``styles``, ``inks`` (name -> rgb), ``pens``, ``effects``,
    ``template_parameters`` and ``fetchable_fonts``.
    """
    if not refresh and "value" in _options_cache:
        return _options_cache["value"]
    from handright import paper as _paper
    fonts, fonts_error, default = _font_entries()
    papers = [{"kind": PAPER_NONE, "name_zh": "白纸（无纹理）",
               "name_en": "Plain white page",
               "description": "A clean white page with margins; no "
                              "texture or printing.", "defaults": {}}]
    papers.extend(_jsonable(_paper.describe_kinds()))
    try:
        effects = [dict(e) for e in _EFFECT_CHOICES] + \
            _effect_presets(_effects_module())
        effects_error = None
    except Exception as e:
        effects, effects_error = [], str(e)
    value = {
        "defaults": dict(DEFAULTS),
        "fonts": fonts,
        "default_font": default,
        "papers": papers,
        "sizes": {k: list(v) for k, v in _paper.SIZES.items()},
        "styles": [{"name": s, "description": STYLE_DESCRIPTIONS.get(s, "")}
                   for s in _style_names()],
        "inks": {k: list(v) for k, v in _ink_table().items()},
        "pens": [{"name": p, "description": PEN_DESCRIPTIONS.get(p, "")}
                 for p in _pen_names()],
        "effects": effects,
        "template_parameters": _jsonable(_template_parameters()),
        "fetchable_fonts": _fetchable(),
    }
    if fonts_error:
        value["fonts_error"] = fonts_error
    if effects_error:
        value["effects_error"] = effects_error
    _options_cache["value"] = value
    return value


def _version(module_name: str) -> Tuple[Optional[str], Optional[str]]:
    import importlib
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        return None, "{}: {}".format(type(e).__name__, e)
    return str(getattr(module, "__version__", "unknown")), None


def _optional_package(name: str) -> Dict[str, Any]:
    """``{ok, version}`` of an installed distribution, without importing
    it (``error`` when it is missing)."""
    import importlib.metadata
    import importlib.util
    try:
        found = importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        return {"ok": False, "optional": True, "version": None,
                "error": "not installed"}
    try:
        version = importlib.metadata.version(name)
    except Exception:
        version = "unknown"
    return {"ok": True, "optional": True, "version": version}


def _writable(path: str) -> bool:
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            return False
        probe = parent
    return os.path.isdir(probe) and os.access(probe, os.W_OK)


def doctor() -> Dict[str, Any]:
    """Check the installation; returns a JSON-safe report.

    ``ok`` is False when handwriting can not be rendered at all;
    ``suggestions`` lists concrete fixes for everything found missing.
    """
    import platform
    import handright
    suggestions: List[str] = []
    versions: Dict[str, Optional[str]] = {
        "handright": handright.__version__,
        "python": platform.python_version(),
    }
    errors: Dict[str, str] = {}
    for label, module in (("Pillow", "PIL"), ("numpy", "numpy"),
                          ("cv2", "cv2")):
        version, error = _version(module)
        versions[label] = version
        if error:
            errors[label] = error
    # Augraphy is optional and slow to import (2-3 s): only its effect
    # preset and the augraphy effect parameter load it
    augraphy = _optional_package("augraphy")
    versions["augraphy"] = augraphy.get("version")
    report: Dict[str, Any] = {"versions": versions,
                              "platform": sys.platform,
                              "executable": sys.executable}

    font: Dict[str, Any] = {"found": False}
    try:
        from handright import fontfinder
        d = fontfinder.default_font_info()
        font = {"found": True, "name": d.name, "style": d.style,
                "path": d.path, "index": d.index,
                "handwriting": bool(d.handwriting), "source": d.source}
        if not d.handwriting:
            suggestions.append(
                "the default font {} is not a handwriting font; run "
                "'handright fonts --fetch lxgw-wenkai' or set "
                "HANDRIGHT_FONT".format(d.name))
        report["cjk_fonts"] = len(fontfinder.find_fonts(cjk_only=True))
    except Exception as e:
        font["error"] = str(e)
        suggestions.append("no Chinese font found: set HANDRIGHT_FONT to a "
                           ".ttf/.otf/.ttc file or run 'handright fonts "
                           "--fetch lxgw-wenkai'")
    report["default_font"] = font
    env = os.environ.get("HANDRIGHT_FONT")
    if env:
        report["HANDRIGHT_FONT"] = env

    modules: Dict[str, Any] = {}
    for name in ("paper", "effects", "io", "fontfinder", "hand",
                 "hand.sheet", "hand.ingest", "hand.segment", "hand.plan",
                 "hand.synth", "hand.cli", "mcp_server", "gui"):
        version, error = _version("handright." + name)
        modules[name] = {"ok": error is None}
        if error:
            modules[name]["error"] = error
    report["modules"] = modules
    augraphy["needed_for"] = ("only the 'augraphy' effect preset and the "
                              "augraphy effect parameter; every other "
                              "effect is built in")
    report["augraphy"] = augraphy
    if not augraphy["ok"]:
        suggestions.append("optional: augraphy is not installed, so the "
                           "'augraphy' effect preset and effect_options "
                           "{\"augraphy\": [...]} are unavailable (pip "
                           "install augraphy); all other effects work "
                           "without it")
    if "cv2" in errors:
        suggestions.append("OpenCV (cv2) is not importable; scan/photo "
                           "effects and personal handwriting need it: pip "
                           "install opencv-python")
    if not modules["effects"]["ok"]:
        suggestions.append("handright.effects failed to import ({}); "
                           "effect= will not work".format(
                               modules["effects"].get("error")))

    try:
        from handright import fontfinder
        dirs = {"fonts_dir": fontfinder.fonts_dir(),
                "cache_dir": fontfinder.cache_dir()}
    except Exception as e:
        dirs = {"error": str(e)}
    cache = {}
    for key, path in dirs.items():
        if key == "error":
            cache[key] = path
            continue
        ok = _writable(path)
        cache[key] = {"path": path, "writable": ok}
        if not ok:
            suggestions.append("{} ({}) is not writable; set "
                               "HANDRIGHT_DATA_DIR / HANDRIGHT_CACHE_DIR"
                               .format(key, path))
    report["cache"] = cache

    render: Dict[str, Any] = {"ok": False}
    if font["found"]:
        t = time.perf_counter()
        try:
            from handright import Template, handwrite
            tpl = Template(background=PIL.Image.new("RGB", (160, 80),
                                                    "white"),
                           font=(font["path"] if not font["index"] else
                                 _load_face(font["path"], font["index"],
                                            40)),
                           font_size=40, left_margin=10, top_margin=10,
                           right_margin=10, bottom_margin=10)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pages = list(handwrite("永和", tpl, seed=1))
            render = {"ok": len(pages) == 1,
                      "elapsed_s": round(time.perf_counter() - t, 3)}
        except Exception as e:
            render = {"ok": False, "error": "{}: {}".format(
                type(e).__name__, e)}
            suggestions.append("a test render failed: {}".format(
                render["error"]))
    report["render_test"] = render
    report["ok"] = bool(font["found"] and render.get("ok"))
    report["suggestions"] = suggestions
    return report

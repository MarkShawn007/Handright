# coding: utf-8
import copy
import math
import os
import warnings
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import PIL.Image
import PIL.ImageColor
import PIL.ImageFont

from handright import _fonts
from handright import _ink
from handright import styles as _styles
from handright._rng import seed_entropy


class Feature(object):
    """Extra features (kept for compatibility).

    GRID_LAYOUT: same as ``Template(layout="grid")``.
    """
    GRID_LAYOUT = 1


DEFAULT_START_CHARS = "“‘（《〈【〔「『［｛([{<"
DEFAULT_END_CHARS = "，。》？；：’”】｝、！％）〉〕」』…—～,.>?;:]}!%)′″℃℉"
DEFAULT_PAGE_SIZE = (2480, 3508)  # A4 at 300 dpi
DEFAULT_FONT_SIZE = 96

_LAYOUTS = ("flow", "grid")
_PENS = ("ballpoint", "gel", "fountain", "pencil", "font")


class _Field(object):
    __slots__ = ("name", "default", "styled", "doc")

    def __init__(self, name: str, default: Any, styled: bool = False,
                 doc: str = "") -> None:
        self.name = name
        self.default = default
        self.styled = styled  # None resolves through the style preset
        self.doc = doc


# Positional order of the first 18 fields is the Handright 8.x signature.
_FIELDS = (
    _Field("background", None, doc="Pillow image, image path, or None for "
                                   "a white A4 page at 300 dpi"),
    _Field("font", None, doc="FreeType font, font path, or a sequence of "
                             "them (mixed randomly per character)"),
    _Field("line_spacing", None, doc="distance between lines, default "
                                     "font size"),
    _Field("fill", None, doc="ink colour (alias: ink)"),
    _Field("left_margin", 0),
    _Field("top_margin", 0),
    _Field("right_margin", 0),
    _Field("bottom_margin", 0),
    _Field("word_spacing", 0, doc="extra gap between characters"),
    _Field("line_spacing_sigma", None, True, "vertical jitter per char"),
    _Field("font_size_sigma", None, True, "size jitter per char (px)"),
    _Field("word_spacing_sigma", None, True, "spacing jitter per char"),
    _Field("start_chars", DEFAULT_START_CHARS,
           doc="chars that must not end a line"),
    _Field("end_chars", DEFAULT_END_CHARS,
           doc="chars that must not start a line"),
    _Field("perturb_x_sigma", None, True, "stroke horizontal jitter (px)"),
    _Field("perturb_y_sigma", None, True, "stroke vertical jitter (px)"),
    _Field("perturb_theta_sigma", None, True, "stroke rotation jitter (rad)"),
    _Field("features", frozenset()),
    # -- keyword-only --------------------------------------------------------
    _Field("style", "default", doc="preset for every *_sigma left as None: "
                                   "default, neat, casual, messy"),
    _Field("font_size", None, doc="font size in px (needed for font paths)"),
    _Field("fallback_fonts", (), doc="fonts used for chars missing in font"),
    _Field("antialias", True, doc="smooth edges; False gives pure ink "
                                  "pixels for printing"),
    _Field("supersample", 2, doc="internal oversampling factor (1-4)"),
    _Field("layout", None, doc='"flow" or "grid" (squared paper)'),
    _Field("vertical", False, doc="vertical right-to-left columns (竖排)"),
    _Field("grid_cell", None, doc="(width, height) of a grid cell"),
    _Field("tightness", None, True, "0: every character fills a full "
                                    "cell (Handright 8.x look); 1: ink to "
                                    "ink; in between: partial equalisation"),
    _Field("char_gap", None, doc="gap between CJK characters, x their ink "
                                 "height (default: the writer's habit)"),
    _Field("word_gap", 0.0, doc="extra gap where a word ends, x ink height; "
                                "words come from U+200B marks in the text, "
                                "jieba if installed, or a heuristic"),
    _Field("letter_spacing", 0.0, doc="extra gap between Latin letters"),
    _Field("space_width", None, doc="width of an ASCII space"),
    _Field("paragraph_spacing", 0.0, doc="extra gap after each paragraph"),
    _Field("paragraph_indent", 0.0, doc="indent of each paragraph (px)"),
    _Field("char_rotation_sigma", None, True, "whole-char rotation (rad)"),
    _Field("slant", 0.0, doc="writing slant, shear factor (0.1 ≈ 6°)"),
    _Field("slant_sigma", None, True, "slant jitter per char"),
    _Field("warp_sigma", None, True, "elastic glyph bending (px)"),
    _Field("perturb_stretch_sigma", 0.0,
           doc="relative jitter along the principal axis of each stroke"),
    _Field("perturb_thickness_sigma", 0.0,
           doc="stroke radius jitter in px around stroke_width"),
    _Field("stroke_width", 0.0, doc="thicken (>0) or thin (<0) strokes, px"),
    _Field("ink_depth_sigma", None, True, "ink density jitter per stroke"),
    _Field("baseline_drift_sigma", None, True,
           "slow wandering of the baseline (px)"),
    _Field("line_tilt_sigma", None, True, "tilt of whole lines (rad)"),
    _Field("left_margin_sigma", None, True, "line start jitter (px)"),
    _Field("speed", None, True, "writing speed, 0 careful .. 1 rushed; "
                                "drives every knob coherently"),
    _Field("fatigue", None, True, "speed gained over a long text "
                                  "(0..0.2)"),
    _Field("strikethrough_probability", 0.0,
           doc="8.7 probability of inserting a crossed-out CJK character"),
    _Field("strikethrough_width", None, doc="8.7 diagonal line width (px)"),
    _Field("strikethrough_width_sigma", None, doc="line width jitter (px)"),
    _Field("strikethrough_length_sigma", None, doc="line length jitter (px)"),
    _Field("strikethrough_angle_sigma", 2.0, doc="line angle jitter (degrees)"),
    _Field("typo_rate", 0.0, doc="legacy: chance per char of a crossed-out "
                                 "slip (sets correction_rate)"),
    _Field("correction_rate", None, True, "crossed-out slips, carets and "
                                          "retraces per 1000 characters"),
    _Field("grid_fill", None, doc="ink height / cell height on grid paper "
                                  "(default: the writer's habit)"),
    _Field("grid_offset_sigma", None, True, "how far characters stray "
                                            "from the cell centre, x cell"),
    _Field("pen", "ballpoint", doc='"ballpoint", "gel", "fountain", '
                                   '"pencil" redraw font glyphs with that '
                                   'pen; "font" keeps the font outlines'),
    _Field("pen_width", None, doc="pen line width in mm (default per pen: "
                                  "ballpoint 0.30, gel 0.35, fountain 0.38, "
                                  "pencil 0.45)"),
    _Field("procedural_punctuation", True, doc="draw 。，、：；“”——…… as "
                                               "pen strokes instead of font "
                                               "glyphs"),
    _Field("punctuation_locale", "zh-CN", doc='"zh-CN" or "zh-TW" '
                                              'punctuation positions'),
    _Field("align", "center", doc='"center": characters line up on their '
                                  'centres (blank and grid paper); "bottom": '
                                  'they sit on the line (ruled paper)'),
    _Field("blend", "subtractive", doc='"subtractive": ink absorbs light '
                                       'like real ink (overlaps darken, rules '
                                       'show through); "normal": alpha blend'),
    _Field("dpi", 300, doc="output resolution, used for physical sizes "
                           "such as pen width"),
    _Field("hand", None, doc="personal handwriting profile directory "
                             "(handright.hand); its glyphs are used first"),
    _Field("hand_synthesize", True, doc="write characters missing from "
                                        "the hand by assembling components "
                                        "the writer did write"),
    _Field("hand_habits", True, doc="use the spacing, size and baseline "
                                    "habits learned from the writer's own "
                                    "sentences (hand.habits)"),
    _Field("hand_match", True, doc="adjust fonts that fill in characters "
                                   "missing from the hand to its stroke "
                                   "width, size and slant"),
    _Field("persona", None, doc="name giving every character persistent "
                                "personal quirks, so two writers using the "
                                "same font still differ"),
    _Field("persona_strength", 1.0, doc="how pronounced persona quirks are"),
)
_FIELD_NAMES = tuple(f.name for f in _FIELDS)
_FIELD_MAP = {f.name: f for f in _FIELDS}
_N_LEGACY = 18


class Template(object):
    """The parameter class for ``handright.handwrite()``.

    All lengths are in pixels. Every ``*_sigma`` left as ``None`` takes its
    value from ``style`` (scaled by the font size), see
    :mod:`handright.styles`.
    """

    __slots__ = ("_raw",)

    def __init__(
            self,
            background=None,
            font=None,
            line_spacing: Optional[int] = None,
            fill=None,
            left_margin: int = 0,
            top_margin: int = 0,
            right_margin: int = 0,
            bottom_margin: int = 0,
            word_spacing: int = 0,
            line_spacing_sigma: Optional[float] = None,
            font_size_sigma: Optional[float] = None,
            word_spacing_sigma: Optional[float] = None,
            start_chars: str = DEFAULT_START_CHARS,
            end_chars: str = DEFAULT_END_CHARS,
            perturb_x_sigma: Optional[float] = None,
            perturb_y_sigma: Optional[float] = None,
            perturb_theta_sigma: Optional[float] = None,
            features: Set = frozenset(),
            *,
            ink=None,
            **kwargs,
    ) -> None:
        """
        Legacy parameters (Handright 8.x) keep their position and meaning.
        New parameters are keyword-only:

        style, font_size, fallback_fonts, ink, antialias, supersample, layout,
        vertical, grid_cell, tightness, letter_spacing, space_width,
        paragraph_spacing,
        paragraph_indent, char_rotation_sigma, slant, slant_sigma, warp_sigma,
        perturb_stretch_sigma, perturb_thickness_sigma, stroke_width,
        ink_depth_sigma, baseline_drift_sigma, line_tilt_sigma,
        left_margin_sigma, speed, fatigue, typo_rate, correction_rate,
        strikethrough_probability, strikethrough_width, strikethrough_width_sigma,
        strikethrough_angle_sigma, strikethrough_length_sigma,
        char_gap, word_gap, hand_habits,
        grid_fill, grid_offset_sigma, pen, pen_width,
        procedural_punctuation, punctuation_locale, align, blend, dpi, hand,
        hand_synthesize, hand_match, persona, persona_strength.

        Run ``python -m handright schema`` for the full parameter reference.
        """
        if ink is not None and fill is not None and ink != fill:
            raise ValueError("pass either fill or ink, not both")
        raw: Dict[str, Any] = {f.name: f.default for f in _FIELDS}
        object.__setattr__(self, "_raw", raw)
        legacy = (background, font, line_spacing,
                  fill if fill is not None else ink, left_margin, top_margin,
                  right_margin, bottom_margin, word_spacing,
                  line_spacing_sigma, font_size_sigma, word_spacing_sigma,
                  start_chars, end_chars, perturb_x_sigma, perturb_y_sigma,
                  perturb_theta_sigma, features)
        for name, value in zip(_FIELD_NAMES, legacy):
            self._set(name, value)
        for name, value in kwargs.items():
            if name not in _FIELD_MAP or _FIELD_NAMES.index(name) < _N_LEGACY:
                raise TypeError(
                    "Template() got an unexpected keyword argument "
                    "{!r}".format(name))
            self._set(name, value)
        self._check_sources()

    def _check_sources(self) -> None:
        if not self._raw["font"] and self._raw["hand"] is None:
            raise TypeError("Template() needs a font (or a hand profile)")

    # -- validation -----------------------------------------------------------
    def _set(self, name: str, value) -> None:
        field = _FIELD_MAP[name]
        if name == "background":
            if isinstance(value, (str, os.PathLike)):
                with PIL.Image.open(value) as im:
                    im.load()
                    value = im.copy()
            elif value is not None and not isinstance(value, PIL.Image.Image):
                raise TypeError("background must be a PIL.Image.Image, a "
                                "path or None")
        elif name in ("font", "fallback_fonts"):
            value = _normalize_fonts(value, name)
        elif name == "style":
            if value not in _styles.STYLES:
                raise ValueError("unknown style {!r}, choose from {}".format(
                    value, ", ".join(_styles.STYLES)))
        elif name == "layout":
            if value is not None and value not in _LAYOUTS:
                raise ValueError("layout must be one of {}".format(_LAYOUTS))
        elif name == "supersample":
            value = int(value)
            if not 1 <= value <= 4:
                raise ValueError("supersample must be within 1..4")
        elif name == "features":
            value = frozenset(value or ())
        elif name.startswith("strikethrough_") and value is None:
            if name in ("strikethrough_probability", "strikethrough_angle_sigma"):
                raise ValueError("{} must be a number".format(name))
        elif (name.startswith("strikethrough_")
              or name in ("perturb_stretch_sigma", "perturb_thickness_sigma",
                          "stroke_width", "typo_rate")
              or name == "ink_depth_sigma" and value is not None):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError("{} must be a finite number".format(name))
            if name == "stroke_width":
                if abs(value) > 32:
                    raise ValueError("stroke_width must be within -32..32 px")
            elif name in ("typo_rate", "strikethrough_probability"):
                if not 0 <= value <= 1:
                    raise ValueError("{} must be within 0..1".format(name))
            elif value < 0:
                raise ValueError("{} must not be negative".format(name))
        elif (field.styled and value is not None and value < 0
              and name not in ("tightness", "speed")):
            raise ValueError("{} must not be negative".format(name))
        elif name in ("tightness", "speed") and value is not None \
                and not 0 <= value <= 1:
            raise ValueError("{} must be within 0..1".format(name))
        elif name == "pen" and value not in _PENS:
            raise ValueError("pen must be one of {}".format(", ".join(_PENS)))
        elif name == "pen_width" and value is not None and value <= 0:
            raise ValueError("pen_width must be positive")
        elif name == "punctuation_locale" and value not in ("zh-CN",
                                                            "zh-TW"):
            raise ValueError('punctuation_locale must be "zh-CN" or '
                             '"zh-TW"')
        elif name == "hand" and value is not None:
            value = _hand_path(value)
        elif name == "persona" and value is not None:
            value = str(value)
        elif name == "persona_strength" and value < 0:
            raise ValueError("persona_strength must not be negative")
        elif name == "align" and value not in ("center", "bottom"):
            raise ValueError('align must be "center" or "bottom"')
        elif name == "blend" and value not in ("subtractive", "normal"):
            raise ValueError('blend must be "subtractive" or "normal"')
        elif name == "dpi" and value <= 0:
            raise ValueError("dpi must be positive")
        self._raw[name] = value

    # -- attribute access -------------------------------------------------------
    def __getattr__(self, name: str):
        if name.startswith("get_"):
            key = name[4:]
            if key in _FIELD_MAP or key == "size":
                return lambda: getattr(self, key)
        elif name.startswith("set_"):
            key = name[4:]
            if key in _FIELD_MAP:
                default = _FIELD_MAP[key].default

                def setter(value=default):
                    self._set(key, value)
                    self._check_sources()
                return setter
        elif name in _FIELD_MAP:
            return self._resolve(name)
        raise AttributeError("{!r} object has no attribute {!r}".format(
            type(self).__name__, name))

    def __setattr__(self, name: str, value) -> None:
        if name in _FIELD_MAP:
            self._set(name, value)
            self._check_sources()
        else:
            raise AttributeError("Template has no parameter {!r}".format(
                name))

    @property
    def size(self) -> Tuple[int, int]:
        return self._background_image().size

    def _background_image(self) -> PIL.Image.Image:
        bg = self._raw["background"]
        if bg is None:
            bg = _default_background()
        return bg

    def _font_list(self) -> Tuple:
        return self._raw["font"]

    def _font_size(self) -> int:
        size = self._raw["font_size"]
        if size is not None:
            return int(size)
        fonts = self._font_list()
        if fonts and isinstance(fonts[0], PIL.ImageFont.FreeTypeFont):
            return int(fonts[0].size)
        return DEFAULT_FONT_SIZE

    def _resolve(self, name: str):
        raw = self._raw
        value = raw[name]
        if name == "background":
            return self._background_image()
        if name == "font":
            fonts = value
            return fonts[0] if len(fonts) == 1 else fonts
        if name == "font_size":
            return self._font_size()
        if name == "line_spacing":
            return self._font_size() if value is None else value
        if name == "fill":
            return _ink.resolve_ink(value, self._background_image().mode)
        if name == "layout":
            if value is None:
                return ("grid" if Feature.GRID_LAYOUT in raw["features"]
                        else "flow")
            return value
        if name == "grid_cell":
            return self._cell()
        if name == "space_width":
            if value is None:
                return self._space_width()
            return value
        if name.startswith("strikethrough_") and value is None:
            return self._font_size() / 32.0
        if name == "correction_rate" and value is None:
            probability = raw["strikethrough_probability"] or raw["typo_rate"]
            if probability:
                return probability * 1000.0
        if _FIELD_MAP[name].styled and value is None:
            return _styles.resolve(raw["style"], name, self._font_size())
        return value

    def _cell(self) -> Tuple[float, float]:
        value = self._raw["grid_cell"]
        if value is not None:
            return float(value[0]), float(value[1])
        size = self._font_size()
        pitch = size + self._raw["word_spacing"]
        ls = self._resolve("line_spacing")
        if self._raw["vertical"]:
            return float(min(ls, pitch)), float(pitch)
        return float(pitch), float(min(ls, pitch))

    def _space_width(self) -> float:
        fonts = [s for s in self.font_states
                 if isinstance(s, _fonts.FontState)]
        if not fonts:
            return 0.3 * self._font_size()
        font = _fonts.open_font(fonts[0], self._font_size())
        width = float(font.getlength(" "))
        return width if width > 0 else 0.3 * self._font_size()

    @property
    def font_states(self) -> Tuple:
        """Glyph sources in priority order: hand, fonts, fallback fonts."""
        size = self._raw["font_size"]
        states = []
        fonts = [_font_state(f, size)
                 for f in self._font_list() + self._raw["fallback_fonts"]]
        if self._raw["hand"] is not None:
            from handright.hand.profile import HandProfile
            profile = HandProfile(self._raw["hand"])
            # the first font file guides synthesis ("path#index" keeps
            # the face of a collection: Songti.ttc face 6, not face 0)
            reference = next(("{}#{}".format(f.source, f.index)
                              if f.index else f.source for f in fonts
                              if isinstance(f.source, str)), None)
            states.append(profile.state(self._font_size(),
                                        self._raw["hand_synthesize"],
                                        reference))
        states.extend(fonts)
        return tuple(states)

    @property
    def font_tiers(self) -> Tuple[int, int, int]:
        """Number of hand, primary font and fallback font sources."""
        return (0 if self._raw["hand"] is None else 1, len(self._font_list()),
                len(self._raw["fallback_fonts"]))

    @property
    def primary_font_count(self) -> int:
        return len(self._font_list())

    def resolve(self) -> "Resolved":
        """A frozen, picklable snapshot with every value resolved."""
        values = {name: self._resolve(name) for name in _FIELD_NAMES
                  if name not in ("font", "fallback_fonts")}
        size = self._font_size()
        states = self.font_states
        tiers = self.font_tiers
        values["font_size"] = size
        values["font_states"] = states
        values["font_tiers"] = tiers
        values["font_adjust"] = _font_adjustments(
            states, tiers[0] > 0 and self._raw["hand_match"],
            self._raw["stroke_width"], self._raw["supersample"])
        values["persona_entropy"] = (
            None if self._raw["persona"] is None
            else seed_entropy(("persona", self._raw["persona"])))
        values["cell"] = self._cell()
        values["size"] = self.size
        values["space_width_set"] = self._raw["space_width"] is not None
        self._apply_habits(values)
        return Resolved(values)

    def _apply_habits(self, values: Dict[str, Any]) -> None:
        """Parameters left at their defaults follow the hand's measured
        habits (spacing, size spread, baseline wander)."""
        raw = self._raw
        if raw["hand"] is None or not raw["hand_habits"]:
            return
        from handright.hand.habits import template_overrides
        from handright.hand.profile import HandProfile
        profile = HandProfile(raw["hand"])
        habits = profile.habits()
        if not habits:
            return
        size = values["font_size"]
        ink = (profile.stats().get("ink_height") or 0.8) * size
        for name, value in template_overrides(habits, size, ink).items():
            field = _FIELD_MAP[name]
            if raw[name] is None or (raw[name] == field.default
                                     and not field.styled):
                values[name] = value

    # -- protocol -------------------------------------------------------------
    def __eq__(self, other) -> bool:
        if not isinstance(other, Template):
            return NotImplemented
        for name in _FIELD_NAMES:
            a = self._raw[name]
            b = other._raw[name]
            if name in ("font", "fallback_fonts"):
                a = tuple(_font_key(f) for f in a)
                b = tuple(_font_key(f) for f in b)
            if a != b:
                return False
        return True

    __hash__ = None

    def __copy__(self) -> "Template":
        clone = object.__new__(Template)
        object.__setattr__(clone, "_raw", dict(self._raw))
        return clone

    def __getstate__(self):
        state = dict(self._raw)
        for name in ("font", "fallback_fonts"):
            state[name] = tuple(
                _fonts.font_state(f)
                if isinstance(f, PIL.ImageFont.FreeTypeFont) else f
                for f in state[name])
        return state

    def __setstate__(self, state) -> None:
        raw = {f.name: f.default for f in _FIELDS}
        raw.update(state)
        for name in ("font", "fallback_fonts"):
            raw[name] = tuple(
                _fonts.open_font(f) if isinstance(f, _fonts.FontState) else f
                for f in raw[name])
        object.__setattr__(self, "_raw", raw)

    def __repr__(self) -> str:
        parts = []
        for f in _FIELDS:
            value = self._raw[f.name]
            if f.name in ("background", "font") or value != f.default:
                parts.append("{}={!r}".format(f.name, value))
        return "Template({})".format(", ".join(parts))

    def release_font_resource(self) -> None:
        """Deprecated: templates are picklable now; this does nothing."""
        warnings.warn("Template.release_font_resource() is no longer needed",
                      DeprecationWarning, stacklevel=2)

    @classmethod
    def from_paper(cls, paper, font, **kwargs) -> "Template":
        """Build a template whose lines or cells match a generated paper.

        ``paper`` is a :class:`handright.paper.Paper`; its suggested font size
        (fitted to ``font``'s measured ink height when the paper can) is used
        unless ``font_size`` is given.
        """
        layout_for = getattr(paper, "layout_for", None)
        values = dict(layout_for(font) if layout_for is not None
                      and "font_size" not in kwargs else paper.layout)
        size = values.get("font_size")
        pitch = values.get("line_spacing")
        if size is not None and pitch is not None and size > pitch:
            values["font_size"] = int(pitch)  # never taller than a line
        values.update(kwargs)
        values["background"] = paper.image
        values["font"] = font
        return cls(**values)

    @staticmethod
    def parameters() -> Dict[str, Dict[str, Any]]:
        """Machine-readable parameter reference."""
        out = {}
        for f in _FIELDS:
            default = f.default
            if isinstance(default, frozenset):
                default = sorted(default)
            out[f.name] = {
                "default": "style" if f.styled else default,
                "description": f.doc,
                "keyword_only": _FIELD_NAMES.index(f.name) >= _N_LEGACY,
            }
        out["ink"] = {"default": None, "description": "alias of fill",
                      "keyword_only": True}
        return out


_default_page: Optional[PIL.Image.Image] = None


def _default_background() -> PIL.Image.Image:
    # shared and never drawn on: the renderer always works on a copy
    global _default_page
    if _default_page is None:
        _default_page = PIL.Image.new("RGB", DEFAULT_PAGE_SIZE, "white")
    return _default_page


class Resolved(object):
    """Plain attribute bag produced by :meth:`Template.resolve`."""

    def __init__(self, values: Dict[str, Any]) -> None:
        self.__dict__.update(values)


def _normalize_fonts(value, name: str) -> Tuple:
    if value is None:
        return ()
    if isinstance(value, (PIL.ImageFont.FreeTypeFont, str, os.PathLike,
                          _fonts.FontState)):
        value = (value,)
    fonts = []
    for f in value:
        if isinstance(f, os.PathLike):
            f = os.fspath(f)
        if isinstance(f, PIL.ImageFont.FreeTypeFont):
            _fonts.remember_font(f)
        elif isinstance(f, _fonts.FontState):
            f = _fonts.open_font(f)
        elif isinstance(f, str):
            if not os.path.exists(f):
                raise FileNotFoundError("font file not found: {}".format(f))
        else:
            raise TypeError(
                "{} must be FreeType fonts (PIL.ImageFont.truetype) or font "
                "paths, got {!r}".format(name, type(f)))
        fonts.append(f)
    return tuple(fonts)


def _hand_path(value) -> str:
    from handright.hand.profile import HandProfile
    if isinstance(value, HandProfile):
        return value.path
    path = os.path.abspath(os.fspath(value))
    if not os.path.exists(os.path.join(path, "profile.json")):
        raise FileNotFoundError("no handwriting profile at {}".format(path))
    return path


def _font_adjustments(states, match: bool, stroke_width: float,
                      supersample: int) -> Tuple[Tuple[int, float, float], ...]:
    """Per glyph source: (stroke radius in supersampled px, size factor,
    extra slant). Fonts standing in for a hand are matched to it."""
    base = int(round(stroke_width * supersample))
    out = [(base, 1.0, 0.0)] * len(states)
    if not match or not states:
        return tuple(out)
    hand = _fonts.style_metrics(states[0], supersample)
    if hand is None:
        return tuple(out)
    for i, state in enumerate(states[1:], 1):
        font = _fonts.style_metrics(state, supersample)
        if font is None:
            continue
        radius = (hand.stroke_width - font.stroke_width) / 2.0 * supersample
        radius = int(round(max(-3 * supersample, min(3 * supersample,
                                                     radius))))
        factor = max(0.7, min(1.4, hand.ink_height / font.ink_height))
        slant = max(-0.3, min(0.3, hand.slant - font.slant))
        out[i] = (base + radius, factor, slant)
    return tuple(out)


def _font_state(font, size: Optional[int]) -> _fonts.FontState:
    if isinstance(font, str):
        state = _fonts.FontState(font, int(size or DEFAULT_FONT_SIZE), 0, "",
                                 None)
        return state
    state = _fonts.font_state(font)
    if size is not None and int(size) != state.size:
        state = state._replace(size=int(size))
    return state


def _font_key(font) -> tuple:
    if isinstance(font, str):
        return ("path", font)
    return _fonts.font_state(font).key


def copy_templates(templates: Iterable[Template]) -> Tuple[Template, ...]:
    return tuple(map(copy.copy, templates))

# coding: utf-8
"""Procedural paper: substrate, printed ruling, templates and wear.

:func:`make` returns a :class:`Paper`: a blank sheet that looks like real
stationery (paper colour, faint formation and grain, soft printed rules with
tiny registration errors, generic printed fields), the page geometry (rule
positions, cells, printable box) and the :class:`handright.Template` keyword
arguments that register handwriting to the printing::

    from handright import handwrite, paper
    sheet = paper.make("manuscript-400", seed=7)
    template = sheet.template(font)  # font size fitted to the font's ink
    pages = list(handwrite(text, template, seed=7))

Always size the font with :meth:`Paper.template` or :meth:`Paper.layout_for`:
``layout["font_size"]`` is only a fallback that assumes a typical font
(CJK ink 0.88 em), and real handwriting fonts range from 0.80 to 0.99 em, so
``Template.from_paper(sheet, font)`` without ``font_size`` can leave the ink
off the intended height. ``geometry["char_height"]`` is that height in px.

Kinds: ``kinds()``; their defaults: ``describe_kinds()``; the whole module as
a JSON-ready dict: ``describe()``. Everything is deterministic for a seed and
identical on every OS: printed labels (班级, 姓名, No., Date, counts) use
glyphs bundled with this module unless ``label_font`` names a font. For a
multi-page document use one sheet per page, e.g. ``seed=(doc, page)``.

Paragraph indentation is left to the text: start paragraphs with two
ideographic spaces ``"　　"`` (two cells on grid paper, two characters on
ruled paper), as Chinese essays do. ``layout["paragraph_indent"]`` is 0.

The image holds the paper texture (the renderer derives the paper tooth from
its high-passed luminance); :attr:`Paper.tooth` is the exact tooth map.
"""
import base64
import functools
import math
import os
import secrets
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple, Union

import numpy as np
import PIL.Image
import PIL.ImageColor
import PIL.ImageDraw
import PIL.ImageFilter
import PIL.ImageFont

from handright import _rng

__all__ = (
    "Paper",
    "make",
    "kinds",
    "describe_kinds",
    "describe",
    "parameters",
    "SIZES",
    "PAPER_COLORS",
    "RULE_COLORS",
)

PAPER_STREAM = getattr(_rng, "PAPER_STREAM", 4)
# sub-streams of PAPER_STREAM: each concern has its own, so toggling one
# option (say template_details) never changes the texture or the ruling
_K_FORMATION, _K_GRAIN, _K_PRINT, _K_SPECKS, _K_WEAR, _K_MOD, _K_LINES = (
    range(7))

_BICUBIC = PIL.Image.Resampling.BICUBIC
_BILINEAR = PIL.Image.Resampling.BILINEAR

#: Page sizes in mm (portrait); ``size`` also takes ``(width_mm, height_mm)``.
SIZES: Dict[str, Tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "A5": (148.0, 210.0),
    "B5": (176.0, 250.0),
    "16K": (184.0, 260.0),
    "Letter": (215.9, 279.4),
    "Legal": (215.9, 355.6),
}

#: Paper colours (sRGB). ``cream`` is 护眼 paper.
PAPER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "copy": (246, 245, 241),
    "cream": (244, 240, 220),
    "zuowen": (248, 246, 238),
    "recycled": (232, 226, 208),
    "newsprint": (228, 224, 212),
}

#: Printing ink colours (sRGB of a full-strength solid on white).
RULE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "blue-grey": (150, 175, 210),
    "green": (90, 160, 110),
    "red": (225, 110, 110),
    "margin-red": (220, 80, 80),
    "grey": (150, 150, 155),
    "blue": (100, 140, 210),
}

_W_REF = (245, 245, 243)  # reference white of the ink model (spec IC2)
_NOMINAL_INK_EM = 0.88  # CJK ink height / font size of a typical font
_EDGES = ("cut", "torn", "perforated", "punched")
_EDGE_SIDES = ("auto", "left", "right", "top", "bottom")
_FOLDS = (None, "half", "tri")
_MODES = ("RGB", "L", "RGBA")
# scanner lid seen through holes and notches: neutral, faintly cool and a
# little darker than the paper's mean level, like the scan effect's own
# lid band (FX1)
_LID_TINT = (0.985, 1.0, 1.02)
_LID_RATIO = (0.92, 0.98)
# printed labels keep this far (mm, em box) inside a torn or punched
# edge's 12 mm reserve, so holes and tears never touch them
_LABEL_CLEAR = 1.5

# Texture amplitudes (relative linear light), calibrated so a blank sheet
# measures about 1.1 sRGB levels of std near white (spec PA1: 0.8-1.5).
_FORMATION_AMP = 0.0085
_GRAIN_AMP = 0.0045
# Recycled pulp is visibly mottled: formation gain and 12 mm octave weight
# per stock (grain unchanged); about 2-3 levels of std, short of cardboard.
_FORMATION = {"recycled": (2.0, 0.8), "newsprint": (2.5, 0.8)}
# Blue-grey notebook rules: 0.2 mm at opacity 0.85 measure ΔL* about 21
# clean and 12-19 (median 16) after the flatbed effect, inside spec PA2's
# 12-25 band after capture, and stay visible in a phone-size image.
_RULE_MM = 0.2

_SEP = "　"  # ideographic space

_KINDS: Dict[str, Dict[str, Any]] = {
    "blank": dict(
        zh="白纸", en="Blank paper",
        desc="Plain copy paper with nothing printed. Writing lines are "
             "virtual: 9 mm pitch, 5.5 mm characters.",
        color="copy", rule_color=None, rule_opacity=None,
        line_pitch_mm=9.0, cell_mm=None, margin_rule=False,
        layout="flow", align="center", ratio=0.61),
    "lined": dict(
        zh="横线本", en="Lined notebook",
        desc="Blue-grey rules running edge to edge, 8.5 mm apart (8 mm on "
             "A4/Letter/Legal), with No./Date fields in the header band. "
             "Characters sit on the rules.",
        color="copy", rule_color="blue-grey", rule_opacity=0.85,
        line_pitch_mm=8.5, cell_mm=None, margin_rule=False,
        layout="flow", align="bottom", ratio=0.66),
    "lined-margin": dict(
        zh="带边线横线本", en="Lined notebook with margin",
        desc="Lined notebook plus a red vertical margin rule on the left; "
             "writing starts just right of it.",
        color="copy", rule_color="blue-grey", rule_opacity=0.85,
        line_pitch_mm=8.5, cell_mm=None, margin_rule=True,
        layout="flow", align="bottom", ratio=0.66),
    "letter": dict(
        zh="信纸", en="Letter paper",
        desc="Red rules 10 mm apart (9 mm on small sheets) between side "
             "frame rules, closed by double rules under the blank header "
             "band and above the foot; 第　页 in the footer.",
        color="zuowen", rule_color="red", rule_opacity=0.75,
        line_pitch_mm=10.0, cell_mm=None, margin_rule=True,
        layout="flow", align="bottom", ratio=0.6),
    "grid": dict(
        zh="方格本", en="Square grid notebook",
        desc="Contiguous 8 mm squares in green, one character per cell, "
             "with No./Date fields.",
        color="copy", rule_color="green", rule_opacity=0.7,
        line_pitch_mm=None, cell_mm=8.0, margin_rule=False,
        layout="grid", align="center", ratio=0.78),
    "tianzige": dict(
        zh="田字格", en="Tianzige practice grid",
        desc="14 mm red squares (12 mm on small sheets) with dashed cross "
             "guides (田), with 班级/姓名 fields.",
        color="copy", rule_color="red", rule_opacity=0.8,
        line_pitch_mm=None, cell_mm=14.0, margin_rule=False,
        layout="grid", align="center", ratio=0.8),
    "mizige": dict(
        zh="米字格", en="Mizige practice grid",
        desc="14 mm red squares (12 mm on small sheets) with dashed cross "
             "and diagonal guides (米), with 班级/姓名 fields.",
        color="copy", rule_color="red", rule_opacity=0.8,
        line_pitch_mm=None, cell_mm=14.0, margin_rule=False,
        layout="grid", align="center", ratio=0.8),
    "manuscript-300": dict(
        zh="作文纸（300格）", en="Composition paper, 300 cells",
        desc="作文纸: 20 columns x 15 rows of green cells (about 8.8 mm on "
             "A4) inside a frame, the spare height going into wide row "
             "gaps (up to 0.9 cell) so the block fills the page; running "
             "counts every 5 rows, a 20×15=300 footer, 第　页 and "
             "班级/姓名/学号/日期 fields near the top edge. Cells shrink to "
             "fit small sheets.",
        color="zuowen", rule_color="green", rule_opacity=0.8,
        line_pitch_mm=None, cell_mm=8.0, margin_rule=False,
        layout="grid", align="center", ratio=0.75, rows=15),
    "manuscript-400": dict(
        zh="作文纸（400格）", en="Composition paper, 400 cells",
        desc="作文纸: 20 x 20 cells (about 8.8 mm on A4) with row gaps of "
             "about half a cell, running counts, a 20×20=400 footer, "
             "第　页 and header fields.",
        color="zuowen", rule_color="green", rule_opacity=0.8,
        line_pitch_mm=None, cell_mm=8.0, margin_rule=False,
        layout="grid", align="center", ratio=0.75, rows=20),
    "manuscript-500": dict(
        zh="作文纸（500格）", en="Composition paper, 500 cells",
        desc="作文纸: 20 x 25 cells (about 8.4 mm on A4) with narrow row "
             "gaps (0.22 cell or more), running counts, a 20×25=500 "
             "footer, 第　页 and header fields.",
        color="zuowen", rule_color="green", rule_opacity=0.8,
        line_pitch_mm=None, cell_mm=8.0, margin_rule=False,
        layout="grid", align="center", ratio=0.75, rows=25),
    "dotted": dict(
        zh="点阵本", en="Dot grid notebook",
        desc="Light grey dots every 5 mm; writing lines sit on every "
             "second dot row (10 mm pitch).",
        color="copy", rule_color="grey", rule_opacity=0.65,
        line_pitch_mm=None, cell_mm=5.0, margin_rule=False,
        layout="flow", align="bottom", ratio=0.55),
    "english": dict(
        zh="英语本（四线三格）", en="English four-line staves",
        desc="Four-line staves for Latin script: three 3 mm spaces, red "
             "baseline (third line), 14 mm stave pitch; Class/Name fields.",
        color="copy", rule_color="blue-grey", rule_opacity=0.85,
        line_pitch_mm=14.0, cell_mm=None, margin_rule=False,
        layout="flow", align="bottom", ratio=None),
    "cornell": dict(
        zh="康奈尔笔记", en="Cornell notes",
        desc="Ruled page with a header band (Topic/Date), a cue column "
             "on the left and a summary box at the foot; text flows in the "
             "notes column.",
        color="copy", rule_color="blue-grey", rule_opacity=0.85,
        line_pitch_mm=8.0, cell_mm=None, margin_rule=False,
        layout="flow", align="bottom", ratio=0.66),
}


def kinds() -> List[str]:
    """Names of the paper kinds :func:`make` accepts."""
    return list(_KINDS)


def describe_kinds() -> List[Dict[str, Any]]:
    """Every kind with its names, description and default options."""
    out = []
    for name, spec in _KINDS.items():
        defaults: Dict[str, Any] = {
            "size": "A4",
            "color": spec["color"],
            "rule_color": spec["rule_color"],
            "rule_opacity": spec["rule_opacity"],
            "layout": spec["layout"],
            "align": spec["align"],
        }
        if spec["line_pitch_mm"] is not None:
            defaults["line_pitch_mm"] = spec["line_pitch_mm"]
        if spec["cell_mm"] is not None:
            defaults["cell_mm"] = spec["cell_mm"]
        if name in ("lined", "lined-margin", "letter", "blank"):
            defaults["margin_rule"] = spec["margin_rule"]
        if spec["layout"] == "grid":
            defaults["fill"] = spec["ratio"]
        elif spec["ratio"] is not None:
            defaults["char_height_ratio"] = spec["ratio"]
        if "rows" in spec:
            # the row gap takes the spare height of the sheet (0.22-0.9 cell)
            defaults.update(rows=spec["rows"], cols=20, row_gap_mm="auto")
        defaults["gsm"] = _paper_gsm(name, spec["color"])
        if name == "english":
            defaults["accent_color"] = "margin-red"
        if name == "lined-margin":
            defaults["accent_color"] = "margin-red"
        out.append({"kind": name, "name_zh": spec["zh"],
                    "name_en": spec["en"], "description": spec["desc"],
                    "defaults": defaults})
    return out


_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "kind": {"default": "lined", "description": "paper kind, see kinds()"},
    "size": {"default": "A4", "description": "A4, A5, B5, 16K, Letter, "
             "Legal (portrait sizes), or (width_mm, height_mm) taken as "
             "given"},
    "dpi": {"default": 300, "description": "pixels per inch (50-1200)"},
    "orientation": {"default": "portrait",
                    "description": "portrait or landscape (custom sizes: "
                    "landscape puts the long side horizontal)"},
    "seed": {"default": None, "description": "any hashable; None draws a "
             "random seed (stored in Paper.seed so the sheet can be "
             "remade)"},
    "color": {"default": None, "description": "paper colour: a name in "
              "PAPER_COLORS, an (r, g, b) tuple or a colour string; None: "
              "per kind"},
    "texture": {"default": 1.0, "description": "texture strength "
                "multiplier; 0 gives a perfectly flat sheet"},
    "rule_color": {"default": None, "description": "printing colour: a "
                   "name in RULE_COLORS, (r, g, b) or a colour string; "
                   "None: per kind"},
    "rule_opacity": {"default": None, "description": "0-1 strength of the "
                     "printing; None: calibrated per kind (0.65-0.85)"},
    "line_pitch_mm": {"default": None, "description": "rule pitch of ruled "
                      "kinds (english: stave pitch); None: per kind"},
    "cell_mm": {"default": None, "description": "cell size of grid kinds "
                "(dotted: dot spacing); None: per kind"},
    "margin_rule": {"default": None, "description": "lined/blank: add a red "
                    "margin rule; letter: side frame rules; None: per kind"},
    "template_details": {"default": True, "description": "print generic "
                         "fields (No./Date, 班级/姓名/学号/日期), running "
                         "counts and footers"},
    "edge": {"default": "cut", "description": "cut, torn (torn out of a "
             "notebook), perforated (micro-perforated tear-off pad) or "
             "punched (loose-leaf binder holes)"},
    "edge_side": {"default": "auto", "description": "side of a torn, "
                  "perforated or punched edge: left, right, top or bottom; "
                  "auto puts perforations on top (tear-off pads are "
                  "top-bound) and tears and holes on the left"},
    "fold": {"default": None, "description": "None, half or tri: creases "
             "of a folded and reopened sheet (hand-folded: slightly off "
             "centre and skewed)"},
    "mode": {"default": "RGB", "description": "RGB, L, or RGBA. RGB and L "
             "show a flatbed lid (geometry backdrop, the scan effect's lid "
             "tone) with the edge's cast shadow in torn notches and holes; "
             "RGBA leaves them transparent (alpha is the paper mask) for a "
             "backdrop of your own"},
    "label_font": {"default": None, "description": "typeface of printed "
                   "labels (班级/姓名, No./Date, counts, 第　页): None uses "
                   "the bundled glyphs (Noto Serif SC, identical on every "
                   "OS); a font file path uses that font (labels it lacks "
                   "fall back to English or are left out); 'system' "
                   "searches common Song/Hei system fonts; False prints no "
                   "words at all"},
}


def parameters() -> Dict[str, Dict[str, Any]]:
    """Machine-readable reference of :func:`make`'s parameters."""
    return {k: dict(v) for k, v in _PARAMETERS.items()}


def describe() -> Dict[str, Any]:
    """The whole module as a plain dict: kinds, sizes, colours, options."""
    return {
        "kinds": describe_kinds(),
        "sizes_mm": {k: list(v) for k, v in SIZES.items()},
        "paper_colors": {k: list(v) for k, v in PAPER_COLORS.items()},
        "rule_colors": {k: list(v) for k, v in RULE_COLORS.items()},
        "parameters": parameters(),
        "usage": "sheet = handright.paper.make(kind, seed=...); "
                 "template = sheet.template(font, **overrides) (sizes the "
                 "font to its measured ink; layout['font_size'] is only a "
                 "fallback for a typical font)",
    }


@dataclass(eq=False)
class Paper:
    """A generated sheet.

    ``image`` is the blank page (printing included); ``layout`` holds
    :class:`handright.Template` keyword arguments (margins, line spacing,
    grid cell, alignment) registering the text to the printing, and a
    fallback ``font_size`` for a typical font (use :meth:`layout_for` or
    :meth:`template` to fit the actual font); ``geometry`` holds the printed
    positions in page pixels; ``tooth`` is the paper tooth map (``'L'``,
    255 = peaks), ``mask`` the paper coverage (``'L'``) when the edge is
    not a clean cut, ``relief`` a 1/8-resolution height map in mm when the
    sheet is folded (``geometry["folds"]`` lists the creases).
    """
    image: PIL.Image.Image
    kind: str
    size_px: Tuple[int, int]
    dpi: float
    size_mm: Tuple[float, float]
    layout: Dict[str, Any]
    geometry: Dict[str, Any] = field(repr=False)
    seed: Any = None
    options: Dict[str, Any] = field(default_factory=dict, repr=False)
    tooth: Optional[PIL.Image.Image] = field(default=None, repr=False)
    mask: Optional[PIL.Image.Image] = field(default=None, repr=False)
    relief: Optional[np.ndarray] = field(default=None, repr=False)

    def describe(self) -> Dict[str, Any]:
        """Plain-dict summary (cells are counted, not listed)."""
        geometry = dict(self.geometry)
        cells = geometry.pop("cells", [])
        geometry["cell_count"] = len(cells)
        spec = _KINDS[self.kind]
        return {
            "kind": self.kind,
            "name_zh": spec["zh"],
            "name_en": spec["en"],
            "size_mm": [round(v, 2) for v in self.size_mm],
            "size_px": list(self.size_px),
            "dpi": self.dpi,
            "seed": self.seed if _plain(self.seed) else repr(self.seed),
            "options": dict(self.options),
            "layout": _jsonable(self.layout),
            "geometry": geometry,
            "usage": "paper.template(font, **overrides) (font size fitted "
                     "to the font) or Template.from_paper(paper, font); "
                     "start paragraphs with two ideographic spaces",
        }

    def layout_for(self, font) -> Dict[str, Any]:
        """:attr:`layout` fitted to ``font``: the font size is chosen from
        the font's measured CJK ink height (or, on ``english`` staves, its
        x-height) so characters get the suggested ``char_height`` / fill.
        ``font`` is a FreeType font, a font path or a sequence of them (the
        first is measured); anything else returns :attr:`layout` as is."""
        out = dict(self.layout)
        metrics = _font_metrics(font)
        if metrics is None:
            return out
        ink, bottom, x_height, cap = metrics
        g = self.geometry
        size = None
        if self.kind == "english":
            a = g.get("space") or 0.0
            if x_height:
                size = a / x_height
                if cap:
                    size = min(size, 1.9 * a / cap)
                # the layout rests a font's CJK ink bottom on the rule;
                # move the rule so the Latin baseline lands on the red line
                shift = (bottom or 0.0) * size
                out["top_margin"] = out["top_margin"] + shift
                out["bottom_margin"] = max(out["bottom_margin"] - shift, 0.0)
        elif ink and g.get("char_height"):
            size = g["char_height"] / ink
        if size is None:
            return out
        limit = out.get("line_spacing") or size
        if out.get("grid_cell"):
            limit = min(out["grid_cell"])
        # round, but never above the cell or line pitch (a size 0.3 px over
        # it fails the template check)
        out["font_size"] = max(min(int(round(size)), int(math.floor(limit))),
                               4)
        return out

    def template(self, font, **overrides):
        """A :class:`handright.Template` on this sheet with the layout
        fitted to ``font`` (see :meth:`layout_for`); ``overrides`` win."""
        from handright._template import Template
        values = self.layout_for(font)
        values.update(overrides)
        values["background"] = self.image
        values["font"] = font
        return Template(**values)


_METRIC_CHARS = "国中永我的是在了不和有大这人上为们地个用工时要"


def _font_metrics(font) -> Optional[Tuple[Optional[float], ...]]:
    """(CJK ink height, CJK ink bottom below the baseline, x-height, cap
    height) as fractions of the font size, or None if not measurable."""
    if isinstance(font, (list, tuple)):
        font = font[0] if font else None
    if isinstance(font, PIL.ImageFont.FreeTypeFont):
        path = font.path if isinstance(font.path, str) else None
        if path is None:
            return _measure_font(font.font_variant(size=200))
        return _cached_metrics(path, int(font.index))
    if isinstance(font, (str, os.PathLike)):
        path = os.fspath(font)
        if os.path.isfile(path):
            return _cached_metrics(path, 0)
    return None


@functools.lru_cache(maxsize=32)
def _cached_metrics(path: str, index: int):
    try:
        font = PIL.ImageFont.truetype(path, 200, index=index)
    except OSError:
        return None
    return _measure_font(font)


def _measure_font(font) -> Tuple[Optional[float], ...]:
    size = 200.0

    def box(text):
        try:
            return font.getbbox(text, anchor="ls")
        except (KeyError, ValueError, OSError):
            return None

    notdef = box("\U0010fffd")
    heights, bottoms = [], []
    for ch in _METRIC_CHARS:
        b = box(ch)
        if b is None or b == notdef or b[3] - b[1] <= 0:
            continue
        heights.append((b[3] - b[1]) / size)
        bottoms.append(b[3] / size)
    ink = float(np.median(heights)) if heights else None
    bottom = float(np.median(bottoms)) if bottoms else None
    out = [ink, bottom]
    for ch in "xH":
        b = box(ch)
        ok = b is not None and b != notdef and b[3] - b[1] > 0
        out.append((b[3] - b[1]) / size if ok else None)
    return tuple(out)


def _plain(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _jsonable(value):
    """Plain JSON types, floats rounded to 1/1000 px."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        return round(value, 3)
    return value


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def make(kind: str = "lined",
         size: Union[str, Tuple[float, float]] = "A4",
         dpi: float = 300,
         orientation: str = "portrait",
         *,
         seed: Optional[Hashable] = None,
         color=None,
         texture: float = 1.0,
         rule_color=None,
         rule_opacity: Optional[float] = None,
         line_pitch_mm: Optional[float] = None,
         cell_mm: Optional[float] = None,
         margin_rule: Optional[bool] = None,
         template_details: bool = True,
         edge: str = "cut",
         edge_side: str = "auto",
         fold: Optional[str] = None,
         mode: str = "RGB",
         label_font=None) -> Paper:
    """Generate a sheet of paper.

    ``kind`` is one of :func:`kinds`; ``size`` a name in :data:`SIZES` or
    ``(width_mm, height_mm)``. See :func:`parameters` for every option.
    Returns a :class:`Paper`; build a template with
    ``Template.from_paper(paper, font)``.
    """
    if kind not in _KINDS:
        raise ValueError("unknown paper kind {!r}, choose from {}".format(
            kind, ", ".join(_KINDS)))
    spec = _KINDS[kind]
    dpi = float(dpi)
    if not 50 <= dpi <= 1200:
        raise ValueError("dpi must be within 50..1200")
    if texture < 0:
        raise ValueError("texture must not be negative")
    if rule_opacity is not None and not 0 <= rule_opacity <= 1:
        raise ValueError("rule_opacity must be within 0..1")
    if edge not in _EDGES:
        raise ValueError("edge must be one of {}".format(_EDGES))
    if edge_side not in _EDGE_SIDES:
        raise ValueError("edge_side must be one of {}".format(_EDGE_SIDES))
    if edge_side == "auto":
        edge_side = "top" if edge == "perforated" else "left"
    if fold not in _FOLDS:
        raise ValueError("fold must be None, 'half' or 'tri'")
    if mode not in _MODES:
        raise ValueError("mode must be one of {}".format(_MODES))
    for name, value in (("line_pitch_mm", line_pitch_mm),
                        ("cell_mm", cell_mm)):
        if value is not None and not 2.0 <= value <= 40.0:
            raise ValueError("{} must be within 2..40".format(name))
    size_label, w_mm, h_mm = _page_size(size, orientation)
    px = dpi / 25.4
    width = int(round(w_mm * px))
    height = int(round(h_mm * px))
    if seed is None:
        seed = secrets.randbits(32)
    entropy = _rng.seed_entropy(seed)

    base_name, base = _paper_color(color if color is not None
                                   else spec["color"])
    main_name, main_rgb = _rule_color(rule_color if rule_color is not None
                                      else spec["rule_color"])
    opacity = (rule_opacity if rule_opacity is not None
               else spec["rule_opacity"])
    if opacity is None:
        opacity = 0.72
    pitch = line_pitch_mm if line_pitch_mm is not None else _default_pitch(
        kind, w_mm)
    cell = cell_mm if cell_mm is not None else _default_cell(kind, w_mm)
    margin = spec["margin_rule"] if margin_rule is None else bool(margin_rule)

    fonts = _LabelFonts(label_font)
    # keep writing clear of deep tears and binder holes (12 mm on that side)
    reserve = {edge_side: 12.0} if edge in ("punched", "torn") else {}
    ctx = _Ctx(width, height, dpi, _rng.generator(entropy, PAPER_STREAM,
                                                  _K_PRINT), fonts,
               details=template_details, reserve=reserve)
    ctx.add_plate("main", main_rgb, opacity)
    builder = _BUILDERS[kind]
    geometry, layout = builder(ctx, kind=kind, pitch=pitch, cell=cell,
                               margin=margin, spec=spec,
                               user_cell=cell_mm is not None)

    # -- substrate (PA1) ----------------------------------------------------
    gain, coarse = _FORMATION.get(base_name or "", (1.0, 0.5))
    m, tooth = _substrate(entropy, width, height, px, texture, gain, coarse)
    depth = _Depth(width, height)
    _rasterize(ctx, depth, tooth, entropy)
    if texture > 0:
        _inclusions(depth, entropy, width, height, px, base_name, texture)

    # -- wear (PA3) -----------------------------------------------------------
    wear = _wear(m, entropy, width, height, px, edge, edge_side, fold)
    geometry.update(wear.geometry)

    rgb = _composite(m, depth, base)
    if wear.mask is not None and mode != "RGBA":
        _backdrop(rgb, wear, base)
        # sRGB of the lid baked into holes and notches
        lid = _enc_array(_lid_rgb(base, wear))
        geometry["backdrop"] = [int(round(float(c))) for c in lid]
    image = PIL.Image.fromarray(rgb, "RGB")
    mask_image = None
    if wear.mask is not None:
        full = np.full((height, width), 255, dtype=np.uint8)
        x0, y0, x1, y1 = wear.box
        full[y0:y1, x0:x1] = np.clip(wear.mask * 255.0 + 0.5, 0,
                                     255).astype(np.uint8)
        mask_image = PIL.Image.fromarray(full, "L")
    if mode == "RGBA":
        image = image.convert("RGBA")
        if mask_image is not None:
            image.putalpha(mask_image)
    elif mode == "L":
        image = image.convert("L")
    image.info["dpi"] = (dpi, dpi)

    layout = _template_kwargs(layout, dpi)
    options = {
        "size": size_label,
        "orientation": orientation,
        "color": base_name if base_name else list(base),
        "texture": texture,
        "rule_color": main_name if main_name else list(main_rgb),
        "rule_opacity": opacity,
        "line_pitch_mm": (round(pitch, 3) if pitch is not None
                          and spec["line_pitch_mm"] is not None else None),
        "cell_mm": cell if spec["cell_mm"] is not None else None,
        "margin_rule": margin,
        "template_details": bool(template_details),
        "edge": edge,
        "edge_side": edge_side if edge != "cut" else None,
        "fold": fold,
        "mode": mode,
        "label_font": fonts.describe(),
        "gsm": _paper_gsm(kind, base_name),
    }
    return Paper(image=image, kind=kind, size_px=(width, height), dpi=dpi,
                 size_mm=(w_mm, h_mm), layout=layout, geometry=geometry,
                 seed=seed, options=options,
                 tooth=PIL.Image.fromarray(tooth, "L"), mask=mask_image,
                 relief=wear.relief)


def _template_kwargs(layout: Dict[str, Any], dpi: float) -> Dict[str, Any]:
    """Keep the keys :class:`Template` accepts (``align``/``dpi`` arrived in
    v9; older templates silently lose them)."""
    from handright._template import _FIELD_MAP
    out = dict(layout)
    out["dpi"] = int(round(dpi)) if float(dpi).is_integer() else dpi
    return {k: v for k, v in out.items() if k in _FIELD_MAP}


def _page_size(size, orientation: str) -> Tuple[str, float, float]:
    if orientation not in ("portrait", "landscape"):
        raise ValueError("orientation must be 'portrait' or 'landscape'")
    if isinstance(size, str):
        lookup = {k.lower(): k for k in SIZES}
        key = lookup.get(size.strip().lower())
        if key is None:
            raise ValueError("unknown paper size {!r}, choose from {} or "
                             "give (width_mm, height_mm)".format(
                                 size, ", ".join(SIZES)))
        w_mm, h_mm = SIZES[key]
        label = key
    else:
        try:
            w_mm, h_mm = (float(v) for v in size)
        except (TypeError, ValueError):
            raise TypeError("size must be a name or (width_mm, height_mm)")
        if not (60 <= w_mm <= 1000 and 60 <= h_mm <= 1000):
            raise ValueError("custom sizes must be within 60..1000 mm")
        label = "{:g}x{:g}mm".format(w_mm, h_mm)
        if orientation == "landscape" and w_mm < h_mm:
            w_mm, h_mm = h_mm, w_mm
        return label, w_mm, h_mm  # custom sizes are taken as given
    if orientation == "landscape":
        w_mm, h_mm = h_mm, w_mm
    return label, w_mm, h_mm


def _default_pitch(kind: str, w_mm: float) -> Optional[float]:
    pitch = _KINDS[kind]["line_pitch_mm"]
    if pitch is None:
        return None
    if kind in ("lined", "lined-margin") and w_mm >= 205:
        return 8.0  # A4 / Letter / Legal pads (spec LY11)
    if kind == "letter" and w_mm < 170:
        return 9.0
    return pitch


def _default_cell(kind: str, w_mm: float) -> Optional[float]:
    cell = _KINDS[kind]["cell_mm"]
    if kind in ("tianzige", "mizige") and w_mm < 170:
        return 12.0  # A5 practice books
    return cell


def _paper_gsm(kind: str, color: Optional[str] = None) -> int:
    """Typical grammage of the stock (drives show-through, spec PP2)."""
    if color in ("recycled", "newsprint"):
        return 55
    if kind == "blank":
        return 80
    if kind == "letter" or kind.startswith("manuscript"):
        return 60
    return 70


def _color(value, table: Dict[str, Tuple[int, int, int]], what: str
           ) -> Tuple[Optional[str], Tuple[int, int, int]]:
    if isinstance(value, str):
        if value in table:
            return value, table[value]
        try:
            rgb = PIL.ImageColor.getrgb(value)
        except ValueError:
            raise ValueError("unknown {} {!r}: use one of {}, (r, g, b) or "
                             "a colour string".format(what, value,
                                                      ", ".join(table)))
        return None, tuple(int(c) for c in rgb[:3])
    try:
        rgb = tuple(int(c) for c in value)
    except TypeError:
        raise TypeError("{} must be a name or (r, g, b)".format(what))
    if len(rgb) < 3 or not all(0 <= c <= 255 for c in rgb[:3]):
        raise ValueError("{} must be (r, g, b) in 0..255".format(what))
    return None, rgb[:3]


def _paper_color(value):
    return _color(value, PAPER_COLORS, "paper colour")


def _rule_color(value):
    if value is None:
        value = "blue-grey"
    return _color(value, RULE_COLORS, "rule colour")


# ---------------------------------------------------------------------------
# colour science
# ---------------------------------------------------------------------------
def _lin(v: float) -> float:
    c = v / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _enc_array(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    out = np.where(lin <= 0.0031308, lin * 12.92,
                   1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return out * 255.0


@functools.lru_cache(maxsize=1)
def _enc_lut() -> np.ndarray:
    """Linear 0..1 in 65536 steps -> sRGB uint8."""
    x = np.arange(65536, dtype=np.float64) / 65535.0
    return np.clip(_enc_array(x) + 0.5, 0, 255).astype(np.uint8)


def _absorbance(rgb: Sequence[int]) -> np.ndarray:
    """Optical density per channel of a colour printed at full strength."""
    return np.array([-math.log(min(max(_lin(c) / _lin(w), 1e-3), 1.0))
                     for c, w in zip(rgb, _W_REF)], dtype=np.float32)


# ---------------------------------------------------------------------------
# printed labels
# ---------------------------------------------------------------------------
_LABEL_FONT_CANDIDATES = (
    # macOS: Song first (school paper), then Hei
    ("/System/Library/Fonts/Supplemental/Songti.ttc", 6),
    ("/System/Library/Fonts/STHeiti Light.ttc", 1),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    # Linux
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc", 0),
    ("/usr/share/fonts/truetype/arphic/uming.ttc", 0),
    # Windows
    (os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts",
                  "simsun.ttc"), 0),
    (os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts",
                  "msyh.ttc"), 0),
    (os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts",
                  "simhei.ttf"), 0),
)


@functools.lru_cache(maxsize=1)
def _system_label_font() -> Optional[Tuple[str, int]]:
    for path, index in _LABEL_FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            font = PIL.ImageFont.truetype(path, 24, index=index)
            if font.getbbox("姓名")[2] > 0:
                return path, index
        except (OSError, ValueError):
            continue
    return None


@functools.lru_cache(maxsize=64)
def _open_label_font(path: str, index: int, size: int):
    return PIL.ImageFont.truetype(path, size, index=index)


@functools.lru_cache(maxsize=4096)
def _font_has(path: str, index: int, ch: str) -> bool:
    """Whether the font draws ``ch`` with a real glyph, not .notdef."""
    if ch.isspace():
        return True
    font = _open_label_font(path, index, 64)
    try:
        box = font.getbbox(ch)
        if box[2] <= box[0] or box[3] <= box[1]:
            return False
        return (box, font.getlength(ch)) != (font.getbbox("\U0010fffd"),
                                             font.getlength("\U0010fffd"))
    except (KeyError, ValueError, OSError, UnicodeError):
        return False


# advances (1/1000 em) of the spaces the bundled glyphs lack
_LABEL_SPACES = {" ": 233, "\u3000": 1000}


@functools.lru_cache(maxsize=1)
def _bundled_glyphs() -> Dict[str, Tuple[int, List[np.ndarray]]]:
    """char -> (advance, closed polygons), in 1/1000 em with y up."""
    raw = zlib.decompress(base64.b64decode("".join(_GLYPH_DATA.split())))
    out: Dict[str, Tuple[int, List[np.ndarray]]] = {}
    pos = 0
    while pos < len(raw):
        cp, adv, contours = np.frombuffer(raw, "<u2", 3, pos).tolist()
        pos += 6
        polys = []
        last = np.zeros(2, np.int64)
        for _ in range(contours):
            n = int(np.frombuffer(raw, "<u2", 1, pos)[0])
            v = np.frombuffer(raw, "<i2", 2 * n, pos + 2).astype(np.int64)
            pos += 2 + 4 * n
            v = v.reshape(n, 2)
            on = (v[:, 0] & 1).astype(bool)
            d = np.stack([v[:, 0] >> 1, v[:, 1]], axis=1)
            pts = np.cumsum(d, axis=0) + last
            last = pts[-1]
            polys.append(_flatten_quadratic(pts.astype(np.float64), on))
        out[chr(cp)] = (adv, polys)
    return out


def _flatten_quadratic(pts: np.ndarray, on: np.ndarray, steps: int = 6
                       ) -> np.ndarray:
    """Polygon of a closed TrueType contour (quadratic B-spline)."""
    if not on.any():  # all off-curve: start at an implied on-curve point
        pts = np.vstack([(pts[-1] + pts[0]) / 2.0, pts])
        on = np.concatenate([[True], on])
    k = int(np.argmax(on))
    pts = np.roll(pts, -k, axis=0)
    on = np.roll(on, -k)
    t = (np.arange(1, steps + 1) / steps)[:, None]
    out = [pts[:1]]
    start, ctrl = pts[0], None
    for p, is_on in zip(list(pts[1:]) + [pts[0]], list(on[1:]) + [True]):
        if is_on or ctrl is not None:
            end = p if is_on else (ctrl + p) / 2.0
            if ctrl is None:
                out.append(end[None, :])
            else:
                out.append((1 - t) ** 2 * start + 2 * (1 - t) * t * ctrl
                           + t ** 2 * end)
            start = end
            ctrl = None if is_on else p
        else:
            ctrl = p
    return np.concatenate(out)[:-1]


class _LabelFonts(object):
    """The printed-label typeface: the bundled glyphs (default), a font
    file, or none (``label_font=False``: no printed words)."""

    def __init__(self, choice) -> None:
        self.source: Optional[Tuple[str, int]] = None
        self.bundled = choice is None
        if isinstance(choice, str) and choice.strip().lower() == "system":
            self.source = _system_label_font()
            self.bundled = self.source is None
        elif choice is not None and choice is not False:
            path = os.fspath(choice)
            if not os.path.isfile(path):
                raise FileNotFoundError("label font not found: {}".format(
                    path))
            self.source = (path, 0)

    def has(self, text: str) -> bool:
        """Whether every character of ``text`` has a real glyph."""
        if self.bundled:
            glyphs = _bundled_glyphs()
            return all(ch in glyphs or ch in _LABEL_SPACES for ch in text)
        if self.source is None:
            return False
        return all(_font_has(self.source[0], self.source[1], ch)
                   for ch in text)

    def _font(self, size_px: float):
        return _open_label_font(self.source[0], self.source[1],
                                max(int(round(size_px)), 6))

    def length(self, text: str, size_px: float) -> float:
        """Advance width of ``text`` in px."""
        if self.bundled:
            glyphs = _bundled_glyphs()
            units = sum(_LABEL_SPACES[ch] if ch in _LABEL_SPACES
                        else glyphs[ch][0] for ch in text)
            return units * size_px / 1000.0
        if self.source is None:
            return 0.0
        return float(self._font(size_px).getlength(text))

    def coverage(self, text: str, x: float, y: float, size_px: float,
                 anchor: str):
        """Box-filtered ink coverage of ``text`` with its ``anchor`` (``ls``,
        ``ms`` or ``rs``) at page (x, y): (float32 array, left, top)."""
        if self.bundled:
            return _bundled_coverage(text, x, y, size_px, anchor)
        if self.source is None:
            return None
        font = self._font(size_px)
        left, top, right, bottom = font.getbbox(text, anchor=anchor)
        pad = 3
        w = int(right - left) + 2 * pad
        h = int(bottom - top) + 2 * pad
        if w <= 2 * pad or h <= 2 * pad:
            return None
        patch = PIL.Image.new("L", (w, h), 0)
        PIL.ImageDraw.Draw(patch).text((pad - left, pad - top), text,
                                       fill=255, font=font, anchor=anchor)
        arr = np.asarray(patch, dtype=np.float32) / 255.0
        return (arr, int(round(x)) + int(left) - pad,
                int(round(y)) + int(top) - pad)

    def describe(self) -> Optional[str]:
        if self.bundled:
            return "bundled"
        if self.source is None:
            return None
        return os.path.basename(self.source[0])


def _bundled_coverage(text: str, x: float, y: float, size_px: float,
                      anchor: str, ss: int = 4):
    """Rasterize ``text`` from the bundled outlines (even-odd fill at
    ``ss``x, box-filtered down): exact sub-pixel placement, the same bytes
    on every OS."""
    glyphs = _bundled_glyphs()
    scale = size_px / 1000.0
    pen = 0.0
    polys = []
    for ch in text:
        if ch in _LABEL_SPACES:
            pen += _LABEL_SPACES[ch]
            continue
        adv, outline = glyphs[ch]
        polys.extend(p + (pen, 0.0) for p in outline)
        pen += adv
    if not polys:
        return None
    shift = {"l": 0.0, "m": -0.5, "r": -1.0}[anchor[0]] * pen * scale
    pts = [np.column_stack([x + shift + p[:, 0] * scale, y - p[:, 1] * scale])
           for p in polys]
    allp = np.concatenate(pts)
    left = int(math.floor(allp[:, 0].min())) - 1
    top = int(math.floor(allp[:, 1].min())) - 1
    w = int(math.ceil(allp[:, 0].max())) + 2 - left
    h = int(math.ceil(allp[:, 1].max())) + 2 - top
    acc = np.zeros((h * ss, w * ss), dtype=bool)
    for p in pts:
        q = (p - (left, top)) * ss
        bx0, by0 = np.floor(q.min(axis=0)).astype(int) - 1
        bx1, by1 = np.ceil(q.max(axis=0)).astype(int) + 2
        bx0, by0 = max(bx0, 0), max(by0, 0)
        bx1, by1 = min(bx1, w * ss), min(by1, h * ss)
        im = PIL.Image.new("1", (bx1 - bx0, by1 - by0), 0)
        PIL.ImageDraw.Draw(im).polygon(
            [tuple(v) for v in (q - (bx0, by0)).tolist()], fill=1)
        acc[by0:by1, bx0:bx1] ^= np.asarray(im, dtype=bool)
    cov = acc.reshape(h, ss, w, ss).mean(axis=(1, 3), dtype=np.float32)
    return cov, left, top


# ---------------------------------------------------------------------------
# print plan
# ---------------------------------------------------------------------------
class _Plate(object):
    __slots__ = ("name", "rgb", "opacity", "xf", "prims")

    def __init__(self, name, rgb, opacity, xf) -> None:
        self.name = name
        self.rgb = rgb
        self.opacity = opacity
        self.xf = xf  # (theta rad, dx px, dy px)
        self.prims: List[tuple] = []


class _Ctx(object):
    """Collects primitives in nominal page px; plates add registration."""

    def __init__(self, width: int, height: int, dpi: float, rng, fonts,
                 details: bool, reserve: Dict[str, float]) -> None:
        self.w = width
        self.h = height
        self.dpi = dpi
        self.px = dpi / 25.4
        self.w_mm = width / self.px
        self.h_mm = height / self.px
        self.rng = rng
        self.fonts = fonts
        self.details = details
        self.reserve = dict(reserve)  # side -> mm kept clear of writing
        self.plates: Dict[str, _Plate] = {}
        self.sigma = 0.0296 * self.px  # print softness, 0.35 px at 300 dpi

    def mm(self, v: float) -> float:
        return v * self.px

    def res(self, *sides: str) -> float:
        """mm kept clear on the widest of ``sides`` (torn edge, holes)."""
        return max((self.reserve.get(s, 0.0) for s in sides), default=0.0)

    def side(self, *sides: str) -> float:
        """mm a printed label keeps from ``sides`` (0 on a clean cut)."""
        r = self.res(*sides)
        return r + _LABEL_CLEAR if r else 0.0

    def label_top(self, size_mm: float) -> float:
        """Smallest baseline y (mm) of a label of em ``size_mm`` that stays
        clear of a torn or punched top edge."""
        r = self.side("top")
        return r + size_mm if r else 0.0

    def label_bottom(self, size_mm: float) -> float:
        """Largest baseline y (mm) of a label of em ``size_mm`` that stays
        clear of a torn or punched bottom edge."""
        return self.h_mm - self.side("bottom") - 0.25 * size_mm

    # -- plates -----------------------------------------------------------
    def add_plate(self, name: str, rgb, opacity: float) -> None:
        rng = self.rng
        if not self.plates:
            theta = float(np.clip(rng.normal(0.0, 0.08), -0.2, 0.2))
            dx, dy = np.clip(rng.normal(0.0, 0.4, 2), -1.0, 1.0)
        else:
            t0, dx0, dy0 = self.plates["main"].xf
            theta = math.degrees(t0) + float(rng.normal(0.0, 0.02))
            ex, ey = np.clip(rng.normal(0.0, 0.08, 2), -0.2, 0.2)
            dx = dx0 / self.px + ex
            dy = dy0 / self.px + ey
        self.plates[name] = _Plate(name, tuple(rgb), float(opacity),
                                   (math.radians(theta), self.mm(float(dx)),
                                    self.mm(float(dy))))

    def map(self, plate: str, x: float, y: float) -> Tuple[float, float]:
        theta, dx, dy = self.plates[plate].xf
        cx, cy = self.w / 2.0, self.h / 2.0
        c, s = math.cos(theta), math.sin(theta)
        return (cx + (x - cx) * c + (y - cy) * s + dx,
                cy - (x - cx) * s + (y - cy) * c + dy)

    def hy(self, plate: str, y: float) -> float:
        """Printed y, at the page centre, of the nominal horizontal y."""
        theta = self.plates[plate].xf[0]
        x1, y1 = self.map(plate, self.w / 2.0, y)
        return y1 + (x1 - self.w / 2.0) * math.tan(theta)

    def vx(self, plate: str, x: float) -> float:
        """Printed x, at the page middle, of the nominal vertical x."""
        theta = self.plates[plate].xf[0]
        x1, y1 = self.map(plate, x, self.h / 2.0)
        return x1 + (self.h / 2.0 - y1) * math.tan(theta)

    def shift(self, plate: str, x: float, y: float) -> Tuple[float, float]:
        """Printed displacement of the nominal point (x, y)."""
        mx, my = self.map(plate, x, y)
        return mx - x, my - y

    # -- primitives (nominal coordinates) ---------------------------------
    def seg(self, plate: str, x0, y0, x1, y1, width_mm: float,
            strength: float = 1.0, dash=None) -> None:
        self.plates[plate].prims.append(
            ("seg", x0, y0, x1, y1, self.mm(width_mm), strength, dash))

    def hline(self, plate: str, y, x0, x1, width_mm: float, **kw) -> None:
        self.seg(plate, x0, y, x1, y, width_mm, **kw)

    def vline(self, plate: str, x, y0, y1, width_mm: float, **kw) -> None:
        self.seg(plate, x, y0, x, y1, width_mm, **kw)

    def rect(self, plate: str, x0, y0, x1, y1, width_mm: float) -> None:
        self.hline(plate, y0, x0, x1, width_mm)
        self.hline(plate, y1, x0, x1, width_mm)
        self.vline(plate, x0, y0, y1, width_mm)
        self.vline(plate, x1, y0, y1, width_mm)

    def dots(self, plate: str, xs, ys, diameter_mm: float) -> None:
        self.plates[plate].prims.append(
            ("dots", np.asarray(xs, np.float64), np.asarray(ys, np.float64),
             self.mm(diameter_mm)))

    def can_print(self, text: str) -> bool:
        """Whether the label font draws every character of ``text`` (a
        missing glyph would print a .notdef box)."""
        return self.details and self.fonts.has(text)

    def text_width(self, text: str, size_mm: float) -> float:
        return self.fonts.length(text, self.mm(size_mm))

    def text(self, plate: str, text: str, x, y, size_mm: float,
             anchor: str = "ls") -> None:
        if not self.can_print(text):
            return
        self.plates[plate].prims.append(
            ("text", text, x, y, self.mm(size_mm), anchor))

    def fields(self, plate: str, items: Sequence[Tuple[str, float]], x0,
               y, size_mm: float, gap_mm: float = 6.0,
               align: str = "left", x1=None) -> Optional[List[float]]:
        """Labels with underlines (班级____ 姓名____). ``items`` are
        (label, underline mm). Returns the box [x0, top, x1, bottom]."""
        labels = [lab for lab, _ in items]
        if not all(self.can_print(lab) for lab in labels):
            return None
        pad = self.mm(1.0)
        widths = [self.text_width(lab, size_mm) for lab in labels]
        lines = [self.mm(n) for _, n in items]
        gap = self.mm(gap_mm)
        total = sum(widths) + sum(lines) + pad * len(items) + gap * (
            len(items) - 1)
        if align == "right":
            x = x0 - total
        elif align == "spread" and x1 is not None:
            spare = (x1 - x0) - (sum(widths) + pad * len(items)
                                 + gap * (len(items) - 1))
            share = max(spare, 0.0) / max(sum(lines), 1e-6)
            lines = [n * share for n in lines]
            x = x0
            total = x1 - x0
        else:
            x = x0
        left = x
        for lab, tw, ln in zip(labels, widths, lines):
            self.text(plate, lab, x, y, size_mm)
            x += tw + pad
            self.hline(plate, y + self.mm(0.7), x, x + ln, 0.15)
            x += ln + gap
        return [left, y - self.mm(size_mm), left + total, y + self.mm(1.0)]


# ---------------------------------------------------------------------------
# kind builders: (ctx, ...) -> (geometry, layout)
# ---------------------------------------------------------------------------
def _need(ok: bool, kind: str) -> None:
    if not ok:
        raise ValueError("the page is too small for {!r} with this pitch or "
                         "cell size".format(kind))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _r(v: float) -> float:
    return round(float(v), 3)


def _box(b) -> Optional[List[float]]:
    return None if b is None else [_r(v) for v in b]


def _font_size(ink_px: float) -> int:
    return max(int(round(ink_px / _NOMINAL_INK_EM)), 4)


_EPS = 1e-3  # margins are shaved by this so float noise never drops a line


def _geometry(ctx: _Ctx, **values) -> Dict[str, Any]:
    main = ctx.plates["main"]
    g: Dict[str, Any] = {
        "unit": "px",
        "page": [ctx.w, ctx.h],
        "dpi": ctx.dpi,
        "tilt_deg": _r(math.degrees(main.xf[0])),
        "offset_px": [_r(main.xf[1]), _r(main.xf[2])],
        "printable": None,
        "header": None,
        "footer": None,
        "line_pitch": None,
        "rules_y": [],
        "rule_x": None,
        "baselines": [],
        "margin_x": [],
        "grid": None,
        "cells": [],
        "row_gap": 0.0,
        "char_height": None,
    }
    g.update(values)
    return g


def _flow_layout(ctx: _Ctx, left: float, right_x: float, first: float,
                 pitch: float, last: float, font_size: int, align: str
                 ) -> Dict[str, Any]:
    """Flow layout whose k-th line has its baseline at first + (k+1)*pitch
    and whose last line is at ``last``."""
    return {
        "left_margin": left,
        "top_margin": first,
        "right_margin": max(ctx.w - right_x - _EPS, 0.0),
        "bottom_margin": max(ctx.h - last - _EPS, 0.0),
        "line_spacing": pitch,
        "font_size": font_size,
        "layout": "flow",
        "align": align,
        "word_spacing": 0,
        "paragraph_indent": 0.0,
    }


def _field_mm(ctx: _Ctx) -> float:
    """Em size (mm) of the header fields (班级/姓名, No./Date)."""
    return _clamp(0.0115 * ctx.h_mm, 2.2, 3.4)


def _header_fields(ctx: _Ctx, kind: str, x_right: float, y: float):
    """Right-aligned generic fields of a kind's header band."""
    size = _field_mm(ctx)
    if kind in ("tianzige", "mizige"):
        items = [("班级", 24), ("姓名", 30)]
        if not ctx.can_print("班级"):
            items = [("Class", 24), ("Name", 30)]
    elif kind == "english":
        items = [("Class", 24), ("Name", 34)]
    elif kind == "cornell":
        if ctx.can_print("主题"):
            items = [("日期", 26)]
        else:
            items = [("Date", 26)]
    else:
        items = [("No.", 18), ("Date", 26)]
    scale = _clamp(ctx.w_mm / 210.0, 0.6, 1.2)
    items = [(lab, n * scale) for lab, n in items]
    return ctx.fields("main", items, x_right, y, size, gap_mm=6 * scale,
                      align="right")


def _build_blank(ctx: _Ctx, pitch: float, spec, margin: bool, **_):
    left = ctx.mm(max(_clamp(0.1 * ctx.w_mm, 10, 25), ctx.res("left") + 2))
    right = ctx.mm(max(_clamp(0.07 * ctx.w_mm, 8, 18), ctx.res("right") + 2))
    top = ctx.mm(max(_clamp(0.07 * ctx.h_mm, 12, 25), ctx.res("top") + 2))
    bottom = ctx.mm(max(_clamp(0.06 * ctx.h_mm, 10, 20),
                        ctx.res("bottom") + 2))
    margin_x = []
    if margin:
        ctx.add_plate("accent", RULE_COLORS["margin-red"], 0.75)
        xm = ctx.mm(max(_clamp(0.12 * ctx.w_mm, 15, 32),
                        ctx.res("left") + 3))
        ctx.vline("accent", xm, -ctx.mm(1), ctx.h + ctx.mm(1), 0.2)
        margin_x = [ctx.vx("accent", xm)]
        left = margin_x[0] + ctx.mm(2.5)
    p = ctx.mm(pitch)
    n = int((ctx.h - bottom - top) // p)
    _need(n >= 1, "blank")
    baselines = [top + (k + 1) * p for k in range(n)]
    ink = spec["ratio"] * p
    geometry = _geometry(
        ctx, printable=_box([left, top, ctx.w - right, baselines[-1]]),
        line_pitch=_r(p), baselines=[_r(y) for y in baselines],
        margin_x=[_r(x) for x in margin_x], char_height=_r(ink))
    layout = _flow_layout(ctx, left, ctx.w - right, top, p, baselines[-1],
                          _font_size(ink), spec["align"])
    return geometry, layout


def _build_lined(ctx: _Ctx, pitch: float, spec, margin: bool, kind: str,
                 **_):
    p_mm = pitch
    size = _field_mm(ctx)
    # the No./Date fields sit between a worn top edge and the first rule
    first_mm = max(_clamp(0.08 * ctx.h_mm + 0.5, 14, 26),
                   ctx.label_top(size) + 4.5)
    bottom_mm = max(_clamp(0.035 * ctx.h_mm, 7, 12), ctx.res("bottom") + 2)
    n = int((ctx.h_mm - bottom_mm - first_mm) // p_mm) + 1
    _need(n >= 2, kind)
    nominal = [ctx.mm(first_mm + k * p_mm) for k in range(n)]
    for y in nominal:
        ctx.hline("main", y, -ctx.mm(1), ctx.w + ctx.mm(1), _RULE_MM)
    rules = [ctx.hy("main", y) for y in nominal]
    right = ctx.mm(max(_clamp(0.048 * ctx.w_mm, 6, 12), ctx.res("right") + 2))
    left = ctx.mm(max(_clamp(0.057 * ctx.w_mm, 8, 14), ctx.res("left") + 2))
    margin_x = []
    if margin:
        ctx.add_plate("accent", RULE_COLORS["margin-red"], 0.75)
        xm = ctx.mm(max(_clamp(0.12 * ctx.w_mm, 15, 32), ctx.res("left") + 3))
        ctx.vline("accent", xm, -ctx.mm(1), ctx.h + ctx.mm(1), 0.2)
        margin_x = [ctx.vx("accent", xm)]
        left = margin_x[0] + ctx.mm(2.5)
    header = None
    if ctx.details:
        y = ctx.mm(max(first_mm * 0.62, ctx.label_top(size)))
        dx, dy = ctx.shift("main", ctx.w - right, y)
        header = _header_fields(ctx, kind, ctx.w - right + dx, y + dy)
    p = (rules[-1] - rules[0]) / (n - 1)
    ink = spec["ratio"] * p
    geometry = _geometry(
        ctx, printable=_box([left, rules[0], ctx.w - right, rules[-1]]),
        header=_box([0, 0, ctx.w, rules[0]]),
        line_pitch=_r(p), rules_y=[_r(y) for y in rules],
        rule_x=[0.0, float(ctx.w)], baselines=[_r(y) for y in rules[1:]],
        margin_x=[_r(x) for x in margin_x], char_height=_r(ink),
        fields=_box(header))
    layout = _flow_layout(ctx, left, ctx.w - right, rules[0], p, rules[-1],
                          _font_size(ink), spec["align"])
    return geometry, layout


def _build_letter(ctx: _Ctx, pitch: float, spec, margin: bool, **_):
    side = ctx.mm(max(_clamp(0.076 * ctx.w_mm, 10, 18),
                      ctx.side("left", "right")))
    top = ctx.mm(max(_clamp(0.095 * ctx.h_mm, 18, 30), ctx.res("top") + 4))
    size = _clamp(0.0105 * ctx.h_mm, 2.2, 3.2)
    # 第　页 sits 6.8 mm under the closing double rule, clear of the edge
    foot = ctx.mm(max(_clamp(0.07 * ctx.h_mm, 12, 22), ctx.res("bottom") + 4,
                      ctx.h_mm - ctx.label_bottom(size) + 6.8))
    p = ctx.mm(pitch)
    n = int((ctx.h - top - foot) // p)
    _need(n >= 1, "letter")
    bottom = top + n * p
    gap = ctx.mm(1.3)
    x0, x1 = side, ctx.w - side
    ctx.hline("main", top - gap, x0, x1, 0.55)
    ctx.hline("main", top, x0, x1, 0.18)
    for k in range(1, n):
        ctx.hline("main", top + k * p, x0, x1, 0.15)
    ctx.hline("main", bottom, x0, x1, 0.18)
    ctx.hline("main", bottom + gap, x0, x1, 0.55)
    margin_x = []
    if margin:
        for x in (x0, x1):
            ctx.vline("main", x, top - gap, bottom + gap, 0.2)
        margin_x = [ctx.vx("main", x0), ctx.vx("main", x1)]
    nominal = [top + k * p for k in range(n + 1)]
    rules = [ctx.hy("main", y) for y in nominal]
    footer = None
    label = "第" + _SEP * 3 + "页"
    if ctx.can_print(label):
        y = bottom + gap + ctx.mm(5.5)
        dx, dy = ctx.shift("main", x1, y)
        ctx.text("main", label, x1 + dx, y + dy, size, anchor="rs")
        width = ctx.text_width(label, size)
        footer = [x1 + dx - width, y + dy - ctx.mm(size), x1 + dx,
                  y + dy + ctx.mm(1)]
    pitch_px = (rules[-1] - rules[0]) / n
    ink = spec["ratio"] * pitch_px
    xl = ctx.vx("main", x0) + ctx.mm(3)
    xr = ctx.vx("main", x1) - ctx.mm(2)
    geometry = _geometry(
        ctx, printable=_box([xl, rules[0], xr, rules[-1]]),
        header=_box([0, 0, ctx.w, ctx.hy("main", top - gap)]),
        footer=_box(footer), line_pitch=_r(pitch_px),
        rules_y=[_r(y) for y in rules],
        rule_x=[_r(ctx.vx("main", x0)), _r(ctx.vx("main", x1))],
        baselines=[_r(y) for y in rules[1:]],
        margin_x=[_r(x) for x in margin_x], char_height=_r(ink),
        double_rules_y=[_r(ctx.hy("main", top - gap)),
                        _r(ctx.hy("main", bottom + gap))])
    layout = _flow_layout(ctx, xl, xr, rules[0], pitch_px, rules[-1],
                          _font_size(ink), spec["align"])
    return geometry, layout


def _block_box(ctx: _Ctx, x0, y0, x1, y1) -> List[float]:
    """Bounding box of a printed (slightly rotated) rectangle."""
    pts = [ctx.map("main", x, y) for x in (x0, x1) for y in (y0, y1)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return _box([min(xs), min(ys), max(xs), max(ys)])


def _cells_geometry(ctx: _Ctx, x0: float, y0: float, cols: int, rows: int,
                    c: float, gap: float) -> List[List[float]]:
    cells = []
    for r in range(rows):
        top = y0 + r * (c + gap)
        for j in range(cols):
            left = x0 + j * c
            dx, dy = ctx.shift("main", left + c / 2, top + c / 2)
            cells.append([_r(left + dx), _r(top + dy), _r(left + c + dx),
                          _r(top + c + dy)])
    return cells


def _grid_layout(ctx: _Ctx, x0: float, y0: float, cols: int, rows: int,
                 c: float, gap: float, fill: float) -> Dict[str, Any]:
    dx, dy = ctx.shift("main", x0 + cols * c / 2,
                       y0 + (rows * (c + gap) - gap) / 2)
    left = x0 + dx
    top = y0 + dy
    pitch = c + gap
    return {
        "left_margin": left,
        "top_margin": top - gap,
        "right_margin": max(ctx.w - (left + cols * c) - _EPS, 0.0),
        "bottom_margin": max(ctx.h - (top - gap + rows * pitch) - _EPS, 0.0),
        "line_spacing": pitch,
        "font_size": min(_font_size(fill * c), int(c)),
        "layout": "grid",
        "grid_cell": (c, c),
        "align": "center",
        "word_spacing": 0,
        "paragraph_indent": 0.0,
    }


def _build_grid(ctx: _Ctx, cell: float, spec, kind: str, **_):
    c = ctx.mm(cell)
    side = ctx.mm(max(_clamp(0.06 * ctx.w_mm, 8, 14), ctx.side("left",
                                                                 "right")))
    size = _field_mm(ctx)
    header_mm = max(_clamp(0.07 * ctx.h_mm + 2, 12, 24),
                    ctx.label_top(size) + 4.5)
    header_h = ctx.mm(header_mm)
    bottom = ctx.mm(max(_clamp(0.04 * ctx.h_mm, 8, 14), ctx.res("bottom")))
    cols = int((ctx.w - 2 * side) // c)
    rows = int((ctx.h - header_h - bottom) // c)
    _need(cols >= 1 and rows >= 1, kind)
    x0 = (ctx.w - cols * c) / 2.0
    y0 = header_h + (ctx.h - header_h - bottom - rows * c) / 3.0
    x1 = x0 + cols * c
    y1 = y0 + rows * c
    inner = 0.2 if kind != "grid" else 0.16
    outer = 0.4 if kind != "grid" else 0.3
    for r in range(1, rows):
        ctx.hline("main", y0 + r * c, x0, x1, inner)
    for j in range(1, cols):
        ctx.vline("main", x0 + j * c, y0, y1, inner)
    ctx.rect("main", x0, y0, x1, y1, outer)
    if kind in ("tianzige", "mizige"):
        dash = (ctx.mm(1.5), ctx.mm(1.0), c)
        for r in range(rows):
            ctx.hline("main", y0 + (r + 0.5) * c, x0, x1, 0.13,
                      strength=0.5, dash=dash)
        for j in range(cols):
            ctx.vline("main", x0 + (j + 0.5) * c, y0, y1, 0.13,
                      strength=0.5, dash=dash)
    if kind == "mizige":
        ddash = (ctx.mm(1.5), ctx.mm(1.0), c * math.sqrt(2.0))
        # down-right diagonals x - y = const through cell corners
        for k in range(-(rows - 1), cols):
            sx, sy = (x0 + k * c, y0) if k >= 0 else (x0, y0 - k * c)
            steps = min(cols - max(k, 0), rows - max(-k, 0))
            ctx.seg("main", sx, sy, sx + steps * c, sy + steps * c, 0.13,
                    strength=0.5, dash=ddash)
        # down-left diagonals x + y = const
        for k in range(1, cols + rows):
            if k <= cols:
                sx, sy = x0 + k * c, y0
            else:
                sx, sy = x1, y0 + (k - cols) * c
            steps = min(int(round((sx - x0) / c)),
                        rows - int(round((sy - y0) / c)))
            ctx.seg("main", sx, sy, sx - steps * c, sy + steps * c, 0.13,
                    strength=0.5, dash=ddash)
    header = None
    if ctx.details:
        y = max(y0 - ctx.mm(_clamp(header_mm * 0.3, 4, 7)),
                ctx.mm(ctx.label_top(size)))
        dx, dy = ctx.shift("main", x1, y)
        header = _header_fields(ctx, kind, x1 + dx, y + dy)
    fill = spec["ratio"]
    geometry = _geometry(
        ctx, printable=_block_box(ctx, x0, y0, x1, y1),
        header=_box([0, 0, ctx.w, ctx.hy("main", y0)]),
        line_pitch=_r(c),
        rules_y=[_r(ctx.hy("main", y0 + r * c)) for r in range(rows + 1)],
        rule_x=[_r(ctx.vx("main", x0)), _r(ctx.vx("main", x1))],
        grid=_grid_dict(ctx, x0, y0, cols, rows, c, 0.0),
        cells=_cells_geometry(ctx, x0, y0, cols, rows, c, 0.0),
        char_height=_r(fill * c), fill=fill, fields=_box(header),
        guides={"tianzige": "cross", "mizige": "cross+diagonals"}.get(kind))
    layout = _grid_layout(ctx, x0, y0, cols, rows, c, 0.0, fill)
    return geometry, layout


def _grid_dict(ctx: _Ctx, x0, y0, cols, rows, c, gap) -> Dict[str, Any]:
    dx, dy = ctx.shift("main", x0 + cols * c / 2,
                       y0 + (rows * (c + gap) - gap) / 2)
    return {"x0": _r(x0 + dx), "y0": _r(y0 + dy), "cols": cols,
            "rows": rows, "cell_w": _r(c), "cell_h": _r(c),
            "row_gap": _r(gap), "row_pitch": _r(c + gap)}


def _build_manuscript(ctx: _Ctx, cell: float, spec, user_cell: bool,
                      kind: str, **_):
    rows = spec["rows"]
    cols = 20
    # the fields sit near the top edge and the footer near the bottom; the
    # block fills the height between them, spare height going into the row
    # gaps (0.3-0.9 cell; from 0.22 for 500 cells so they stay near 8 mm)
    size_f = _field_mm(ctx)
    size_b = _clamp(0.0098 * ctx.h_mm, 2.0, 3.0)  # footer
    fields_mm = max(_clamp(0.055 * ctx.h_mm, 12, 20), ctx.label_top(size_f))
    top_mm = fields_mm + _clamp(0.025 * ctx.h_mm, 5, 9)
    # the footer sits 7.5 mm under the block, clear of a worn bottom edge
    footer_mm = max(_clamp(0.06 * ctx.h_mm, 10, 20), ctx.res("bottom") + 4,
                    ctx.h_mm - ctx.label_bottom(size_b) + 7.5)
    side_mm = max(_clamp(0.08 * ctx.w_mm, 8, 22), ctx.side("left", "right"))
    g_min = 0.22 if rows > 20 else 0.3
    avail_w = ctx.w_mm - 2 * side_mm
    avail_h = ctx.h_mm - top_mm - footer_mm
    # default cells grow up to 12 % on roomy sheets and shrink to fit small
    # ones; an explicit cell_mm only ever shrinks
    c_mm = min(cell * (1.0 if user_cell else 1.12), avail_w / cols,
               avail_h / (rows + (rows - 1) * g_min))
    _need(c_mm >= 1.5, kind)
    g_mm = _clamp((avail_h - rows * c_mm) / max(rows - 1, 1), g_min * c_mm,
                  0.9 * c_mm)
    c = ctx.mm(c_mm)
    g = ctx.mm(g_mm)
    block_h = rows * c + (rows - 1) * g
    x0 = (ctx.w - cols * c) / 2.0
    y0 = ctx.mm(top_mm) + (ctx.mm(avail_h) - block_h) / 2.0
    x1 = x0 + cols * c
    y1 = y0 + block_h
    for r in range(rows):
        top = y0 + r * (c + g)
        ctx.hline("main", top, x0, x1, 0.18)
        ctx.hline("main", top + c, x0, x1, 0.18)
        for j in range(1, cols):
            ctx.vline("main", x0 + j * c, top, top + c, 0.18)
    ctx.rect("main", x0, y0, x1, y1, 0.42)
    counts = []
    if ctx.details:
        size = min(_clamp(0.0068 * ctx.h_mm, 1.4, 2.2), 0.8 * g_mm)
        for r in range(5, rows + 1, 5):
            # just under the row's bottom rule, inside the gap
            y = (y0 + (r - 1) * (c + g) + c
                 + min(ctx.mm(size + 0.5), 0.88 * g))
            if r == rows:
                y = y1 + ctx.mm(size) + ctx.mm(0.8)
            dx, dy = ctx.shift("main", x1, y)
            ctx.text("main", str(cols * r), x1 + dx - ctx.mm(0.4), y + dy,
                     size, anchor="rs")
            counts.append([cols * r, _r(x1 + dx), _r(y + dy)])
    footer = None
    if ctx.details:
        size = size_b
        y = min(y1 + ctx.mm(min(7.5, footer_mm * 0.6)),
                ctx.mm(ctx.label_bottom(size)))
        dx, dy = ctx.shift("main", ctx.w / 2.0, y)
        label = "{}×{}={}".format(cols, rows, cols * rows)
        if not ctx.can_print(label):  # a label font without U+00D7
            label = label.replace("×", "x")
        ctx.text("main", label, x1 + dx, y + dy, size, anchor="rs")
        page = "第" + _SEP * 2 + "页"
        ctx.text("main", page, ctx.w / 2.0 + dx, y + dy, size, anchor="ms")
        footer = [x0 + dx, y1 + dy + ctx.mm(1), x1 + dx,
                  y + dy + ctx.mm(1.2)]
    header = None
    if ctx.details:
        size = size_f
        items = [("班级", 1), ("姓名", 1.3), ("学号", 1), ("日期", 1.2)]
        if not ctx.can_print("班级"):
            items = [("Class", 1), ("Name", 1.3), ("No.", 1),
                     ("Date", 1.2)]
        y = ctx.mm(fields_mm)
        dx, dy = ctx.shift("main", ctx.w / 2.0, y)
        header = ctx.fields("main", items, x0 + dx, y + dy, size,
                            gap_mm=5 * c_mm / 8.0, align="spread",
                            x1=x1 + dx)
    fill = spec["ratio"]
    geometry = _geometry(
        ctx, printable=_block_box(ctx, x0, y0, x1, y1),
        header=_box([0, 0, ctx.w, ctx.hy("main", y0)]),
        footer=_box([0, ctx.hy("main", y1), ctx.w, ctx.h]),
        line_pitch=_r(c + g),
        rules_y=sorted(_r(ctx.hy("main", y0 + r * (c + g) + e))
                       for r in range(rows) for e in (0.0, c)),
        rule_x=[_r(ctx.vx("main", x0)), _r(ctx.vx("main", x1))],
        grid=_grid_dict(ctx, x0, y0, cols, rows, c, g),
        cells=_cells_geometry(ctx, x0, y0, cols, rows, c, g),
        row_gap=_r(g), char_height=_r(fill * c), fill=fill,
        counts=counts, fields=_box(header), footer_text=_box(footer),
        cell_mm=_r(c / ctx.px))
    layout = _grid_layout(ctx, x0, y0, cols, rows, c, g, fill)
    return geometry, layout


def _build_dotted(ctx: _Ctx, cell: float, spec, **_):
    d = ctx.mm(cell)
    edge = ctx.mm(max(8.0, ctx.res("left", "right", "top", "bottom")))
    cols = int((ctx.w - 2 * edge) // d) + 1
    rows = int((ctx.h - 2 * edge) // d) + 1
    x0 = (ctx.w - (cols - 1) * d) / 2.0
    y0 = (ctx.h - (rows - 1) * d) / 2.0
    xs, ys = np.meshgrid(x0 + d * np.arange(cols), y0 + d * np.arange(rows))
    ctx.dots("main", xs.ravel(), ys.ravel(), 0.45)
    dx, dy = ctx.shift("main", ctx.w / 2.0, ctx.h / 2.0)
    row_y = [y0 + dy + r * d for r in range(rows)]
    pitch = 2 * d
    first = row_y[0]  # baselines on dot rows 2, 4, 6, ...
    n = (rows - 1) // 2
    _need(n >= 1, "dotted")
    baselines = [first + (k + 1) * pitch for k in range(n)]
    left = x0 + dx + d
    right_x = x0 + dx + (cols - 2) * d
    ink = spec["ratio"] * pitch
    geometry = _geometry(
        ctx, printable=_box([left, first, right_x, baselines[-1]]),
        line_pitch=_r(pitch), baselines=[_r(y) for y in baselines],
        char_height=_r(ink),
        dots={"x0": _r(x0 + dx), "y0": _r(y0 + dy), "pitch": _r(d),
              "cols": cols, "rows": rows})
    layout = _flow_layout(ctx, left, right_x, first, pitch, baselines[-1],
                          _font_size(ink), spec["align"])
    return geometry, layout


def _build_english(ctx: _Ctx, pitch: float, spec, kind: str, **_):
    ctx.add_plate("accent", RULE_COLORS["margin-red"], 0.7)
    P = ctx.mm(pitch)
    a = P * 3.0 / 14.0
    size = _field_mm(ctx)
    header_mm = max(_clamp(0.075 * ctx.h_mm + 2, 14, 26),
                    ctx.label_top(size) + 4.5)
    if ctx.res("top"):  # the layout's top margin (a pitch above the first
        # baseline, give or take the print offset) clears the worn edge too
        header_mm = max(header_mm, ctx.res("top") + 8.0 / 14.0 * pitch + 1)
    bottom = ctx.mm(max(_clamp(0.04 * ctx.h_mm, 8, 14), ctx.res("bottom")))
    side = ctx.mm(max(_clamp(0.05 * ctx.w_mm, 6, 12), ctx.side("left",
                                                                 "right")))
    top0 = ctx.mm(header_mm)
    n = int((ctx.h - bottom - top0 - 3 * a) // P) + 1
    _need(n >= 1, "english")
    staves = []
    for k in range(n):
        s = top0 + k * P
        for i in range(4):
            ctx.hline("accent" if i == 2 else "main", s + i * a, side,
                      ctx.w - side, _RULE_MM)
        staves.append([ctx.hy("main", s), ctx.hy("main", s + a),
                       ctx.hy("accent", s + 2 * a),
                       ctx.hy("main", s + 3 * a)])
    header = None
    if ctx.details:
        y = max(top0 - ctx.mm(_clamp(header_mm * 0.3, 4, 7)),
                ctx.mm(ctx.label_top(size)))
        dx, dy = ctx.shift("main", ctx.w - side, y)
        header = _header_fields(ctx, kind, ctx.w - side + dx, y + dy)
    bases = [s[2] for s in staves]
    pitch_px = (bases[-1] - bases[0]) / max(n - 1, 1) if n > 1 else P
    left = ctx.vx("main", side) + ctx.mm(2)
    right_x = ctx.vx("main", ctx.w - side) - ctx.mm(2)
    em = 2.2 * a  # x-height about one space, capitals near the top line
    geometry = _geometry(
        ctx, printable=_box([left, staves[0][0], right_x, staves[-1][3]]),
        header=_box([0, 0, ctx.w, staves[0][0]]), line_pitch=_r(pitch_px),
        rules_y=sorted(_r(y) for s in staves for y in s),
        rule_x=[_r(ctx.vx("main", side)), _r(ctx.vx("main", ctx.w - side))],
        baselines=[_r(y) for y in bases], char_height=_r(1.9 * a),
        staves=[[_r(y) for y in s] for s in staves], space=_r(a),
        fields=_box(header))
    layout = _flow_layout(ctx, left, right_x, bases[0] - pitch_px, pitch_px,
                          bases[-1], max(int(round(em)), 4), spec["align"])
    return geometry, layout


def _build_cornell(ctx: _Ctx, pitch: float, spec, kind: str, **_):
    p = ctx.mm(pitch)
    side = ctx.mm(max(_clamp(0.045 * ctx.w_mm, 6, 10), ctx.side("left",
                                                                  "right")))
    hsize = _field_mm(ctx)
    # Topic/Date fields, then the Cues/Notes labels, above the first rule
    yh = ctx.mm(max(_clamp(0.1 * ctx.h_mm, 18, 32), ctx.res("top") + 8,
                    ctx.label_top(hsize) + 6.5))
    summary_h = ctx.mm(_clamp(0.17 * ctx.h_mm, 30, 55))
    bottom = ctx.mm(max(_clamp(0.035 * ctx.h_mm, 7, 12), ctx.res("bottom")))
    n = int((ctx.h - bottom - summary_h - yh) // p)
    if n < 2:  # small sheets: shrink the summary box first
        summary_h = max(ctx.h - bottom - yh - 2 * p, 0.0)
        n = int((ctx.h - bottom - summary_h - yh) // p)
    _need(n >= 1, "cornell")
    ys = yh + n * p
    x0, x1 = side, ctx.w - side
    xc = side + 0.28 * (x1 - x0)
    for k in range(1, n):
        ctx.hline("main", yh + k * p, x0, x1, _RULE_MM)
    m = int((ctx.h - bottom - ys) // p)
    for k in range(1, m + 1):
        ctx.hline("main", ys + k * p, x0, x1, _RULE_MM)
    ctx.hline("main", yh, x0, x1, 0.35)
    ctx.hline("main", ys, x0, x1, 0.35)
    ctx.vline("main", xc, yh, ys, 0.3)
    cjk = ctx.can_print("线索")
    size = _clamp(0.0085 * ctx.h_mm, 1.8, 2.6)
    labels = ((("线索", "Cues"), x0 + ctx.mm(1), yh - ctx.mm(1.6)),
              (("笔记", "Notes"), xc + ctx.mm(1.5), yh - ctx.mm(1.6)),
              (("总结", "Summary"), x0 + ctx.mm(1), ys + ctx.mm(1) +
               ctx.mm(size)))
    for (zh, en), x, y in labels:
        dx, dy = ctx.shift("main", x, y)
        ctx.text("main", zh if cjk else en, x + dx, y + dy, size)
    header = None
    if ctx.details:
        y = max(yh - ctx.mm(_clamp(0.36 * yh / ctx.px, 6, 11)),
                ctx.mm(ctx.label_top(hsize)))
        dx, dy = ctx.shift("main", x1, y)
        topic = [("主题", 70)] if cjk else [("Topic", 70)]
        scale = _clamp(ctx.w_mm / 210.0, 0.6, 1.2)
        topic = [(t, n_ * scale) for t, n_ in topic]
        box1 = ctx.fields("main", topic, x0 + dx, y + dy, hsize)
        box2 = _header_fields(ctx, kind, x1 + dx, y + dy)
        if box1 and box2:
            header = [box1[0], min(box1[1], box2[1]), box2[2],
                      max(box1[3], box2[3])]
    rules = [ctx.hy("main", yh + k * p) for k in range(n + 1)]
    pitch_px = (rules[-1] - rules[0]) / n
    xcp = ctx.vx("main", xc)
    left = xcp + ctx.mm(3)
    right_x = ctx.vx("main", x1) - ctx.mm(2)
    ink = spec["ratio"] * pitch_px
    summary_rules = [ctx.hy("main", ys + k * p) for k in range(1, m + 1)]
    geometry = _geometry(
        ctx, printable=_box([left, rules[0], right_x, rules[-1]]),
        header=_box([0, 0, ctx.w, rules[0]]),
        footer=_box([ctx.vx("main", x0), rules[-1], ctx.vx("main", x1),
                     summary_rules[-1] if summary_rules else ctx.h]),
        line_pitch=_r(pitch_px),
        rules_y=[_r(y) for y in rules + summary_rules],
        rule_x=[_r(ctx.vx("main", x0)), _r(ctx.vx("main", x1))],
        baselines=[_r(y) for y in rules[1:]], margin_x=[_r(xcp)],
        char_height=_r(ink), cue_x=_r(xcp),
        cue_box=_box([ctx.vx("main", x0), rules[0], xcp, rules[-1]]),
        notes_box=_box([xcp, rules[0], ctx.vx("main", x1), rules[-1]]),
        summary_box=_box([ctx.vx("main", x0), rules[-1], ctx.vx("main", x1),
                          summary_rules[-1] if summary_rules
                          else ctx.h - bottom]),
        fields=_box(header))
    layout = _flow_layout(ctx, left, right_x, rules[0], pitch_px, rules[-1],
                          _font_size(ink), spec["align"])
    return geometry, layout


_BUILDERS = {
    "blank": _build_blank,
    "lined": _build_lined,
    "lined-margin": _build_lined,
    "letter": _build_letter,
    "grid": _build_grid,
    "tianzige": _build_grid,
    "mizige": _build_grid,
    "manuscript-300": _build_manuscript,
    "manuscript-400": _build_manuscript,
    "manuscript-500": _build_manuscript,
    "dotted": _build_dotted,
    "english": _build_english,
    "cornell": _build_cornell,
}


# ---------------------------------------------------------------------------
# rasterizing the print (PA2)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=128)
def _profile(width: float, sigma: float, foot: float
             ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Coverage across a printed line of ``width`` px blurred by ``sigma``
    and box-filtered by a pixel footprint ``foot`` px wide, as a function of
    the distance from the line centre. Exact (erf antiderivative)."""
    s = math.sqrt(2.0) * max(sigma, 0.05)
    k = s / math.sqrt(math.pi)

    def e(x: float) -> float:
        return x * math.erf(x / s) + k * math.exp(-(x / s) ** 2)

    hw, hp = width / 2.0, foot / 2.0
    reach = hw + hp + 4.0 * max(sigma, 0.05) + 0.25
    n = int(reach * 16) + 2
    xp = np.arange(n, dtype=np.float64) / 16.0
    vals = [0.5 / foot * (e(d + hp + hw) - e(d + hp - hw) - e(d - hp + hw)
                          + e(d - hp - hw)) for d in xp]
    return xp, np.clip(np.array(vals), 0.0, 1.0), reach


def _dash_factor(s: np.ndarray, dash) -> np.ndarray:
    on, off, restart = dash
    if restart:
        s = np.mod(s, restart)
    period = on + off
    u = np.mod(s, period)
    u = np.where(u > on + off / 2.0, u - period, u)
    return np.clip(0.5 + np.minimum(u, on - u) / 0.5, 0.0, 1.0)


def _seg_major(a: np.ndarray, x0, y0, x1, y1, width, strength, sigma,
               dash) -> None:
    """Draw a segment whose |dx| >= |dy| (callers transpose otherwise)."""
    rows, cols = a.shape
    dxl, dyl = x1 - x0, y1 - y0
    length = math.hypot(dxl, dyl)
    cos_a = abs(dxl) / length
    foot = cos_a + abs(dyl) / length
    xp, table, reach = _profile(round(width, 3), round(sigma, 3),
                                round(foot, 2))
    xa, xb = min(x0, x1), max(x0, x1)
    j0 = max(int(math.floor(xa)), 0)
    j1 = min(int(math.ceil(xb)), cols)
    if j1 <= j0:
        return
    jj = np.arange(j0, j1)
    t = (jj + 0.5 - x0) / dxl
    yl = y0 + t * dyl
    weight = np.clip(np.minimum(jj + 1, xb) - np.maximum(jj, xa), 0.0, 1.0)
    weight = weight * strength
    if dash is not None:
        weight = weight * _dash_factor(t * length, dash)
    band = reach / cos_a
    k = int(math.ceil(2 * band)) + 2
    ii = np.floor(yl - band).astype(np.int64)[:, None] + np.arange(k)
    cov = np.interp(np.abs(ii + 0.5 - yl[:, None]) * cos_a, xp, table)
    cov *= weight[:, None]
    ok = (ii >= 0) & (ii < rows) & (cov > 1e-4)
    ri = ii[ok]
    ci = np.broadcast_to(jj[:, None], ii.shape)[ok]
    a[ri, ci] = np.maximum(a[ri, ci], cov[ok].astype(np.float32))


def _draw_seg(a: np.ndarray, x0, y0, x1, y1, width, strength, sigma,
              dash) -> None:
    if math.hypot(x1 - x0, y1 - y0) < 1e-6:
        return
    if abs(x1 - x0) >= abs(y1 - y0):
        _seg_major(a, x0, y0, x1, y1, width, strength, sigma, dash)
    else:
        _seg_major(a.T, y0, x0, y1, x1, width, strength, sigma, dash)


def _draw_dots(a: np.ndarray, xs: np.ndarray, ys: np.ndarray,
               diameter: float, strength: float, sigma: float) -> None:
    rows, cols = a.shape
    xp, table, reach = _profile(round(diameter, 3), round(sigma, 3), 1.0)
    k = int(math.ceil(2 * reach)) + 2
    offs = np.arange(k) - k // 2
    ci = np.floor(xs).astype(np.int64)[:, None, None] + offs[None, None, :]
    ri = np.floor(ys).astype(np.int64)[:, None, None] + offs[None, :, None]
    d = np.hypot(ci + 0.5 - xs[:, None, None], ri + 0.5 - ys[:, None, None])
    cov = np.interp(d, xp, table) * strength
    ri, ci = np.broadcast_arrays(ri, ci)
    ok = (ri >= 0) & (ri < rows) & (ci >= 0) & (ci < cols) & (cov > 1e-4)
    a[ri[ok], ci[ok]] = np.maximum(a[ri[ok], ci[ok]],
                                   cov[ok].astype(np.float32))


def _draw_text(a: np.ndarray, fonts: "_LabelFonts", text: str, x: float,
               y: float, size: float, anchor: str, sigma: float) -> None:
    got = fonts.coverage(text, x, y, size, anchor)
    if got is None:
        return
    arr, ox, oy = got
    pad = 2
    if sigma > 0.1:  # print softness, through 'L' (fine for a mask)
        arr = np.pad(arr, pad)
        ox -= pad
        oy -= pad
        im = PIL.Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255)
                                 .astype(np.uint8), "L")
        im = im.filter(PIL.ImageFilter.GaussianBlur(sigma))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w = arr.shape
    rows, cols = a.shape
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + w, cols), min(oy + h, rows)
    if x1 <= x0 or y1 <= y0:
        return
    sub = arr[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    np.maximum(a[y0:y1, x0:x1], sub, out=a[y0:y1, x0:x1])


class _Depth(object):
    """Sparse optical depth of everything printed or embedded in the sheet:
    per-channel ``d`` at flat pixel indices, composited as exp(-d)."""

    def __init__(self, width: int, height: int) -> None:
        self.shape = (height, width)
        self.parts: List[Tuple[np.ndarray, np.ndarray]] = []

    def add(self, idx: np.ndarray, depth: np.ndarray) -> None:
        """``idx`` flat indices (unique), ``depth`` (n, 3) float32."""
        if idx.size:
            self.parts.append((idx, depth))


def _sample_bilinear(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                     width: int, height: int) -> np.ndarray:
    gh, gw = grid.shape
    fx = np.clip(xs / max(width, 1) * (gw - 1), 0, gw - 1.001)
    fy = np.clip(ys / max(height, 1) * (gh - 1), 0, gh - 1.001)
    x0 = fx.astype(np.int64)
    y0 = fy.astype(np.int64)
    tx = fx - x0
    ty = fy - y0
    top = grid[y0, x0] * (1 - tx) + grid[y0, x0 + 1] * tx
    bot = grid[y0 + 1, x0] * (1 - tx) + grid[y0 + 1, x0 + 1] * tx
    return top * (1 - ty) + bot * ty


def _rasterize(ctx: _Ctx, depth: _Depth, tooth: np.ndarray,
               entropy: int) -> None:
    """Draw every plate as box-filtered analytic coverage, then apply the
    printing imperfections (PA2) and store its optical depth."""
    shape = (ctx.h, ctx.w)
    mod_rng = _rng.generator(entropy, PAPER_STREAM, _K_MOD)
    line_rng = _rng.generator(entropy, PAPER_STREAM, _K_LINES)
    line_opacity = np.clip(line_rng.normal(1.0, 0.03, 8192), 0.9, 1.1)
    cell_mm = 10.0
    mod_grid = mod_rng.standard_normal(
        (max(int(ctx.h_mm / cell_mm), 2) + 1,
         max(int(ctx.w_mm / cell_mm), 2) + 1)).astype(np.float32)
    count = 0
    for plate in ctx.plates.values():
        if not plate.prims:
            continue
        a = np.zeros(shape, dtype=np.float32)
        for prim in plate.prims:
            kind = prim[0]
            if kind == "seg":
                _, x0, y0, x1, y1, width, strength, dash = prim
                x0, y0 = ctx.map(plate.name, x0, y0)
                x1, y1 = ctx.map(plate.name, x1, y1)
                op = line_opacity[count % line_opacity.size]
                count += 1
                _draw_seg(a, x0, y0, x1, y1, width, strength * op,
                          ctx.sigma, dash)
            elif kind == "dots":
                _, xs, ys, diameter = prim
                theta, dx, dy = plate.xf
                cx, cy = ctx.w / 2.0, ctx.h / 2.0
                c, s = math.cos(theta), math.sin(theta)
                mx = cx + (xs - cx) * c + (ys - cy) * s + dx
                my = cy - (xs - cx) * s + (ys - cy) * c + dy
                _draw_dots(a, mx, my, diameter, 1.0, ctx.sigma)
            else:
                _, text, x, y, size, anchor = prim
                _draw_text(a, ctx.fonts, text, x, y, size, anchor,
                           max(ctx.sigma, 0.3))
        idx = np.flatnonzero(a > 2e-3)
        cov = a.ravel()[idx]
        del a
        ys, xs = np.divmod(idx, ctx.w)
        # along-line modulation <= 4 % on a 5-20 mm scale
        mod = 1.0 + 0.015 * _sample_bilinear(mod_grid, xs.astype(np.float32),
                                             ys.astype(np.float32), ctx.w,
                                             ctx.h)
        # fiber dropout: ink misses the valleys of the paper tooth
        valley = 1.0 - tooth.ravel()[idx].astype(np.float32) / 255.0
        cov = cov * mod * np.clip(1.0 - 0.1 * valley, 0.0, 1.0)
        k = _absorbance(plate.rgb) * plate.opacity
        depth.add(idx, cov[:, None].astype(np.float32) * k[None, :])


# ---------------------------------------------------------------------------
# substrate (PA1)
# ---------------------------------------------------------------------------
def _upsample(grid: np.ndarray, width: int, height: int) -> np.ndarray:
    im = PIL.Image.fromarray(np.ascontiguousarray(grid, np.float32), "F")
    return np.array(im.resize((width, height), _BICUBIC),
                      dtype=np.float32)


def _octave(rng, w_mm: float, h_mm: float, cell_mm: float) -> np.ndarray:
    """Standard-normal grid with ``cell_mm`` cells, stretched 1.5:1 along
    the machine direction (vertical)."""
    nx = max(int(math.ceil(w_mm / cell_mm)) + 1, 2)
    ny = max(int(math.ceil(h_mm / (1.5 * cell_mm))) + 1, 2)
    return rng.standard_normal((ny, nx), dtype=np.float32)


def _std(a: np.ndarray) -> float:
    return float(a[::7, ::5].std()) or 1.0


def _substrate(entropy: int, width: int, height: int, px: float,
               texture: float, gain: float = 1.0, coarse_w: float = 0.5
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Multiplicative paper field m (1 + formation + grain) and the tooth
    map (uint8, spec H_map = normalize(grain + 0.5 * fine formation)).
    ``gain`` scales the formation and ``coarse_w`` weights its 12 mm
    octave (recycled pulp is mottled)."""
    w_mm, h_mm = width / px, height / px
    rng = _rng.generator(entropy, PAPER_STREAM, _K_FORMATION)
    fine = _octave(rng, w_mm, h_mm, 1.5)
    gh, gw = fine.shape
    coarse = np.zeros_like(fine)
    for cell, weight in ((4.0, 0.7), (12.0, coarse_w)):
        g = _octave(rng, w_mm, h_mm, cell)
        g = np.asarray(PIL.Image.fromarray(g, "F").resize((gw, gh),
                                                          _BICUBIC))
        coarse += weight * g / (g.std() or 1.0)
    fine_full = _upsample(fine, width, height)
    fine_full /= _std(fine_full)
    coarse_full = _upsample(coarse, width, height)
    coarse_full /= _std(coarse_full) / math.sqrt(0.7 ** 2 + coarse_w ** 2)

    grng = _rng.generator(entropy, PAPER_STREAM, _K_GRAIN)
    grain = grng.standard_normal(
        (max(int(height / 1.5), 2), max(int(width / 1.5), 2)),
        dtype=np.float32)
    grain = _upsample(grain, width, height)
    grain /= _std(grain)

    # tooth: grain plus half the fine formation, +-2.5 sd -> 0..255
    tooth = fine_full * 0.5
    tooth += grain
    tooth *= 255.0 / (5.0 * math.sqrt(1.25))
    tooth += 127.5
    np.clip(tooth, 0, 255, out=tooth)
    tooth8 = tooth.astype(np.uint8)
    del tooth

    norm = math.sqrt(1.0 + 0.7 ** 2 + 0.5 ** 2)
    m = fine_full
    m += coarse_full
    m *= texture * gain * _FORMATION_AMP / norm
    grain *= texture * _GRAIN_AMP
    m += grain
    m += 1.0
    return m, tooth8


def _inclusions(depth: _Depth, entropy: int, width: int, height: int,
                px: float, color_name: Optional[str], texture: float) -> None:
    """Dark specks and, on recycled stock, coloured flecks (PA1)."""
    rng = _rng.generator(entropy, PAPER_STREAM, _K_SPECKS)
    area = (width / px) * (height / px) / (210.0 * 297.0)
    recycled = color_name in ("recycled", "newsprint")
    if recycled:
        n_specks = int(rng.integers(40, 151) * area)
        n_flecks = int(rng.integers(50, 301) * area)
    else:
        n_specks = int(rng.integers(0, 7) * area + rng.random())
        n_flecks = 0
    ss = 4
    for i in range(n_specks + n_flecks):
        fleck = i >= n_specks
        if fleck:
            length = rng.uniform(0.3, 1.5) * px
            wid = rng.uniform(0.08, 0.15) * px  # 1-2 px at 300 dpi
            dark = rng.uniform(0.08, 0.25)
            tint = ((0.45, 0.45, 0.45), (0.35, 0.5, 0.75), (0.25, 0.45, 0.6),
                    (0.3, 0.7, 0.75), (0.6, 0.5, 0.25))[int(rng.integers(5))]
        else:
            length = float(np.clip(rng.lognormal(math.log(0.12), 0.4),
                                   0.05, 0.4)) * px
            wid = length * rng.uniform(0.6, 1.0)
            dark = rng.uniform(0.1, 0.4)
            tint = (1.0, 1.0, 0.92)
        cx = rng.uniform(0, width)
        cy = rng.uniform(0, height)
        angle = rng.uniform(0, math.pi)
        half = int(math.ceil(length / 2 + wid)) + 2
        size = 2 * half * ss
        patch = PIL.Image.new("L", (size, size), 0)
        draw = PIL.ImageDraw.Draw(patch)
        c = size / 2.0
        if fleck:
            bend = rng.normal(0, 0.15) * length * ss
            ux, uy = math.cos(angle), math.sin(angle)
            h = length * ss / 2.0
            pts = [(c - ux * h, c - uy * h),
                   (c - uy * bend, c + ux * bend),
                   (c + ux * h, c + uy * h)]
            draw.line(pts, fill=255, width=max(int(round(wid * ss)), 1),
                      joint="curve")
        else:
            rx, ry = length * ss / 2.0, wid * ss / 2.0
            draw.ellipse([c - rx, c - ry, c + rx, c + ry], fill=255)
            patch = patch.rotate(math.degrees(angle), resample=_BILINEAR)
        cov = np.asarray(patch.reduce(ss), dtype=np.float32) / 255.0
        ox = int(cx) - half
        oy = int(cy) - half
        ys, xs = np.nonzero(cov > 0.01)
        ys = ys + oy
        xs = xs + ox
        ok = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        if not ok.any():
            continue
        vals = cov[ys[ok] - oy, xs[ok] - ox]
        k = -np.log(1.0 - dark * np.array(tint, np.float32))
        depth.add(ys[ok] * width + xs[ok],
                  (vals[:, None] * k[None, :] * min(texture, 2.0)
                   ).astype(np.float32))


# ---------------------------------------------------------------------------
# wear (PA3)
# ---------------------------------------------------------------------------
class _Wear(object):
    def __init__(self) -> None:
        self.mask: Optional[np.ndarray] = None  # paper coverage in box
        self.box: Optional[Tuple[int, int, int, int]] = None
        self.relief: Optional[np.ndarray] = None
        self.shadow_dy = 0.0  # flatbed cast-shadow offset along y, px
        self.shadow_dark = 0.0
        self.lid_ratio = 0.95  # lid brightness / paper (linear light)
        self.k300 = 1.0  # px per 300-dpi px
        self.geometry: Dict[str, Any] = {"edge": "cut", "edge_side": None,
                                         "folds": [], "holes": []}


def _noise1d(rng, n: int, corr: float) -> np.ndarray:
    """Smooth 1-D standard-normal noise of length n, correlation ~corr px."""
    k = max(int(n / max(corr, 1.0)) + 3, 4)
    g = rng.standard_normal(k)
    x = np.linspace(0, k - 1, n)
    return np.interp(x, np.arange(k), g)


def _fbm1d(rng, n: int, corr: float, octaves: int = 3) -> np.ndarray:
    out = np.zeros(n)
    amp = 1.0
    total = 0.0
    for i in range(octaves):
        out += amp * _noise1d(rng, n, corr / (2 ** i))
        total += amp ** 2
        amp *= 0.5
    return out / math.sqrt(total)


def _wear(m: np.ndarray, entropy: int, width: int, height: int, px: float,
          edge: str, side: str, fold: Optional[str]) -> _Wear:
    wear = _Wear()
    wear.geometry["edge"] = edge
    if edge == "cut" and fold is None:
        return wear
    rng = _rng.generator(entropy, PAPER_STREAM, _K_WEAR)
    # the flatbed lamp lights the sheet from one side along the scan (y)
    # axis: edges cast their shadow away from it, creases catch its light
    lamp = 1.0 if rng.random() < 0.5 else -1.0
    wear.geometry["scan_lamp"] = "bottom" if lamp > 0 else "top"
    if edge != "cut":
        _edge(wear, m, rng, width, height, px, edge, side, lamp)
    if fold is not None:
        _folds(wear, m, rng, width, height, px, fold, lamp)
    return wear


def _edge(wear: _Wear, m: np.ndarray, rng, width: int, height: int,
          px: float, edge: str, side: str, lamp: float) -> None:
    """A torn, perforated or punched edge on ``side``, built as a band
    (along the edge x into the sheet) and turned into place."""
    along = height if side in ("left", "right") else width
    cov, mult, holes, depth_max = _edge_band(rng, along, px, edge)
    band = cov.shape[1]

    def place(a: np.ndarray) -> np.ndarray:
        if side == "left":
            return a
        if side == "right":
            return a[:, ::-1]
        return a.T if side == "top" else a.T[::-1, :]

    box = {"left": (0, 0, band, height),
           "right": (width - band, 0, width, height),
           "top": (0, 0, width, band),
           "bottom": (0, height - band, width, height)}[side]
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] *= place(mult)
    wear.mask = np.ascontiguousarray(place(cov))
    wear.box = box
    wear.shadow_dy = -lamp * rng.uniform(0.12, 0.2) * px
    wear.shadow_dark = rng.uniform(0.2, 0.35)
    wear.lid_ratio = rng.uniform(*_LID_RATIO)
    wear.k300 = px / (300 / 25.4)
    wear.geometry["edge_side"] = side
    if edge == "punched":
        out = []
        for a, b, r in holes:
            x, y = {"left": (b, a), "right": (width - b, a),
                    "top": (a, b), "bottom": (a, height - b)}[side]
            out.append([_r(x), _r(y), _r(r)])
        wear.geometry["holes"] = out
    else:
        key = "torn_edge" if edge == "torn" else "perforated_edge"
        wear.geometry[key] = {"side": side, "max_depth_px": _r(depth_max)}


def _edge_band(rng, n: int, px: float, edge: str):
    """(paper coverage, texture multiplier, holes, max depth) of an edge
    band: rows run along the edge, columns from the edge into the sheet."""
    k300 = px / (300 / 25.4)
    if edge == "punched":
        # loose-leaf (活页) holes: 5.5 mm, 9.5 mm pitch, 6.5 mm in
        pitch, radius, cx = 9.5 * px, 2.75 * px, 6.5 * px
        count = int((n / px - 8.0) // 9.5) + 1
        start = (n - (count - 1) * pitch) / 2.0
        band = int(math.ceil(cx + radius + 3))
        x = np.arange(band, dtype=np.float32)[None, :] + 0.5
        cov = np.ones((n, band), dtype=np.float32)
        holes = []
        for i in range(count):
            cy = start + i * pitch
            r0 = max(int(cy - radius - 3), 0)
            r1 = min(int(cy + radius + 4), n)
            yy = np.arange(r0, r1, dtype=np.float32)[:, None] + 0.5
            d = np.hypot(x - cx, yy - cy)
            cov[r0:r1] = np.minimum(cov[r0:r1],
                                    np.clip(d - radius + 0.5, 0, 1))
            holes.append((cy, cx, radius))
        return cov, np.ones_like(cov), holes, 0.0
    if edge == "torn":
        # spec: |fbm(2-6 px)| * (3-8 px) fibre roughness, plus a slow
        # wander (mm scale) so the tear does not run ruler-straight
        coarse = np.abs(_fbm1d(rng, n, 10.0 * px))
        fine = np.abs(_fbm1d(rng, n, rng.uniform(2.0, 6.0) * k300))
        depth = (0.5 * px + rng.uniform(0.6, 1.6) * px * coarse
                 + rng.uniform(3.0, 8.0) * k300 * fine)
        # 1-3 bites where the tear wandered: 10-40 mm long, 2.5-7 mm deep
        idx = np.arange(n, dtype=np.float64)
        for _ in range(int(rng.integers(1, 4))):
            length = rng.uniform(10.0, 40.0) * px
            t = (idx - rng.uniform(-0.5 * length, n - 0.5 * length)
                 ) / length
            peak = rng.uniform(0.25, 0.75)  # the deepest point
            p = math.log(0.5) / math.log(peak)
            bite = np.sin(math.pi * np.clip(t, 0.0, 1.0) ** p)
            depth += rng.uniform(2.5, 7.0) * px * bite
        depth = np.minimum(depth, 10.5 * px)
    else:
        pitch = 1.0 * px
        y = np.arange(n) + rng.uniform(0, pitch)
        phase = np.mod(y, pitch) / pitch
        tie = np.clip((0.35 - np.abs(phase - 0.5)) * 8.0, 0.0, 1.0)
        bump = rng.uniform(0.15, 0.3, int(n / pitch) + 2) * px
        bumps = bump[(y // pitch).astype(np.int64)]
        depth = (0.9 * px - tie * bumps
                 + 0.4 * k300 * _fbm1d(rng, n, 2.0 * k300))
    band = int(math.ceil(depth.max() + 4))
    x = np.arange(band, dtype=np.float32)[None, :] + 0.5
    cov = np.clip(x - depth[:, None].astype(np.float32) + 0.5, 0, 1)
    # torn fibres show a lighter fringe 1-2 px wide
    fringe = (1.0 + 1.5 * np.abs(_noise1d(rng, n, 3.0))) * k300
    inside = x - depth[:, None]
    light = np.clip(1.0 - inside / fringe[:, None], 0, 1) * (inside > 0)
    lift = 0.045 if edge == "torn" else 0.02
    mult = (1.0 + lift * light).astype(np.float32)
    if edge == "torn":
        # loose fibres, 0.3-1 mm, poking out of the tear into the notch:
        # 40-120 per 100 mm of edge at 30-60 % coverage
        hair = np.zeros_like(cov)
        count = int(rng.uniform(40, 120) * n / px / 100.0)
        for _ in range(count):
            a = rng.uniform(0, n)
            b = float(depth[min(int(a), n - 1)]) + 0.5 * k300
            phi = rng.uniform(-1.05, 1.05)
            length = rng.uniform(0.3, 1.0) * px
            _draw_seg(hair, b, a, b - length * math.cos(phi),
                      a + length * math.sin(phi),
                      rng.uniform(0.5, 0.9) * k300, rng.uniform(0.3, 0.6),
                      0.3 * k300, None)
        cov = np.maximum(cov, hair)
    return cov.astype(np.float32), mult, [], float(depth.max())


def _folds(wear: _Wear, m: np.ndarray, rng, width: int, height: int,
           px: float, fold: str, lamp: float) -> None:
    """Creases of a hand-folded, reopened sheet as a flatbed shows them: a
    dark broken-fibre core, a highlight on the lamp side and a soft dark
    band where the sheet lifts off the glass (spec PA3), plus the relief."""
    k300 = px / (300 / 25.4)
    nominal = [0.5] if fold == "half" else [1 / 3.0, 2 / 3.0]
    first = 1.0 if rng.random() < 0.5 else -1.0  # +1 valley, -1 mountain
    zigzag = rng.random() < 0.5  # tri-fold: Z (alternating) or C
    rh, rw = max(height // 8, 1), max(width // 8, 1)
    relief = np.zeros((rh, rw), dtype=np.float32)
    yy8 = (np.arange(rh, dtype=np.float32)[:, None] + 0.5) * 8
    xx8 = (np.arange(rw, dtype=np.float32)[None, :] + 0.5) * 8
    xs = np.arange(width, dtype=np.float32)
    folds = []
    for i, pos in enumerate(nominal):
        sign = -first if zigzag and i == 1 else first
        yc = pos * height + float(np.clip(rng.normal(0, 4.0), -10, 10)) * px
        angle = math.radians(float(np.clip(rng.normal(0, 0.6), -1.5, 1.5)))
        slope = math.tan(angle)
        st = rng.uniform(0.6, 1.0)  # how well the crease was pressed out
        # linear light near white: core about -8..-15 sRGB levels on
        # average, highlight +3..+5, lift band -2..-4
        core = (0.6 + 0.4 * st) * rng.uniform(0.08, 0.13)
        sc = rng.uniform(0.8, 1.2) * k300
        hi = st * rng.uniform(0.028, 0.046)
        off = lamp * sign * rng.uniform(2.5, 3.5) * k300
        lift = st * rng.uniform(0.02, 0.04)
        sb = rng.uniform(2.0, 4.0) * px
        # pressed harder in places and barely at all in others: the crease
        # varies along its length (+-35-50 % over 5-40 mm, with a few
        # 2-10 mm stretches faded to about 30 %) and wanders a little
        prof = 1.0 + rng.uniform(0.35, 0.5) * _fbm1d(
            rng, width, rng.uniform(5.0, 40.0) * px)
        for _ in range(int(rng.poisson(width / px / 150.0))):
            half = rng.uniform(1.0, 5.0) * px
            gone = np.exp(-0.5 * ((xs - rng.uniform(0, width))
                                  / (0.6 * half)) ** 2)
            prof *= 1.0 - rng.uniform(0.6, 0.75) * gone
        prof = np.clip(prof, 0.2, 1.6).astype(np.float32)
        wander = (rng.uniform(0.3, 0.6) * k300
                  * _noise1d(rng, width, rng.uniform(20.0, 50.0) * px))
        reach = int(abs(off) + 3.5 * sb) + 4
        line = yc - (xs - width / 2.0) * slope + wander.astype(np.float32)
        lo = max(int(line.min()) - reach, 0)
        hi_row = min(int(line.max()) + reach + 1, height)
        if hi_row > lo:
            yy = np.arange(lo, hi_row, dtype=np.float32)[:, None] + 0.5
            d = yy - line[None, :]
            # the lift-off band follows the pressing only loosely
            soft = 0.5 + 0.5 * prof
            shade = (1.0 - (core * prof) * np.exp(-0.5 * (d / sc) ** 2)
                     + (hi * prof) * np.exp(-0.5 * ((d - off) / k300) ** 2)
                     - (lift * soft) * np.exp(
                         -0.5 * ((d + np.sign(off) * sb) / sb) ** 2))
            m[lo:hi_row] *= shade.astype(np.float32)
        # relief: the panels tilt away from the crease (a 0.5-2 mm, w
        # 15-40 mm) rather than stepping
        a = st * rng.uniform(0.5, 2.0)
        w = rng.uniform(15.0, 40.0) * px
        dd = yy8 - (yc - (xx8 - width / 2.0) * slope)
        relief += sign * a * (1.0 - np.exp(-np.abs(dd) / w))
        folds.append({"y": _r(yc), "angle_deg": _r(math.degrees(angle)),
                      "sign": int(sign),
                      "type": "valley" if sign > 0 else "mountain",
                      "strength": _r(st)})
    wear.relief = relief
    wear.geometry["folds"] = folds


def _lid_rgb(base, wear: _Wear) -> np.ndarray:
    """Linear RGB of the scanner lid: the scan effect's model (a neutral,
    faintly cool pad a little darker than the paper's mean level), so a lid
    baked into holes and notches matches the lid band the effect adds
    beside the sheet instead of tone-mapping to a white ribbon."""
    level = float(np.mean([_lin(c) for c in base]))
    lid = level * np.float32(wear.lid_ratio) * np.float32(_LID_TINT)
    return np.minimum(lid, 1.0)


def _backdrop(rgb: np.ndarray, wear: _Wear, base) -> None:
    """Show the flatbed lid in torn notches and holes, darkened by the
    shadow the sheet's edge casts away from the lamp (a 1-2 px line; a
    crescent inside each hole) and a faint contact shadow all round."""
    x0, y0, x1, y1 = wear.box
    mask = wear.mask
    pad = int(math.ceil(abs(wear.shadow_dy))) + 6
    padded = np.pad(mask, pad, mode="edge")
    k = int(math.floor(wear.shadow_dy))
    f = wear.shadow_dy - k
    shifted = ((1 - f) * np.roll(padded, k, axis=0)
               + f * np.roll(padded, k + 1, axis=0))

    def blur(a: np.ndarray, sigma: float) -> np.ndarray:
        im = PIL.Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255)
                                 .astype(np.uint8), "L")
        im = im.filter(PIL.ImageFilter.GaussianBlur(sigma))
        return np.asarray(im, dtype=np.float32) / 255.0

    k300 = wear.k300
    cast = np.clip(blur(shifted, 0.8 * k300) - padded, 0, 1)
    halo = np.clip(blur(padded, 1.2 * k300) - padded, 0, 1)
    shadow = np.clip(cast + 0.5 * halo, 0, 1)[pad:-pad, pad:-pad]
    shade = 1.0 - wear.shadow_dark * shadow
    lid = _lid_rgb(base, wear)
    lid_rgb = _enc_array(lid[None, None, :] * shade[:, :, None])
    region = rgb[y0:y1, x0:x1].astype(np.float32)
    km = mask[:, :, None]
    rgb[y0:y1, x0:x1] = np.clip(region * km + lid_rgb * (1 - km) + 0.5, 0,
                                255).astype(np.uint8)


# ---------------------------------------------------------------------------
# compositing
# ---------------------------------------------------------------------------
_M_LO = 0.5
_M_STEPS = 8192  # LUT steps per unit of m


def _composite(m: np.ndarray, depth: _Depth, base) -> np.ndarray:
    """sRGB uint8 (H, W, 3) of lin(base) * m * exp(-depth)."""
    height, width = m.shape
    lin = np.array([_lin(c) for c in base], dtype=np.float64)
    n = _M_STEPS + 1
    levels = _M_LO + np.arange(n) / _M_STEPS
    lut = np.clip(_enc_array(lin[None, :] * levels[:, None]) + 0.5, 0,
                  255).astype(np.uint8)
    idx = m - _M_LO
    idx *= _M_STEPS
    idx += 0.5
    np.clip(idx, 0, n - 1, out=idx)
    rgb = lut[idx.astype(np.int32)]
    del idx
    if not depth.parts:
        return rgb
    flat_idx = np.concatenate([p[0] for p in depth.parts])
    flat_d = np.concatenate([p[1] for p in depth.parts])
    if len(depth.parts) > 1:
        order = np.argsort(flat_idx, kind="stable")
        flat_idx = flat_idx[order]
        flat_d = flat_d[order]
        uniq, start = np.unique(flat_idx, return_index=True)
        flat_d = np.add.reduceat(flat_d, start, axis=0)
        flat_idx = uniq
    mv = m.ravel()[flat_idx].astype(np.float32)
    enc = _enc_lut()
    out = rgb.reshape(-1, 3)
    for c in range(3):
        v = (lin[c] * mv) * np.exp(-flat_d[:, c])
        q = np.clip(v * 65535.0 + 0.5, 0, 65535).astype(np.int32)
        out[flat_idx, c] = enc[q]
    return rgb

# ---------------------------------------------------------------------------
# bundled label glyphs
# ---------------------------------------------------------------------------
# Outlines of the characters printed labels use (班级姓名学号日期第页主题线索
# 笔记总结, digits, "×=." and the letters of No./Date/Class/Name) from Noto
# Serif SC Regular, (c) 2017-2024 Adobe (http://www.adobe.com/), licensed
# under the SIL Open Font License 1.1 (https://openfontlicense.org); this
# data stays under that licence. Per glyph, little-endian: code point,
# advance and contour count (u16), then per contour its point count (u16)
# and the points as i16 deltas (2*dx + on-curve flag, dy) in 1/1000 em;
# zlib-compressed, base64.
_GLYPH_DATA = """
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
"""

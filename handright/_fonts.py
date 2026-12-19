# coding: utf-8
"""Fonts: picklable font references, glyph rasterisation and caching.

Pillow fonts cannot be pickled, which is what used to force
``Template.release_font_resource()``. A font is now described by a small
picklable *state* (its file path, or its raw bytes when it was loaded from a
file object, plus size/index/encoding) and re-opened lazily in every process
that needs it.
"""
import collections
import hashlib
import io
import os
import threading
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFilter
import PIL.ImageFont

from handright import _text

FreeTypeFont = PIL.ImageFont.FreeTypeFont

# A char that no font maps, so it renders as the .notdef glyph.
_NOTDEF_PROBE = "\U0010FFFD"
# Pixels at least this opaque seed the connected components; fainter
# anti-aliasing fringe pixels are attached to their nearest component.
_COMPONENT_THRESHOLD = 90
_FRINGE_PASSES = 3


class FontState(NamedTuple):
    source: object  # str path or bytes data
    size: int
    index: int
    encoding: str
    layout_engine: Optional[int]

    @property
    def key(self) -> tuple:
        return (_source_key(self.source), self.size, self.index,
                self.encoding)


_source_keys: Dict[int, tuple] = {}


def _source_key(source) -> tuple:
    if isinstance(source, str):
        return ("path", source)
    k = id(source)
    cached = _source_keys.get(k)
    if cached is None or cached[0] is not source:
        digest = hashlib.sha1(source).hexdigest()
        cached = (source, ("sha1", digest))
        _source_keys[k] = cached
    return cached[1]


def font_state(font) -> FontState:
    if not isinstance(font, FreeTypeFont):
        raise TypeError(
            "font must be a FreeType font created by "
            "PIL.ImageFont.truetype(...), got {!r}".format(type(font)))
    path = font.path
    if isinstance(path, (str, os.PathLike)):
        source = os.fspath(path)
    elif isinstance(path, bytes):
        source = os.fsdecode(path)
    else:
        data = getattr(font, "font_bytes", None)
        if data is None:
            raise TypeError("can not recover the data of font {!r}".format(
                font))
        source = bytes(data)
    return FontState(source, int(font.size), int(getattr(font, "index", 0)),
                     getattr(font, "encoding", ""),
                     getattr(font, "layout_engine", None))


def open_font(state: FontState, size: Optional[int] = None) -> FreeTypeFont:
    size = state.size if size is None else size
    key = state.key[:1] + (size,) + state.key[2:]
    with _lock:
        font = _fonts.get(key)
    if font is None:
        source = state.source
        if not isinstance(source, str):
            source = io.BytesIO(source)
        font = PIL.ImageFont.truetype(
            source, size=size, index=state.index, encoding=state.encoding,
            layout_engine=state.layout_engine)
        with _lock:
            _fonts[key] = font
    return font


def remember_font(font: FreeTypeFont) -> FontState:
    """Register a live font object so this process reuses it."""
    state = font_state(font)
    with _lock:
        _fonts.setdefault(state.key, font)
    return state


_lock = threading.RLock()
_fonts: Dict[tuple, FreeTypeFont] = {}


class Component(NamedTuple):
    """A connected piece of a glyph ("pseudo stroke")."""
    mask: np.ndarray  # uint8 alpha crop, zero outside the component
    x0: float  # crop origin relative to the glyph anchor, hi-res px
    y0: float
    cx: float  # bounding box centre relative to the anchor
    cy: float
    area: int


class GlyphBitmap(NamedTuple):
    """A rasterised glyph at hi-res (supersampled) scale.

    Coordinates are relative to the anchor: the pen position on the baseline.
    """
    char: str
    ox: float  # ink box left/top relative to the anchor
    oy: float
    width: int  # ink box size
    height: int
    advance: float  # typographic advance width
    components: Tuple[Component, ...]
    ink: float  # total alpha mass, used for stroke width estimates
    cache: dict  # lazily derived analysis (pen fields, groups, ...)

    @property
    def empty(self) -> bool:
        return not self.components


def _label_runs(binary: np.ndarray) -> Tuple[np.ndarray, int]:
    """8-connected component labelling by run-length union-find."""
    h, w = binary.shape
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = binary
    diff = np.diff(padded, axis=1)
    parent: List[int] = []

    def find(a: int) -> int:
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    rows = []
    prev: List[Tuple[int, int, int]] = []
    for y in range(h):
        starts = np.flatnonzero(diff[y] == 1).tolist()
        ends = np.flatnonzero(diff[y] == -1).tolist()
        cur = []
        j = 0
        for s, e in zip(starts, ends):
            rid = len(parent)
            parent.append(rid)
            # runs [s, e) and [ps, pe) touch (8-connected) if ps <= e and
            # pe >= s
            while j < len(prev) and prev[j][1] < s:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= e:
                ra = find(rid)
                rb = find(prev[k][2])
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
                k += 1
            cur.append((s, e, rid))
        rows.append(cur)
        prev = cur
    labels = np.zeros((h, w), dtype=np.int32)
    roots: Dict[int, int] = {}
    for y, cur in enumerate(rows):
        for s, e, rid in cur:
            r = find(rid)
            lab = roots.get(r)
            if lab is None:
                lab = len(roots) + 1
                roots[r] = lab
            labels[y, s:e] = lab
    return labels, len(roots)


def _attach_fringe(labels: np.ndarray, alpha: np.ndarray) -> None:
    """Give faint anti-aliasing pixels the label of a touching component."""
    for _ in range(_FRINGE_PASSES):
        todo = (labels == 0) & (alpha > 0)
        if not todo.any():
            return
        grown = np.zeros_like(labels)
        grown[1:, :] = np.maximum(grown[1:, :], labels[:-1, :])
        grown[:-1, :] = np.maximum(grown[:-1, :], labels[1:, :])
        grown[:, 1:] = np.maximum(grown[:, 1:], labels[:, :-1])
        grown[:, :-1] = np.maximum(grown[:, :-1], labels[:, 1:])
        labels[todo] = grown[todo]


def rasterize(font: FreeTypeFont, char: str, stroke_radius: int = 0
              ) -> GlyphBitmap:
    """Render ``char`` and split it into connected components.

    ``stroke_radius`` thickens (> 0) or thins (< 0) every stroke by that many
    pixels with a morphological max/min filter.
    """
    advance = float(font.getlength(char))
    left, top, right, bottom = font.getbbox(char, anchor="ls")
    pad = 2
    w = max(right - left, 0) + 2 * pad
    h = max(bottom - top, 0) + 2 * pad
    if right <= left or bottom <= top:
        return GlyphBitmap(char, 0.0, 0.0, 0, 0, advance, (), 0.0, {})
    image = PIL.Image.new("L", (w, h), 0)
    PIL.ImageDraw.Draw(image).text(
        (pad - left, pad - top), char, font=font, fill=255, anchor="ls")
    return bitmap_from_image(char, image, left - pad, top - pad, advance,
                             stroke_radius)


def vary_radius(bitmap: GlyphBitmap, radii: Sequence[int]) -> GlyphBitmap:
    """Thicken individual strokes without changing the cached source."""
    parts = []
    for comp, radius in zip(bitmap.components, radii):
        if not radius:
            parts.append(comp)
            continue
        radius = int(radius)
        pad = max(0, radius)
        mask = PIL.Image.fromarray(np.pad(comp.mask, pad))
        op = (PIL.ImageFilter.MaxFilter if radius > 0
              else PIL.ImageFilter.MinFilter)
        changed = mask.filter(op(2 * abs(radius) + 1))
        if changed.getbbox():
            comp = comp._replace(mask=np.asarray(changed), x0=comp.x0 - pad,
                                 y0=comp.y0 - pad)
        parts.append(comp)
    return bitmap._replace(components=tuple(parts), cache={})


def bitmap_from_image(char: str, image: PIL.Image.Image, x: float, y: float,
                      advance: float, stroke_radius: int = 0) -> GlyphBitmap:
    """Build a glyph from an "L" coverage image placed at ``(x, y)``
    relative to the anchor."""
    if stroke_radius:
        pad = abs(stroke_radius)
        padded = PIL.Image.new("L", (image.width + 2 * pad,
                                     image.height + 2 * pad), 0)
        padded.paste(image, (pad, pad))
        image = padded
        x -= pad
        y -= pad
    if stroke_radius > 0:
        image = image.filter(PIL.ImageFilter.MaxFilter(2 * stroke_radius + 1))
    elif stroke_radius < 0:
        thinned = image.filter(
            PIL.ImageFilter.MinFilter(2 * -stroke_radius + 1))
        if thinned.getbbox() is not None:
            image = thinned
    box = image.getbbox()
    if box is None:
        return GlyphBitmap(char, 0.0, 0.0, 0, 0, advance, (), 0.0, {})
    alpha = np.asarray(image.crop(box), dtype=np.uint8)
    ox = box[0] + x
    oy = box[1] + y
    labels, n = _label_runs(alpha >= _COMPONENT_THRESHOLD)
    if n == 0:
        labels = (alpha > 0).astype(np.int32)
        n = 1
    _attach_fringe(labels, alpha)
    components = []
    for lab in range(1, n + 1):
        ys, xs = np.nonzero(labels == lab)
        if ys.size == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = np.where(labels[y0:y1, x0:x1] == lab,
                        alpha[y0:y1, x0:x1], 0).astype(np.uint8)
        components.append(Component(
            crop, float(ox + x0), float(oy + y0),
            ox + (x0 + x1) / 2.0, oy + (y0 + y1) / 2.0, int(ys.size)))
    ink = float(alpha.sum()) / 255.0
    return GlyphBitmap(char, float(ox), float(oy), alpha.shape[1],
                       alpha.shape[0], advance, tuple(components), ink, {})


class _LRU(object):
    def __init__(self, maxsize: int) -> None:
        self._maxsize = maxsize
        self._data: "collections.OrderedDict" = collections.OrderedDict()

    def get(self, key):
        with _lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key, value) -> None:
        with _lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with _lock:
            self._data.clear()


_glyphs = _LRU(4096)
_coverage: Dict[tuple, Dict[str, bool]] = {}
_notdef: Dict[tuple, Optional[bytes]] = {}


class HandState(NamedTuple):
    """Picklable reference to a :class:`handright.hand.HandProfile`."""
    path: str
    stamp: int  # profile.json mtime, invalidates caches after edits
    size: int  # font size the hand is rendered at
    synthesize: bool = True  # build unseen chars from written components
    reference: Optional[str] = None  # font file guiding component layout

    @property
    def key(self) -> tuple:
        return ("hand", self.path, self.stamp, self.synthesize,
                self.reference)


def _hand(state: HandState):
    from handright.hand.profile import HandProfile
    key = state.key
    with _lock:
        profile = _hands.get(key)
        if profile is not None:
            _hands.move_to_end(key)
    if profile is None:
        profile = HandProfile(state.path)
        with _lock:
            _hands[key] = profile
            while len(_hands) > _MAX_HANDS:  # each holds a synthesis cache
                _hands.popitem(last=False)
    return profile


# Every profile edit changes the key (its stamp), so a long-running server
# would otherwise keep each old version and its synthesis cache.
_MAX_HANDS = 4
_hands: "collections.OrderedDict[tuple, object]" = collections.OrderedDict()


class StyleMetrics(NamedTuple):
    stroke_width: float  # page px at the source's nominal size
    ink_height: float  # typical ideograph ink height / font size
    slant: float  # shear factor, > 0 leans forward


_STYLE_CHARS = "永国中的我是人有大"
_styles: Dict[tuple, Optional[StyleMetrics]] = {}


def style_metrics(state, supersample: int = 2) -> Optional[StyleMetrics]:
    """Measure stroke width, size and slant of a glyph source."""
    key = (state.key, state.size)
    with _lock:
        if key in _styles:
            return _styles[key]
    from handright.hand.profile import _slant, _stroke_width
    result = None
    if isinstance(state, HandState):
        profile = _hand(state)
        stats = profile.stats()
        if stats.get("stroke_width") and stats.get("ink_height"):
            result = StyleMetrics(
                stats["stroke_width"] * state.size / profile.em,
                stats["ink_height"], stats.get("slant") or 0.0)
    else:
        font = open_font(state)
        widths, heights, slants = [], [], []
        for ch in _STYLE_CHARS:
            if not has_glyph(state, ch):
                continue
            probe = _render_probe_image(font, ch)
            if probe is None:
                continue
            alpha = np.asarray(probe, dtype=np.uint8)
            sw = _stroke_width(alpha)
            if sw is not None:
                widths.append(sw)
            sl = _slant(alpha)
            if sl is not None:
                slants.append(sl)
            heights.append(alpha.shape[0] / float(state.size))
        if widths and heights:
            result = StyleMetrics(float(np.median(widths)),
                                  float(np.median(heights)),
                                  float(np.median(slants)) if slants
                                  else 0.0)
    with _lock:
        _styles[key] = result
    return result


def _render_probe_image(font: FreeTypeFont, char: str
                        ) -> Optional[PIL.Image.Image]:
    box = font.getbbox(char, anchor="ls")
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    image = PIL.Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
    PIL.ImageDraw.Draw(image).text((-box[0], -box[1]), char, font=font,
                                   fill=255, anchor="ls")
    bbox = image.getbbox()
    return image.crop(bbox) if bbox else None


def variants(state, char: str) -> int:
    if isinstance(state, HandState):
        return len(_hand(state).glyph_sources(char, state.synthesize,
                                              state.reference))
    return 1


def glyph(state, char: str, supersample: int, stroke_radius: int = 0,
          variant: int = 0) -> GlyphBitmap:
    size = state.size * supersample
    if isinstance(state, HandState):
        key = (state.key, size, char, stroke_radius, variant)
        cached = _glyphs.get(key)
        if cached is None:
            cached = _hand(state).bitmap(char, variant, size, stroke_radius,
                                         state.synthesize, state.reference)
            if not cached.empty and not _text.is_cjk(char):
                cached = _proportional(cached, 0.06 * size)
            _glyphs.put(key, cached)
        return cached
    key = (state.key, size, char, stroke_radius)
    cached = _glyphs.get(key)
    if cached is None:
        cached = rasterize(open_font(state, size), char, stroke_radius)
        _glyphs.put(key, cached)
    return cached


def _proportional(g: GlyphBitmap, bearing: float) -> GlyphBitmap:
    """Hand samples sit in a full em; digits and Latin letters advance by
    their own ink width instead (2 0 2 6 would look typed otherwise)."""
    dx = bearing - g.ox
    parts = tuple(c._replace(x0=c.x0 + dx, cx=c.cx + dx)
                  for c in g.components)
    return g._replace(ox=bearing, advance=g.width + 2.0 * bearing,
                      components=parts, cache={})


def clear_caches() -> None:
    _glyphs.clear()
    with _lock:
        _coverage.clear()
        _notdef.clear()
        _hands.clear()
        _styles.clear()
        _cmaps.clear()


def _cmap(state: FontState) -> Optional[frozenset]:
    """The code points mapped by the font, if fontTools is available."""
    try:
        from fontTools.ttLib import TTCollection, TTFont
    except ImportError:  # pragma: no cover - optional dependency
        return None
    try:
        source = state.source
        if not isinstance(source, str):
            source = io.BytesIO(source)
        if (isinstance(state.source, str)
                and state.source.lower().endswith((".ttc", ".otc"))):
            collection = TTCollection(source, lazy=True)
            try:
                table = collection.fonts[state.index].getBestCmap()
            finally:
                collection.close()
        else:
            tt = TTFont(source, fontNumber=state.index, lazy=True)
            try:
                table = tt.getBestCmap()
            finally:
                tt.close()
        return frozenset(table) if table else None
    except Exception:  # pragma: no cover - unusual font files
        return None


_cmaps: Dict[tuple, Optional[frozenset]] = {}


def has_glyph(state, char: str) -> bool:
    """Whether the font draws ``char`` with a real glyph."""
    if char.isspace():
        return True
    if isinstance(state, HandState):
        return bool(_hand(state).glyph_sources(char, state.synthesize,
                                               state.reference))
    fkey = state.key
    with _lock:
        known = _coverage.setdefault(fkey, {})
        if char in known:
            return known[char]
        if fkey not in _cmaps:
            _cmaps[fkey] = _cmap(state)
        cmap = _cmaps[fkey]
    if cmap is not None:
        # mapped is not enough: some fonts map chars to empty outlines
        result = ord(char) in cmap and _draws_ink(state, char)
    else:
        result = _has_glyph_by_rendering(state, char)
    with _lock:
        known[char] = result
    return result


def _render_probe(font: FreeTypeFont, char: str) -> Optional[bytes]:
    box = font.getbbox(char, anchor="ls")
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    image = PIL.Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
    PIL.ImageDraw.Draw(image).text((-box[0], -box[1]), char, font=font,
                                   fill=255, anchor="ls")
    return repr(box).encode() + image.tobytes()


def _draws_ink(state: FontState, char: str) -> bool:
    if is_blank(char):
        return True
    box = open_font(state, 32).getbbox(char, anchor="ls")
    return box[2] > box[0] and box[3] > box[1]


def is_blank(char: str) -> bool:
    import unicodedata
    return char.isspace() or unicodedata.category(char) in ("Cf", "Zs")


def _has_glyph_by_rendering(state: FontState, char: str) -> bool:
    font = open_font(state, 32)
    fkey = state.key
    with _lock:
        missing = _notdef.get(fkey, False)
    if missing is False:
        missing = _render_probe(font, _NOTDEF_PROBE)
        with _lock:
            _notdef[fkey] = missing
    probe = _render_probe(font, char)
    if probe is None:
        return False
    return probe != missing

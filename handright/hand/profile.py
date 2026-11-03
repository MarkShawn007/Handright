# coding: utf-8
"""A personal handwriting profile: samples of one person's characters.

On disk a profile is a directory::

    my-hand/
      profile.json      # metadata, sample index, statistics, sheet manifests
      glyphs/*.png      # one "L" coverage image per sample (255 = ink)

Every sample is stored relative to an *em square* of ``em`` pixels (the
writing cell the character was written in, 256 px by default) whose
baseline sits at ``baseline * em`` from its top, the same convention CJK
fonts use. A sample keeps its position inside that square, so a comma
written in the lower-left of its cell stays there.
"""
import collections
import datetime
import json
import os
import tempfile
import threading
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

FORMAT = "handright-hand"
VERSION = 1
EM = 256
BASELINE = 0.88

_lock = threading.RLock()


class Sample(NamedTuple):
    char: str
    file: str  # path relative to the profile directory
    box: Tuple[int, int, int, int]  # ink box inside the em square, em px
    source: str  # where it came from, e.g. "sheet:3f2a/r2c5"
    quality: float  # 0..1, higher is better
    added: str  # ISO timestamp


SYNTH_CACHE_BYTES = 64 << 20  # synthesized glyphs kept in memory per profile


class _GlyphCache(object):
    """Glyph tuples by key, the least recently used dropped once their
    pixels pass ``limit`` bytes (a synthesized char takes about 100 KB, so
    a server writing many texts would otherwise grow without end)."""

    def __init__(self, limit: int = SYNTH_CACHE_BYTES) -> None:
        self.limit = int(limit)
        self.bytes = 0
        self._data: "collections.OrderedDict" = collections.OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _size(glyphs: tuple) -> int:
        return 256 + sum(int(g.alpha.nbytes) + 128 for g in glyphs)

    def get(self, key) -> Optional[tuple]:
        with self._lock:
            found = self._data.get(key)
            if found is not None:
                self._data.move_to_end(key)
                return found[0]
            return None

    def put(self, key, glyphs: tuple) -> None:
        size = self._size(glyphs)
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self.bytes -= old[1]
            if size > self.limit:
                return
            self._data[key] = (glyphs, size)
            self.bytes += size
            while self.bytes > self.limit:
                self.bytes -= self._data.popitem(last=False)[1][1]

    def __len__(self) -> int:
        return len(self._data)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def to_alpha(image, invert: Optional[bool] = None) -> np.ndarray:
    """Convert a handwriting crop to ink coverage (uint8, 255 = ink).

    Accepts a Pillow image or array, dark ink on light paper (the usual
    photo/scan) or already an alpha mask. Paper and ink levels are estimated
    from percentiles so uneven exposure still yields a clean 0..255 range.
    """
    if isinstance(image, PIL.Image.Image):
        if image.mode in ("RGBA", "LA"):
            background = PIL.Image.new("RGBA", image.size, "white")
            background.alpha_composite(image.convert("RGBA"))
            image = background
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3:
            arr = arr[..., :3].astype(np.float32) @ np.array(
                [0.299, 0.587, 0.114], dtype=np.float32)
        gray = arr.astype(np.float32)
    if gray.size == 0:
        return gray.astype(np.uint8)
    if invert is None:
        invert = float(np.median(gray)) > 127  # mostly light: dark ink
    if invert:
        gray = 255.0 - gray
    lo = float(np.percentile(gray, 50))  # paper
    hi = float(np.percentile(gray, 99.5))  # ink
    if hi - lo < 16:
        return np.zeros(gray.shape, dtype=np.uint8)
    alpha = (gray - lo) / (hi - lo)
    return np.clip(alpha * 255.0, 0, 255).astype(np.uint8)


class HandProfile(object):
    """Load, edit and save a handwriting profile directory."""

    def __init__(self, path, create: bool = False,
                 name: Optional[str] = None) -> None:
        self.path = os.path.abspath(os.fspath(path))
        meta = os.path.join(self.path, "profile.json")
        if not os.path.exists(meta):
            if not create:
                raise FileNotFoundError(
                    "no handwriting profile at {} (create one with "
                    "HandProfile(path, create=True) or "
                    "'handright hand init')".format(self.path))
            os.makedirs(os.path.join(self.path, "glyphs"), exist_ok=True)
            self._data = {
                "format": FORMAT, "version": VERSION,
                "name": name or os.path.basename(self.path),
                "created": _now(), "updated": _now(),
                "em": EM, "baseline": BASELINE,
                "glyphs": {}, "stats": {}, "sheets": {},
            }
            self.save()
        else:
            with open(meta, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("format") != FORMAT:
                raise ValueError("{} is not a handwriting profile".format(
                    meta))
            if data.get("version", 0) > VERSION:
                raise ValueError("profile version {} is newer than this "
                                 "Handright".format(data["version"]))
            data.setdefault("glyphs", {})
            data.setdefault("stats", {})
            data.setdefault("sheets", {})
            self._data = data
        self._alpha_cache: Dict[str, np.ndarray] = {}
        self._synth_cache = _GlyphCache()

    # -- basic info ---------------------------------------------------------
    @property
    def name(self) -> str:
        return self._data["name"]

    @property
    def em(self) -> int:
        return int(self._data["em"])

    @property
    def baseline(self) -> float:
        return float(self._data["baseline"])

    @property
    def sheets(self) -> Dict[str, dict]:
        """Manifests of generated sample sheets, by sheet id."""
        return self._data["sheets"]

    @property
    def stamp(self) -> int:
        try:
            return os.stat(os.path.join(self.path,
                                        "profile.json")).st_mtime_ns
        except OSError:
            return 0

    def chars(self) -> frozenset:
        return frozenset(c for c, s in self._data["glyphs"].items() if s)

    def samples(self, char: str) -> Tuple[Sample, ...]:
        return tuple(Sample(char, e["file"], tuple(e["box"]),
                            e.get("source", ""), float(e.get("quality", 1)),
                            e.get("added", ""))
                     for e in self._data["glyphs"].get(char, ()))

    def __len__(self) -> int:
        return sum(len(v) for v in self._data["glyphs"].values())

    def __contains__(self, char: str) -> bool:
        return bool(self._data["glyphs"].get(char))

    def __repr__(self) -> str:
        return "HandProfile({!r}, chars={}, samples={})".format(
            self.path, len(self.chars()), len(self))

    # -- samples --------------------------------------------------------------
    def alpha(self, sample: Sample) -> np.ndarray:
        """The sample's coverage crop (uint8, 255 = ink)."""
        cached = self._alpha_cache.get(sample.file)
        if cached is None:
            with PIL.Image.open(os.path.join(self.path, sample.file)) as im:
                cached = np.asarray(im.convert("L"), dtype=np.uint8)
            self._alpha_cache[sample.file] = cached
        return cached

    def add_cell(self, char: str, cell, *, source: str = "",
                 quality: Optional[float] = None, is_alpha: bool = False,
                 save: bool = True) -> Optional[Sample]:
        """Add a character written inside a square cell.

        ``cell`` is the cell interior (Pillow image or array), dark ink on
        light paper unless ``is_alpha``. It is scaled to the em square, so
        the character keeps its position inside the cell. Returns None for
        a blank cell.
        """
        alpha = np.asarray(cell, dtype=np.uint8) if is_alpha \
            else to_alpha(cell)
        if alpha.size == 0 or alpha.max() < 64:
            return None
        image = PIL.Image.fromarray(alpha).resize(
            (self.em, self.em), PIL.Image.Resampling.LANCZOS
            if hasattr(PIL.Image, "Resampling") else PIL.Image.LANCZOS)
        box = image.getbbox()
        if box is None:
            return None
        crop = np.asarray(image.crop(box), dtype=np.uint8)
        return self.add_glyph(char, crop, box, source=source,
                              quality=quality, save=save)

    def add_glyph(self, char: str, alpha, box: Sequence[int], *,
                  source: str = "", quality: Optional[float] = None,
                  save: bool = True) -> Sample:
        """Add a tight ink crop whose top-left corner is at ``box[:2]`` of
        the em square (``box`` in em px; the crop is resized to the box)."""
        if len(char) != 1:
            raise ValueError("char must be a single character")
        alpha = np.asarray(alpha, dtype=np.uint8)
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("empty box")
        image = PIL.Image.fromarray(alpha)
        if image.size != (x1 - x0, y1 - y0):
            image = image.resize((x1 - x0, y1 - y0), PIL.Image.LANCZOS)
        if quality is None:
            quality = estimate_quality(np.asarray(image), (x0, y0, x1, y1),
                                       self.em)
        with _lock:
            entries = self._data["glyphs"].setdefault(char, [])
            n = 0
            while True:
                rel = "glyphs/{:05x}_{}.png".format(ord(char), n)
                if not os.path.exists(os.path.join(self.path, rel)):
                    break
                n += 1
            image.save(os.path.join(self.path, rel))
            entry = {"file": rel, "box": [x0, y0, x1, y1], "source": source,
                     "quality": round(float(quality), 3), "added": _now()}
            entries.append(entry)
        if save:
            self.save()
        return self.samples(char)[-1]

    def remove(self, char: str, index: Optional[int] = None,
               save: bool = True) -> int:
        """Remove one sample (or all samples of ``char``). Returns count."""
        with _lock:
            entries = self._data["glyphs"].get(char, [])
            doomed = entries if index is None else [entries[index]]
            for e in doomed:
                try:
                    os.remove(os.path.join(self.path, e["file"]))
                except OSError:
                    pass
                self._alpha_cache.pop(e["file"], None)
            if index is None:
                self._data["glyphs"].pop(char, None)
            else:
                del entries[index]
                if not entries:
                    self._data["glyphs"].pop(char, None)
        if save:
            self.save()
        return len(doomed)

    def habits(self) -> dict:
        """Layout habits learned from written sentences (see
        :mod:`handright.hand.habits`); empty when none were learned."""
        return dict(self._data.get("habits") or {})

    def raw_habits_weight(self) -> int:
        return int(self._data.get("habits_weight") or 0)

    def set_habits(self, habits: Optional[dict], weight: int = 0,
                   save: bool = True) -> None:
        if habits:
            self._data["habits"] = dict(habits)
            self._data["habits_weight"] = int(weight)
        else:
            self._data.pop("habits", None)
            self._data.pop("habits_weight", None)
        if save:
            self.save()

    def add_sheet(self, sheet_id: str, manifest: dict,
                  save: bool = True) -> None:
        self._data["sheets"][sheet_id] = manifest
        if save:
            self.save()

    def save(self) -> None:
        with _lock:
            self._data["updated"] = _now()
            self._data["stats"] = (compute_stats(self)
                                   if self._data.get("glyphs") else {})
            fd, tmp = tempfile.mkstemp(dir=self.path, suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=1,
                          sort_keys=True)
            os.replace(tmp, os.path.join(self.path, "profile.json"))

    # -- synthesis ------------------------------------------------------------
    def synthesized(self, char: str, reference: Optional[str] = None
                    ) -> tuple:
        """Glyphs for a char the writer never wrote, assembled from the
        components they did write (see :mod:`handright.hand.synth`).

        Returns a tuple of ``SynthGlyph(alpha, box, sources, score)``, empty
        when the char cannot be built from this profile.
        """
        key = (char, reference, self.stamp)
        cached = self._synth_cache.get(key)
        if cached is None:
            try:
                from handright.hand import synth
            except ImportError:  # pragma: no cover - module not built yet
                return ()
            cached = tuple(synth.synthesize(self, char, reference=reference))
            self._synth_cache.put(key, cached)
        return cached

    def glyph_sources(self, char: str, synthesize: bool = False,
                      reference: Optional[str] = None) -> tuple:
        """(alpha, box) pairs usable for ``char``: real samples, or
        synthesized ones when there are none and ``synthesize`` is set."""
        samples = self.samples(char)
        if samples:
            return tuple((self.alpha(s), s.box) for s in samples)
        if synthesize:
            return tuple((g.alpha, g.box) for g in
                         self.synthesized(char, reference))
        return ()

    # -- rendering ------------------------------------------------------------
    def stats(self) -> dict:
        return dict(self._data.get("stats") or {})

    def state(self, size: int, synthesize: bool = True,
              reference: Optional[str] = None):
        """Picklable reference used by the rendering engine."""
        from handright._fonts import HandState
        return HandState(self.path, self.stamp, int(size), bool(synthesize),
                         reference)

    def bitmap(self, char: str, variant: int, size: int,
               stroke_radius: int = 0, synthesize: bool = False,
               reference: Optional[str] = None):
        """A :class:`handright._fonts.GlyphBitmap` of a sample rendered so
        that the em square is ``size`` pixels."""
        from handright._fonts import GlyphBitmap, bitmap_from_image
        sources = self.glyph_sources(char, synthesize, reference)
        if not sources:
            return GlyphBitmap(char, 0.0, 0.0, 0, 0, float(size), (), 0.0,
                               {})
        alpha, box = sources[variant % len(sources)]
        scale = size / float(self.em)
        x0, y0, x1, y1 = box
        w = max(int(round((x1 - x0) * scale)), 1)
        h = max(int(round((y1 - y0) * scale)), 1)
        image = PIL.Image.fromarray(alpha).resize((w, h), PIL.Image.LANCZOS)
        ox = x0 * scale
        oy = (y0 - self.baseline * self.em) * scale
        return bitmap_from_image(char, image, ox, oy, float(size),
                                 stroke_radius)

    # -- review ---------------------------------------------------------------
    def contact_sheet(self, chars: Optional[Iterable[str]] = None,
                      cell: int = 96, cols: int = 12,
                      font: Optional[str] = None) -> PIL.Image.Image:
        """A grid of every sample labelled ``char#index`` for visual review
        (by a person or a multimodal agent)."""
        items: List[Tuple[str, int, Sample]] = []
        for ch in (sorted(self.chars()) if chars is None else chars):
            for i, s in enumerate(self.samples(ch)):
                items.append((ch, i, s))
        rows = max((len(items) + cols - 1) // cols, 1)
        label_h = max(cell // 5, 12)
        sheet = PIL.Image.new("RGB", (cols * cell, rows * (cell + label_h)),
                              "white")
        draw = PIL.ImageDraw.Draw(sheet)
        label_font = None
        if font is None:
            try:  # a CJK font lets the sheet show the char itself
                from handright.fontfinder import default_font
                font = default_font(prefer_handwriting=False)
            except Exception:
                font = None
        if font:
            try:
                label_font = PIL.ImageFont.truetype(font, label_h - 2)
            except OSError:
                label_font = None
        if label_font is None:
            label_font = PIL.ImageFont.load_default()
        from handright import _fonts as _font_mod
        for k, (ch, i, s) in enumerate(items):
            col, row = k % cols, k // cols
            x, y = col * cell, row * (cell + label_h)
            em = PIL.Image.new("L", (self.em, self.em), 0)
            em.paste(PIL.Image.fromarray(self.alpha(s)), tuple(s.box[:2]))
            em = em.resize((cell - 4, cell - 4), PIL.Image.LANCZOS)
            ink = PIL.Image.new("RGB", em.size, (20, 30, 80))
            sheet.paste(ink, (x + 2, y + 2), em)
            draw.rectangle([x, y, x + cell - 1, y + cell - 1],
                           outline=(220, 220, 220))
            base = y + 2 + int(self.baseline * (cell - 4))
            draw.line([x + 2, base, x + cell - 3, base], fill=(255, 200, 200))
            label = "U+{:04X}#{}".format(ord(ch), i)
            if isinstance(label_font, PIL.ImageFont.FreeTypeFont):
                if _font_mod.has_glyph(_font_mod.font_state(label_font), ch):
                    label = "{} {}#{}".format(ch, label, i)
            draw.text((x + 3, y + cell), label, fill=(90, 90, 90),
                      font=label_font)
        return sheet


def estimate_quality(alpha: np.ndarray, box: Sequence[int], em: int
                     ) -> float:
    """Heuristic 0..1 score: penalise tiny, faint, clipped or blobby ink."""
    alpha = np.asarray(alpha, dtype=np.float32) / 255.0
    if alpha.size == 0:
        return 0.0
    x0, y0, x1, y1 = box
    score = 1.0
    extent = max(x1 - x0, y1 - y0) / float(em)
    if extent < 0.25:
        score -= 0.3  # very small (fine for punctuation)
    if x0 <= 1 or y0 <= 1 or x1 >= em - 1 or y1 >= em - 1:
        score -= 0.3  # touches the cell edge: probably clipped
    solid = alpha[alpha > 0.1]
    if solid.size and float(solid.mean()) < 0.45:
        score -= 0.2  # faint / blurry
    coverage = float((alpha > 0.5).mean())
    if coverage > 0.6:
        score -= 0.3  # a blot rather than strokes
    return max(0.0, min(1.0, score))


def _stroke_width(alpha: np.ndarray) -> Optional[float]:
    mask = alpha > 127
    area = int(mask.sum())
    if area < 20:
        return None
    edge = mask.copy()
    edge[1:-1, 1:-1] &= ~(mask[:-2, 1:-1] & mask[2:, 1:-1]
                          & mask[1:-1, :-2] & mask[1:-1, 2:])
    perimeter = int(edge.sum())
    if perimeter == 0:
        return None
    return 2.0 * area / perimeter


def _slant(alpha: np.ndarray) -> Optional[float]:
    w = alpha.astype(np.float64)
    total = w.sum()
    if total <= 0:
        return None
    ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    mx = (w * xs).sum() / total
    my = (w * ys).sum() / total
    mu11 = (w * (xs - mx) * (ys - my)).sum() / total
    mu02 = (w * (ys - my) ** 2).sum() / total
    if mu02 <= 0:
        return None
    return float(-mu11 / mu02)  # > 0: leans right (forward)


def compute_stats(profile: HandProfile) -> dict:
    """Measure the writer's habits from all samples."""
    widths, slants, heights, ratios = [], [], [], []
    from handright._text import CJK_PUNCTUATION, is_cjk
    n = 0
    for ch in profile.chars():
        for s in profile.samples(ch):
            n += 1
            a = profile.alpha(s)
            sw = _stroke_width(a)
            if sw is not None:
                widths.append(sw)
            if is_cjk(ch) and ch not in CJK_PUNCTUATION:
                sl = _slant(a)
                if sl is not None:
                    slants.append(sl)
                x0, y0, x1, y1 = s.box
                heights.append((y1 - y0) / float(profile.em))
                ratios.append((x1 - x0) / max(float(y1 - y0), 1.0))

    def med(values):
        return round(float(np.median(values)), 4) if values else None

    return {
        "chars": len(profile.chars()), "samples": n,
        "stroke_width": med(widths),  # em px
        "slant": med(slants),
        "ink_height": med(heights),  # fraction of em
        "aspect": med(ratios),
    }

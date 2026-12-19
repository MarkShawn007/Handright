# coding: utf-8
"""Layout: turn text into per-page glyph placements.

Layout runs in the calling process and owns every decision about a glyph as
a whole: where it goes, its size, aspect, rotation, slant, the rise of its
horizontal strokes and its ink density. The renderer only adds variation
*inside* glyphs (strokes, elastic bending), page by page, possibly in other
processes.

The writer model follows ``docs/dev/realism-spec.md`` (LY1-LY8): one writer
per document, one speed/fatigue state driving every knob, correlated (slow,
per clause) plus white variation, a baseline model that differs on blank,
ruled and grid paper, margin creep, a gap table between character classes,
and human line ends (hanging punctuation, squeezing the last characters).
"""
import math
import warnings
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from handright import _analysis
from handright import _fonts
from handright import _text
from handright import styles as _styles
from handright._exceptions import LayoutError, MissingGlyphWarning
from handright._rng import LAYOUT_STREAM, generator
from handright._writer import AR1, habit_entropy, pen as _pen, writer

try:
    from handright import _marks
except ImportError:  # pragma: no cover - module built separately
    _marks = None

STRUCK = 1  # glyph is a slip of the pen that gets crossed out
MARK = 2  # procedural punctuation, drawn by handright._marks
SCRIBBLE = 4  # cross out by scribbling over it instead of a line
CARET = 8  # insertion mark ∧ (x, y: gap position on the baseline)
PARTIAL = 16  # only the first (flags >> 8) components are drawn
OVERLAY = 32  # retraced on top of the previous glyph


class Placement(NamedTuple):
    font: int  # index into the template's glyph sources
    char: str
    x: float  # anchor (pen position on the baseline), page px
    y: float
    scale: float  # horizontal scale (marks: the line's ink height in px)
    rotation: float  # glyph rotation in radians (> 0 counter-clockwise)
    mess: float  # multiplier for the renderer's inner variation
    flags: int
    variant: int = 0  # which sample of a hand-written char
    stretch: float = 1.0  # vertical scale / horizontal scale (marks: slot
    #                       width / ink height)
    density: float = 1.0  # ink density multiplier of the whole glyph
    slant: float = 0.0  # x-shear: lean of vertical strokes
    rise: float = 0.0  # y-shear: rise of horizontal strokes
    form: int = 0  # which of the writer's personal forms of the char


class PageDraft(NamedTuple):
    num: int
    template: int
    glyphs: Tuple[Placement, ...]


class _Metrics(NamedTuple):
    ink_left: float  # page px at scale 1, relative to the anchor
    ink_top: float
    ink_width: float
    ink_height: float
    advance: float
    empty: bool
    complexity: float


# character classes for spacing
_CJK = 0
_LATIN = 1
_DIGIT = 2
_COMMA = 3  # ，。、．
_STOP = 4  # ：；？！
_OPEN = 5  # “（《
_CLOSE = 6  # ”）》
_OTHER = 7
_DASH = 8  # —— and …… (two cells)

_COMMAS = frozenset("，。、．,.")
_STOPS = frozenset("：；？！:;?!")
_OPENS = frozenset("“‘（《〈【〔「『［｛([{<")
_CLOSES = frozenset("”’）》〉】〕」』］｝)]}>")

# gap between classes, in units of the ink height h (spec LY7)
_GAPS = {
    (_CJK, _COMMA): 0.02, (_LATIN, _COMMA): 0.02, (_DIGIT, _COMMA): 0.02,
    (_COMMA, _CJK): 0.10, (_STOP, _CJK): 0.14,
    (_CJK, _LATIN): 0.12, (_LATIN, _CJK): 0.12,
    (_CJK, _DIGIT): 0.12, (_DIGIT, _CJK): 0.12,
    (_CLOSE, _CJK): 0.10, (_CJK, _OPEN): 0.10,
    (_OPEN, _CJK): 0.02, (_CJK, _CLOSE): 0.02,
    (_DIGIT, _DIGIT): 0.0, (_CJK, _STOP): 0.03,
}
# width of procedural punctuation slots, x h
_SLOTS = {_COMMA: 0.42, _STOP: 0.45, _OPEN: 0.42, _CLOSE: 0.42}
_REFERENCE_CHARS = "国中口永田MH"
_BASELINE_GAP = 0.04  # gap between a line's characters and its ruling
_TOUCH = -0.02  # deepest ink-to-ink overlap of neighbours, x h


def _latin(char: str) -> bool:
    """A Latin letter, a digit or ASCII punctuation (a word-space side)."""
    return (_classify(char) in (_LATIN, _DIGIT)
            or (ord(char) < 128 and not char.isspace()))


def _classify(char: str) -> int:
    if char in _COMMAS:
        return _COMMA
    if char in _STOPS:
        return _STOP
    if char in _OPENS:
        return _OPEN
    if char in _CLOSES:
        return _CLOSE
    if char.isdigit():
        return _DIGIT
    if _text.is_cjk(char) and char not in _text.CJK_PUNCTUATION:
        return _CJK
    if _text.is_word_char(char):
        return _LATIN
    return _OTHER


class _Item(object):
    """One glyph ready to be put on a line."""
    __slots__ = ("font", "char", "metrics", "sx", "sy", "kind", "rotated",
                 "shifted", "extent", "flags", "variant", "mark", "rotation",
                 "slant", "rise", "density", "mess", "gap", "dy", "mess_dv",
                 "retrace", "insert", "form", "pos", "word_start")

    def __init__(self, **kw) -> None:
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class _FontInfo(NamedTuple):
    state: object  # FontState or HandState
    size: int
    ref_top: float  # ink top of a reference ideograph (negative: above)
    ref_bottom: float
    stroke_radius: int
    factor: float  # size factor matching this source to the others
    cal: Optional[_analysis.Calibration]
    hand: bool


class _Context(object):
    """Per-template state shared by all pages laid out with it."""

    def __init__(self, tpl, index: int) -> None:
        self.tpl = tpl
        self.index = index
        self.size = tpl.font_size
        self.ss = tpl.supersample
        self.fonts = [self._font_info(s, adjust) for s, adjust
                      in zip(tpl.font_states, tpl.font_adjust)]
        n_hand, n_primary, n_fallback = tpl.font_tiers
        self.tiers = (tuple(range(n_hand)),
                      tuple(range(n_hand, n_hand + n_primary)),
                      tuple(range(n_hand + n_primary,
                                  n_hand + n_primary + n_fallback)))
        self.default = (self.tiers[1] or self.tiers[0])[:1]
        self._choices: Dict[str, Tuple[int, ...]] = {}
        self._metrics: Dict[Tuple[int, str, int], _Metrics] = {}
        self._last_variant: Dict[Tuple[int, str], int] = {}
        self.persona = tpl.persona_entropy
        self.missing: List[str] = []
        ref = next((f.cal for f in self.fonts if f.cal is not None), None)
        self.h = ref.h if ref is not None else 0.75 * self.size
        self.style = tpl.style
        knob = lambda k: _styles.value(tpl.style, k)  # noqa: E731
        self.knob = knob
        lo, hi = knob("char_gap_lo"), knob("char_gap_hi")
        self.gap_range = (lo, hi)
        self.paper = ("grid" if tpl.layout == "grid"
                      else "ruled" if tpl.align == "bottom" else "blank")
        pen_name = tpl.pen if tpl.pen != "font" else "ballpoint"
        self.pen_hw = _pen(pen_name, tpl.pen_width, tpl.dpi).width / 2.0
        self.marks = (_marks is not None and tpl.procedural_punctuation
                      and not tpl.vertical)

    def _font_info(self, state, adjust) -> _FontInfo:
        radius, factor, _ = adjust
        hand = isinstance(state, _fonts.HandState)
        cal = _analysis.calibrate(state, self.ss)
        if cal is not None:
            return _FontInfo(state, state.size, cal.bottom - cal.h,
                             cal.bottom, radius, factor, cal, hand)
        for ch in _REFERENCE_CHARS:
            if _fonts.has_glyph(state, ch):
                g = _fonts.glyph(state, ch, self.ss)
                if not g.empty:
                    return _FontInfo(state, state.size, g.oy / self.ss,
                                     (g.oy + g.height) / self.ss, radius,
                                     factor, None, hand)
        return _FontInfo(state, state.size, -0.85 * state.size,
                         0.1 * state.size, radius, factor, None, hand)

    def choices(self, char: str) -> Tuple[int, ...]:
        """Sources that can draw ``char``: the hand if it has the char,
        else every primary font that has it, else the first fallback."""
        found = self._choices.get(char)
        if found is None:
            hand, primary, fallback = self.tiers
            found = ()
            for tier in (hand, primary):
                found = tuple(i for i in tier
                              if _fonts.has_glyph(self.fonts[i].state, char))
                if found:
                    break
            if not found:
                found = tuple(i for i in fallback
                              if _fonts.has_glyph(self.fonts[i].state,
                                                  char))[:1]
            if not found:
                self.missing.append(char)
                found = self.default
            self._choices[char] = found
        return found

    def has(self, font: int, char: str) -> bool:
        return _fonts.has_glyph(self.fonts[font].state, char)

    def variant(self, font: int, char: str, rng) -> int:
        """Pick a sample of a hand-written char, avoiding the one used last
        time so neighbouring repeats look different."""
        n = _fonts.variants(self.fonts[font].state, char)
        if n <= 1:
            return 0
        key = (font, char)
        last = self._last_variant.get(key)
        v = int(rng.integers(n - 1 if last is not None else n))
        if last is not None and v >= last:
            v += 1
        self._last_variant[key] = v
        return v

    def metrics(self, font: int, char: str, variant: int = 0) -> _Metrics:
        key = (font, char, variant)
        m = self._metrics.get(key)
        if m is None:
            info = self.fonts[font]
            g = _fonts.glyph(info.state, char, self.ss, info.stroke_radius,
                             variant)
            ss = float(self.ss)
            hw = (info.cal.hw if info.cal is not None else 0.04 * self.size)
            c = _analysis.complexity(g, hw * ss, info.size * ss)
            m = _Metrics(g.ox / ss, g.oy / ss, g.width / ss, g.height / ss,
                         g.advance / ss, g.empty, c)
            self._metrics[key] = m
        return m

    def habit(self, char: str) -> float:
        """Persona: persistent size habit of a character (scale factor)."""
        if self.persona is None:
            return 1.0
        strength = self.tpl.persona_strength
        rng = generator(self.persona, 7, ord(char[0]))
        return float(np.exp(rng.normal(0.0, 0.04 * strength)))


def check_template(tpl) -> None:
    width, height = tpl.size
    size = tpl.font_size
    ls = tpl.line_spacing
    if tpl.vertical:
        if width < tpl.left_margin + ls + tpl.right_margin:
            raise LayoutError(
                "for (width < left_margin + line_spacing + right_margin)")
        if height < tpl.top_margin + size + tpl.bottom_margin:
            raise LayoutError(
                "for (height < top_margin + font.size + bottom_margin)")
    else:
        if height < tpl.top_margin + ls + tpl.bottom_margin:
            raise LayoutError(
                "for (height < top_margin + line_spacing + bottom_margin)")
        if width < tpl.left_margin + size + tpl.right_margin:
            raise LayoutError(
                "for (width < left_margin + font.size + right_margin)")
    if size > ls:
        raise LayoutError("for (font.size > line_spacing)")
    if tpl.word_spacing <= -size // 2:
        raise LayoutError("for (word_spacing <= -font.size // 2)")


class _Cursor(object):
    __slots__ = ("pos", "sub", "fresh_line", "paragraph_start", "signoff")

    def __init__(self) -> None:
        self.pos = 0  # token index
        self.sub = 0  # index inside a WORD token that was split
        self.fresh_line = False  # line started by wrapping
        self.paragraph_start = True
        self.signoff = False  # the line goes on a sign-off too long for one


class _State(object):
    """The writer's correlated state, carried from glyph to glyph."""

    def __init__(self) -> None:
        self.size = AR1(0.97)
        self.gap = AR1(0.97)
        self.rot = AR1(0.97)
        self.sloppy = AR1(0.97)
        self.speed = AR1(0.95)
        self.ink = AR1(0.995)
        self.fast_size = 0.0
        self.fast_gap = 0.0
        self.n_eff = 0.0
        self.glyphs = 0


class _Layouter(object):
    def __init__(self, text: str, templates: Sequence, entropy: int) -> None:
        self.tokens = _text.normalize_punctuation(_text.tokenize(text))
        if any(t.word_gap > 0 for t in templates):
            self.tokens = _text.mark_words(self.tokens)
        self.contexts = [_Context(t, i) for i, t in enumerate(templates)]
        self.rng = generator(entropy, LAYOUT_STREAM)
        self.writer = writer(habit_entropy(templates[0], entropy))
        self.state = _State()
        pool = [ch for ch in _text.iter_visible_chars(text)
                if _text.is_cjk(ch) and ch not in _text.CJK_PUNCTUATION]
        self.typo_pool = pool
        self.page_line = 0
        self.crng = generator(entropy, 6)  # corrections
        self.last_char = None
        self.last_form = 0
        self.run = 0
        self.chars = 0
        self.last_correction = -10 ** 9
        self.page_corrections = 0

    # -- random helpers ---------------------------------------------------
    def gauss(self, mu: float, sigma: float) -> float:
        if sigma <= 0:
            return mu
        return float(self.rng.normal(mu, sigma))

    # -- writer state -----------------------------------------------------
    def _progress(self, ctx: _Context) -> float:
        n = max(ctx.knob("fatigue_length"), 1.0)
        return 1.0 - math.exp(-self.state.n_eff / n)

    def _reset(self, factor: float, ctx: _Context) -> None:
        """Rest (paragraph or page): scale the fatigue progress."""
        p = self._progress(ctx) * factor
        n = max(ctx.knob("fatigue_length"), 1.0)
        self.state.n_eff = -n * math.log(max(1.0 - p, 1e-9))
        self.state.size.value *= 0.7
        self.state.rot.value *= 0.7

    def _speed(self, ctx: _Context) -> float:
        """Speed above the style's baseline (dv)."""
        tpl = ctx.tpl
        jitter = self.state.speed.step(self.rng, 0.04)
        return tpl.fatigue * self._progress(ctx) + jitter

    def _clause(self, char: str) -> None:
        """Clause boundary: fast size/gap state moves on."""
        s = self.state
        s.fast_size = 0.5 * s.fast_size + float(self.rng.normal(0.0, 0.866))
        s.fast_gap = 0.5 * s.fast_gap + float(self.rng.normal(0.0, 0.866))

    # -- pages ------------------------------------------------------------
    def pages(self) -> Iterator[PageDraft]:
        cursor = _Cursor()
        num = 0
        try:
            while cursor.pos < len(self.tokens):
                if num and all(t.kind in (_text.NEWLINE, _text.SPACE,
                                          _text.PAGEBREAK)
                               for t in self.tokens[cursor.pos:]):
                    break  # only blank lines left: no empty trailing page
                ctx = self.contexts[num % len(self.contexts)]
                check_template(ctx.tpl)
                if num:
                    self._reset(0.9, ctx)
                glyphs: List[Placement] = []
                self.page_corrections = 0
                self._fill_page(ctx, cursor, glyphs)
                yield PageDraft(num, ctx.index, tuple(glyphs))
                num += 1
        finally:
            self._warn_missing()

    def _warn_missing(self) -> None:
        missing = []
        for ctx in self.contexts:
            missing.extend(c for c in ctx.missing if c not in missing)
        if missing:
            warnings.warn(
                "no font has a glyph for {}; add a font with these "
                "characters to fallback_fonts".format(
                    "".join(sorted(set(missing)))),
                MissingGlyphWarning, stacklevel=4)

    def _fill_page(self, ctx: _Context, cursor: _Cursor,
                   out: List[Placement]) -> None:
        tpl = ctx.tpl
        width, height = tpl.size
        line = 0
        offset = 0.0  # accumulated paragraph spacing
        ls = tpl.line_spacing
        placed_any = False
        page = _PageState(self, ctx)
        while cursor.pos < len(self.tokens):
            if tpl.vertical:
                center = width - tpl.right_margin - offset - (line + 0.5) * ls
                if center - ls / 2.0 < tpl.left_margin - 1e-6:
                    break
                lo, hi = float(tpl.top_margin), float(height
                                                      - tpl.bottom_margin)
                ruling = center
            else:
                ruling = tpl.top_margin + offset + (line + 1) * ls
                if ruling > height - tpl.bottom_margin + 1e-6:
                    break
                lo, hi = float(tpl.left_margin), float(width
                                                       - tpl.right_margin)
            result = self._fill_line(ctx, cursor, out, page, line, ruling, lo,
                                     hi, force=not placed_any)
            placed_any = True
            line += 1
            if result == "paragraph":
                offset += tpl.paragraph_spacing
                self._reset(0.93, ctx)
            elif result == "page":
                return

    # -- lines ------------------------------------------------------------
    def _fill_line(self, ctx: _Context, cursor: _Cursor,
                   out: List[Placement], page: "_PageState", index: int,
                   ruling: float, lo: float, hi: float, force: bool) -> str:
        """Fill one line. Returns "wrap", "paragraph", "page" or "end"."""
        tpl = ctx.tpl
        tokens = self.tokens
        grid = tpl.layout == "grid"
        line = _Line(self, ctx, page, index, ruling, lo, hi)
        if cursor.paragraph_start and not tpl.vertical:
            # a line opening with a long run of blanks is a sign-off or a
            # date (落款): writers right-align it instead of typing blanks
            j = cursor.pos
            blanks = 0.0
            while j < len(tokens) and tokens[j].kind == _text.SPACE:
                blanks += 1.0 if tokens[j].text in (
                    _text.IDEOGRAPHIC_SPACE, _text.TAB) else 0.5
                j += 1
            if blanks >= 4 and j < len(tokens) and tokens[j].kind in (
                    _text.CHAR, _text.WORD):
                cursor.pos = j
                line.align_right = True
        elif cursor.signoff and not tpl.vertical:
            line.align_right = True  # the rest of a sign-off: right too
        if line.align_right:
            line.keep_whole(lo, tpl.size[0], tpl.right_margin)
        if cursor.paragraph_start and tpl.paragraph_indent \
                and not line.align_right:
            line.u += tpl.paragraph_indent
        cursor.paragraph_start = False
        cursor.signoff = False
        while cursor.pos < len(tokens):
            token = tokens[cursor.pos]
            kind = token.kind
            if kind == _text.NEWLINE:
                cursor.pos += 1
                cursor.fresh_line = False
                cursor.paragraph_start = True
                line.align_end()
                line.flush(out)
                return "paragraph"
            if kind == _text.PAGEBREAK:
                cursor.pos += 1
                cursor.fresh_line = False
                cursor.paragraph_start = True
                line.align_end()
                line.flush(out)
                return "page"
            if kind == _text.BOUNDARY:
                cursor.pos += 1
                line.word_break = True
                continue
            if kind == _text.SPACE:
                if cursor.fresh_line and not line.items:
                    cursor.pos += 1  # no blanks at the start of a wrapped line
                    continue
                advance = self._space(ctx, token.text, grid,
                                      self._between_latin(line, cursor.pos))
                if line.align_right and line.items:
                    # a blank inside a sign-off (学生：李明　2026年…): the
                    # place to break it if it must be, and never a reason
                    line.breaks.append((len(line.items), cursor.pos + 1))
                    if line.u + advance > line.reach + 1e-6:
                        cursor.pos += 1
                        continue
                if line.u + advance > line.reach + 1e-6:
                    cursor.pos += 1
                    if not line.items:
                        continue  # blanks wider than the line: drop them
                    cursor.fresh_line = True
                    line.flush(out)
                    return "wrap"
                line.space(advance)
                cursor.pos += 1
                continue
            if kind == _text.CHAR:
                text = token.text
                width = 1
                pair = None
                if (text in ("—", "…") and cursor.pos + 1 < len(tokens)
                        and tokens[cursor.pos + 1].text == text):
                    if ctx.marks:
                        width = 2  # —— and …… are one two-cell mark
                    else:
                        pair = text  # two glyphs that must stay together
                item = self._char_item(ctx, text, width=width)
                item.pos = cursor.pos
                if width == 2:
                    item.char = text * 2  # one mark standing for the pair
                if pair is not None:
                    second = self._char_item(ctx, pair)
                    if (line.items and not line.fits(
                            item, extra=line.gap(second) + second.extent)):
                        cursor.fresh_line = True
                        line.flush(out)
                        return "wrap"
                    line.add(item)
                    line.add(second)
                    cursor.pos += 2
                    force = False
                    continue
                if not line.fits(item):
                    if not line.items:
                        # an empty line takes the glyph whatever its width;
                        # leading blanks that filled the line go first
                        line.u = min(line.u, line.start)
                    elif line.align_right:
                        self._break_signoff(line, cursor)
                        line.flush(out)
                        return "wrap"
                    elif self._line_end(ctx, cursor, line, item):
                        pass  # hung or squeezed into this line
                    elif (text in tpl.end_chars
                          and self._carry(ctx, line, cursor)):
                        # kinsoku: the previous char comes along so the
                        # punctuation never starts a line
                        cursor.fresh_line = True
                        line.flush(out)
                        return "wrap"
                    elif text not in tpl.end_chars:
                        self._carry_opening(ctx, line, cursor)
                        cursor.fresh_line = True
                        line.flush(out)
                        return "wrap"
                elif (text in tpl.start_chars and line.items
                      and not line.fits(item, extra=self._next_width(
                          ctx, line, cursor.pos + 1))):
                    cursor.fresh_line = True
                    line.flush(out)
                    return "wrap"
                self.chars += 1
                if not self._correct(ctx, line, item, cursor):
                    line.add(item)
                cursor.pos += width
                if item.kind in (_COMMA, _STOP, _CLOSE) or self.rng.random() \
                        < 1.0 / 6.0:
                    self._clause(text)
                force = False
                continue
            # WORD
            letters = self._word_items(ctx, token.text)
            rest = letters[cursor.sub:]
            if (not line.items and line.u > line.start
                    and not line.fits_span(line.span(rest))
                    and line.span(rest) <= line.reach - line.start):
                line.u = line.start  # blanks must not split a word
            only_openers = all(it.char in tpl.start_chars
                               for it, _ in line.items)
            if (line.items and not only_openers
                    and not line.fits_span(line.span(rest))):
                if line.align_right:
                    self._break_signoff(line, cursor)
                else:
                    self._carry_opening(ctx, line, cursor)
                    cursor.fresh_line = True
                line.flush(out)
                return "wrap"
            placed = 0
            for item in rest:
                if (not line.fits(item, inside_word=placed > 0)
                        and (placed or line.items)):
                    break
                item.word_start = (cursor.pos, cursor.sub + placed)
                line.add(item, inside_word=placed > 0)
                placed += 1
            if cursor.sub + placed >= len(letters):
                cursor.sub = 0
                cursor.pos += 1
                force = False
                continue
            cursor.sub += placed
            cursor.fresh_line = True
            if line.align_right:  # a sign-off word longer than a line
                self._break_signoff(line, cursor)
            line.flush(out)
            return "wrap"
        line.align_end()
        line.flush(out)
        return "end"

    def _break_signoff(self, line: "_Line", cursor: _Cursor) -> None:
        """A sign-off longer than a whole line, at the token under
        ``cursor`` that does not fit: break it at its last blank (name |
        date), else so that at least three chars go on, never one hanging
        alone nor a word cut; both lines are right-aligned."""
        cursor.fresh_line = True
        cursor.signoff = True
        done = False
        for k, pos in reversed(line.breaks):
            if 0 < k < len(line.items):
                line.truncate(k)
                cursor.pos, cursor.sub = pos, 0
                done = True
            elif k == len(line.items):
                done = True  # the blank before this token: break here
            if done:
                break
        if not done:
            self._carry_signoff(line, cursor)
        line.align_end()

    def _carry_signoff(self, line: "_Line", cursor: _Cursor) -> None:
        """Move the last chars of the line along with the rest of the
        sign-off until at least three go on, whole words at a time."""
        rest = 0
        for token in self.tokens[cursor.pos:]:
            if token.kind in (_text.NEWLINE, _text.PAGEBREAK):
                break
            if token.kind in (_text.CHAR, _text.WORD):
                rest += len(token.text)
        rest -= cursor.sub

        def where(k):  # the cursor that writes item k again, or None
            it = line.items[k][0]
            if it.flags & STRUCK:
                return None
            if it.word_start is not None:
                return it.word_start
            return None if it.pos is None else (it.pos, 0)

        k = len(line.items)
        while rest < 3 and k > 1 and where(k - 1) is not None:
            k -= 1
            rest += 1
        if k == len(line.items):
            return
        pos, sub = where(k)
        start = k - sub  # the word's first letter, if it is on this line
        if sub and start >= 1 and line.items[start][0].word_start == (pos, 0):
            k, sub = start, 0  # the whole word goes down
        cursor.pos, cursor.sub = pos, sub
        line.truncate(k)

    def _line_end(self, ctx: _Context, cursor: _Cursor, line: "_Line",
                  item: _Item) -> bool:
        """Hanging punctuation or squeezing the last characters (LY8)."""
        tpl = ctx.tpl
        if not line.items or tpl.layout == "grid":
            return False
        h = ctx.h
        width = tpl.size[0]
        if item.char in tpl.end_chars or item.kind in (_COMMA, _STOP, _CLOSE):
            limit = min(line.hi + max(0.6 * tpl.right_margin, 0.3 * h),
                        width - 0.15 * h)
            item.sx *= 0.85
            item.sy *= 0.85
            item.extent = min(item.extent, 0.3 * h)
            return line.u + line.gap(item) + item.extent <= limit
        # squeeze: more willing before a widow or a forbidden line start
        rest = 0
        nxt = None
        for token in self.tokens[cursor.pos + 1:cursor.pos + 4]:
            if token.kind == _text.NEWLINE:
                break
            if token.kind in (_text.CHAR, _text.WORD):
                rest += 1
                if nxt is None:
                    nxt = token.text
        forced = rest <= 1 or (nxt is not None and nxt in tpl.end_chars)
        p = ctx.knob("squeeze_p") if forced else ctx.knob("squeeze_p_other")
        if self.rng.random() >= p:
            return False
        return line.squeeze(item)

    def _next_width(self, ctx: _Context, line: "_Line", pos: int) -> float:
        """Width the token at ``pos`` needs after a start char, measured
        from the font (capped at a line: longer words get split)."""
        if pos >= len(self.tokens):
            return 0.0
        token = self.tokens[pos]
        h = ctx.h
        if token.kind == _text.CHAR:
            ch = token.text
            m = ctx.metrics(ctx.choices(ch)[0], ch)
            ink = m.ink_width
            width = ink + max(0.95 * h - ink, 0.0) * (1 - ctx.tpl.tightness)
        elif token.kind == _text.WORD:
            width = sum(ctx.metrics(ctx.choices(c)[0], c).advance * 0.95
                        for c in token.text)
        else:
            return 0.0
        return min(width + 0.12 * h, line.edge - line.start)

    def _carry_opening(self, ctx: _Context, line: "_Line",
                       cursor: _Cursor) -> None:
        """An opening quote or bracket left at the line end goes down with
        what it opens."""
        items = line.items
        if (len(items) >= 2 and items[-1][0].char in ctx.tpl.start_chars
                and items[-1][0].pos is not None):
            cursor.pos = items[-1][0].pos
            cursor.sub = 0
            line.truncate(len(items) - 1)

    def _carry(self, ctx: _Context, line: "_Line", cursor: _Cursor) -> bool:
        """Move the last character (with any end chars hung after it and
        any slip written before it) to the next line. False if that would
        leave the line empty or the char came from a Latin word."""
        items = line.items
        end_chars = ctx.tpl.end_chars
        k = len(items) - 1
        while k >= 0 and items[k][0].char in end_chars:
            k -= 1
        while k >= 1 and items[k - 1][0].flags & STRUCK:
            k -= 1
        if k < 1 or items[k][0].pos is None:
            return False
        cursor.pos = items[k][0].pos
        line.truncate(k)
        return True

    def _between_latin(self, line: "_Line", pos: int) -> bool:
        """The blank at token ``pos`` separates two Latin words or numbers
        (CET6 469, Hello world): the last glyph on the line and the next
        visible token are both Latin, digits or ASCII punctuation."""
        if not line.items:
            return False
        for token in self.tokens[pos + 1:]:
            if token.kind in (_text.SPACE, _text.BOUNDARY):
                continue
            if token.kind not in (_text.CHAR, _text.WORD):
                return False
            return _latin(line.items[-1][0].char[-1]) and _latin(
                token.text[0])
        return False

    def _space(self, ctx: _Context, char: str, grid: bool,
               latin: bool = False) -> float:
        tpl = ctx.tpl
        if char == _text.IDEOGRAPHIC_SPACE:
            return tpl.cell[0] if grid else 0.95 * ctx.h + ctx.h * sum(
                ctx.gap_range) / 2.0
        if char == _text.TAB:
            return 2 * (tpl.cell[0] if grid else ctx.size)
        if grid:
            return tpl.cell[0] / 2.0
        if tpl.space_width_set:
            return tpl.space_width
        if latin:
            # a hand's word space is 0.6-0.8 em ink to ink, clearly wider
            # than the gaps between letters (0.3 em reads as one word)
            return min(max(self.gauss(0.62, 0.06), 0.5), 0.8) * ctx.size
        return max(self.gauss(0.35, 0.08), 0.15) * ctx.h

    # -- items ------------------------------------------------------------
    def _pick_font(self, ctx: _Context, char: str) -> int:
        choices = ctx.choices(char)
        if len(choices) == 1:
            return choices[0]
        return choices[int(self.rng.integers(len(choices)))]

    def _style(self, ctx: _Context, item: _Item) -> None:
        """Draw the correlated glyph state (LY2/LY3) into ``item``."""
        tpl = ctx.tpl
        s = self.state
        dv = self._speed(ctx)
        item.mess_dv = dv
        metric = max(0.3, 1.0 + 1.5 * dv)
        size_cv = tpl.font_size_sigma / max(ctx.size, 1) * metric
        z = (s.size.step(self.rng, size_cv * math.sqrt(0.45))
             + s.fast_size * size_cv * math.sqrt(0.15)
             + self.gauss(0.0, size_cv * math.sqrt(0.40)))
        size = (1.0 + z) * (1.0 + 0.3 * dv)
        rot_sd = tpl.char_rotation_sigma * metric
        rot = (s.rot.step(self.rng, rot_sd * math.sqrt(0.35))
               + self.gauss(0.0, rot_sd * math.sqrt(0.65)))
        gap_sd = tpl.word_spacing_sigma * metric
        item.gap = (s.gap.step(self.rng, gap_sd * math.sqrt(0.3))
                    + s.fast_gap * gap_sd * math.sqrt(0.3)
                    + self.gauss(0.0, gap_sd * math.sqrt(0.4))
                    + 0.15 * ctx.h * max(dv, 0.0))
        sloppy = s.sloppy.step(self.rng, 1.0)
        item.mess = metric * math.exp(0.25 * sloppy)
        info = ctx.fonts[item.font]
        w = self.writer
        if info.hand:
            item.slant = tpl.slant + self.gauss(0.0, tpl.slant_sigma)
            item.rise = math.tan(self.gauss(0.0, ctx.knob("rise_sigma")))
            item.rotation = rot
        else:
            font_rise = info.cal.rise if info.cal is not None else 0.0
            extra = min(max(w.rise - font_rise, math.radians(-2)),
                        math.radians(4))
            item.rise = math.tan(extra + self.gauss(0.0,
                                                    ctx.knob("rise_sigma")))
            item.slant = (tpl.slant + w.slant
                          + math.tan(math.radians(3.0) * dv)
                          + self.gauss(0.0, tpl.slant_sigma))
            item.rotation = w.rotation + rot
        ink = s.ink.step(self.rng, 0.05)
        ramp = min(1.0, 0.8 + 0.02 * s.glyphs)
        item.density = float(np.clip(
            math.exp(ink + self.gauss(0.0, tpl.ink_depth_sigma))
            * ramp * (1.0 - 0.1 * dv), 0.3, 1.6))
        s.glyphs += 1
        s.n_eff += 1.0
        item.sx = size
        item.sy = size
        if not info.hand:
            item.sx *= w.aspect * (1.0 - 0.4 * max(dv, 0.0))

    def _complexity_scale(self, ctx: _Context, item: _Item) -> None:
        """Simple chars smaller, complex ones a bit larger (LY4), as a
        residual on top of what the font already does."""
        info = ctx.fonts[item.font]
        m = item.metrics
        if item.kind != _CJK or info.cal is None or m.empty or info.hand:
            return
        gamma = ctx.knob("complexity_gamma") - max(info.cal.k, 0.0)
        gamma = min(max(gamma, 0.0), 0.15)
        if ctx.tpl.layout == "grid":
            gamma *= 0.6
        if gamma > 0 and m.complexity > 0:
            s = (m.complexity / max(info.cal.c_med, 1e-6)) ** gamma
            s = min(max(s, 0.80), 1.08)
            item.sx *= s
            item.sy *= s
        aspect = m.ink_width / max(m.ink_height, 1e-6)
        if aspect > 3.0:
            item.sx *= 0.88
        elif aspect < 1 / 3.0:
            item.sy *= 0.88
        elif aspect > 1.15:
            item.sx *= (1.15 / aspect) ** 0.3

    def _make_item(self, ctx: _Context, font: int, char: str, kind: int,
                   flags: int = 0, width: int = 1) -> _Item:
        tpl = ctx.tpl
        vertical = tpl.vertical
        rotated = shifted = False
        mark = (ctx.marks and char in _marks.MARKS
                and not ctx.fonts[font].hand)
        if vertical:
            form = _text.VERTICAL_FORMS.get(char)
            if form is not None and ctx.has(font, form):
                char = form
            elif kind == _LATIN or char in _text.VERTICAL_ROTATE:
                rotated = True
            elif char in _text.VERTICAL_SHIFT:
                shifted = True
        variant = ctx.variant(font, char, self.rng)
        item = _Item(font=font, char=char, kind=kind, rotated=rotated,
                     shifted=shifted, flags=flags, variant=variant,
                     mark=mark, dy=0.0, form=self._form(ctx, char))
        item.metrics = ctx.metrics(font, char, variant)
        self._style(ctx, item)
        factor = ctx.fonts[font].factor * ctx.habit(char)
        item.sx *= factor
        item.sy *= factor
        self._complexity_scale(ctx, item)
        if tpl.layout == "grid":
            cal = ctx.fonts[font].cal
            if cal is not None and cal.h > 0:
                # LY10: size by the writer's habitual cell fill
                fill = tpl.grid_fill or self.writer.grid_fill
                k = fill * min(tpl.cell) / cal.h
                if kind in (_LATIN, _DIGIT):
                    k *= 0.6
                item.sx *= k
                item.sy *= k
        item.extent = self._extent(ctx, item, width)
        return item

    _ZIPF = (0.65, 0.25, 0.10)

    def _form(self, ctx: _Context, char: str) -> int:
        """Pick one of the writer's 2-3 personal forms of ``char`` with
        Zipf weights; a doubled char (天天) keeps the same form (GT7)."""
        count = int(ctx.knob("allograph_count"))
        if count <= 1:
            return 0
        if char == self.last_char:
            self.run += 1
            if self.run == 1:  # a doubled char: same form twice
                return self.last_form
        else:
            self.run = 0
        weights = np.array(self._ZIPF[:count])
        form = int(self.rng.choice(count, p=weights / weights.sum()))
        self.last_char = char
        self.last_form = form
        return form

    def _extent(self, ctx: _Context, item: _Item, width: int) -> float:
        """Length the glyph occupies along the line (LY7)."""
        tpl = ctx.tpl
        m = item.metrics
        h = ctx.h
        loose = 1.0 - tpl.tightness
        if tpl.layout == "grid":
            extent = tpl.cell[0] if not tpl.vertical else tpl.cell[1]
            if item.kind in (_LATIN, _DIGIT):
                extent /= 2.0
            return extent * width
        if item.mark:
            if width == 2 or item.kind == _DASH:
                return 2.0 * (0.95 * h + h * sum(ctx.gap_range) / 2.0)
            return _SLOTS.get(item.kind, 0.42) * h * item.sy
        if item.kind in (_LATIN, _DIGIT):
            return m.advance * item.sx * (0.95 if item.kind == _LATIN
                                          else 0.9)
        if tpl.vertical:
            if item.rotated:
                return (m.ink_width + max(m.advance - m.ink_width, 0.0)
                        * loose) * item.sx
            if item.shifted:
                return 0.45 * ctx.size * item.sy
            ink = m.ink_height * item.sy
            return ink + max(0.95 * h * item.sy - ink, 0.0) * loose
        ink = m.ink_width * item.sx
        if m.empty:
            return max(m.advance * item.sx, ink)
        if item.kind == _CJK:
            return ink + max(0.95 * h * item.sy - ink, 0.0) * loose
        nominal = 0.5 * h * item.sy
        return ink + max(nominal - ink, 0.0) * loose

    def _char_item(self, ctx: _Context, char: str, flags: int = 0,
                   width: int = 1) -> _Item:
        font = self._pick_font(ctx, char)
        kind = _classify(char)
        if width == 2:
            kind = _DASH
        return self._make_item(ctx, font, char, kind, flags, width)

    def _typo_item(self, ctx: _Context, correct: str) -> Optional[_Item]:
        for _ in range(4):
            wrong = self.typo_pool[int(self.rng.integers(len(self.typo_pool)))]
            if wrong != correct:
                return self._char_item(ctx, wrong, flags=STRUCK)
        return None

    def _correct(self, ctx: _Context, line: "_Line", item: _Item,
                 cursor: _Cursor) -> bool:
        """Maybe make a human slip before ``item`` (spec FX5).

        Returns True when ``item`` was already placed (caret insertion).
        Slips are plausible ones: a homophone or look-alike, the next
        character written too early, a character abandoned half way, a
        forgotten character inserted with a caret, or a retraced glyph.
        """
        tpl = ctx.tpl
        rate = tpl.correction_rate
        # the legacy typo_rate is a plain chance per character, without the
        # spacing rules that keep the new correction_rate believable
        legacy = tpl.typo_rate > 0
        if (rate <= 0 or item.kind != _CJK or item.metrics.empty
                or tpl.vertical):
            return False
        if not legacy and (
                self.chars < 15 or self.chars - self.last_correction < 30
                or self.page_corrections >= ctx.knob("correction_cap")):
            return False
        r = self.crng
        chance = (tpl.typo_rate if legacy else rate / 1000.0 * max(
            1.0 + 4.0 * item.mess_dv, 0.2))
        if r.random() >= chance:
            return False
        mix = np.asarray(ctx.knob("correction_mix"), dtype=float)
        if legacy:
            mix = np.array([1.0, 0, 1.0, 0, 0, 0])  # struck wrong chars only
        kind = int(r.choice(len(mix), p=mix / mix.sum()))
        self.last_correction = self.chars
        self.page_corrections += 1
        style = ctx.style
        scribble_p = {"neat": 0.2, "messy": 0.6, "rushed": 0.6}.get(style,
                                                                   0.5)
        flags = STRUCK | (SCRIBBLE if r.random() < scribble_p else 0)
        if kind == 5:  # retrace: the same glyph gone over again
            item.retrace = True
            return False
        if kind == 3 and tpl.line_spacing - ctx.h >= 0.35 * ctx.h \
                and line.items and tpl.layout != "grid":
            # forgotten, then squeezed in above the line with a caret
            item.insert = True
            item.sx *= 0.6
            item.sy *= 0.6
            line.insert(item)
            return True
        wrong = None
        if kind == 1:
            n = len(_fonts.glyph(ctx.fonts[item.font].state, item.char,
                                 ctx.ss).components)
            if n >= 2:
                k = int(r.integers(1, n))
                slip = self._make_item(
                    ctx, item.font, item.char, _CJK,
                    STRUCK | SCRIBBLE | PARTIAL | (k << 8))
                slip.pos = item.pos
                if line.fits(slip, extra=item.extent):
                    line.add(slip)
                return False
            kind = 0
        if kind == 2:
            for token in self.tokens[cursor.pos + 1:cursor.pos + 6]:
                if (token.kind == _text.CHAR and _text.is_cjk(token.text)
                        and token.text not in _text.CJK_PUNCTUATION
                        and token.text != item.char):
                    wrong = token.text
                    break
        if wrong is None:
            options = _text.CONFUSABLES.get(item.char)
            if options:
                wrong = options[int(r.integers(len(options)))]
        if wrong is None:
            slip = self._typo_item(ctx, item.char)
        else:
            slip = self._char_item(ctx, wrong)
        if slip is None:
            return False
        slip.flags = flags
        slip.pos = item.pos
        if line.fits(slip, extra=item.extent):
            line.add(slip)
        return False

    def _word_items(self, ctx: _Context, word: str) -> List[_Item]:
        # one font per word keeps the letters of a word consistent
        choices = None
        for ch in word:
            c = set(ctx.choices(ch))
            choices = c if choices is None else (choices & c)
        if choices:
            ordered = sorted(choices)
            font = ordered[int(self.rng.integers(len(ordered)))]
        else:
            font = None
        items = []
        for ch in word:
            f = font if font is not None else self._pick_font(ctx, ch)
            items.append(self._make_item(ctx, f, ch, _classify(ch)))
        return items


class _PageState(object):
    """Per page: line tilt process, margin process, tilt trend."""

    def __init__(self, layouter: _Layouter, ctx: _Context) -> None:
        self.tilt = AR1(0.85)
        self.margin = AR1(0.6)
        self.pitch = AR1(0.6)
        self.trend = math.radians(layouter.gauss(0.0, 0.04))


class _Line(object):
    """A line (or a vertical column) being filled."""

    def __init__(self, layouter: _Layouter, ctx: _Context,
                 page: _PageState, index: int, ruling: float, lo: float,
                 hi: float) -> None:
        self.layouter = layouter
        self.ctx = ctx
        self.tpl = tpl = ctx.tpl
        self.page = page
        self.lo = lo
        self.hi = hi
        rng = layouter.rng
        gauss = layouter.gauss
        h = ctx.h
        w = layouter.writer
        paper = ctx.paper
        dv = layouter._speed(ctx)
        metric = max(0.3, 1.0 + 1.5 * dv)
        self.metric = metric
        if paper == "grid":
            margin = 0.0
        else:
            if rng.random() < 0.06:
                page.margin.value = 0.0
            creep = min(max(w.creep * h * index, -0.3 * h), 0.6 * h)
            margin = creep + page.margin.step(
                rng, tpl.left_margin_sigma * metric)
            margin = max(margin, -0.5 * tpl.left_margin)
        self.start = lo + margin
        self.u = self.start
        width = tpl.size[0] if not tpl.vertical else tpl.size[1]
        if paper == "grid":
            self.edge = hi
        else:
            edge = hi + gauss(0.0, ctx.knob("right_edge_sigma") * h)
            self.edge = min(max(edge, hi - 0.5 * h), hi + 0.3 * h,
                            width - 0.15 * h)
        # baseline model (LY5)
        length = max(hi - lo, 1.0)
        self.length = length
        self.sines = ()
        self.bow = 0.0
        if paper == "blank":
            self.tilt = (w.tilt + page.trend * index
                         + page.tilt.step(rng, tpl.line_tilt_sigma * metric))
            self.bow = (w.arc + gauss(0.0, ctx.knob("line_bow"))) * h
            n = 2 + int(rng.random() < 0.5)
            amp = 0.02 * h / math.sqrt(n)
            self.sines = tuple(
                (gauss(0.0, amp), rng.uniform(4.0, 14.0) * h,
                 rng.uniform(0.0, 2 * math.pi)) for _ in range(n))
            offset = page.pitch.step(rng, ctx.knob("line_pitch_sigma") * h)
            ou = tpl.baseline_drift_sigma
        elif paper == "ruled":
            self.tilt = page.tilt.step(rng, math.radians(0.1))
            offset = gauss(0.0, 0.02 * h)
            ou = 0.4 * tpl.baseline_drift_sigma
        else:
            self.tilt = 0.0
            offset = 0.0
            ou = 0.0
        # collision guard: keep the line within a third of the pitch
        swing = abs(math.tan(self.tilt)) * length + abs(self.bow)
        limit = 0.3 * tpl.line_spacing
        if swing > limit:
            k = limit / swing
            self.tilt *= k
            self.bow *= k
        self.ruling = ruling
        self.offset = offset
        self.ou = AR1(0.75)
        self.ou_sigma = ou * metric
        self.white = tpl.line_spacing_sigma * metric
        self.items: List[Tuple[_Item, float]] = []
        self.last: Optional[_Item] = None
        self.word_break = False
        self.align_right = False
        self.reach = self.edge  # how far glyphs may go (a sign-off: more)
        self.breaks: List[Tuple[int, int]] = []  # blanks in a sign-off
        self.inserts: List[Tuple[int, _Item]] = []
        if paper == "grid":
            cell = tpl.cell[1] if not tpl.vertical else tpl.cell[0]
            self.grid_row = (gauss(0.0, 0.025 * cell),
                             gauss(0.0, 0.025 * cell))

    # -- geometry -----------------------------------------------------------
    def drift(self, u: float) -> Tuple[float, float]:
        """Baseline displacement (y down) and slope at position ``u``."""
        t = (u - self.start) / self.length
        tilt = -math.tan(self.tilt)
        y = tilt * (u - self.start) + self.bow * t * t
        slope = tilt + 2.0 * self.bow * t / self.length
        for amp, lam, phase in self.sines:
            arg = 2 * math.pi * (u - self.start) / lam + phase
            y += amp * math.sin(arg)
            slope += amp * 2 * math.pi / lam * math.cos(arg)
        return y + self.offset, slope

    def gap(self, item: _Item, inside_word: bool = False) -> float:
        """Spacing inserted before ``item``."""
        if not self.items or self.tpl.layout == "grid" or self.last is None:
            return 0.0
        if inside_word:
            return self.tpl.letter_spacing
        prev = self.last
        ctx = self.ctx
        h = ctx.h
        base = _GAPS.get((prev.kind, item.kind))
        if base is None:
            if self.tpl.char_gap is not None:
                base = self.tpl.char_gap
            else:
                lo, hi = ctx.gap_range
                base = lo + self.layouter.writer.gap * (hi - lo)
        if self.word_break and prev.kind == _CJK and item.kind == _CJK:
            base += self.tpl.word_gap
        gap = base * h + self.tpl.word_spacing + (item.gap or 0.0)
        floor = -0.03 * h if item.kind in (_LATIN, _DIGIT) else -0.01 * h
        if not self.tpl.vertical:
            # ink to ink, under each glyph's tilt and slant: a writer's
            # neighbours may touch, never overprint, whatever the jitter
            # (a learned 0.11 h gap spread put 了's hook inside 看)
            a = self._reach(prev, self.items[-1][1], right=True)
            b = self._reach(item, self.u, right=False)
            if a is not None and b is not None:
                floor = max(floor, _TOUCH * h + a + b)
        return max(gap, floor)

    def _reach(self, item: _Item, u: float, right: bool) -> Optional[float]:
        """How far ``item``'s ink reaches past that end of its extent once
        rotated, slanted and risen as it will be drawn (negative: blank
        inside the extent); None for marks and other punctuation."""
        m = item.metrics
        if item.mark or m.empty or item.kind not in (_CJK, _LATIN, _DIGIT):
            return None
        a = m.ink_width * item.sx / 2.0
        b = m.ink_height * item.sy / 2.0
        theta = (item.rotation or 0.0) - 0.6 * math.atan(self.drift(u)[1])
        k = (item.slant or 0.0) + self.tpl.font_adjust[item.font][2]
        r = item.rise or 0.0
        c, s = math.cos(theta), math.sin(theta)
        half = a * abs(c * (1.0 + k * r) - s * r) + b * abs(s - c * k)
        # the renderer grows a component by N(0, 0.03 mess): allow 1.5 sd
        half += 0.045 * item.mess * a
        if item.kind == _CJK:
            inside = (item.extent - 2.0 * a) / 2.0
        elif right:
            inside = item.extent - (m.ink_left * item.sx + 2.0 * a)
        else:
            inside = m.ink_left * item.sx
        return half - a - inside

    def fits(self, item: _Item, extra: float = 0.0,
             inside_word: bool = False) -> bool:
        if self.tpl.layout == "grid":
            return self.u + item.extent + extra <= self.reach + 1e-6
        return (self.u + self.gap(item, inside_word) + item.extent + extra
                <= self.reach + 1e-6)

    def span(self, items: Sequence[_Item]) -> float:
        if not items:
            return 0.0
        grid = self.tpl.layout == "grid"
        spacing = 0.0 if grid else self.tpl.letter_spacing
        return (sum(i.extent for i in items) + spacing * (len(items) - 1)
                + (0.0 if not self.items or grid else self.gap(items[0])))

    def fits_span(self, span: float) -> bool:
        return self.u + span <= self.reach + 1e-6

    def keep_whole(self, lo: float, width: float, right_margin: float
                   ) -> None:
        """A sign-off line keeps together: it may start at the margin
        itself and, off the grid, run a little into the right margin
        like hanging punctuation before anything breaks it."""
        self.start = self.u = min(self.start, lo)
        if self.tpl.layout != "grid":
            h = self.ctx.h
            self.reach = max(self.edge, min(
                self.hi + max(0.6 * right_margin, 0.3 * h), width - 0.15 * h))

    def align_end(self) -> None:
        """Right-align a sign-off line, a little in from the margin."""
        if not self.align_right or not self.items:
            return
        tpl = self.tpl
        grid = tpl.layout == "grid"
        unit = tpl.cell[0] if grid else self.ctx.h
        offset = self.layouter.rng.uniform(0.5, 2.0) * unit
        last, u = self.items[-1]
        end = u + last.extent  # trailing blanks do not count
        shift = self.edge - offset - end
        if grid:
            shift = math.floor(shift / unit) * unit
        if shift <= 0:
            return
        self.items = [(it, u + shift) for it, u in self.items]
        self.u += shift

    def truncate(self, k: int) -> None:
        """Drop items from index ``k`` on (they go to the next line)."""
        self.items = self.items[:k]
        self.inserts = [(i, it) for i, it in self.inserts if i < k]
        self.breaks = [(i, pos) for i, pos in self.breaks if i < k]
        if self.items:
            last, u = self.items[-1]
            self.u = u + last.extent
            self.last = last
        else:
            self.u = self.start
            self.last = None

    def insert(self, item: _Item) -> None:
        """Place ``item`` above the gap before the next glyph (caret)."""
        self.inserts.append((len(self.items), item))

    def space(self, advance: float) -> None:
        self.u += advance
        self.last = None

    def add(self, item: _Item, inside_word: bool = False) -> None:
        u = self.u + self.gap(item, inside_word)
        self.items.append((item, u))
        self.u = u + item.extent
        self.last = item
        self.word_break = False

    def squeeze(self, item: _Item) -> bool:
        """Make room for ``item`` by taking up to 70% of the last three gaps
        and compressing the last two glyphs (LY8). Returns success."""
        need = self.u + self.gap(item) + item.extent - self.edge
        if need <= 0:
            return True
        tail = self.items[-3:]
        gaps = []
        for k in range(len(tail)):
            idx = len(self.items) - len(tail) + k
            if idx == 0:
                continue
            prev_item, prev_u = self.items[idx - 1]
            cur_item, cur_u = self.items[idx]
            gaps.append(max(cur_u - (prev_u + prev_item.extent), 0.0))
        from_gaps = 0.7 * sum(gaps)
        last2 = [it for it, _ in self.items[-2:] if it.kind == _CJK]
        from_glyphs = sum(it.extent * 0.18 * wt for it, wt in zip(
            last2, (0.35, 0.65)[-len(last2):])) if last2 else 0.0
        if need > from_gaps + from_glyphs:
            return False
        h = self.ctx.h
        take_gaps = min(need, from_gaps)
        k_gap = take_gaps / max(sum(gaps), 1e-6)
        rest = need - take_gaps
        k_glyph = rest / from_glyphs if from_glyphs > 0 else 0.0
        shift = 0.0
        start = len(self.items) - len(tail)
        new = list(self.items[:start])
        weights = {}
        if last2:
            for it, wt in zip(last2, (0.35, 0.65)[-len(last2):]):
                weights[id(it)] = wt
        for k, (it, u) in enumerate(self.items[start:]):
            idx = start + k
            if idx > 0 and k > 0:
                prev_item, prev_u = self.items[idx - 1]
                g = max(u - (prev_u + prev_item.extent), 0.0)
                shift += g * k_gap
            wt = weights.get(id(it))
            if wt is not None and k_glyph > 0:
                sx = 1.0 - 0.18 * wt * k_glyph
                saved = it.extent * (1.0 - sx)
                it.sx *= sx
                it.sy *= 1.0 - 0.4 * (1.0 - sx)
                it.extent -= saved
                it.dy -= 0.015 * h
                it.rotation += math.radians(0.7)
                new.append((it, u - shift))
                shift += saved
            else:
                new.append((it, u - shift))
        self.items = new
        last_item, last_u = self.items[-1]
        self.u = last_u + last_item.extent
        return self.u + self.gap(item) + item.extent <= self.edge + 1e-6

    # -- output -------------------------------------------------------------
    def flush(self, out: List[Placement]) -> None:
        start = len(out)
        if self.tpl.vertical:
            self._flush_vertical(out)
        else:
            self._flush_horizontal(out)
            self._flush_inserts(out, start)
        self._retrace(out, start)
        self.items = []
        self.last = None
        self.inserts = []

    def _retrace(self, out: List[Placement], start: int) -> None:
        """Glyphs gone over a second time: slightly offset and pressed a
        little harder (the doubled strokes darken where the inks add; the
        renderer goes over only some of the strokes)."""
        h = self.ctx.h
        extra = []
        for p, (item, _) in zip(out[start:], self.items):
            if item.retrace:
                extra.append(p._replace(
                    x=p.x + 0.012 * h, y=p.y - 0.006 * h,
                    density=min(p.density * 1.1, 1.6), flags=p.flags
                    | OVERLAY))
        out.extend(extra)

    def _flush_inserts(self, out: List[Placement], start: int) -> None:
        if not self.inserts:
            return
        ctx = self.ctx
        h = ctx.h
        placed = out[start:]
        for index, item in self.inserts:
            if index == 0 or index > len(self.items):
                continue
            prev, pu = self.items[index - 1]
            gap_x = pu + prev.extent
            if index < len(self.items):
                gap_x = (gap_x + self.items[index][1]) / 2.0
            drift, _ = self.drift(gap_x)
            base = self._bottom() + drift
            m = item.metrics
            # squeezed into the blank between the lines, just above this
            # one: never over the glyphs of the line above
            room = self.tpl.line_spacing - h
            k = min(1.0, 0.75 * room / max(m.ink_height * item.sy, 1e-6))
            sx, sy = item.sx * k, item.sy * k
            x = gap_x - (m.ink_left + m.ink_width / 2.0) * sx
            top = base - h - max(0.08 * h, 0.12 * room)
            y = top - (m.ink_top + m.ink_height) * sy
            out.append(Placement(item.font, item.char, x, y, sx,
                                 item.rotation, item.mess, item.flags,
                                 item.variant, sy / max(sx, 1e-6),
                                 item.density, item.slant, item.rise))
            out.append(Placement(item.font, "∧", gap_x, base + 0.05 * h,
                                 h, 0.0, item.mess, CARET | MARK, 0, 0.5,
                                 item.density, 0.0, 0.0))
        del placed

    def _bottom(self) -> float:
        ctx = self.ctx
        if ctx.paper == "ruled":
            return self.ruling - self.layouter.writer.rule_lift * ctx.h
        return self.ruling - _BASELINE_GAP * ctx.size

    def _vertical_noise(self) -> float:
        return (self.ou.step(self.layouter.rng, self.ou_sigma)
                + self.layouter.gauss(0.0, self.white))

    def _flush_horizontal(self, out: List[Placement]) -> None:
        tpl = self.tpl
        ctx = self.ctx
        grid = tpl.layout == "grid"
        size = ctx.size
        h = ctx.h
        cell_w, cell_h = tpl.cell
        w = self.layouter.writer
        if ctx.paper == "ruled":
            bottom = self.ruling - w.rule_lift * h
        else:
            bottom = self.ruling - _BASELINE_GAP * size
        for item, u in self.items:
            info = ctx.fonts[item.font]
            m = item.metrics
            sx, sy = item.sx, item.sy
            drift, slope = self.drift(u)
            noise = self._vertical_noise() + item.dy
            rotation = item.rotation - 0.6 * math.atan(slope)
            if item.mark:
                top = bottom - h + drift + noise
                out.append(Placement(
                    item.font, item.char, u, top, h, rotation,
                    item.mess, item.flags | MARK, 0, item.extent / max(h, 1),
                    item.density, item.slant, item.rise))
                continue
            if grid:
                # LY10: writers centre by eye, a little low, with a habit
                width = item.extent
                cell_top = self.ruling - cell_h
                bias_x, bias_y = w.grid_bias
                spread = tpl.grid_offset_sigma * item.mess
                jx = (bias_x + self.layouter.gauss(0.0, spread)) * cell_w \
                    + self.grid_row[0]
                jy = (bias_y + self.layouter.gauss(0.0, spread)) * cell_h \
                    + self.grid_row[1]
                if item.kind not in (_CJK, _LATIN, _DIGIT) or m.empty:
                    x = u + (width - m.advance * sx) / 2.0
                    ref_mid = (info.ref_top + info.ref_bottom) / 2.0 * sy
                    y = cell_top + cell_h / 2.0 - ref_mid
                else:
                    x = u + (width - m.ink_width * sx) / 2.0 - m.ink_left * sx
                    y = (cell_top + cell_h / 2.0
                         - (m.ink_top + m.ink_height / 2.0) * sy)
                x += jx
                y += jy
                rotation = item.rotation
            else:
                if item.kind in (_LATIN, _DIGIT) or m.empty:
                    x = u
                elif item.kind == _CJK:
                    x = u + (item.extent - m.ink_width * sx) / 2.0 \
                        - m.ink_left * sx
                else:
                    # keep the mark where the font puts it inside its box
                    ratio = min(1.0, item.extent / max(m.advance * sx, 1e-6))
                    x = u + m.ink_left * sx * ratio - m.ink_left * sx
                    # After a Latin word we cannot carry its last letter.
                    if item.char in tpl.end_chars:
                        right = (m.ink_left + m.ink_width) * sx
                        x = min(x, tpl.size[0] - right - 0.12 * h)
                cal = info.cal
                if cal is not None and ctx.paper == "blank":
                    center = bottom - 0.5 * h
                    y = center - cal.center * sy
                elif cal is not None:
                    y = bottom - cal.bottom * sy
                else:
                    y = bottom - info.ref_bottom * sy
                y += drift + noise
            out.append(Placement(item.font, item.char, x, y, sx, rotation,
                                 item.mess, item.flags, item.variant,
                                 sy / max(sx, 1e-6), item.density,
                                 item.slant, item.rise, item.form or 0))

    def _flush_vertical(self, out: List[Placement]) -> None:
        tpl = self.tpl
        ctx = self.ctx
        grid = tpl.layout == "grid"
        size = ctx.size
        center = self.ruling
        for item, u in self.items:
            info = ctx.fonts[item.font]
            m = item.metrics
            sx, sy = item.sx, item.sy
            noise = self._vertical_noise()
            rotation = item.rotation
            cell_mid = u + item.extent / 2.0
            if item.rotated:
                rotation += -math.pi / 2.0
                cx = (m.ink_left + m.ink_width / 2.0) * sx
                cy = (m.ink_top + m.ink_height / 2.0) * sy
                x = center - cx
                y = cell_mid - cy
            elif item.shifted:
                x = center - m.advance * sx / 2.0 + 0.5 * size * sx
                y = u - info.ref_top * sy - 0.5 * size * sy
            else:
                x = center - (m.ink_left + m.ink_width / 2.0) * sx
                y = cell_mid - (m.ink_top + m.ink_height / 2.0) * sy
            x += noise
            x += math.tan(self.tilt) * (u - self.start)
            if grid:
                y += self.layouter.gauss(0.0, tpl.word_spacing_sigma
                                         * item.mess)
            out.append(Placement(item.font, item.char, x, y, sx, rotation,
                                 item.mess, item.flags, item.variant,
                                 sy / max(sx, 1e-6), item.density,
                                 item.slant, item.rise, item.form or 0))


def layout(text: str, templates: Sequence, entropy: int
           ) -> Iterator[PageDraft]:
    return _Layouter(text, templates, entropy).pages()

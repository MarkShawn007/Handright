# coding: utf-8
"""Behaviour of the layout stage, checked through the Placement contract.

The writer model draws habits from the seed that no parameter switches off
(margin creep, how far a line may run into the right margin, slant, size
and spacing drift), so geometric checks allow the envelope the model keeps
instead of expecting exact positions, and exact checks compare two layouts
made with the same seed.
"""
import functools
import math
import warnings
from typing import List, Sequence

import numpy as np
import PIL.Image
import pytest

from handright import Feature, LayoutError, MissingGlyphWarning, Template
from handright import _fonts
from handright import _glyph
from handright import _marks
from handright import _text
from handright._layout import (CARET, MARK, OVERLAY, PARTIAL, STRUCK,
                               PageDraft, Placement, layout)
from handright._template import DEFAULT_END_CHARS, DEFAULT_START_CHARS
from handright._text import IDEOGRAPHIC_SPACE
from tests.test_fonts import bytes_font, latin_font, synthetic_font
from tests.util import *
from tests.util import get_default_font, get_long_text

SIZE = 16
LS = 20
MARGIN = 8
TOP = 4
# how far a writer may run past the right margin / creep into the left one
OVERRUN = 0.35 * SIZE
CREEP = 0.35 * SIZE
# every style-driven randomness switched off (tightness is not randomness)
QUIET = {name: 0.0 for name, info in Template.parameters().items()
         if info["default"] == "style" and name != "tightness"}
POEM = "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"
ENGLISH = ("The quick brown fox jumps over the lazy dog, isn't it? "
           "Pack my box with five dozen liquor-jugs; well-known e.g. "
           "U.S.A. 3.14 sphinx of black quartz judge my vow. ")
# a long paragraph without blanks, dashes or ellipses
CJK_TEXT = "".join(ch for ch in get_long_text()
                   if not ch.isspace() and ch not in "—…")
# enough for some 1600 line ends over the widths a kinsoku sweep tries
KINSOKU_TEXT = CJK_TEXT[:300]
CORRECTIONS = STRUCK | CARET | OVERLAY


def make(width: int = 160, height: int = 120, quiet: bool = True,
         **kwargs) -> Template:
    params = dict(
        background=PIL.Image.new("L", (width, height), 255),
        font=get_default_font(SIZE),
        line_spacing=LS,
        left_margin=MARGIN,
        right_margin=MARGIN,
        top_margin=TOP,
        bottom_margin=4,
    )
    if quiet:
        params.update(QUIET)
    params.update(kwargs)
    return Template(**params)


def drafts(text: str, *templates: Template, seed: int = 0) -> List[PageDraft]:
    return list(layout(text, [t.resolve() for t in templates], seed))


def placements(text: str, template: Template, seed: int = 0
               ) -> List[Placement]:
    return [g for page in drafts(text, template, seed=seed)
            for g in page.glyphs]


def written(glyphs: Sequence[Placement]) -> str:
    """The text the placements write: slips, carets and retraces left out,
    a two-cell —— or …… mark counted twice."""
    out = []
    for g in glyphs:
        if g.flags & CORRECTIONS:
            continue
        wide = g.flags & MARK and g.char in "—…" and g.stretch > 1.25
        out.append(g.char * (2 if wide else 1))
    return "".join(out)


def baseline(p: Placement) -> float:
    """Height of the line a placement sits on: a glyph's anchor is on the
    baseline, the slot of a mark (the line's virtual square) ends there."""
    if p.flags & MARK and not p.flags & CARET:
        return p.y + p.scale
    return p.y


def split_lines(glyphs: Sequence[Placement], top: float = TOP,
                pitch: float = LS) -> List[List[Placement]]:
    """Group the horizontal placements of one page by their ruling."""
    lines: List[List[Placement]] = []
    last = None
    for g in glyphs:
        if g.flags & (CARET | OVERLAY):
            continue
        index = round((baseline(g) - top) / pitch)
        if index != last:
            assert last is None or index > last, (g, last)
            lines.append([])
            last = index
        lines[-1].append(g)
    return lines


def split_columns(glyphs: Sequence[Placement], pitch: float = LS
                  ) -> List[List[Placement]]:
    """Group vertical placements into columns (y jumps back up)."""
    columns: List[List[Placement]] = []
    for g in glyphs:
        if columns and g.y > columns[-1][-1].y - pitch:
            columns[-1].append(g)
        else:
            columns.append([g])
    return columns


def ink_box(res, p: Placement):
    """Ink box (left, top, right, bottom) of a placement before the
    renderer's inner jitter: the font glyph under the placement's own
    transform, or the slot of a procedural mark. ``res`` is the resolved
    template."""
    if p.flags & MARK:
        return p.x, p.y, p.x + p.scale * p.stretch, p.y + p.scale
    ss = res.supersample
    radius, _, slant = res.font_adjust[p.font]
    g = _fonts.glyph(res.font_states[p.font], p.char, ss, radius, p.variant)
    sx, sy = p.scale, p.scale * p.stretch
    cx = (g.ox + g.width / 2.0) * sx
    cy = (g.oy + g.height / 2.0) * sy
    m = (_glyph.rotate(p.rotation, cx, cy) @ _glyph.shear(p.slant + slant, cy)
         @ _glyph.rise(p.rise, cx) @ _glyph.scale(sx, sy))
    corners = np.array([[x, y, 1.0] for x in (g.ox, g.ox + g.width)
                        for y in (g.oy, g.oy + g.height)]).T
    xs, ys = (m @ corners)[:2] / ss
    return (p.x + xs.min(), p.y + ys.min(), p.x + xs.max(), p.y + ys.max())


def ink_centre(res, p: Placement):
    left, top, right, bottom = ink_box(res, p)
    return (left + right) / 2.0, (top + bottom) / 2.0


def visible(text: str) -> str:
    return "".join(_text.iter_visible_chars(text))


def token_ids(text: str) -> List[int]:
    """Index of the token every visible char belongs to."""
    ids = []
    for i, token in enumerate(_text.tokenize(text)):
        if token.kind in (_text.CHAR, _text.WORD):
            ids.extend([i] * len(token.text))
    return ids


# -- contract --------------------------------------------------------------
def test_placement_contract():
    pages = drafts("我能吞下玻璃，“Hello!”", make(), seed=3)
    assert [p.num for p in pages] == list(range(len(pages)))
    for page in pages:
        assert page.template == 0
        for g in page.glyphs:
            assert isinstance(g.font, int) and g.font == 0
            assert isinstance(g.char, str) and len(g.char) == 1
            assert isinstance(g.flags, int)
            values = (g.x, g.y, g.scale, g.rotation, g.mess, g.stretch,
                      g.density, g.slant, g.rise)
            assert all(math.isfinite(v) for v in values), g
            assert g.scale > 0 and g.stretch > 0 and g.density > 0, g
            # mess multiplies the renderer's inner jitter; careful
            # stretches go below 1
            assert g.mess > 0, g
            # upright text: only the writer's habit and the line's slope
            assert abs(g.rotation) < 0.1, g
            assert abs(g.slant) < 0.3 and abs(g.rise) < 0.3, g
            # procedural punctuation, and nothing else, is drawn as a mark
            assert g.flags == (MARK if g.char in _marks.MARKS else 0), g


def test_marks_follow_procedural_punctuation():
    text = "我能吞下玻璃，“好”。"
    marks = [g for g in placements(text, make()) if g.flags & MARK]
    assert "".join(g.char for g in marks) == "，“”。"
    for g in marks:
        # scale: the line's ink height; stretch: slot width / ink height
        assert 0.5 * SIZE < g.scale < SIZE, g
        assert 0.2 < g.stretch < 1.0, g
    for t in (make(procedural_punctuation=False),
              make(120, 160, vertical=True, font=synthetic_font(text, SIZE))):
        glyphs = placements(text, t)
        assert not any(g.flags & MARK for g in glyphs)
        assert written(glyphs) == visible(text)


def test_double_dash_and_ellipsis_are_one_mark():
    text = "春眠——不觉……晓"
    glyphs = placements(text, make(240, 60))
    marks = [g for g in glyphs if g.flags & MARK]
    assert [g.char for g in marks] == ["——", "……"]
    assert all(g.stretch > 1.25 for g in marks)  # one slot, two cells wide
    assert written(glyphs) == visible(text)
    glyphs = placements(text, make(240, 60, procedural_punctuation=False))
    assert "".join(g.char for g in glyphs) == visible(text)


def test_layout_is_deterministic():
    t = make(quiet=False)
    assert drafts(CJK_TEXT[:300], t, seed=7) == drafts(CJK_TEXT[:300], t,
                                                       seed=7)
    assert drafts(CJK_TEXT[:300], t, seed=7) != drafts(CJK_TEXT[:300], t,
                                                       seed=8)


def test_empty_text_has_no_pages():
    assert drafts("", make()) == []


def test_all_visible_chars_are_placed_in_order():
    text = CJK_TEXT[:400] + ENGLISH
    pages = drafts(text, make(quiet=False), seed=5)
    assert len(pages) > 1
    assert written([g for p in pages for g in p.glyphs]) == visible(text)


def test_templates_are_used_cyclically():
    small = make(width=100, height=60)
    large = make(width=160, height=120)
    pages = drafts(CJK_TEXT[:400], small, large)
    assert len(pages) >= 3
    assert [p.template for p in pages] == [i % 2 for i in range(len(pages))]


# -- line breaking ---------------------------------------------------------
def _check_words_unsplit(quiet: bool, seeds: Sequence[int]) -> None:
    ids = token_ids(ENGLISH * 2)
    # the longest word must fit on a line
    for width in range(140, 260, 5):
        t = make(width, 1000, quiet)
        for seed in seeds:
            glyphs = placements(ENGLISH * 2, t, seed)
            assert written(glyphs) == visible(ENGLISH * 2)
            i = 0
            for line in split_lines(glyphs)[:-1]:
                i += len(line)
                assert ids[i - 1] != ids[i], (width, seed, line[-1].char,
                                              glyphs[i])


def test_latin_words_are_never_split():
    _check_words_unsplit(quiet=True, seeds=(0,))


def test_latin_words_are_never_split_with_jitter():
    _check_words_unsplit(quiet=False, seeds=range(4))


def test_long_word_is_split():
    word = "Supercalifragilisticexpialidocious" * 2
    t = make(120, 200)
    res = t.resolve()
    lines = split_lines(placements("ab " + word, t))
    assert "".join(g.char for g in lines[0]) == "ab"
    assert "".join(g.char for line in lines[1:] for g in line) == word
    assert len(lines) >= 4
    for line in lines[1:]:
        for g in line:
            left, _, right, _ = ink_box(res, g)
            assert left >= MARGIN - CREEP
            assert right <= 120 - MARGIN + OVERRUN


@functools.lru_cache(maxsize=None)
def _kinsoku_sweep(text, quiet):
    """Lay ``text`` out on one tall page of many widths: (width, resolved
    template, lines) for each. Cached, as several tests check the same
    layouts."""
    sweep = []
    for width in range(90, 260, 3):
        t = make(width, 4000, quiet)
        pages = drafts(text, t, seed=width)
        assert len(pages) == 1
        sweep.append((width, t.resolve(),
                      tuple(map(tuple, split_lines(pages[0].glyphs)))))
    return tuple(sweep)


def _context(before, after) -> str:
    return "".join(g.char for g in before[-3:]) + "|" + "".join(
        g.char for g in after[:3])


@pytest.mark.parametrize("quiet", [True, False])
def test_end_chars_never_start_a_wrapped_line(quiet):
    for width, res, lines in _kinsoku_sweep(KINSOKU_TEXT, quiet):
        for prev, line in zip(lines, lines[1:]):
            assert line[0].char not in DEFAULT_END_CHARS, (
                width, _context(prev, line))


@pytest.mark.parametrize("quiet", [True, False])
def test_end_chars_hang_into_the_margin(quiet):
    hung = 0
    for width, res, lines in _kinsoku_sweep(KINSOKU_TEXT, quiet):
        for line in lines[:-1]:
            last = line[-1]
            if (last.char in DEFAULT_END_CHARS
                    and ink_box(res, last)[2] > width - MARGIN + 0.5):
                hung += 1
    assert hung >= 5, "end chars should hang into the right margin"


def test_end_char_runs_never_start_a_wrapped_line():
    text = "".join("春眠不觉晓处处闻啼鸟"[:n] + "——" + "夜来风雨声"[:n % 5]
                   + "……" for n in range(1, 11)) * 2
    for width, res, lines in _kinsoku_sweep(text, True):
        assert written([g for line in lines for g in line]) == text
        for prev, line in zip(lines, lines[1:]):
            assert line[0].char not in DEFAULT_END_CHARS, (
                width, _context(prev, line))


START_TEXT = "".join("春眠不觉晓处处闻啼鸟"[:n] + "“夜来风雨声”，（花落）"
                     for n in range(1, 11)) * 2


@pytest.mark.parametrize("quiet", [True, False])
def test_start_chars_never_end_a_line(quiet):
    for width, res, lines in _kinsoku_sweep(START_TEXT, quiet):
        for line, after in zip(lines, lines[1:]):
            assert line[-1].char not in DEFAULT_START_CHARS, (
                width, _context(line, after))


def test_start_char_before_latin_word_never_ends_a_line():
    text = "一二三四五六“Hello” ab “cdefghijkl”"
    for width, res, lines in _kinsoku_sweep(text, True):
        for line, after in zip(lines, lines[1:]):
            assert line[-1].char not in DEFAULT_START_CHARS, (
                width, _context(line, after))


# the no-break spaces and the joiners: a line never breaks at them
NO_BREAK = ["\xa0", "\u2007", "\u202f", "\u2060", "\ufeff"]


@pytest.mark.parametrize("joiner", [
    pytest.param(ch, id="U+{:04X}".format(ord(ch)))
    for ch in NO_BREAK])
def test_no_break_space_never_breaks_a_line(joiner):
    # short pairs, so a joined pair always fits on a line
    letters = "abcdefghijklmnopqrstuvwxyz" * 3
    pairs, joins, i = [], [], 0
    for n, m in [(2, 3), (3, 2), (2, 2), (3, 3)] * 4:
        pairs.append(letters[i:i + n] + joiner + letters[i + n:i + n + m])
        joins.append(i + n)  # index of the first letter after the joiner
        i += n + m
    text = " ".join(pairs)
    for width in range(90, 260, 3):
        glyphs = [g for g in placements(text, make(width, 4000, False),
                                        seed=width) if g.char.isalpha()]
        assert "".join(g.char for g in glyphs) == letters[:i]
        line_of = [n for n, line in enumerate(split_lines(glyphs))
                   for _ in line]
        for j in joins:
            assert line_of[j - 1] == line_of[j], (width, glyphs[j].char)


def _check_margins(res, glyphs, width: int, context) -> None:
    hi = width - MARGIN
    for g in glyphs:
        left, _, right, _ = ink_box(res, g)
        assert MARGIN - CREEP <= left <= hi + 0.5 * SIZE, (context, g)
        if g.char in DEFAULT_END_CHARS:
            # hanging punctuation may use the margin, never the page edge
            assert right <= width, (context, g)
        else:
            assert right <= hi + OVERRUN, (context, g)


@pytest.mark.parametrize("text", [KINSOKU_TEXT, START_TEXT, ENGLISH * 2],
                         ids=["cjk", "quotes", "english"])
def test_ink_stays_inside_margins(text):
    for width, res, lines in _kinsoku_sweep(text, True):
        _check_margins(res, [g for line in lines for g in line], width,
                       width)


def test_ink_stays_inside_margins_with_jitter():
    t = make(150, 4000, quiet=False)
    res = t.resolve()
    for seed in range(5):
        _check_margins(res, placements(CJK_TEXT[:400], t, seed=seed), 150,
                       seed)


@pytest.mark.parametrize("blanks", [
    pytest.param(IDEOGRAPHIC_SPACE * 8, id="ideographic"),
    pytest.param("\t" * 3, id="tabs"),
    pytest.param(" " * 30, id="spaces"),
])
def test_leading_blanks_wider_than_the_line(blanks):
    t = make(90, 200)
    res = t.resolve()
    glyphs = placements(blanks + "荷塘月色", t)
    assert written(glyphs) == "荷塘月色"
    for g in glyphs:
        left, _, right, _ = ink_box(res, g)
        assert right <= 90 - MARGIN + OVERRUN, g


def test_spaces_at_start_of_wrapped_lines_are_dropped():
    text = "ab      cd      ef      gh      ij      kl      mn      op"
    blank = 6  # six of them make 36 px: a kept one would show
    t = make(110, 300, space_width=blank)
    res = t.resolve()
    lines = split_lines(placements(text, t))
    assert len(lines) >= 3
    starts = [ink_box(res, line[0])[0] for line in lines]
    for left in starts[1:]:
        assert abs(left - starts[0]) < blank / 2.0, starts
    # leading blanks of a paragraph are kept (blanks draw no randomness)
    assert (placements("    ab", t)[0].x
            == pytest.approx(placements("ab", t)[0].x + 4 * blank))


def test_tab_and_ideographic_space_advance():
    blank = 5
    t = make(300, 60, space_width=blank)

    def second_x(text):
        return placements(text, t)[1].x

    # blanks draw no randomness: what follows moves by their width exactly
    spaced = second_x("中 文")
    assert second_x("中\t文") == pytest.approx(spaced - blank + 2 * SIZE)
    assert second_x("a b") == pytest.approx(second_x("ab") + blank)
    # a full-width blank takes the room of a character
    xs = [g.x for g in placements("中" * 8, t)]
    pitch = (xs[-1] - xs[0]) / (len(xs) - 1)
    ideographic = second_x("中" + IDEOGRAPHIC_SPACE + "文") - spaced + blank
    assert ideographic == pytest.approx(pitch, rel=0.2)


def test_trailing_newline_is_ignored():
    t = make(160, 60)  # two lines per page
    assert len(drafts("中\n中", t)) == 1
    assert drafts("中\n中\n", t) == drafts("中\n中", t)


def test_trailing_blank_lines_add_no_page():
    t = make(160, 60)  # two lines per page
    assert len(drafts("中\n中\n\n", t)) == 1
    assert len(drafts("中\f\n", t)) == 1


def test_form_feed_breaks_page():
    t = make()
    assert [len(p.glyphs) for p in drafts("中\f文字", t)] == [1, 2]
    assert len(drafts("中\f", t)) == 1
    assert [len(p.glyphs) for p in drafts("中\f\f文", t)] == [1, 0, 1]


def test_zero_width_chars_are_ignored():
    t = make(quiet=False)
    assert (drafts("中\u200b文\ufeff字\u200d", t, seed=1)
            == drafts("中文字", t, seed=1))


@pytest.mark.parametrize("separator", ["\r", "\r\n", "\u2028"])
def test_line_separators_are_equivalent(separator):
    t = make(quiet=False)
    text = "中文\n字\n\nabc\n"
    assert (drafts(text.replace("\n", separator), t, seed=2)
            == drafts(text, t, seed=2))


def test_a_glyph_that_does_not_fit_never_leaves_a_line_empty():
    # one character per line: an empty line would push the rest down
    per_page = (400 - TOP - 4) // LS
    for seed in range(10):
        t = make(32, 400, quiet=False, tightness=0.0)
        pages = drafts("国" * 60, t, seed=seed)
        counts = [len(p.glyphs) for p in pages]
        assert counts == [per_page] * 3 + [60 - 3 * per_page], (seed, counts)
        for page in pages:
            rows = [round((baseline(g) - TOP) / LS) for g in page.glyphs]
            assert rows == list(range(1, len(rows) + 1)), (seed, rows)


# -- paragraphs ------------------------------------------------------------
def test_paragraph_spacing_shifts_later_lines():
    text = "中" * 15 + "\n中\n中"
    base = split_lines(placements(text, make(160, 300)))
    spaced = split_lines(placements(text, make(160, 300,
                                               paragraph_spacing=7)))
    assert len(base) == len(spaced) == 4
    offsets = [s[0].y - b[0].y for b, s in zip(base, spaced)]
    # the wrapped second line belongs to the first paragraph
    assert offsets == pytest.approx([0, 0, 7, 14])


def test_paragraph_indent_indents_first_lines():
    text = "中" * 20 + "\n" + "中" * 20
    plain = placements(text, make(160, 300))
    indented = placements(text, make(160, 300, paragraph_indent=24))
    # the indent draws no randomness: the first line moves as a whole
    assert indented[0].x == pytest.approx(plain[0].x + 24)
    starts = {}
    first = 0
    for line in split_lines(indented):
        starts[first] = line[0].x
        first += len(line)
    assert len(starts) >= 4 and 20 in starts
    body = [x for i, x in starts.items() if i not in (0, 20)]
    assert body
    for i in (0, 20):
        for x in body:
            assert starts[i] - x == pytest.approx(24, abs=CREEP), starts


# -- tightness -------------------------------------------------------------
def test_tightness_is_monotonic():
    ends = []
    for tightness in (0.0, 0.25, 0.5, 0.75, 1.0):
        glyphs = placements(POEM, make(800, 60, tightness=tightness))
        assert len(split_lines(glyphs)) == 1
        ends.append(glyphs[-1].x)
    assert all(a > b for a, b in zip(ends, ends[1:])), ends


def test_tightness_changes_line_count():
    # Narrow glyphs leave space for the two pitches to differ.
    text = ("一二三十日月山水人小中" * 40)[:400]
    loose = drafts(text, make(160, 2000, tightness=0.0))
    tight = drafts(text, make(160, 2000, tightness=1.0))
    assert len(split_lines(loose[0].glyphs)) > len(split_lines(
        tight[0].glyphs))


def _pitch(text: str, tightness: float) -> float:
    t = make(2000, 60, tightness=tightness)
    res = t.resolve()
    centres = [ink_centre(res, g)[0] for g in placements(text, t)]
    return (centres[-1] - centres[0]) / (len(centres) - 1)


def test_tightness_zero_gives_narrow_glyphs_a_full_cell():
    # 丨 is a sliver of ink, 国 fills its square
    loose = _pitch("丨" * 20, 0.0) / _pitch("国" * 20, 0.0)
    tight = _pitch("丨" * 20, 1.0) / _pitch("国" * 20, 1.0)
    assert loose > 0.65
    assert tight < 0.55
    assert tight < loose - 0.25


def test_tightness_one_sets_ink_to_ink():
    t = make(800, 60, tightness=1.0)
    res = t.resolve()
    glyphs = placements(POEM, t)
    gaps = [ink_box(res, b)[0] - ink_box(res, a)[2]
            for a, b in zip(glyphs, glyphs[1:])]
    # the writer's own gap between inks whatever the glyph widths: a touch
    # or a little overlap is fine, holes are not
    assert max(gaps) - min(gaps) < 0.1 * SIZE, gaps
    assert -0.15 * SIZE <= min(gaps) and max(gaps) <= 0.3 * SIZE, gaps


# -- grid --------------------------------------------------------------------
def _check_grid(t: Template, text: str, spread: float) -> None:
    """Ink centres at most ``spread`` cells away from their cell's centre."""
    res = t.resolve()
    cell_w, cell_h = res.cell
    per_row = int((res.size[0] - 2 * MARGIN) // cell_w)
    pages = drafts(text, t, seed=4)
    assert len(pages) == 1
    glyphs = pages[0].glyphs
    assert written(glyphs) == text
    for i, g in enumerate(glyphs):
        row, col = divmod(i, per_row)
        centre_x = MARGIN + (col + 0.5) * cell_w
        centre_y = TOP + (row + 1) * res.line_spacing - cell_h / 2.0
        cx, cy = ink_centre(res, g)
        assert abs(cx - centre_x) <= spread * cell_w, (i, g)
        assert abs(cy - centre_y) <= spread * cell_h, (i, g)


@pytest.mark.parametrize("quiet", [True, False])
def test_grid_puts_ink_centres_in_cells(quiet):
    # quiet: near the centre (the writer's habit); jittered: inside the cell
    _check_grid(make(120, 200, quiet, layout="grid"), POEM * 2,
                0.15 if quiet else 0.5)


def test_grid_cell_is_respected():
    t = make(130, 300, layout="grid", grid_cell=(24, 18))
    assert t.resolve().cell == (24.0, 18.0)
    _check_grid(t, POEM * 2, 0.15)


def test_legacy_grid_feature_equals_grid_layout():
    text = POEM + "，Hello。" + POEM
    legacy = make(quiet=False, features={Feature.GRID_LAYOUT})
    modern = make(quiet=False, layout="grid")
    assert legacy.resolve().layout == "grid"
    assert drafts(text, legacy, seed=9) == drafts(text, modern, seed=9)


def test_grid_punctuation_stays_in_its_cell():
    t = make(160, 200, layout="grid")
    res = t.resolve()
    cell_w, cell_h = res.cell
    glyphs = placements("春眠，不觉。晓处", t)
    assert len(split_lines(glyphs)) == 1
    for i, g in enumerate(glyphs):
        cx, cy = ink_centre(res, g)
        assert MARGIN + i * cell_w <= cx <= MARGIN + (i + 1) * cell_w
        assert TOP + LS - cell_h <= cy <= TOP + LS


# -- vertical ----------------------------------------------------------------
UPRIGHT = 0.1  # rad: the writer's habitual rotation and the column's tilt


def test_vertical_columns_run_right_to_left():
    t = make(120, 120, vertical=True)
    res = t.resolve()
    glyphs = placements(POEM, t)
    columns = split_columns(glyphs)
    assert len(columns) >= 3
    xs = [ink_centre(res, column[0])[0] for column in columns]
    assert xs[0] == pytest.approx(120 - MARGIN - LS / 2.0, abs=0.1 * LS)
    assert all(a > b for a, b in zip(xs, xs[1:])), xs
    for column in columns:
        ys = [ink_centre(res, g)[1] for g in column]
        assert all(a < b for a, b in zip(ys, ys[1:])), ys
        assert ys[0] > TOP
        assert all(abs(g.rotation) < UPRIGHT for g in column)


def test_vertical_rotates_latin_words():
    glyphs = placements("春眠abc不觉", make(120, 160, vertical=True))
    rotations = {g.char: g.rotation for g in glyphs}
    for ch in "abc":
        assert rotations[ch] == pytest.approx(-math.pi / 2, abs=UPRIGHT)
    for ch in "春眠不觉":
        assert abs(rotations[ch]) < UPRIGHT


def test_vertical_without_presentation_forms():
    font = synthetic_font("春，眠（觉）", SIZE)
    glyphs = placements("春，眠（觉）", make(120, 160, vertical=True, font=font))
    chars = "".join(g.char for g in glyphs)
    assert chars == "春，眠（觉）"  # the test font has no vertical forms
    rotations = {g.char: g.rotation for g in glyphs}
    assert abs(rotations["，"]) < UPRIGHT
    assert rotations["（"] == pytest.approx(-math.pi / 2, abs=UPRIGHT)


def test_vertical_uses_presentation_forms():
    font = synthetic_font("春眠觉，。（）︐︒︵︶", SIZE)
    t = make(120, 160, vertical=True, font=font)
    glyphs = placements("春，眠（觉）。", t)
    assert "".join(g.char for g in glyphs) == "春︐眠︵觉︶︒"
    assert all(abs(g.rotation) < UPRIGHT for g in glyphs)
    horizontal = placements("春，眠（觉）。", make(120, 160, font=font))
    assert written(horizontal) == "春，眠（觉）。"


def test_vertical_end_chars_never_start_a_column():
    text = CJK_TEXT[:300]
    for height in range(90, 200, 7):
        t = make(1200, height, vertical=True)
        for page in drafts(text, t):
            columns = split_columns(page.glyphs)
            for column in columns[1:]:
                assert column[0].char not in DEFAULT_END_CHARS, height


# -- fonts -------------------------------------------------------------------
def test_multiple_fonts_are_mixed():
    t = make(200, 2000, font=[get_default_font(SIZE), bytes_font(SIZE)])
    text = CJK_TEXT[:200] + ENGLISH
    glyphs = placements(text, t, seed=1)
    cjk = [g.font for g in glyphs if _text.is_cjk(g.char)]
    assert set(cjk) == {0, 1}
    # one font per Latin word
    ids = token_ids(text)
    words = {}
    for i, g in zip(ids, glyphs):
        if _text.is_word_char(g.char):
            words.setdefault(i, set()).add(g.font)
    assert all(len(fonts) == 1 for fonts in words.values())
    assert set().union(*words.values()) == {0, 1}


def test_fallback_fonts_fill_missing_chars():
    t = make(300, 100, font=latin_font(SIZE),
             fallback_fonts=[get_default_font(SIZE)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingGlyphWarning)
        glyphs = placements("Hello 世界，ok", t)
    assert written(glyphs) == "Hello世界，ok"
    for g in glyphs:
        assert g.font == (1 if _text.is_cjk(g.char) else 0), g


def test_fallback_fonts_reverse():
    t = make(300, 100, font=synthetic_font("中文", SIZE),
             fallback_fonts=[latin_font(SIZE)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingGlyphWarning)
        glyphs = placements("中文©", t)
    assert [g.font for g in glyphs] == [0, 0, 1]


def test_missing_glyph_warning():
    t = make(300, 100, fallback_fonts=[latin_font(SIZE)])
    with pytest.warns(MissingGlyphWarning, match="ก") as record:
        glyphs = placements("中ก文", t)
    message = str(record[0].message)
    assert "中" not in message and "文" not in message
    assert "".join(g.char for g in glyphs) == "中ก文"


# -- writer --------------------------------------------------------------------
def is_subsequence(part: Sequence[str], whole: Sequence[str]) -> bool:
    rest = iter(whole)
    return all(ch in rest for ch in part)


def test_typo_rate_is_a_plain_chance_per_char():
    # legacy typo_rate keeps its 8.x meaning: no spacing rules, so even a
    # short text gets slips, and every slip is a struck wrong character
    text = CJK_TEXT[:20]
    legacy = make(400, 4000, quiet=False, typo_rate=1.0)
    assert legacy.resolve().correction_rate == 1000.0
    glyphs = placements(text, legacy, 1)
    struck = [g for g in glyphs if g.flags & STRUCK]
    assert len(struck) >= 5
    assert not any(g.flags & (CARET | PARTIAL) for g in glyphs)


def test_corrections_keep_the_text():
    text = CJK_TEXT[:600]
    t = make(400, 4000, quiet=False, correction_rate=1000.0)
    kinds = set()
    for seed in range(8):
        glyphs = placements(text, t, seed)
        inserted = {i - 1 for i, g in enumerate(glyphs) if g.flags & CARET}
        for i, g in enumerate(glyphs):
            if g.flags & STRUCK:
                # a slip, crossed out and followed by the intended char
                fixed = glyphs[i + 1]
                assert not fixed.flags & CORRECTIONS, (seed, g, fixed)
                assert _text.is_cjk(g.char) and fixed.x > g.x, (seed, g)
                if g.flags & PARTIAL:  # abandoned half way
                    assert g.char == fixed.char, (seed, g, fixed)
                    kinds.add("partial")
                else:
                    assert g.char != fixed.char, (seed, g, fixed)
                    kinds.add("slip")
            elif g.flags & OVERLAY:
                kinds.add("retrace")
            elif g.flags & CARET:
                kinds.add("caret")
        # every char is written once; a forgotten one is added above the
        # line, next to its caret
        assert sorted(written(glyphs)) == sorted(visible(text)), seed
        rest = [g.char for i, g in enumerate(glyphs)
                if i not in inserted and not g.flags & CORRECTIONS]
        assert len(rest) == len(visible(text)) - len(inserted)
        assert is_subsequence(rest, visible(text)), seed
    assert kinds == {"slip", "partial", "retrace", "caret"}


def test_no_corrections_by_default():
    glyphs = placements(CJK_TEXT[:600], make(400, 4000, quiet=False),
                        seed=3)
    assert not any(g.flags & (CORRECTIONS | PARTIAL) for g in glyphs)
    assert written(glyphs) == visible(CJK_TEXT[:600])


def _mess_trend(fatigue: float, seed: int) -> float:
    """Mean mess of the last 300 chars over that of the first 300."""
    t = make(200, 4000, quiet=False, fatigue=fatigue)
    mess = [g.mess for g in placements(CJK_TEXT[:1200], t, seed)]
    return float(np.mean(mess[-300:]) / np.mean(mess[:300]))


def test_fatigue_grows_mess():
    tired = np.mean([_mess_trend(1.0, seed) for seed in range(4)])
    rested = np.mean([_mess_trend(0.0, seed) for seed in range(4)])
    assert tired > 1.2
    assert tired > rested + 0.2


# -- errors ------------------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    dict(line_spacing=SIZE - 1),
    dict(width=40, left_margin=15, right_margin=15),
    dict(height=30, top_margin=10, bottom_margin=10),
    dict(word_spacing=-(SIZE // 2)),
    dict(word_spacing=-SIZE),
    dict(vertical=True, width=40, left_margin=10, right_margin=11),
    dict(vertical=True, height=30, top_margin=8, bottom_margin=8),
])
def test_layout_errors(kwargs):
    with pytest.raises(LayoutError):
        drafts("中文", make(**kwargs))


def test_word_spacing_just_above_limit_is_fine():
    assert drafts("中文", make(word_spacing=-(SIZE // 2) + 1))


# -- word spaces, ink overlaps and sign-offs -----------------------------------
def test_latin_word_space_is_clearly_wider_than_letter_gaps():
    """A handwritten word space is 0.6-0.8 em ink to ink; at 0.3-0.4 em
    it matches the gaps between letters and "CET6 469" reads CET6469."""
    text = "CET6 469 Hello world 2026 10 22 the quick brown fox"
    words = text.split()
    for quiet in (True, False):
        t = make(2000, 60, quiet)
        res = t.resolve()
        for seed in range(3):
            glyphs = placements(text, t, seed)
            assert written(glyphs) == visible(text)
            boxes = [ink_box(res, g) for g in glyphs]
            gaps, i = [], 0
            for word in words:
                gaps.append([boxes[j + 1][0] - boxes[j][2]
                             for j in range(i, i + len(word) - 1)])
                i += len(word)
            i = 0
            for k, word in enumerate(words[:-1]):
                i += len(word)
                space = boxes[i][0] - boxes[i - 1][2]
                near = max(gaps[k][-1:] + gaps[k + 1][:1] or [0.0])
                assert 0.45 * SIZE < space < 1.0 * SIZE, (seed, word)
                assert space > near + 0.15 * SIZE, (seed, word, space, near)
    # CJK blanks keep their width: narrower than a Latin word space
    t = make(2000, 60)
    cjk = placements("中 文", t)
    latin = placements("ab cd", t)
    assert cjk[1].x - cjk[0].x < latin[2].x - latin[1].x + 0.6 * SIZE


def _hand_profile(path, chars: str):
    """A synthetic hand: the test font drawn into sample cells, with
    learned habits of a tight writer (gap 0.11 h, spread 0.11 h)."""
    from handright.hand import HandProfile
    import PIL.ImageDraw
    profile = HandProfile(str(path), create=True)
    font = get_default_font(64)
    for ch in sorted(set(chars)):
        cell = PIL.Image.new("L", (100, 100), 255)
        draw = PIL.ImageDraw.Draw(cell)
        left, top, right, bottom = draw.textbbox((0, 0), ch, font=font)
        draw.text(((100 - right - left) / 2, (100 - bottom - top) / 2), ch,
                  font=font, fill=0)
        profile.add_cell(ch, cell)
    profile.set_habits({"gap": 0.11, "gap_sd": 0.11}, 50)
    return profile


@pytest.mark.parametrize("style", ["casual", "messy"])
def test_learned_tight_gaps_touch_but_never_overprint(tmp_path, style,
                                                      monkeypatch):
    """Learned ink-to-ink habits (tightness 1, gap 0.11 h, spread 0.11 h):
    neighbours may touch, but their inks, tilted and slanted as drawn,
    never overlap by more than 0.02 h (了's hook inside 看)."""
    from handright import _analysis
    from handright import _layout
    text = "我看了一下医生说需要去医院检查身体今天下午我们去了学校旁边的图书馆"
    profile = _hand_profile(tmp_path / "hand", text)
    t = make(1200, 400, quiet=False, font=get_default_font(40),
             hand=profile.path, line_spacing=60, style=style)
    res = t.resolve()
    assert res.tightness == 1.0 and res.char_gap == pytest.approx(0.11)
    cal = next(c for c in (_analysis.calibrate(s, res.supersample)
                           for s in res.font_states) if c is not None)
    h = cal.h

    def worst(seeds):
        out = []
        for seed in seeds:
            for line in split_lines(placements(text, t, seed), pitch=60):
                boxes = [ink_box(res, g) for g in line]
                out += [b[0] - a[2] for a, b in zip(boxes, boxes[1:])]
        return min(out) / h

    assert worst(range(6)) >= -0.02 - 1e-6
    # without the clamp the same writer overprints
    monkeypatch.setattr(_layout._Line, "_reach",
                        lambda self, item, u, right: None)
    assert worst(range(6)) < -0.05


def _signoff_rows(glyphs, sign: str):
    """The rows (lists of chars) the sign-off ``sign`` ends the text on."""
    want = [c for c in sign if not c.isspace()]
    tail = [g for g in glyphs if not g.flags & CORRECTIONS][-len(want):]
    assert [g.char for g in tail] == want
    rows = []
    for g in tail:
        y = baseline(g)
        if rows and abs(y - rows[-1][0]) < LS / 2:
            rows[-1][1].append(g)
        else:
            rows.append((y, [g]))
    return [r[1] for r in rows]


SIGNOFFS = ("2026年10月22日", "学生：李明", "李四敬上", "2026.10.22",
            "学生：李明　　2026年10月22日", "高二（3）班学生王小明")


def _right_aligned(res, row) -> bool:
    """The row ends a little in from the right margin: 0.5-2 units, on
    grid paper shifted by whole cells (so up to three short of the row's
    last full cell)."""
    width = res.size[0]
    right = max(ink_box(res, g)[2] for g in row)
    if res.layout == "grid":
        cell = res.cell[0]
        last = MARGIN + (width - 2 * MARGIN) // cell * cell
        return right > last - 3.2 * cell
    return right > width - MARGIN - 3.0 * SIZE


@pytest.mark.parametrize("grid", [False, True])
def test_signoff_never_wraps_where_its_text_fits(grid):
    """A sign-off (a paragraph opening with four or more blanks) is
    right-aligned and kept whole: wherever the same text fits on a line
    as a plain paragraph it stays on one row, on grid paper too (a date's
    last char was seen alone on the next row)."""
    kw = {"layout": "grid"} if grid else {}
    for width in range(120, 300, 11):
        t = make(width, 400, quiet=False, **kw)
        res = t.resolve()
        for sign in SIGNOFFS:
            for seed in range(3):
                plain = placements(POEM + "\n" + sign, t, seed)
                whole = len(_signoff_rows(plain, sign)) == 1
                signed = placements(POEM + "\n" + IDEOGRAPHIC_SPACE * 8
                                    + sign, t, seed)
                rows = _signoff_rows(signed, sign)
                if whole:
                    assert len(rows) == 1, (width, sign, seed)
                    assert _right_aligned(res, rows[0]), (width, sign)


@pytest.mark.parametrize("grid", [False, True])
def test_long_signoff_breaks_at_its_blank_never_leaving_one_char(grid):
    """A sign-off longer than a line breaks at its own blank (name |
    date) or else leaves at least three chars and whole words for the
    next row, which is right-aligned too."""
    kw = {"layout": "grid"} if grid else {}
    for width in range(100, 200, 9):
        t = make(width, 600, quiet=False, **kw)
        res = t.resolve()
        for sign in SIGNOFFS:
            parts = [p for p in sign.split(IDEOGRAPHIC_SPACE) if p]
            for seed in range(2):
                text = POEM + "\n" + IDEOGRAPHIC_SPACE * 6 + sign
                rows = _signoff_rows(placements(text, t, seed), sign)
                if len(rows) == 1:
                    continue
                chars = ["".join(g.char for g in r) for r in rows]
                assert min(map(len, chars)) >= 3 or chars[:len(parts)] \
                    == parts[:len(chars)], (width, sign, seed, chars)
                if sign != "2026.10.22":  # a word longer than the line
                    for a, b in zip(chars, chars[1:]):  # numbers stay whole
                        assert not (a[-1].isdigit() and b[0].isdigit()), \
                            (width, sign, chars)
                for r in rows:
                    assert _right_aligned(res, r), (width, sign, chars)

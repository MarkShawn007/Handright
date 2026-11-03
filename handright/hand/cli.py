# coding: utf-8
"""``handright hand``: the personal-handwriting workflow from a shell.

Built for AI agents (Claude Code and friends) that can run commands and
look at images but cannot draw::

    handright hand init ~/my-hand
    handright hand sheet ~/my-hand --chars auto --target essay.txt -o s.pdf
    #   ... the user prints s.pdf, writes it and takes a photo ...
    handright hand ingest ~/my-hand photo.jpg        # look at review image
    handright hand remove ~/my-hand 字#2              # drop a bad sample
    handright hand plan ~/my-hand --target essay.txt  # what to write next
    handright hand render ~/my-hand essay.txt -o preview.png --compare

    # handwriting the user already has (notes, letters):
    handright hand segment notes.jpg --work-dir seg   # look at contact.png
    handright hand label ~/my-hand --session seg --line L1="今天 天气 很 好，"
    handright hand habits ~/my-hand   # spacing and layout learned from it

Every subcommand accepts ``--json`` and then prints exactly one JSON object
on stdout (``ok``, ``command``, results, ``next`` suggestions, or
``error``/``hint``); logs go to stderr. Exit codes: 0 ok, 1 failure,
2 usage error. ``python -m handright.hand ...`` runs the same commands.

The main ``handright`` CLI mounts this group with :func:`register`; every
leaf parser sets ``func`` (call ``args.func(args)`` for the exit code),
which is :func:`run`.
"""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import traceback
import unicodedata
from collections import Counter
from typing import (Any, Callable, Dict, Iterable, List, Optional, Sequence,
                    Tuple)

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

from handright.hand.profile import HandProfile, compute_stats

__all__ = (
    "register",
    "build_parser",
    "main",
    "run",
    "review_sheets",
    "render_preview",
    "text_sources",
    "CommandError",
    "MAX_SIDE",
)

#: Longest side of any image written for an agent to look at, px.
MAX_SIDE = 2000
#: Samples below this quality are outlined in orange on review sheets.
LOW_QUALITY = 0.6
DEFAULT_PREFIX = "python -m handright.hand"
_DESCRIPTION = (
    "Personal handwriting: collect the user's own characters (printed "
    "practice sheets or photos of existing handwriting), check them by "
    "looking at review images, plan what to write next and write text "
    "with the user's own glyphs. Workflow: init -> sheet -> ingest -> "
    "review/remove -> plan -> sheet ... ; segment -> label for free "
    "handwriting; render to preview.")

_INK = (20, 30, 80)
_ORANGE = (235, 130, 0)
_GRID = (215, 215, 215)
_BASE = (255, 190, 190)
_LABEL = (70, 70, 70)
_ARGV: Optional[List[str]] = None  # argv of main(), to spot --json early


class CommandError(Exception):
    """A failure reported as ``{"ok": false, "error", "hint"}``; ``code``
    is the exit code (1 failure, 2 usage)."""

    def __init__(self, message: str, hint: Optional[str] = None,
                 code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.code = code


def _usage(message: str, hint: Optional[str] = None) -> CommandError:
    return CommandError(message, hint, 2)


# -- output -------------------------------------------------------------------
def _write(stream, text: str) -> None:
    try:
        stream.write(text)
    except UnicodeEncodeError:  # e.g. a legacy Windows console code page
        enc = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(enc, "backslashreplace").decode(enc))
    stream.flush()


def _print_json(obj: dict) -> None:
    try:
        text = json.dumps(obj, ensure_ascii=False, indent=1)
        sys.stdout.write(text + "\n")
    except UnicodeEncodeError:
        sys.stdout.write(json.dumps(obj, ensure_ascii=True, indent=1) + "\n")
    sys.stdout.flush()


def _log(message: str) -> None:
    _write(sys.stderr, message.rstrip("\n") + "\n")


def _wants_json() -> bool:
    argv = _ARGV if _ARGV is not None else sys.argv[1:]
    return "--json" in argv


def _quote(part: str) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline([part])
    return shlex.quote(part)


def _cmd(args, *parts) -> str:
    """A command line suggestion with this CLI's own prefix."""
    prefix = getattr(args, "_hand_prefix", DEFAULT_PREFIX)
    return " ".join([prefix] + [_quote(str(p)) for p in parts])


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that answers usage errors in JSON under --json."""

    def error(self, message: str):
        if _wants_json():
            name = getattr(self, "_hand_name", None)
            _print_json({"ok": False,
                         "command": "hand " + name if name else "hand",
                         "error": message,
                         "hint": "run '{} --help'".format(self.prog),
                         "exit_code": 2})
            sys.exit(2)
        self.print_usage(sys.stderr)
        self.exit(2, "{}: error: {}\n".format(self.prog, message))


# -- helpers ------------------------------------------------------------------
def _path(value) -> str:
    return os.path.abspath(os.path.expanduser(os.fspath(value)))


def _open(args, path) -> HandProfile:
    path = _path(path)
    try:
        return HandProfile(path)
    except FileNotFoundError:
        raise CommandError(
            "no handwriting profile at {}".format(path),
            "create it first: {}".format(_cmd(args, "init", path)))
    except ValueError as e:
        raise CommandError(str(e), "pass the profile directory (the one "
                                   "holding profile.json)")


def _font_spec(value: Optional[str]):
    """"path", "path#index" or a font name -> what the hand modules take."""
    if value is None:
        return None
    m = re.match(r"^(.*)#(\d+)$", value)
    if m and os.path.isfile(_path(m.group(1))):
        return _path(m.group(1)), int(m.group(2))
    if os.path.isfile(_path(value)):
        return _path(value)
    try:
        from handright import fontfinder
        info = fontfinder.find_font(value)
        return info.path, info.index
    except Exception:
        raise _usage("font not found: {}".format(value),
                     "pass a .ttf/.otf/.ttc path ('x.ttc#1' picks a face)")


def _label_spec(value: Optional[str]):
    """``(path, index)`` of a font for Chinese labels, or None."""
    from handright.hand import sheet as _sheet
    return _sheet.find_label_font(_font_spec(value))


def _reference_arg(value: Optional[str]):
    """``--reference`` for synthesis: None (the installed default) or
    ``(path, index)``."""
    spec = _font_spec(value)
    if isinstance(spec, str):
        return spec, 0
    return spec


def _decode(data: bytes, name: str) -> str:
    """Text of a file: UTF-8 (with or without BOM), UTF-16 with a BOM, or
    GB18030 (what Chinese Windows editors save as "ANSI")."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise _usage("{} is neither UTF-8 nor GB18030 text".format(name))


def _read_file(name: str, what: str = "target file") -> str:
    try:
        with open(_path(name), "rb") as fh:
            return _decode(fh.read(), name)
    except OSError as e:
        raise _usage("can not read {} {}: {}".format(what, name,
                                                     e.strerror or e))


def _read_texts(files: Optional[Sequence[str]],
                texts: Optional[Sequence[str]]) -> List[str]:
    out = []
    for f in files or ():
        if f == "-":
            out.append(sys.stdin.read())
            continue
        out.append(_read_file(f))
    out.extend(t for t in texts or () if t)
    return out


def _visible(text: str) -> List[str]:
    from handright._text import iter_visible_chars
    return list(iter_visible_chars(text))


def _unique(chars: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for c in chars:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _page(value: str):
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[xX×*]\s*(\d+(?:\.\d+)?)\s*$",
                 value)
    if m:
        return float(m.group(1)), float(m.group(2))
    return value


def _capacity(page, dpi: int, cell_mm: float, cols: Optional[int],
              rows: Optional[int]) -> int:
    """Cells on one sheet page with these settings."""
    from handright.hand import sheet as _sheet
    try:
        _, w, h = _sheet._page_mm(page)
        grid = _sheet._geometry(w, h, int(dpi), cell_mm, cols, rows)
    except ValueError as e:
        raise _usage(str(e))
    return int(grid["cols"] * grid["rows"])


def _char_spec(value: str) -> Tuple[str, Optional[int]]:
    """"字", "字#2" or "U+5B57#2" -> (char, index or None)."""
    value = unicodedata.normalize("NFC", value.strip())
    m = re.match(r"^(?:U\+|u\+)([0-9A-Fa-f]{4,6})(?:#(\d+))?$", value)
    if m:
        return chr(int(m.group(1), 16)), (int(m.group(2)) if m.group(2)
                                          is not None else None)
    if len(value) == 1:
        return value, None
    head, sep, tail = value.rpartition("#")
    if sep and len(head) == 1 and tail.isdigit():
        return head, int(tail)
    raise _usage("bad sample {!r}: use a character, 字#index or "
                 "U+5B57#index".format(value))


def _profile_counts(prof: HandProfile) -> dict:
    return {"path": prof.path, "chars": len(prof.chars()),
            "samples": len(prof)}


def _all_items(prof: HandProfile, chars: Optional[Iterable[str]] = None
               ) -> List[Tuple[str, int]]:
    pool = sorted(prof.chars()) if chars is None else chars
    return [(ch, i) for ch in pool for i in range(len(prof.samples(ch)))]


# -- review sheets ------------------------------------------------------------
def _ttf(spec, size: int):
    if spec is not None:
        try:
            return PIL.ImageFont.truetype(spec[0], size, index=spec[1])
        except (OSError, ValueError):
            pass
    try:
        return PIL.ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return PIL.ImageFont.load_default()


def _glyph_test(spec, font) -> Callable[[str], bool]:
    if spec is None:
        return lambda ch: ch.isascii() and ch.isprintable()
    from handright import _fonts
    try:
        state = _fonts.font_state(font)
    except TypeError:
        return lambda ch: ch.isascii()
    return lambda ch: _fonts.has_glyph(state, ch)


def _review_layout(cell: int, cols: int, rows: Optional[int],
                   max_side: int = MAX_SIDE) -> Tuple[int, int, int, int,
                                                      int]:
    """``(cell, cols, rows, label_h, header)`` of a review page."""
    cell = max(int(cell), 48)
    cols = max(1, min(int(cols), max_side // cell))
    label_h = max(cell // 4, 18)
    header = 34
    if rows is None:
        rows = (max_side - header) // (cell + label_h)
    return cell, cols, max(int(rows), 1), label_h, header


def review_sheets(profile, items: Optional[Sequence] = None, *,
                  font=None, cell: int = 112, cols: int = 12,
                  rows: Optional[int] = None, max_side: int = MAX_SIDE,
                  title: Optional[str] = None,
                  notes: Optional[Dict[Tuple[str, int], str]] = None,
                  low_quality: float = LOW_QUALITY
                  ) -> List[PIL.Image.Image]:
    """Contact sheets of samples for visual QA by a person or an agent.

    ``items`` are ``(char, index)`` pairs (default: every sample). Each
    sample is drawn in its em square with the baseline in light red and
    labelled ``字#index`` (``U+5B57#index`` without a Chinese ``font``,
    path or ``(path, index)``) plus its quality; samples below
    ``low_quality`` get an orange frame, ``notes`` adds a short remark.
    Pages hold at most ``rows`` x ``cols`` samples and stay within
    ``max_side`` px.
    """
    from handright.hand import sheet as _sheet
    prof = profile if isinstance(profile, HandProfile) \
        else HandProfile(_path(profile))
    items = _all_items(prof) if items is None else [
        (str(c), int(i)) for c, i in items]
    notes = notes or {}
    spec = _sheet.find_label_font(font)
    cell, cols, rows, label_h, header = _review_layout(cell, cols, rows,
                                                       max_side)
    per_page = cols * rows
    chunks = [items[k:k + per_page]
              for k in range(0, len(items), per_page)] or [[]]
    label_font = _ttf(spec, label_h - 6)
    small = _ttf(spec, max(label_h // 2, 10))
    head_font = _ttf(spec, 18)
    has_glyph = _glyph_test(spec, label_font)
    name = title or "hand '{}'".format(prof.name)
    pages = []
    for k, chunk in enumerate(chunks):
        n_rows = max((len(chunk) + cols - 1) // cols, 1)
        sheet = PIL.Image.new("RGB", (cols * cell,
                                      header + n_rows * (cell + label_h)),
                              "white")
        draw = PIL.ImageDraw.Draw(sheet)
        first = k * per_page + 1
        head = "{} - page {}/{} - samples {}-{} of {} - orange frame: " \
               "quality < {}".format(name, k + 1, len(chunks), first,
                                     first + len(chunk) - 1, len(items),
                                     low_quality)
        if not all(has_glyph(c) for c in head if not c.isascii()):
            head = head.encode("ascii", "replace").decode("ascii")
        draw.text((6, 8), head, fill=_LABEL, font=head_font)
        for j, (ch, i) in enumerate(chunk):
            x = (j % cols) * cell
            y = header + (j // cols) * (cell + label_h)
            samples = prof.samples(ch)
            if not 0 <= i < len(samples):
                continue
            s = samples[i]
            inner = cell - 8
            try:
                alpha = prof.alpha(s)
            except OSError:
                alpha = None
            base = y + 4 + int(prof.baseline * inner)
            draw.line([x + 4, base, x + 4 + inner, base], fill=_BASE)
            if alpha is not None:
                em = PIL.Image.new("L", (prof.em, prof.em), 0)
                em.paste(PIL.Image.fromarray(alpha), tuple(s.box[:2]))
                em = em.resize((inner, inner), PIL.Image.LANCZOS)
                ink = PIL.Image.new("RGB", em.size, _INK)
                sheet.paste(ink, (x + 4, y + 4), em)
            low = s.quality < low_quality
            draw.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2],
                           outline=_ORANGE if low else _GRID,
                           width=3 if low else 1)
            note = notes.get((ch, i))
            if note:
                draw.text((x + 6, y + 5), note[:14], fill=_ORANGE,
                          font=small)
            label = "{}#{}".format(ch if has_glyph(ch) else
                                   "U+{:04X}".format(ord(ch)), i)
            draw.text((x + 4, y + cell + label_h // 2), label, fill=_LABEL,
                      font=label_font, anchor="lm")
            draw.text((x + cell - 4, y + cell + label_h // 2),
                      "{:.2f}".format(s.quality),
                      fill=_ORANGE if low else (150, 150, 150), font=small,
                      anchor="rm")
        pages.append(sheet)
    return pages


def _save_pages(pages: Sequence[PIL.Image.Image], out: str) -> List[str]:
    out = _path(out)
    stem, ext = os.path.splitext(out)
    if not ext:
        ext = ".png"
        out = stem + ext
    os.makedirs(os.path.dirname(out), exist_ok=True)
    files = []
    for k, page in enumerate(pages):
        path = out if len(pages) == 1 else "{}-{}{}".format(stem, k + 1,
                                                            ext)
        page.save(path)
        files.append(path)
    return files


# -- rendering ----------------------------------------------------------------
def text_sources(template, text: str) -> dict:
    """Which glyph source writes each character of ``text``.

    ``template`` is a :class:`handright.Template` with a hand. Returns
    unique-char strings and occurrence counts for ``hand`` (the writer's
    own samples), ``synthesized`` (assembled from their components),
    ``pen`` (procedural punctuation), ``font`` and ``missing``, plus
    ``hand_share`` (occurrences in the writer's own samples) and
    ``own_share`` (hand + synthesized).
    """
    from handright import _fonts
    states = template.font_states
    n_hand = template.font_tiers[0]
    hand = states[0] if n_hand else None
    profile = HandProfile(hand.path) if hand is not None else None
    fonts = states[n_hand:]
    try:
        from handright._marks import MARKS
    except ImportError:  # pragma: no cover
        MARKS = frozenset()
    marks = MARKS if template.procedural_punctuation else frozenset()
    occ = Counter(_visible(text))
    kinds: Dict[str, List[str]] = {k: [] for k in
                                   ("hand", "synthesized", "pen", "font",
                                    "missing")}
    counts: Counter = Counter()
    for ch in _unique(_visible(text)):
        if profile is not None and ch in profile:
            kind = "hand"
        elif hand is not None and hand.synthesize and \
                _fonts.has_glyph(hand, ch):
            kind = "synthesized"
        elif ch in marks:
            kind = "pen"
        elif any(_fonts.has_glyph(s, ch) for s in fonts):
            kind = "font"
        else:
            kind = "missing"
        kinds[kind].append(ch)
        counts[kind] += occ[ch]
    total = sum(occ.values())
    return {
        "chars": {k: "".join(v) for k, v in kinds.items()},
        "unique": {k: len(v) for k, v in kinds.items()},
        "occurrences": {k: counts.get(k, 0) for k in kinds},
        "total": total,
        "hand_share": round(counts["hand"] / float(total), 4) if total
        else 0.0,
        "own_share": round((counts["hand"] + counts["synthesized"])
                           / float(total), 4) if total else 0.0,
    }


def _default_font():
    try:
        from handright import fontfinder
        info = fontfinder.default_font_info(prefer_handwriting=True)
        return info.path, info.index
    except Exception:
        return None


def render_preview(profile, text: str, *, font=None, size: int = 96,
                   width: int = 1600, style: str = "neat", seed=0,
                   synthesize: bool = True, use_hand: bool = True
                   ) -> Tuple[List[PIL.Image.Image], dict]:
    """Write ``text`` on plain white pages with the hand (falling back to
    ``font``: path, ``(path, index)`` or None for the installed default).

    Returns ``(pages, info)``; ``info`` has the font used and, with the
    hand, :func:`text_sources`. ``use_hand=False`` renders the same text
    with the font alone (for a side-by-side comparison).
    """
    from handright import Template, handwrite
    prof = profile if isinstance(profile, HandProfile) \
        else HandProfile(_path(profile))
    if not text.strip():
        raise ValueError("no text to write")
    if isinstance(font, str):
        font = (font, 0)
    if font is None:
        font = _default_font()
    face = None
    if font is not None:
        face = PIL.ImageFont.truetype(font[0], int(size), index=font[1])
    if face is None and not use_hand:
        raise ValueError("no font to compare with; pass font=")
    size = int(size)
    margin = int(size * 0.6)
    spacing = int(size * 1.5)
    width = max(int(width), 4 * size)
    per_line = max(int((width - 2 * margin) // (size * 1.2)), 1)
    lines = 0
    for para in text.split("\n"):
        lines += max(1, math.ceil(len(_visible(para)) / float(per_line)))
    height = 2 * margin + int((lines + 0.6) * spacing)
    height = min(max(height, 2 * margin + spacing), 8000)
    template = Template(
        background=PIL.Image.new("RGB", (width, height), "white"),
        font=face, font_size=size, line_spacing=spacing,
        left_margin=margin, right_margin=margin, top_margin=margin,
        bottom_margin=margin // 2, style=style,
        hand=prof.path if use_hand else None, hand_synthesize=synthesize)
    pages = list(handwrite(text, template, seed=seed))
    info: Dict[str, Any] = {"font": list(font) if font else None,
                            "size": size, "style": style, "seed": seed,
                            "page_size": [width, height]}
    if use_hand:
        info["sources"] = text_sources(template, text)
    return pages, info


def _trim_bottom(pages: List[PIL.Image.Image],
                 plain: List[PIL.Image.Image], margin: int
                 ) -> Tuple[List[PIL.Image.Image], List[PIL.Image.Image]]:
    """Cut the empty paper below the writing (the same height for a page
    and its comparison page, so they line up)."""
    def bottom(page: PIL.Image.Image) -> int:
        rows = np.flatnonzero((np.asarray(page.convert("L")) < 200).any(
            axis=1))
        return int(rows[-1]) + 1 if rows.size else 0

    for k, page in enumerate(pages):
        other = plain[k] if k < len(plain) else None
        low = max(bottom(page), bottom(other) if other is not None else 0)
        height = min(page.height, max(low + margin, 2 * margin))
        pages[k] = page.crop((0, 0, page.width, height))
        if other is not None and other.size == page.size:
            plain[k] = other.crop((0, 0, other.width, height))
    return pages, plain


def _ink_fraction(image: PIL.Image.Image) -> float:
    gray = np.asarray(image.convert("L"))
    return round(float((gray < 160).mean()), 5)


# -- commands -----------------------------------------------------------------
def _cmd_init(args) -> dict:
    path = _path(args.profile)
    if os.path.isfile(path):
        raise CommandError("{} is a file, not a directory".format(path))
    existed = os.path.exists(os.path.join(path, "profile.json"))
    try:
        prof = HandProfile(path, create=True, name=args.name)
    except ValueError as e:
        raise CommandError(str(e))
    result = {"profile": prof.path, "created": not existed,
              "name": prof.name, "chars": len(prof.chars()),
              "samples": len(prof)}
    if existed and args.name and args.name != prof.name:
        result["warning"] = ("profile already existed; --name ignored "
                             "(it is still {!r})".format(prof.name))
    result["message"] = "{} handwriting profile {!r} at {} ({} chars, {} " \
                        "samples).".format("Created" if not existed
                                           else "Found existing",
                                           prof.name, prof.path,
                                           result["chars"],
                                           result["samples"])
    result["next"] = [
        _cmd(args, "sheet", prof.path, "--chars", "auto", "-o",
             "sheet.pdf") + "   # first practice sheet (add --target "
                            "FILE to focus on a text)",
        _cmd(args, "segment", "notes.jpg", "--work-dir", "seg") +
        "   # or: cut up a photo of handwriting the user already has",
    ]
    return result


def _cmd_sheet(args) -> dict:
    from handright.hand import plan as _plan
    from handright.hand import sheet as _sheet
    prof = _open(args, args.profile)
    page = _page(args.page)
    repeats = max(int(args.repeats), 1)
    capacity = _capacity(page, args.dpi, args.cell_mm, args.cols, args.rows)
    result: Dict[str, Any] = {"profile": prof.path}
    auto = args.chars is not None and args.chars.strip().lower() == "auto"
    if not auto and (args.target or args.target_text or args.batch
                     or args.no_punctuation or args.no_synth
                     or args.reference or args.min_quality is not None):
        raise _usage("--target, --target-text, --batch, --no-punctuation, "
                     "--no-synth, --reference and --min-quality only apply "
                     "to --chars auto")
    if args.batch is not None and args.batch < 1:
        raise _usage("--batch must be at least 1")
    if auto:
        targets = _read_texts(args.target, args.target_text)
        batch = args.batch or max(capacity // repeats, 1)
        quality = (_plan.MIN_QUALITY if args.min_quality is None
                   else args.min_quality)
        plan = _plan.make_plan(prof, targets, batch=batch, max_rounds=1,
                               include_punctuation=not args.no_punctuation,
                               min_quality=quality,
                               synthesis=not args.no_synth,
                               reference=_reference_arg(args.reference))
        chars = list(plan["next_batch"])
        rounds = plan["rounds"]
        result["source"] = "plan"
        result["plan"] = {
            "summary": plan["summary"], "batch": batch,
            "why": rounds[0]["why"] if rounds else "",
            "why_zh": rounds[0]["why_zh"] if rounds else "",
            "tiers": rounds[0]["counts"] if rounds else {},
            "by_tier": rounds[0]["by_tier"] if rounds else {},
            "coverage_after": rounds[0]["coverage_after"] if rounds
            else None}
    else:
        if args.chars_file:
            text = _read_file(args.chars_file, "characters file")
        else:
            text = args.chars
        chars = _sheet.writable_chars(text)
        if args.unique:
            chars = _unique(chars)
        result["source"] = "given"
    if not chars:
        raise CommandError("no characters to write on the sheet",
                           "the profile may already cover everything "
                           "planned; pass --chars or --target", 1)
    spec = _label_spec(args.label_font)
    if spec is None:
        result["warning"] = ("no Chinese font found for the printed "
                             "labels; they show code points (U+XXXX). Pass "
                             "--label-font FONT.ttf")
    try:
        sheets = _sheet.make_sheet(
            prof, chars, repeats=repeats, page=page, dpi=args.dpi,
            cell_mm=args.cell_mm, cols=args.cols, rows=args.rows,
            label_font=spec, title=args.title, guides=args.guides,
            dropout_color=args.dropout_color, sheet_id=args.sheet_id)
        files = _sheet.save_sheets(sheets, _path(args.output),
                                   manifest_json=args.manifest)
    except ValueError as e:
        raise _usage(str(e))
    result.update({
        "files": files,
        "pages": len(sheets),
        "cells": sum(len(s.manifest["cells"]) for s in sheets),
        "cells_per_page": capacity,
        "chars": "".join(chars),
        "count": len(chars),
        "repeats": repeats,
        "sheets": [{"sheet_id": s.sheet_id,
                    "page": s.manifest["page_index"] + 1,
                    "cells": len(s.manifest["cells"]),
                    "chars": "".join(s.chars)} for s in sheets],
        "label_font": list(spec) if spec else None,
    })
    result["message"] = (
        "Wrote {} ({} page{}, {} cells for {} characters). Print at 100% "
        "scale, write one character per cell in black or blue pen, then "
        "photograph each page flat with all four corner markers in view."
        .format(", ".join(files), len(sheets), "s" if len(sheets) > 1
                else "", result["cells"], len(chars)))
    result["next"] = [
        "show the user {} and ask them to print it, fill it in and send a "
        "photo of every page".format(files[0]),
        _cmd(args, "ingest", prof.path, "photo.jpg"),
    ]
    return result


def _ingest_review(args, prof: HandProfile, report: dict,
                   spec) -> Optional[str]:
    """A readable review sheet of the samples cut from one photo."""
    items, notes = [], {}
    for smp in report.get("samples", ()):
        items.append((smp["char"], smp["index"]))
    for flag in report.get("flagged", ()):
        if flag.get("index") is not None:
            notes[(flag["char"], flag["index"])] = flag["reason"]
    if not items:
        return None
    out = report.get("review_image")
    if not out:
        out = os.path.join(_path(args.review_dir or os.path.join(
            prof.path, "review")), "{}-review.png".format(
            report.get("sheet_id") or "photo"))
    pages = review_sheets(prof, items, font=spec, notes=notes,
                          title="sheet {}".format(report.get("sheet_id")))
    return _save_pages(pages, out)[0]


def _cmd_ingest(args) -> dict:
    from handright.hand import ingest as _ingest
    prof = _open(args, args.profile)
    review_dir = None
    if not args.no_review:
        review_dir = _path(args.review_dir or os.path.join(prof.path,
                                                           "review"))
    spec = _label_spec(args.label_font) if review_dir else None
    func = _ingest.ingest_scan if args.scan else _ingest.ingest_photo
    manifest = _path(args.manifest) if args.manifest else None
    reports = []
    for photo in args.photos:
        path = _path(photo)
        _log("ingesting {}".format(path))
        try:
            report = func(prof, path, sheet_id=args.sheet_id,
                          manifest=manifest, debug_dir=review_dir,
                          skip_flagged=args.skip_flagged,
                          replace=not args.no_replace)
        except Exception as e:  # keep going with the other photos
            report = {"ok": False, "error": "{}: {}".format(
                type(e).__name__, e), "samples": [], "flagged": []}
            _log(traceback.format_exc())
        own = report.get("photo_sheet_id")
        if (not report.get("ok") and own and args.sheet_id
                and manifest is None and len(args.photos) > 1
                and own in prof.sheets):
            # one --sheet-id for a batch is meant for the photo whose
            # markers can not be read; this one names its own sheet
            report = func(prof, path, sheet_id=None, manifest=None,
                          debug_dir=review_dir,
                          skip_flagged=args.skip_flagged,
                          replace=not args.no_replace)
            report["notes"] = list(report.get("notes") or ()) + [
                "cut as sheet {} (its own markers); --sheet-id {} is for "
                "another photo".format(own, args.sheet_id)]
        report["photo"] = path
        if report.get("error"):  # the library speaks in keyword arguments
            report["error"] = (report["error"]
                               .replace("pass sheet_id=", "pass --sheet-id")
                               .replace("sheet_id=", "--sheet-id")
                               .replace("manifest=", "--manifest")
                               .replace("use ingest_photo", "drop --scan"))
        if report.get("ok") and review_dir:
            report["review_image"] = _ingest_review(args, prof, report,
                                                    spec)
        reports.append(report)
    failed = [r["photo"] for r in reports if not r.get("ok")]
    added = sum(r.get("added", 0) for r in reports)
    flagged = [dict(f, photo=r["photo"]) for r in reports
               for f in r.get("flagged", ())]
    result: Dict[str, Any] = {
        "ok": not failed,
        "profile": _profile_counts(prof),
        "photos": reports,
        "added": added,
        "replaced": sum(r.get("replaced", 0) for r in reports),
        "kept": sum(len(r.get("kept") or ()) for r in reports),
        "blank": sum(r.get("blank", 0) for r in reports),
        "flagged": flagged,
        "failed": failed,
        "review_images": [r["review_image"] for r in reports
                          if r.get("review_image")],
        "overlay_images": [r["overlay_image"] for r in reports
                           if r.get("overlay_image")],
    }
    if failed:
        result["error"] = "; ".join("{}: {}".format(
            os.path.basename(r["photo"]), r.get("error"))
            for r in reports if not r.get("ok"))
    lines = ["Added {} sample{} from {} of {} photo{}; profile now has {} "
             "chars ({} samples).".format(
                 added, "" if added == 1 else "s",
                 len(reports) - len(failed), len(reports),
                 "" if len(reports) == 1 else "s",
                 result["profile"]["chars"], result["profile"]["samples"])]
    if flagged:
        lines.append("{} flagged cell{} ({}): {}.".format(
            len(flagged), "" if len(flagged) == 1 else "s",
            "left out" if args.skip_flagged else
            "lower quality, still added",
            ", ".join("{}{} {}".format(
                f["char"], "" if f.get("index") is None
                else "#{}".format(f["index"]), f["reason"])
                for f in flagged[:12])
            + (" …" if len(flagged) > 12 else "")))
    if result["kept"]:
        lines.append("{} cell{} kept the earlier, better sample (this photo "
                     "is worse there).".format(
                         result["kept"], "" if result["kept"] == 1 else "s"))
    warnings = []
    for r in reports:
        name = os.path.basename(r["photo"])
        if r.get("warning"):
            warnings.append("{}: {}".format(name, r["warning"]))
        for note in r.get("notes") or ():
            warnings.append("{}: {}".format(name, note))
        if r.get("ok") and r.get("cells") and \
                r.get("blank") == r.get("cells"):
            warnings.append("{}: all {} cells of sheet {} look blank; was "
                            "the filled-in page photographed?".format(
                                name, r["cells"], r.get("sheet_id")))
    if warnings:
        result["warnings"] = warnings
    result["message"] = " ".join(lines)
    nxt = []
    for img in result["review_images"]:
        nxt.append("look at {}: each sample must show the labelled "
                   "character, clean and uncut".format(img))
    for img in result["overlay_images"]:
        nxt.append("check {} (green added, orange flagged, grey blank)"
                   .format(img))
    nxt.append(_cmd(args, "remove", prof.path, "字#N") +
               "   # drop a wrong or messy sample")
    for path in failed:
        nxt.append("retake {} (see its error) and run ingest again"
                   .format(path))
    nxt.append(_cmd(args, "plan", prof.path) + "   # what to write next")
    result["next"] = nxt
    return result


def _session_summary(args, session: dict) -> dict:
    work = session["work_dir"]
    out = {
        "session": os.path.join(work, "session.json"),
        "work_dir": work,
        "image": session.get("image"),
        "lines": [{"id": ln["id"], "boxes": len(ln["boxes"]),
                   "bbox": ln.get("bbox")} for ln in session["lines"]],
        "boxes": session.get("boxes", 0),
        "contact": [os.path.join(work, c) for c in session.get("contact",
                                                                ())],
        "overlay": os.path.join(work, session.get("overlay",
                                                  "overlay.png")),
        "rotation": session.get("rotation", 0),
        "warnings": [w.replace("rotate=", "--rotate ")
                     for w in session.get("warnings", ())],
        "instructions": session.get("instructions", "").replace(
            "rotate=", "--rotate "),
        "labels_template": session.get("labels_template"),
    }
    return out


def _cmd_segment(args) -> dict:
    from handright.hand import segment as _segment
    photo = _path(args.photo)
    if not os.path.isfile(photo):
        raise CommandError("no such image: {}".format(photo))
    font = _font_spec(args.font)
    if isinstance(font, tuple):
        font = font[0]
    try:
        session = _segment.segment_image(photo, work_dir=_path(args.work_dir),
                                         expected_lines=args.expected_lines,
                                         font=font, rotate=args.rotate)
    except (OSError, ValueError) as e:
        raise CommandError("can not segment {}: {}".format(photo, e))
    result = _session_summary(args, session)
    result["ok"] = result["boxes"] > 0
    if not result["ok"]:
        result["error"] = "no handwriting found in {}".format(photo)
        result["hint"] = ("use a sharp, evenly lit photo of horizontal "
                          "handwriting on light paper")
    result["message"] = (
        "Found {} line{} with {} boxes. Look at {} and type what each line "
        "says (one character per box, punctuation included). Compare each "
        "box with its character first: a radical missing (cut into the "
        "neighbouring box) or an extra one means a wrong cut; fix it with "
        "segment-edit (--move, --merge, --split).".format(
            len(result["lines"]), "" if len(result["lines"]) == 1 else "s",
            result["boxes"], ", ".join(result["contact"])))
    session_path = result["session"]
    result["next"] = [
        "look at {} (box ids under each crop) and {}".format(
            ", ".join(result["contact"]), result["overlay"]),
        _cmd(args, "label", "PROFILE", "--session", session_path,
             "--line", "L1=<text of line 1>", "--line",
             "L2=<text of line 2>"),
        _cmd(args, "segment-edit", session_path, "--merge", "L2-4,L2-5",
             "--split", "L3-6=2", "--move", "L4-7>L4-8@x")
        + "   # fix boxes first if needed (--move: ink of L4-7 beyond "
          "column x goes to L4-8)",
    ]
    return result


def _split_specs(values: Optional[Sequence[str]]) -> Dict[str, Any]:
    from handright.hand import segment as _segment
    out: Dict[str, Any] = {}
    for v in values or ():
        key, sep, n = v.partition("=")
        try:
            if not sep or not key.strip():
                raise ValueError(v)
            out[key.strip()] = _segment._split_spec(n)
        except ValueError:
            raise _usage("bad --split {!r}: use BOX=N (N characters), "
                         "BOX=@x (cut at work-image column x) or "
                         "BOX=x1,x2".format(v))
    return out


def _move_specs(values: Optional[Sequence[str]]) -> List[str]:
    from handright.hand import segment as _segment
    for v in values or ():
        try:
            _segment._move_spec(v)
        except ValueError as e:
            raise _usage("bad --move {!r}: {}".format(v, e))
    return list(values or ())


def _merge_specs(values: Optional[Sequence[str]]) -> List[List[str]]:
    groups = []
    for v in values or ():
        group = [g.strip() for g in re.split(r"[,+\s]+", v) if g.strip()]
        if len(group) < 2:
            raise _usage("bad --merge {!r}: list two or more box ids, e.g. "
                         "L2-4,L2-5".format(v))
        groups.append(group)
    return groups


def _cmd_segment_edit(args) -> dict:
    from handright.hand import segment as _segment
    merge = _merge_specs(args.merge)
    split = _split_specs(args.split)
    move = _move_specs(args.move)
    if not merge and not split and not move:
        raise _usage("nothing to do: pass --merge, --split and/or --move")
    try:
        session = _segment.edit_session(_path(args.session), merge=merge,
                                        split=split, move=move)
    except FileNotFoundError as e:
        raise CommandError("no segmentation session at {}".format(
            args.session), "run segment first ({})".format(e))
    except (KeyError, ValueError) as e:
        raise _usage(str(e.args[0] if e.args else e))
    result = _session_summary(args, session)
    result["message"] = ("Edited the session: {} lines, {} boxes. Look at "
                         "{} again before labelling.".format(
                             len(result["lines"]), result["boxes"],
                             ", ".join(result["contact"])))
    result["next"] = [_cmd(args, "label", "PROFILE", "--session",
                           result["session"], "--line", "L1=...")]
    return result


def _cmd_label(args) -> dict:
    from handright.hand import segment as _segment
    prof = _open(args, args.profile)
    labels: Dict[str, Any] = {}
    if args.labels:
        text = args.labels
        try:
            if os.path.isfile(_path(text)):
                labels = json.loads(_read_file(text, "labels file"))
            else:
                labels = json.loads(text)
        except ValueError as e:
            raise _usage("--labels is neither a JSON file nor JSON text: "
                         "{}".format(e))
        if isinstance(labels, list):
            labels = {"lines": labels}
        if not isinstance(labels, dict):
            raise _usage("--labels must hold a JSON object")
        labels = dict(labels)
    lines = dict(labels.get("lines") or {}) if not isinstance(
        labels.get("lines"), list) else {
        "L{}".format(i): t for i, t in enumerate(labels["lines"], 1)}
    for v in args.line or ():
        key, sep, text = v.partition("=")
        if not sep:
            raise _usage("bad --line {!r}: use L1=text".format(v))
        key = key.strip()
        lines["L" + key if key.isdigit() else key] = text
    boxes = dict(labels.get("boxes") or {})
    for v in args.box or ():
        key, sep, ch = v.partition("=")
        if not sep:
            raise _usage("bad --box {!r}: use L1-3=字".format(v))
        boxes[key.strip()] = ch.strip()
    if lines:
        labels["lines"] = lines
    if boxes:
        labels["boxes"] = boxes
    merge = list(labels.get("merge") or []) + _merge_specs(args.merge)
    split = dict(labels.get("split") or {})
    split.update(_split_specs(args.split))
    move = labels.get("move") or []
    move = ([move] if isinstance(move, (str, dict)) else list(move)) \
        + _move_specs(args.move)
    if merge:
        labels["merge"] = merge
    if split:
        labels["split"] = split
    if move:
        labels["move"] = move
    if args.force:
        labels["force"] = True
    elif args.force_line:
        labels["force"] = list(args.force_line)
    if not lines and not boxes and not any(
            k for k in labels if re.match(r"^L\d+(-\w+)?$", str(k))):
        raise _usage("no labels: pass --labels FILE, --line L1=text or "
                     "--box L1-3=字")
    try:
        session = _segment.load_session(_path(args.session))
    except (OSError, ValueError) as e:
        raise CommandError("can not read session {}: {}".format(
            args.session, e), "run segment first")
    report = _segment.apply_labels(
        prof, session, labels, min_quality=args.min_quality,
        habits=not args.no_habits,
        boundaries="fix" if args.fix_boundaries
        else "off" if args.no_boundary_check else "check",
        reference=args.reference)
    result: Dict[str, Any] = dict(report)
    result["ok"] = not report.get("errors")
    if report.get("errors"):
        result["error"] = "; ".join(report["errors"])
    result["profile_path"] = prof.path
    result["complete"] = not (report["mismatched_lines"]
                              or report["suspect_lines"]
                              or report.get("unknown_lines")
                              or any(not m.get("fixed") for m in
                                     report.get("suspect_boundaries", ())))
    if report["samples"] and not args.no_review:
        work = session["work_dir"]
        items = []
        for smp in report["samples"]:
            files = [x.file for x in prof.samples(smp["char"])]
            if smp["file"] in files:
                items.append((smp["char"], files.index(smp["file"])))
        pages = review_sheets(prof, items, font=_label_spec(args.font),
                              title="labelled from {}".format(
                                  session.get("source", "photo")))
        result["review_image"] = _save_pages(
            pages, os.path.join(work, "labelled.png"))[0]
    msg = ["Added {} sample{} ({} skipped).".format(
        report["added"], "" if report["added"] == 1 else "s",
        report["skipped"])]
    if report.get("replaced"):
        msg.append("Replaced {} earlier sample{} of the same ink{}.".format(
            report["replaced"], "" if report["replaced"] == 1 else "s",
            "" if not report.get("relabelled") else " ({})".format(
                ", ".join("{} {}->{}".format(r["box"], r["was"], r["char"])
                          for r in report["relabelled"][:8]))))
    if report.get("warning"):
        msg.append(report["warning"][0].upper() + report["warning"][1:]
                   + ".")
    for m in report["mismatched_lines"]:
        msg.append("{}: {} boxes but {} chars - not filed.".format(
            m["line"], m["boxes"], m["chars"]))
    for m in report["suspect_lines"]:
        msg.append("{}: suspicious boxes {}.".format(
            m["line"], ", ".join(m["boxes"])))
    bad_cuts = report.get("suspect_boundaries") or []
    for m in bad_cuts:
        m["command"] = _cmd(args, "segment-edit", session["work_dir"],
                            "--move", m["move"])
        msg.append("{} {}: the cut between {} and {} looks wrong ({}; "
                   "their shapes would match {} and {} better){}.".format(
                       m["boxes"][0], m["boxes"][1], m["chars"][0],
                       m["chars"][1], m["what"], m["chars"][0],
                       m["chars"][1], ": fixed" if m.get("fixed")
                       else " - not filed"))
    learned = report.get("habits") or {}
    if learned.get("learned"):
        msg.append("Learned writing habits from {} of this photo ({} "
                   "character gaps, {} word gaps).".format(
                       _plural(len(learned["lines"]), "line"),
                       learned["measured"]["gaps"],
                       learned["measured"]["word_gaps"]))
    elif learned:
        msg.append("No writing habits learned: {}.".format(
            learned.get("reason")))
    result["message"] = " ".join(msg)
    nxt = []
    if result.get("review_image"):
        nxt.append("look at {}: every sample must show its label".format(
            result["review_image"]))
    open_cuts = [m for m in bad_cuts if not m.get("fixed")]
    if open_cuts:
        nxt.append("look at {} (each doubtful pair now, as proposed and in "
                   "a reference font); if the proposals are right, label "
                   "again with --fix-boundaries (or run: {}); if the boxes "
                   "were right, file them with --box ID=字".format(
                       report.get("boundary_check", {}).get(
                           "picture", "boundaries.png"),
                       "; ".join(m["command"] for m in open_cuts)))
    if report["mismatched_lines"] or report["suspect_lines"]:
        nxt.append("fix the listed lines: relabel them with exactly one "
                   "char per box, use --box L1-3=字, --merge/--split, or "
                   "--force-line L2 (labelling a box again replaces its "
                   "earlier sample; suspect lines file nothing until "
                   "fixed or forced)")
    if learned.get("learned"):
        nxt.append(_cmd(args, "habits", prof.path) + "   # what the "
                   "sentences taught (spacing, size, baseline, lines)")
    nxt.append(_cmd(args, "plan", prof.path))
    result["next"] = nxt
    return result


def _plural(n: int, word: str) -> str:
    return "{} {}{}".format(n, word, "" if n == 1 else "s")


def _describe_habits(h: dict) -> List[str]:
    """Learned habits in words."""
    out = []
    if h.get("gap") is not None:
        out.append("characters sit {:.2f} of their height apart (spread "
                   "{:.2f})".format(h["gap"], h.get("gap_sd") or 0.0))
    if h.get("word_gap") is not None:
        out.append("words sit {:+.2f} of the character height further "
                   "apart".format(h["word_gap"]))
    else:
        out.append("word spacing not measured (no spaces between words in "
                   "the labelled lines)")
    if h.get("size_cv") is not None:
        out.append("character height varies by {:.0%}".format(h["size_cv"]))
    if h.get("aspect") is not None:
        out.append("characters are {:.2f} times as wide as tall".format(
            h["aspect"]))
    if h.get("wander") is not None:
        rho = h.get("wander_rho") or 0.0
        out.append("characters bob {:.2f} of their height around the line "
                   "({})".format(h["wander"], "a smooth drift" if rho >= 0.5
                                 else "jittery" if rho < 0.2
                                 else "partly a smooth drift"))
    if h.get("align"):
        out.append("characters sit on a common baseline"
                   if h["align"] == "bottom"
                   else "characters are centred on the line")
    if h.get("pitch") is not None:
        out.append("lines are {:.2f} character heights apart".format(
            h["pitch"]))
    return out


def habits_info(profile, font_size: Optional[float] = None) -> dict:
    """What ``profile`` learned about the writer's habits from labelled
    sentences: the values, in words, the photos they came from and, at
    ``font_size`` px, the Template parameters they set (those left at
    their defaults; ``hand_habits=False`` turns them off)."""
    from handright.hand.habits import _KEYS, template_overrides
    stored = profile.habits()
    values = {k: stored.get(k) for k in _KEYS if k in stored}
    if not any(v is not None for v in values.values()):
        return {"learned": False,
                "note": "nothing learned yet: segment a photo of sentences "
                        "or a paragraph and label its lines with a space "
                        "between words"}
    pages = stored.get("pages") or {}
    out: Dict[str, Any] = {
        "learned": True, "habits": values,
        "described": _describe_habits(values),
        "weight": profile.raw_habits_weight(),
        "photos": [{"source": p.get("source", k),
                    "lines": list(p.get("lines") or ()),
                    "chars": p.get("chars"), "gaps": p.get("gaps"),
                    "word_gaps": p.get("word_gaps")}
                   for k, p in sorted(pages.items())],
    }
    if font_size:
        from handright._template import _FIELD_MAP
        ink = (profile.stats().get("ink_height") or 0.8) * float(font_size)
        params = template_overrides(values, float(font_size), ink)
        out["template"] = {
            "font_size": font_size, "ink_height_px": round(ink, 1),
            "parameters": {k: round(float(v), 4) for k, v in params.items()},
            "meaning": {k: _FIELD_MAP[k].doc for k in params
                        if k in _FIELD_MAP and _FIELD_MAP[k].doc},
            "note": "Template(hand=profile) uses these where its own "
                    "parameters are left at their defaults; explicit "
                    "values win and hand_habits=False turns them off"}
    return out


def _cmd_habits(args) -> dict:
    prof = _open(args, args.profile)
    if args.source and not args.clear:
        raise _usage("--source needs --clear (it says which photo's habits "
                     "to forget)")
    result: Dict[str, Any] = {"profile": prof.path}
    if args.clear:
        from handright.hand import segment as _segment
        before = habits_info(prof)
        gone = _segment.forget_habits(prof, args.source)
        if args.source and not gone:
            raise CommandError(
                "no learned habits come from {!r}".format(args.source),
                "learned from: {}".format(", ".join(
                    p["source"] for p in before.get("photos", ()))
                    or "nothing"))
        result["cleared"] = gone if gone or args.source else (
            ["learned habits"] if before.get("learned") else [])
    info = habits_info(prof, font_size=args.font_size)
    result.update(info)
    if args.clear:
        result["message"] = ("Forgot the habits learned from {}.".format(
            ", ".join(result["cleared"])) if result["cleared"]
            else "No habits were learned; nothing to clear.")
        if info.get("learned"):
            result["message"] += " Still learned from {}.".format(
                _plural(len(info["photos"]), "photo"))
    elif info.get("learned"):
        result["message"] = "Learned from {} ({} characters): {}.".format(
            _plural(len(info["photos"]) or 1, "photo"), info["weight"],
            "; ".join(info["described"]))
    else:
        result["message"] = info["note"][0].upper() + info["note"][1:] + "."
    result["next"] = [
        _cmd(args, "render", prof.path, "TEXT", "-o", "preview.png")
        + "   # see the habits at work"] if info.get("learned") else [
        _cmd(args, "segment", "PHOTO", "--work-dir", "seg"),
        _cmd(args, "label", prof.path, "--session", "seg", "--line",
             "L1=<text with a space between words>")]
    return result


def _cmd_review(args) -> dict:
    from handright.hand import sheet as _sheet
    prof = _open(args, args.profile)
    if args.chars:
        pool = _unique(_sheet.writable_chars(args.chars))
        missing = [c for c in pool if c not in prof]
        items = _all_items(prof, [c for c in pool if c in prof])
    else:
        missing = []
        items = _all_items(prof)
    if args.source:
        items = [(c, i) for c, i in items
                 if args.source in prof.samples(c)[i].source]
        sources = sorted({prof.samples(c)[i].source for c, i in items})
    if args.max_quality is not None:
        items = [(c, i) for c, i in items
                 if prof.samples(c)[i].quality <= args.max_quality]
    out = args.output or os.path.join(prof.path, "review", "samples.png")
    pages = review_sheets(prof, items, font=_label_spec(args.font),
                          cell=args.cell, cols=args.cols, rows=args.rows)
    files = _save_pages(pages, out)
    _, cols, rows, _, _ = _review_layout(args.cell, args.cols, args.rows)
    per_page = cols * rows
    quality = {(c, i): prof.samples(c)[i].quality for c, i in items}
    limit = len(items) if args.full else 300
    result = {
        "profile": _profile_counts(prof),
        "files": files,
        "pages": len(files),
        "samples": len(items),
        "low_quality": sum(1 for q in quality.values() if q < LOW_QUALITY),
        "missing_chars": "".join(missing),
        "items": [[c, i, round(quality[(c, i)], 3), k // per_page + 1]
                  for k, (c, i) in enumerate(items[:limit])],
    }
    if args.source:  # exact sources, to paste into remove --source
        result["sources"] = sources[:limit]
    if len(items) > limit:
        result["items_total"] = len(items)
        result["truncated"] = ("items lists the first {} samples [char, "
                               "index, quality, page]; pass --full for all"
                               .format(limit))
    result["message"] = "Wrote {} ({} samples, {} below quality {}).".format(
        ", ".join(files[:3]) + (" … ({} pages)".format(len(files))
                                if len(files) > 3 else ""),
        len(items), result["low_quality"], LOW_QUALITY)
    if missing:
        result["message"] += " No samples for: {}.".format("".join(missing))
    result["next"] = [
        "look at {}: labels read 字#index and quality".format(
            ", ".join(files[:3]) + (" …" if len(files) > 3 else "")),
        _cmd(args, "remove", prof.path, "字#N") +
        "   # for each wrong, cut or smudged sample"]
    if len(files) > 3 and args.max_quality is None:
        result["next"].insert(0, _cmd(
            args, "review", prof.path, "--max-quality", str(LOW_QUALITY))
            + "   # many pages: start with the weak samples")
    return result


def source_matches(source: str, wanted: str) -> bool:
    """Whether a sample ``source`` is ``wanted`` or lies under it: a prefix
    ending where the source has a ``/``, ``#`` or ``@`` (``sheet:ID``, or
    just ``ID``, covers its cells; ``photo:NAME@HASH`` or ``NAME`` its
    boxes), but ``#L1-1`` never takes ``#L1-10`` and ``r1c1`` never
    ``r1c10``."""
    if not wanted:
        return False
    for prefix in ("", "sheet:", "photo:"):
        full = prefix + wanted
        if source.startswith(full):
            rest = source[len(full):]
            if not rest or rest[0] in "/#@" or full[-1] in "/#@":
                return True
    return False


def _cmd_remove(args) -> dict:
    prof = _open(args, args.profile)
    specs = [_char_spec(s) for s in args.samples or ()]
    if args.index is not None:
        if len(specs) != 1 or specs[0][1] is not None:
            raise _usage("--index needs exactly one plain CHAR")
        specs = [(specs[0][0], args.index)]
    if not specs and not args.source and not args.source_contains:
        raise _usage("say what to remove: CHAR, 字#N, --source SOURCE or "
                     "--source-contains TEXT")
    targets: Dict[str, set] = {}
    errors = []
    for ch, idx in specs:
        n = len(prof.samples(ch))
        if n == 0:
            errors.append("no samples of {!r}".format(ch))
            continue
        if idx is None:
            if n > 1 and not args.all:
                errors.append("{!r} has {} samples; pass {}#N (see review) "
                              "or --all".format(ch, n, ch))
                continue
            targets.setdefault(ch, set()).update(range(n))
        elif not 0 <= idx < n:
            errors.append("{!r} has no sample #{} (it has {})".format(
                ch, idx, n))
        else:
            targets.setdefault(ch, set()).add(idx)
    if args.source or args.source_contains:
        hits, near = 0, set()
        for ch in sorted(prof.chars()):
            for i, s in enumerate(prof.samples(ch)):
                if (args.source and source_matches(s.source, args.source)) \
                        or (args.source_contains
                            and args.source_contains in s.source):
                    targets.setdefault(ch, set()).add(i)
                    hits += 1
                elif args.source and args.source in s.source:
                    near.add(s.source)
        if args.source and not hits:
            errors.append("no sample has the source {!r}{}".format(
                args.source, "" if not near else
                "; {} sources contain it, e.g. {} (pass one exactly, or "
                "--source-contains to remove them all)".format(
                    len(near), ", ".join(sorted(near)[:5]))))
    removed = []
    for ch in sorted(targets):
        samples = prof.samples(ch)
        for i in sorted(targets[ch], reverse=True):
            removed.append([ch, i, samples[i].source])
            prof.remove(ch, i, save=False)
    if removed:
        prof.save()
    removed.sort(key=lambda r: (r[0], r[1]))
    result: Dict[str, Any] = {
        "ok": not errors,
        "removed": removed,
        "count": len(removed),
        "profile": _profile_counts(prof),
    }
    if errors:
        result["error"] = "; ".join(errors)
        result["hint"] = "list samples with: {}".format(
            _cmd(args, "review", prof.path, "--chars",
                 "".join(_unique(c for c, _ in specs))))
    result["message"] = "Removed {} sample{}{}.".format(
        len(removed), "" if len(removed) == 1 else "s",
        (": " + ", ".join("{}#{}".format(c, i) for c, i, _ in removed[:20]))
        if removed else "")
    if removed:
        result["message"] += (" Later samples of the same character move "
                              "down one index.")
    result["next"] = [_cmd(args, "plan", prof.path)]
    return result


def _cmd_stats(args) -> dict:
    from handright.hand import plan as _plan
    prof = _open(args, args.profile)
    chars = sorted(prof.chars())
    samples = [s for ch in chars for s in prof.samples(ch)]
    # stats are only recomputed by save() while samples exist
    stats = prof.stats() if samples else compute_stats(prof)
    qualities = [s.quality for s in samples]
    kinds = Counter(_plan.char_kind(ch) for ch in chars)
    sources = Counter(s.source.split(":", 1)[0] if ":" in s.source
                      else "other" for s in samples)
    per_sheet = Counter(s.source.split(":", 1)[1].split("/", 1)[0]
                        for s in samples if s.source.startswith("sheet:"))
    sheets = []
    for sid, manifest in sorted(prof.sheets.items(),
                                key=lambda kv: kv[1].get("created", "")):
        sheets.append({"sheet_id": sid,
                       "cells": len(manifest.get("cells", ())),
                       "samples": per_sheet.get(sid, 0),
                       "created": manifest.get("created")})
    cov = _plan.coverage(prof)
    result = {
        "profile": prof.path,
        "name": prof.name,
        "chars": len(chars),
        "samples": len(samples),
        "stats": stats,
        "quality": {
            "mean": round(float(np.mean(qualities)), 3) if qualities
            else None,
            "min": round(min(qualities), 3) if qualities else None,
            "low": sum(1 for q in qualities if q < LOW_QUALITY),
            "threshold": LOW_QUALITY},
        "kinds": dict(kinds),
        "sources": dict(sources),
        "variants": dict(sorted(Counter(len(prof.samples(c))
                                        for c in chars).items())),
        "sheets": sheets,
        "pending_sheets": [s["sheet_id"] for s in sheets
                           if not s["samples"]],
        "coverage": {"general_text": cov["general_text_coverage"],
                     "by_frequency_band": cov["by_frequency_band"]},
        "habits": habits_info(prof),
    }
    result["message"] = (
        "{!r}: {} chars, {} samples, ~{:.1f}% of everyday text; stroke "
        "width {} em px, slant {}, ink height {}.".format(
            prof.name, len(chars), len(samples),
            100 * cov["general_text_coverage"], stats.get("stroke_width"),
            stats.get("slant"), stats.get("ink_height")))
    if result["habits"]["learned"]:
        result["message"] += " Writing habits learned from {} ({}).".format(
            _plural(len(result["habits"]["photos"]) or 1, "photo"),
            _cmd(args, "habits", prof.path))
    result["next"] = [_cmd(args, "plan", prof.path)]
    if result["pending_sheets"]:
        result["next"].insert(0, "sheets printed but not ingested yet: {}"
                              .format(", ".join(result["pending_sheets"])))
    return result


def _lang(value: Optional[str]) -> str:
    if value:
        return value
    env = (os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES")
           or os.environ.get("LANG") or "")
    return "zh" if env.lower().startswith("zh") else "en"


def _cmd_plan(args) -> dict:
    from handright.hand import plan as _plan
    prof = _open(args, args.profile)
    targets = _read_texts(args.target, args.target_text)
    batch = args.batch or _capacity("A4", 300, 20.0, None, None)
    try:
        plan = _plan.make_plan(prof, targets, batch=batch,
                               max_rounds=args.rounds,
                               include_punctuation=not args.no_punctuation,
                               min_quality=args.min_quality,
                               synthesis=not args.no_synth,
                               reference=_reference_arg(args.reference))
    except ValueError as e:
        raise _usage(str(e))
    result = dict(plan) if args.full else _plan.compact(plan)
    if "truncated" in result:
        result["truncated"] = ("long lists are cut (see the *_total "
                               "counts); pass --full for every entry")
    lang = _lang(args.lang)
    zh = lang == "zh"
    lines = [plan["summary"][lang]]
    for r in plan["rounds"]:
        why = r["why_zh"] if zh else r["why"]
        if r["round"] == 1:
            lines.append(("下一张（{} 字）：{}\n  {}" if zh else
                          "Next sheet ({} chars): {}\n  {}").format(
                len(r["chars"]), "".join(r["chars"]), why))
        else:
            lines.append(("第 {} 张：{}" if zh else "Sheet {}: {}").format(
                r["round"], why))
    syn = plan["synthesis"]
    if syn.get("available") is False and targets:
        lines.append(("（不做部件拼字：{}）" if zh else
                      "(no synthesis: {})").format(syn["reason"]))
    if plan["redo"]:
        lines.append(("重写或删除：" if zh else "Rewrite or remove: ")
                     + ", ".join("{}#{} ({})".format(c, i, why)
                                 for c, i, why in plan["redo"][:15])
                     + (" …" if len(plan["redo"]) > 15 else ""))
    tips = plan["tips_zh"] if zh else plan["tips"]
    lines.extend("- " + t for t in tips[:3])
    result["message"] = "\n".join(lines)
    extra = []
    for f in args.target or ():
        extra += ["--target", f]
    for t in args.target_text or ():
        extra += ["--target-text", t]
    if args.batch:
        extra += ["--batch", str(args.batch)]
    if args.no_punctuation:
        extra.append("--no-punctuation")
    if args.no_synth:
        extra.append("--no-synth")
    if args.reference:
        extra += ["--reference", args.reference]
    if args.min_quality != _plan.MIN_QUALITY:
        extra += ["--min-quality", str(args.min_quality)]
    result["next"] = [
        _cmd(args, "sheet", prof.path, "--chars", "auto", *extra,
             "-o", "sheet.pdf") + "   # prints the next batch",
    ]
    if plan["redo"]:
        result["next"].append(
            _cmd(args, "review", prof.path, "--max-quality",
                 str(args.min_quality)) + "   # look at the weak samples")
    return result


def _cmd_render(args) -> dict:
    prof = _open(args, args.profile)
    source = args.text
    if source == "-":
        text = sys.stdin.read()
    elif os.path.isfile(_path(source)) and not args.literal:
        text = _read_file(source, "text file")
    else:
        text = source.replace("\\n", "\n")
    if not text.strip():
        raise _usage("no text to write")
    font = _font_spec(args.font)
    if isinstance(font, str):
        font = (font, 0)
    if font is None:
        font = _default_font()
    try:
        pages, info = render_preview(prof, text, font=font, size=args.size,
                                     width=args.width, style=args.style,
                                     seed=args.seed,
                                     synthesize=not args.no_synth)
    except ValueError as e:
        raise _usage(str(e))
    plain: List[PIL.Image.Image] = []
    if args.compare and font is not None:
        plain, _ = render_preview(prof, text, font=font, size=args.size,
                                  width=args.width, style=args.style,
                                  seed=args.seed, use_hand=False)
    pages, plain = _trim_bottom(pages, plain, int(args.size * 0.6))
    files = _save_pages(pages, args.output)
    src = info["sources"]
    result: Dict[str, Any] = {
        "profile": _profile_counts(prof),
        "files": files,
        "pages": len(files),
        "font": info["font"],
        "seed": args.seed,
        "sources": src,
        "hand_share": src["hand_share"],
        "own_share": src["own_share"],
        "ink": _ink_fraction(pages[0]),
    }
    if font is None:
        result["warning"] = ("no fallback font: characters missing from "
                             "the hand are left blank (pass --font)")
    if args.compare:
        if font is None:
            result["warning"] = "--compare needs a font (pass --font)"
        else:
            stem, ext = os.path.splitext(_path(args.output))
            result["compare_files"] = _save_pages(
                plain, "{}-font{}".format(stem, ext or ".png"))
    need = src["chars"]["font"] + src["chars"]["missing"]
    result["message"] = (
        "Wrote {}. {:.0f}% of the characters are the writer's own samples, "
        "{:.0f}% including synthesized ones; {} from the font{}.".format(
            ", ".join(files), 100 * src["hand_share"],
            100 * src["own_share"], src["unique"]["font"],
            ", {} missing".format(src["unique"]["missing"])
            if src["unique"]["missing"] else ""))
    nxt = ["look at {}{}".format(", ".join(files), " and compare with " +
                                 ", ".join(result["compare_files"])
                                 if result.get("compare_files") else "")]
    if need:
        nxt.append(_cmd(args, "sheet", prof.path, "--chars", need, "-o",
                        "sheet.pdf") + "   # chars still written by the "
                                       "font")
    result["next"] = nxt
    return result


# -- parser -------------------------------------------------------------------
_COMMANDS = (
    ("init", _cmd_init, "create a handwriting profile"),
    ("sheet", _cmd_sheet, "print a practice sheet (--chars auto plans it)"),
    ("ingest", _cmd_ingest, "cut a photographed sheet into samples"),
    ("segment", _cmd_segment, "find characters in a photo of free "
                              "handwriting (for labelling)"),
    ("segment-edit", _cmd_segment_edit, "merge, split or move ink between "
                                        "boxes of a segmentation session"),
    ("label", _cmd_label, "file labelled boxes of a session into the "
                          "profile"),
    ("review", _cmd_review, "contact sheet of samples for visual checks"),
    ("remove", _cmd_remove, "delete bad samples"),
    ("stats", _cmd_stats, "counts, coverage and measured style"),
    ("habits", _cmd_habits, "spacing and layout habits learned from "
                            "labelled sentences (show or --clear)"),
    ("plan", _cmd_plan, "training plan: what to write next"),
    ("render", _cmd_render, "preview text written with the hand"),
)


def _add(sub, name: str, help_text: str, description: str = ""
         ) -> argparse.ArgumentParser:
    p = sub.add_parser(name, help=help_text,
                       description=description or help_text)
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                   help="print one JSON object on stdout")
    p._hand_name = name  # type: ignore[attr-defined]
    return p


def _setup(sub, prefix: str) -> None:
    """Add every leaf command to the subparsers action ``sub``."""
    parsers = {}
    for name, _, help_text in _COMMANDS:
        parsers[name] = _add(sub, name, help_text)

    p = parsers["init"]
    p.add_argument("profile", help="profile directory to create")
    p.add_argument("--name", help="display name (default: directory name)")

    p = parsers["sheet"]
    p.add_argument("profile")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--chars", help='characters to write, or "auto" to '
                                     "take the training plan's next batch")
    src.add_argument("--chars-file", help="UTF-8 file with the characters")
    p.add_argument("--target", action="append", metavar="FILE",
                   help="text the hand should cover first (auto; "
                        "repeatable, - for stdin)")
    p.add_argument("--target-text", action="append", metavar="TEXT",
                   help="target text given inline (auto; repeatable)")
    p.add_argument("--batch", type=int, help="characters to plan (auto; "
                                             "default: one page)")
    p.add_argument("--no-punctuation", action="store_true",
                   help="plan characters only (auto)")
    p.add_argument("--no-synth", action="store_true",
                   help="plan without checking what synthesis can build "
                        "(auto)")
    p.add_argument("--reference", help="reference font for synthesis "
                                       "checks (auto; default: the "
                                       "installed non-handwriting font)")
    p.add_argument("--min-quality", type=float,
                   help="samples below this count as missing (auto; as "
                        "in plan, default 0.6)")
    p.add_argument("--repeats", type=int, default=1,
                   help="cells per character (variants), default 1")
    p.add_argument("--unique", action="store_true",
                   help="drop repeated characters of --chars/--chars-file")
    p.add_argument("-o", "--output", required=True,
                   help="sheet.pdf (all pages) or sheet.png (sheet-1.png…)")
    p.add_argument("--page", default="A4",
                   help="A4, A5, B5, Letter or WxH in mm (default A4)")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--cell-mm", type=float, default=20.0,
                   help="writing cell size in mm (default 20)")
    p.add_argument("--cols", type=int)
    p.add_argument("--rows", type=int)
    p.add_argument("--guides", default="tianzige",
                   choices=("tianzige", "cross", "none"))
    p.add_argument("--label-font", help="font for the printed characters "
                                        "(path, path#index or name)")
    p.add_argument("--title")
    p.add_argument("--dropout-color", default="#f2a7a7",
                   help="light grid colour removed again on ingest; must "
                        "differ from the pen colour")
    p.add_argument("--sheet-id", help="id of the first page (6 symbols)")
    p.add_argument("--manifest", action="store_true",
                   help="also write <name>.json with the sheet manifests")

    p = parsers["ingest"]
    p.add_argument("profile")
    p.add_argument("photos", nargs="+", metavar="PHOTO")
    p.add_argument("--debug-dir", "--review-dir", dest="review_dir",
                   help="where review images go (default PROFILE/review)")
    p.add_argument("--no-review", action="store_true",
                   help="write no review images")
    p.add_argument("--scan", action="store_true",
                   help="flatbed scan / PDF export: without readable "
                        "markers the image is the whole page (needs "
                        "--sheet-id or --manifest)")
    p.add_argument("--sheet-id", help="sheet id printed after 'ID' on the "
                                      "sheet, if the markers are unreadable")
    p.add_argument("--manifest", help="manifest JSON from 'sheet "
                                      "--manifest' (sheet made for another "
                                      "profile)")
    p.add_argument("--skip-flagged", action="store_true",
                   help="leave out cells that look wrong instead of adding "
                        "them with low quality")
    p.add_argument("--no-replace", action="store_true",
                   help="keep samples cut earlier from the same cells")
    p.add_argument("--label-font", help="font for review labels")

    p = parsers["segment"]
    p.add_argument("photo")
    p.add_argument("--work-dir", required=True,
                   help="folder for session.json, crops and contact sheets")
    p.add_argument("--expected-lines", type=int,
                   help="number of handwritten lines, if known")
    p.add_argument("--font", help="font for contact sheet labels")
    p.add_argument("--rotate", type=int, choices=(0, 90, 180, 270),
                   help="turn the photo clockwise first (default: detect "
                        "sideways or upside-down writing)")

    p = parsers["segment-edit"]
    p.add_argument("session", help="session.json or its work dir")
    p.add_argument("--merge", action="append", metavar="IDS",
                   help="box ids forming one character, e.g. L2-4,L2-5")
    p.add_argument("--split", action="append", metavar="BOX=N",
                   help="cut a box into N characters, or at work-image "
                        "column x with BOX=@x (or BOX=x1,x2)")
    p.add_argument("--move", action="append", metavar="FROM>TO@X",
                   help="give TO the ink of FROM beyond work-image column "
                        "X (on TO's side), or inside FROM>TO@x0,y0,x1,y1; "
                        "both keep their ids (repeatable)")

    p = parsers["label"]
    p.add_argument("profile")
    p.add_argument("--session", required=True,
                   help="session.json from segment (or its work dir)")
    p.add_argument("--labels", help="labels JSON file or JSON text")
    p.add_argument("--line", action="append", metavar="L1=TEXT",
                   help="text of a line, one char per box; a space "
                        "between words teaches word spacing (repeatable)")
    p.add_argument("--box", action="append", metavar="L1-3=字",
                   help="label of one box; ? skips it (repeatable)")
    p.add_argument("--merge", action="append", metavar="IDS")
    p.add_argument("--split", action="append", metavar="BOX=N")
    p.add_argument("--force", action="store_true",
                   help="align every line whose count differs by shape")
    p.add_argument("--force-line", action="append", metavar="L2",
                   help="align this line by shape (repeatable)")
    p.add_argument("--min-quality", type=float, default=0.0)
    p.add_argument("--move", action="append", metavar="FROM>TO@X",
                   help="move ink between boxes first (see segment-edit)")
    p.add_argument("--fix-boundaries", action="store_true",
                   help="apply the proposed moves for cuts that look wrong "
                        "against the labels, then file the boxes")
    p.add_argument("--no-boundary-check", action="store_true",
                   help="do not check the cuts against the labels")
    p.add_argument("--reference", action="append", metavar="FONT",
                   help="font(s) to compare the crops with in the boundary "
                        "check (default: installed Song/Hei and Kai)")
    p.add_argument("--no-habits", action="store_true",
                   help="file the samples but learn no writing habits "
                        "(spacing, size, baseline) from the lines")
    p.add_argument("--no-review", action="store_true")
    p.add_argument("--font", help="font for review labels")

    p = parsers["review"]
    p.add_argument("profile")
    p.add_argument("-o", "--output",
                   help="PNG (default PROFILE/review/samples.png; "
                        "-1, -2… when several pages)")
    p.add_argument("--chars", help="only these characters")
    p.add_argument("--source", help="only samples whose source contains "
                                    "this (a sheet id, a photo name)")
    p.add_argument("--max-quality", type=float,
                   help="only samples with quality <= this")
    p.add_argument("--cols", type=int, default=12)
    p.add_argument("--rows", type=int, help="rows per page")
    p.add_argument("--cell", type=int, default=112, help="cell size, px")
    p.add_argument("--font", help="font for labels")
    p.add_argument("--full", action="store_true",
                   help="JSON: list every sample (default: the first 300)")

    p = parsers["remove"]
    p.add_argument("profile")
    p.add_argument("samples", nargs="*", metavar="CHAR",
                   help="字 (its only sample), 字#2 or U+5B57#2")
    p.add_argument("--index", type=int, help="sample index of CHAR")
    p.add_argument("--all", action="store_true",
                   help="remove every sample of each CHAR")
    p.add_argument("--source", help="remove the samples with exactly this "
                                    "source, or every source under it "
                                    "(sheet:ID, photo:NAME@HASH; see "
                                    "review --source)")
    p.add_argument("--source-contains", metavar="TEXT",
                   help="remove every sample whose source contains TEXT")

    p = parsers["stats"]
    p.add_argument("profile")

    p = parsers["habits"]
    p.add_argument("profile")
    p.add_argument("--clear", action="store_true",
                   help="forget the learned habits")
    p.add_argument("--source", help="with --clear: only those learned from "
                                    "this photo (as listed under photos)")
    p.add_argument("--font-size", type=float, default=96,
                   help="show the Template parameters implied at this "
                        "font size, px (default 96)")

    p = parsers["plan"]
    p.add_argument("profile")
    p.add_argument("--target", action="append", metavar="FILE")
    p.add_argument("--target-text", action="append", metavar="TEXT")
    p.add_argument("--batch", type=int,
                   help="characters per sheet (default: one A4 page)")
    p.add_argument("--rounds", type=int, default=6,
                   help="sheets to plan ahead (default 6)")
    p.add_argument("--no-punctuation", action="store_true",
                   help="plan characters only")
    p.add_argument("--min-quality", type=float, default=0.6,
                   help="samples below this count as missing (default 0.6)")
    p.add_argument("--no-synth", action="store_true",
                   help="do not check which target characters synthesis "
                        "can already build from the writer's parts")
    p.add_argument("--reference", help="reference font for synthesis "
                                       "checks (default: the installed "
                                       "non-handwriting font)")
    p.add_argument("--full", action="store_true",
                   help="JSON: every list entry (default: long lists cut)")
    p.add_argument("--lang", choices=("en", "zh"),
                   help="language of the text output")

    p = parsers["render"]
    p.add_argument("profile")
    p.add_argument("text", metavar="TEXT_OR_FILE",
                   help="text, a UTF-8 file, or - for stdin")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--font", help="font for characters the hand lacks "
                                  "(default: the installed handwriting "
                                  "font)")
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--width", type=int, default=1600)
    from handright import styles
    p.add_argument("--style", default="neat", choices=list(styles.STYLES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-synth", action="store_true",
                   help="do not assemble missing characters from parts")
    p.add_argument("--compare", action="store_true",
                   help="also write <name>-font.png without the hand")
    p.add_argument("--literal", action="store_true",
                   help="TEXT_OR_FILE is text even if a file has that name")

    for name, handler, _ in _COMMANDS:
        parsers[name].set_defaults(func=run, _hand_handler=handler,
                                   _hand_name=name, _hand_prefix=prefix)


def register(subparsers) -> argparse.ArgumentParser:
    """Mount the ``hand`` command group on a main CLI's subparsers action
    and return its parser. Dispatch with ``args.func(args)`` (= :func:`run`,
    returns the exit code)."""
    hand = subparsers.add_parser(
        "hand", help="personal handwriting: learn the user's own glyphs",
        description=_DESCRIPTION)
    hand.add_argument("--json", action="store_true",
                      default=argparse.SUPPRESS,
                      help="print one JSON object on stdout (also accepted "
                           "after the command)")
    sub = hand.add_subparsers(dest="hand_command", metavar="COMMAND",
                              parser_class=_Parser)
    hand.set_defaults(func=run, _hand_handler=None, _hand_parser=hand)
    _setup(sub, hand.prog)
    return hand


def build_parser(prog: str = DEFAULT_PREFIX) -> argparse.ArgumentParser:
    """The standalone parser behind ``python -m handright.hand``."""
    parser = _Parser(prog=prog, description=_DESCRIPTION,
                     epilog="Every command takes --json. Exit codes: 0 ok, "
                            "1 failure, 2 usage.")
    parser.add_argument("--json", action="store_true",
                        default=argparse.SUPPRESS,
                        help="print one JSON object on stdout (also "
                             "accepted after the command)")
    sub = parser.add_subparsers(dest="hand_command", metavar="COMMAND",
                                parser_class=_Parser)
    parser.set_defaults(func=run, _hand_handler=None, _hand_parser=parser)
    _setup(sub, prog)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run a parsed command, print its result and return the exit code."""
    handler = getattr(args, "_hand_handler", None)
    as_json = bool(getattr(args, "json", False))
    name = getattr(args, "_hand_name", None)
    if handler is None:
        parser = getattr(args, "_hand_parser", None)
        if as_json:
            _print_json({"ok": False, "command": "hand",
                         "error": "missing command",
                         "commands": [c for c, _, _ in _COMMANDS],
                         "exit_code": 2})
        elif parser is not None:
            parser.print_help(sys.stderr)
        return 2
    code = 0
    try:
        result = handler(args)
        if not result.get("ok", True):
            code = 1
    except CommandError as e:
        result = {"ok": False, "error": e.message}
        if e.hint:
            result["hint"] = e.hint
        code = e.code
    except KeyboardInterrupt:
        raise
    except Exception as e:  # report instead of a bare traceback
        _log(traceback.format_exc())
        result = {"ok": False, "error": "{}: {}".format(type(e).__name__, e),
                  "hint": "this looks like a bug; the traceback is on "
                          "stderr"}
        code = 1
    result["ok"] = code == 0 and result.get("ok", True)
    out = {"ok": result.pop("ok"), "command": "hand " + name}
    out.update(result)
    if code:
        out["exit_code"] = code
    if as_json:
        _print_json(out)
    else:
        _print_text(out)
    return code


def _print_text(out: dict) -> None:
    if not out["ok"]:
        _write(sys.stderr, "error: {}\n".format(out.get("error")))
        if out.get("hint"):
            _write(sys.stderr, "hint: {}\n".format(out["hint"]))
    if out.get("message"):
        _write(sys.stdout, out["message"] + "\n")
    if out.get("warning"):
        _write(sys.stderr, "warning: {}\n".format(out["warning"]))
    for w in out.get("warnings") or ():
        _write(sys.stderr, "warning: {}\n".format(w))
    if out.get("next"):
        _write(sys.stdout, "next:\n" + "".join(
            "  {}\n".format(n) for n in out["next"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m handright.hand``; returns the exit code."""
    global _ARGV
    argv = list(sys.argv[1:] if argv is None else argv)
    _ARGV = argv
    try:
        parser = build_parser()
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:
            return e.code if isinstance(e.code, int) else (
                0 if e.code is None else 2)
        return run(args)
    finally:
        _ARGV = None

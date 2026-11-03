# coding: utf-8
"""Printable sample sheets for collecting one person's handwriting.

A sheet is a page of large writing cells printed in a light *dropout*
colour that :mod:`handright.hand.ingest` removes again, each with the
character to write printed in grey in a strip above it (never inside the
writing area)::

    sheets = make_sheet(profile, "永和九年岁在癸丑", repeats=2)
    save_sheets(sheets, "sheet.pdf")      # print, write, photograph
    ingest_photo(profile, "photo.jpg")    # cells -> profile samples

Four ArUco markers (``DICT_4X4_50``) in the page corners let a phone photo
be rectified. Two strips of smaller markers, one between the top corner
markers and one between the bottom ones, spell the sheet id so a photo
finds its manifest from the id alone:

* marker ids 0-3 are the corners: top-left, top-right, bottom-right,
  bottom-left;
* marker ids 4-35 are the 32 symbols of :data:`ALPHABET`; each strip holds
  the :data:`ID_LENGTH` id symbols plus one check symbol, centred at the
  fractions :data:`ID_SLOTS_U` of the distance between the left and right
  corner marker centres, so the id can be read before the page size is
  known.
"""
import datetime
import hashlib
import json
import os
import secrets
import unicodedata
import zlib
from typing import (Dict, Iterable, List, Optional, Sequence, Tuple, Union)

import numpy as np
import PIL.Image
import PIL.ImageColor
import PIL.ImageDraw
import PIL.ImageFont

FORMAT = "handright-sheet"
VERSION = 1

#: Sheet id symbols (Crockford base 32, lower case).
ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
#: Symbols in a sheet id (30 bits).
ID_LENGTH = 6
ARUCO_DICT = "DICT_4X4_50"
#: Marker ids of the top-left, top-right, bottom-right, bottom-left corner.
CORNER_IDS = (0, 1, 2, 3)
#: Marker id of ``ALPHABET[0]``; ``ALPHABET[k]`` is ``SYMBOL_BASE + k``.
SYMBOL_BASE = 4
#: Centres of the id markers (and the check marker last) as fractions of
#: the distance between the left and right corner marker centres.
ID_SLOTS_U = tuple(round(0.42 + k * 0.5 / ID_LENGTH, 6)
                   for k in range(ID_LENGTH + 1))

PAGE_SIZES = {  # mm, portrait
    "A4": (210.0, 297.0),
    "A5": (148.0, 210.0),
    "B5": (176.0, 250.0),
    "LETTER": (215.9, 279.4),
}
GUIDES = ("tianzige", "cross", "none")

INSTRUCTION_ZH = ("用黑色或蓝色笔在格子中央书写，每格一个字，字不要碰到格子"
                  "边线；拍照时纸面放平，四角标记完整入镜。")
INSTRUCTION_EN = ("Write one character per cell in black or blue pen, "
                  "centred and not touching the lines. Photograph the page "
                  "flat with all four corner markers visible.")
PUNCT_ZH = "标点写在格中的虚线小框里。"
PUNCT_EN = " Punctuation goes in its small dashed box."

# Where a mark sits in its cell (fractions of the cell, x0 y0 x1 y1), as on
# Chinese grid paper: the hand keeps this position, so a comma written in
# the middle of its cell would float in the middle of a line.
_LOW_LEFT = (0.06, 0.6, 0.48, 0.97)
_LEFT = (0.08, 0.12, 0.5, 0.94)
_RIGHT = (0.5, 0.06, 0.92, 0.97)
_LEFT_HALF = (0.06, 0.06, 0.5, 0.97)
_UPPER_RIGHT = (0.52, 0.06, 0.94, 0.45)
_UPPER_LEFT = (0.06, 0.06, 0.48, 0.45)
_MIDDLE = (0.04, 0.36, 0.96, 0.66)
PUNCT_BOXES = dict(
    [(c, _LOW_LEFT) for c in "，。、．,."]
    + [(c, _LEFT) for c in "：；:;"]
    + [(c, _LEFT_HALF) for c in "？！?!"]
    + [(c, _UPPER_RIGHT) for c in "“‘"]
    + [(c, _UPPER_LEFT) for c in "”’"]
    + [(c, _RIGHT) for c in "（《〈【〔「『［｛〖"]
    + [(c, _LEFT_HALF) for c in "）》〉】〕」』］｝〗"]
    + [(c, _MIDDLE) for c in "…—～‥"]
    + [("·", (0.32, 0.32, 0.68, 0.68))])

# Layout in mm.
_MARGIN = 8.0  # page edge to corner marker
_CORNER = 14.0  # corner marker side
_SIDE = 10.0  # page edge to grid, left and right
_COL_GAP = 3.5
_ROW_GAP = 2.0
_GRID_TOP = 37.0  # top of the first label strip
_LINE = 0.4  # cell border width
_GUIDE = 0.25  # guide line width
_LABEL_GREY = (120, 120, 120)
_TEXT = (60, 60, 60)

_CJK_FONT_CANDIDATES = (
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyh.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/Deng.ttf",
)

FontSpec = Tuple[str, int]  # (path, face index)


class Sheet(object):
    """One printable page: ``image`` (RGB), ``sheet_id`` and ``manifest``
    (JSON-serialisable geometry that ingest needs to cut the cells)."""
    __slots__ = ("image", "sheet_id", "manifest")

    def __init__(self, image: PIL.Image.Image, sheet_id: str,
                 manifest: dict) -> None:
        self.image = image
        self.sheet_id = sheet_id
        self.manifest = manifest

    @property
    def chars(self) -> List[str]:
        return [c for _, _, c in self.manifest["cells"]]

    def save(self, path) -> str:
        return save_sheets([self], path)[0]

    def __repr__(self) -> str:
        return "Sheet({!r}, page {}/{}, cells={})".format(
            self.sheet_id, self.manifest["page_index"] + 1,
            self.manifest["page_count"], len(self.manifest["cells"]))


def writable(char: str) -> bool:
    """Whether ``char`` gets a cell of its own: one visible character, not
    a space, control, combining mark, variation selector or surrogate."""
    if not isinstance(char, str) or len(char) != 1 or char.isspace() \
            or not char.isprintable():
        return False
    return unicodedata.category(char)[0] != "M"


def writable_chars(text: str) -> List[str]:
    """The characters of ``text`` (NFC-normalised) that get a cell, in
    order; see :func:`writable`."""
    return [c for c in unicodedata.normalize("NFC", str(text))
            if writable(c)]


# -- sheet ids ---------------------------------------------------------------
def normalize_sheet_id(sheet_id: str) -> str:
    """Lower-case ``sheet_id`` and fix Crockford look-alikes (i, l -> 1,
    o -> 0). Raises ValueError unless it is ``ID_LENGTH`` symbols."""
    s = unicodedata.normalize("NFKC", str(sheet_id)).strip().lower()
    s = s.replace("i", "1").replace("l", "1").replace("o", "0")
    if len(s) != ID_LENGTH or any(c not in ALPHABET for c in s):
        raise ValueError("sheet id must be {} characters from {!r}, got "
                         "{!r}".format(ID_LENGTH, ALPHABET, sheet_id))
    return s


def check_symbol(sheet_id: str) -> str:
    """The check symbol printed after the id symbols."""
    digest = zlib.crc32(("handright:" + sheet_id).encode("ascii"))
    return ALPHABET[digest % len(ALPHABET)]


def encode_sheet_id(sheet_id: str) -> List[int]:
    """Marker ids of one id strip: the id symbols, then the check symbol."""
    s = normalize_sheet_id(sheet_id)
    return [SYMBOL_BASE + ALPHABET.index(c) for c in s + check_symbol(s)]


def decode_sheet_id(marker_ids: Sequence[Optional[int]]) -> Optional[str]:
    """Inverse of :func:`encode_sheet_id`; None if incomplete or the check
    symbol does not match."""
    if len(marker_ids) != ID_LENGTH + 1:
        return None
    chars = []
    for m in marker_ids:
        if m is None or not SYMBOL_BASE <= m < SYMBOL_BASE + len(ALPHABET):
            return None
        chars.append(ALPHABET[m - SYMBOL_BASE])
    sheet_id = "".join(chars[:-1])
    return sheet_id if check_symbol(sheet_id) == chars[-1] else None


def _id_from_bits(bits: int) -> str:
    return "".join(ALPHABET[(bits >> (5 * k)) & 31]
                   for k in range(ID_LENGTH))


def new_sheet_id(taken: Iterable[str] = ()) -> str:
    """A random sheet id not in ``taken``."""
    taken = set(taken)
    while True:
        s = _id_from_bits(secrets.randbits(5 * ID_LENGTH))
        if s not in taken:
            return s


def _derived_id(base: str, k: int, taken: set, n: int = 0) -> str:
    """Id of page ``k`` of a sheet whose first page is ``base``: the same
    every time, skipping ids in ``taken`` (``n``: start further on)."""
    while True:
        digest = hashlib.sha1("{}/{}/{}".format(base, k, n).encode()
                              ).digest()
        s = _id_from_bits(int.from_bytes(digest[:4], "big"))
        if s not in taken:
            return s
        n += 1


# -- geometry ----------------------------------------------------------------
def cell_box(manifest: dict, row: int, col: int) -> Tuple[int, int, int, int]:
    """Writing square ``(x0, y0, x1, y1)`` of a cell in page px, borders
    included."""
    g = manifest["grid"]
    x0 = g["x0"] + col * g["pitch_x"]
    y0 = g["y0"] + row * g["pitch_y"]
    return x0, y0, x0 + g["cell"], y0 + g["cell"]


def _page_mm(page) -> Tuple[str, float, float]:
    if isinstance(page, str):
        key = page.strip().upper()
        if key not in PAGE_SIZES:
            raise ValueError("unknown page {!r}; use one of {} or (width_mm,"
                             " height_mm)".format(page, ", ".join(PAGE_SIZES)))
        w, h = PAGE_SIZES[key]
        return key, w, h
    w, h = (float(v) for v in page)
    if w < 100 or h < 120:
        raise ValueError("page {}x{} mm is too small".format(w, h))
    return "{:g}x{:g}mm".format(w, h), w, h


def _geometry(w_mm: float, h_mm: float, dpi: int, cell_mm: float,
              cols: Optional[int], rows: Optional[int]) -> dict:
    def px(mm: float) -> int:
        return int(round(mm * dpi / 25.4))

    bottom = h_mm - _MARGIN - _CORNER - 3.0
    avail_w = w_mm - 2 * _SIDE
    avail_h = bottom - _GRID_TOP

    def label_mm(cell: float) -> float:
        return max(4.0, min(6.0, 0.3 * cell))

    cell = float(cell_mm)
    if cols:
        cell = min(cell, (avail_w + _COL_GAP) / cols - _COL_GAP)
    if rows:
        for _ in range(3):  # label height depends on the cell size
            cell = min(cell, (avail_h + _ROW_GAP) / rows - _ROW_GAP
                       - label_mm(cell))
    if cell < 8.0:
        raise ValueError("cells would be {:.1f} mm; use fewer cols/rows"
                         .format(cell))
    label = label_mm(cell)
    ncols = cols or int((avail_w + _COL_GAP) // (cell + _COL_GAP))
    nrows = rows or int((avail_h + _ROW_GAP) // (label + cell + _ROW_GAP))
    if ncols < 1 or nrows < 1:
        raise ValueError("cell_mm={} does not fit on the page".format(
            cell_mm))
    cell_px = px(cell)
    pitch_x = px(cell + _COL_GAP)
    pitch_y = px(label + cell + _ROW_GAP)
    grid_w = (ncols - 1) * pitch_x + cell_px
    line = max(2, px(_LINE))
    return {
        "x0": (px(w_mm) - grid_w) // 2,
        "y0": px(_GRID_TOP + label),
        "cell": cell_px,
        "cell_mm": round(cell, 2),
        "pitch_x": pitch_x,
        "pitch_y": pitch_y,
        "cols": ncols,
        "rows": nrows,
        "label_height": px(label),
        "line_width": line,
        # The border is drawn inside the box: skip it plus a small margin.
        "inset": line + max(2, int(round(cell_px * 0.012))),
    }


def _marker_layout(w: int, h: int, dpi: int) -> dict:
    def px(mm: float) -> int:
        return int(round(mm * dpi / 25.4))

    side = max(6, px(_CORNER) // 6 * 6)  # 6 modules incl. the border
    m = px(_MARGIN)
    corners = [
        [0, m, m, m + side, m + side],
        [1, w - m - side, m, w - m, m + side],
        [2, w - m - side, h - m - side, w - m, h - m],
        [3, m, h - m - side, m + side, h - m],
    ]
    left = m + side / 2.0
    span = (w - m - side / 2.0) - left
    spacing = span * (ID_SLOTS_U[1] - ID_SLOTS_U[0])
    id_side = max(6, int(min(px(8.0), 0.55 * spacing)) // 6 * 6)
    return {"dictionary": ARUCO_DICT, "corner_side": side,
            "id_side": id_side, "corners": corners,
            "centers_x": [left, left + span],
            "centers_y": [m + side / 2.0, h - m - side / 2.0],
            "slot_u": list(ID_SLOTS_U), "ids": []}


def _place_id_markers(layout: dict, sheet_id: str) -> None:
    ids = encode_sheet_id(sheet_id)
    left, right = layout["centers_x"]
    s = layout["id_side"]
    for strip, cy in zip(("top", "bottom"), layout["centers_y"]):
        for slot, (u, mid) in enumerate(zip(ID_SLOTS_U, ids)):
            cx = left + u * (right - left)
            x0 = int(round(cx - s / 2.0))
            y0 = int(round(cy - s / 2.0))
            layout["ids"].append([mid, x0, y0, x0 + s, y0 + s, strip, slot])


def _marker_image(marker_id: int, side: int) -> PIL.Image.Image:
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    array = cv2.aruco.generateImageMarker(dictionary, int(marker_id),
                                          int(side), borderBits=1)
    return PIL.Image.fromarray(np.asarray(array, dtype=np.uint8), "L")


# -- fonts -------------------------------------------------------------------
def _font_spec(font) -> Optional[FontSpec]:
    if font is None:
        return None
    if isinstance(font, PIL.ImageFont.FreeTypeFont):
        path = font.path
        if isinstance(path, (str, bytes, os.PathLike)):
            return os.fsdecode(path), int(getattr(font, "index", 0))
        return None
    if hasattr(font, "path") and hasattr(font, "index"):  # FontInfo
        return os.fspath(font.path), int(font.index)
    if isinstance(font, (tuple, list)) and len(font) == 2:
        return os.fspath(font[0]), int(font[1])
    return os.fspath(font), 0


def _has_cjk(spec: FontSpec) -> bool:
    try:
        font = PIL.ImageFont.truetype(spec[0], 32, index=spec[1])
    except (OSError, ValueError):
        return False
    from handright import _fonts
    try:
        return _fonts.has_glyph(_fonts.font_state(font), "永")
    except Exception:  # pragma: no cover - unusual font objects
        return False


def find_label_font(label_font=None) -> Optional[FontSpec]:
    """``(path, face index)`` of a font that draws Chinese labels, or None.

    Order: ``label_font`` (path, FreeTypeFont or FontInfo),
    :func:`handright.fontfinder.default_font_info` without the handwriting
    preference, then common system font paths.
    """
    spec = _font_spec(label_font)
    if spec is not None and _has_cjk(spec):
        return spec
    try:
        from handright import fontfinder
        getter = getattr(fontfinder, "default_font_info", None)
        if getter is not None:
            spec = _font_spec(getter(prefer_handwriting=False))
        else:
            spec = _font_spec(fontfinder.default_font(
                prefer_handwriting=False))
        if spec is not None and _has_cjk(spec):
            return spec
    except Exception:  # missing module or no font installed
        pass
    for path in _CJK_FONT_CANDIDATES:
        if os.path.exists(path) and _has_cjk((path, 0)):
            return path, 0
    return None


def _latin(size: int):
    try:
        return PIL.ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return PIL.ImageFont.load_default()


def _font(spec: Optional[FontSpec], size: int):
    size = max(int(size), 6)
    if spec is not None:
        try:
            return PIL.ImageFont.truetype(spec[0], size, index=spec[1])
        except (OSError, ValueError):
            pass
    return _latin(size)


def _fit(draw, text: str, spec: Optional[FontSpec], size: int,
         max_width: float):
    """The font (shrunk as needed) that keeps ``text`` within max_width."""
    size = int(size)
    while True:
        font = _font(spec, size)
        if size <= 8 or draw.textlength(text, font=font) <= max_width:
            return font
        size = int(size * 0.92)


# -- drawing -----------------------------------------------------------------
def _tint(rgb: Tuple[int, int, int], amount: float) -> Tuple[int, int, int]:
    return tuple(int(round(c + (255 - c) * amount)) for c in rgb)


def _dashed(draw, p0, p1, fill, width: int, dash: float) -> None:
    (x0, y0), (x1, y1) = p0, p1
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length <= 0:
        return
    n = max(int(length // (2 * dash)), 1)
    step = length / (2 * n - 1)
    dx, dy = (x1 - x0) / length, (y1 - y0) / length
    for k in range(0, 2 * n - 1, 2):
        a, b = k * step, (k + 1) * step
        draw.line([x0 + dx * a, y0 + dy * a, x0 + dx * b, y0 + dy * b],
                  fill=fill, width=width)


def _draw_cell(draw, box, guides: str, color, guide_color, line: int,
               guide: int) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=line)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    size = x1 - x0
    if guides == "tianzige":
        dash = size / 24.0
        pad = line + 1
        _dashed(draw, (x0 + pad, cy), (x1 - pad, cy), guide_color, guide,
                dash)
        _dashed(draw, (cx, y0 + pad), (cx, y1 - pad), guide_color, guide,
                dash)
    elif guides == "cross":
        arm = size * 0.08
        draw.line([cx - arm, cy, cx + arm, cy], fill=guide_color,
                  width=guide)
        draw.line([cx, cy - arm, cx, cy + arm], fill=guide_color,
                  width=guide)


def _draw_hint(draw, char: str, box, inset: int, color, width: int
               ) -> bool:
    """A small dashed box showing where in the cell a mark goes."""
    frac = PUNCT_BOXES.get(char)
    if frac is None:
        return False
    x0, y0, x1, y1 = box
    a, b = x0 + inset, y0 + inset
    side = (x1 - x0) - 2 * inset
    r = [a + frac[0] * side, b + frac[1] * side, a + frac[2] * side,
         b + frac[3] * side]
    dash = max(side / 30.0, 2.0)
    for p, q in (((r[0], r[1]), (r[2], r[1])), ((r[2], r[1]), (r[2], r[3])),
                 ((r[2], r[3]), (r[0], r[3])), ((r[0], r[3]), (r[0], r[1]))):
        _dashed(draw, p, q, color, width, dash)
    return True


def _draw_label(draw, char: str, box, label_h: int, font, has_glyph,
                fallback) -> None:
    x0, y0, x1, _ = box
    cx = (x0 + x1) / 2.0
    cy = y0 - label_h * 0.52
    if has_glyph(char):
        draw.text((cx, cy), char, font=font, fill=_LABEL_GREY, anchor="mm")
    else:
        draw.text((cx, cy), "U+{:04X}".format(ord(char)), font=fallback,
                  fill=_LABEL_GREY, anchor="mm")


def _glyph_checker(spec: Optional[FontSpec], font):
    if spec is None:
        return lambda ch: False
    from handright import _fonts
    try:
        state = _fonts.font_state(font)
    except TypeError:
        return lambda ch: False
    return lambda ch: _fonts.has_glyph(state, ch)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def _open_profile(profile):
    if profile is None:
        return None
    from handright.hand.profile import HandProfile
    if isinstance(profile, HandProfile):
        return profile
    return HandProfile(profile)


def make_sheet(profile, chars: Sequence[str], *, repeats: int = 1,
               page: Union[str, Tuple[float, float]] = "A4", dpi: int = 300,
               cell_mm: float = 20.0, cols: Optional[int] = None,
               rows: Optional[int] = None, label_font=None,
               title: Optional[str] = None, guides: str = "tianzige",
               dropout_color: str = "#f2a7a7",
               sheet_id: Optional[str] = None) -> List[Sheet]:
    """Lay out ``chars`` (each ``repeats`` times) on printable pages.

    ``profile`` (HandProfile, profile path or None) receives every page's
    manifest so :func:`handright.hand.ingest.ingest_photo` finds it from
    the sheet id printed on the photo. ``cols``/``rows`` shrink the cells
    as needed. ``guides`` is "tianzige" (dashed centre lines), "cross" or
    "none". ``sheet_id`` names the first page; later pages get ids derived
    from it. An id the profile already uses for a different page raises
    ValueError (printing the very same page again is fine). Returns one
    :class:`Sheet` per page.
    """
    items = []
    if isinstance(chars, str):
        chars = unicodedata.normalize("NFC", chars)
    for c in chars:
        if not isinstance(c, str) or len(c) != 1:
            raise ValueError("chars must be single characters, got "
                             "{!r}".format(c))
        c = unicodedata.normalize("NFC", c)
        if not writable(c):
            continue  # spaces, controls, combining marks, selectors
        items.extend([c] * max(int(repeats), 1))
    if not items:
        raise ValueError("no characters to write")
    if guides not in GUIDES:
        raise ValueError("guides must be one of {}".format(GUIDES))
    dpi = int(dpi)
    if not 72 <= dpi <= 1200:
        raise ValueError("dpi must be within 72..1200")
    color = PIL.ImageColor.getrgb(dropout_color)[:3]
    page_name, w_mm, h_mm = _page_mm(page)
    grid = _geometry(w_mm, h_mm, dpi, cell_mm, cols, rows)
    grid["guides"] = guides
    w = int(round(w_mm * dpi / 25.4))
    h = int(round(h_mm * dpi / 25.4))
    per_page = grid["cols"] * grid["rows"]
    chunks = [items[k:k + per_page] for k in range(0, len(items), per_page)]

    prof = _open_profile(profile)
    registered = dict(prof.sheets) if prof is not None else {}
    grid_rows = [dict(grid, rows=(len(chunk) - 1) // grid["cols"] + 1)
                 for chunk in chunks]
    cells = [[[i // grid["cols"], i % grid["cols"], c]
              for i, c in enumerate(chunk)] for chunk in chunks]

    def reprint(sid: str, k: int) -> bool:
        """The registered sheet ``sid`` is this very page (same cells in
        the same places): printing it again is harmless."""
        old = registered.get(sid)
        same = ("x0", "y0", "cell", "pitch_x", "pitch_y", "cols")
        return (old is not None and old.get("cells") == cells[k]
                and all(old.get("grid", {}).get(g) == grid_rows[k][g]
                        for g in same)
                and old.get("page", {}).get("width") == w
                and old.get("page", {}).get("height") == h)

    taken = set(registered)
    ids = []
    for k in range(len(chunks)):
        if sheet_id is not None:
            base = normalize_sheet_id(sheet_id)
            if k == 0:
                sid = base
                if sid in registered and not reprint(sid, 0):
                    raise ValueError(
                        "sheet id {} is already used by another sheet of "
                        "this profile ({}); photos of that page would be "
                        "cut with the wrong characters. Omit the sheet id "
                        "or pick a new one".format(sid, "".join(
                            c[2] for c in registered[sid].get("cells", ())
                        )[:20]))
            else:  # the same derived ids again for a reprint
                n = 0
                while True:
                    sid = _derived_id(base, k, set(ids), n)
                    if sid not in taken or reprint(sid, k):
                        break
                    n += 1
        else:
            sid = new_sheet_id(taken | set(ids))
        taken.add(sid)
        ids.append(sid)

    spec = find_label_font(label_font)
    created = _now()
    sheets = []
    for k, sid in enumerate(ids):
        manifest = {
            "format": FORMAT, "version": VERSION, "sheet_id": sid,
            "page_index": k, "page_count": len(chunks),
            "created": created, "title": title,
            "profile": prof.name if prof is not None else None,
            "page": {"name": page_name, "width_mm": w_mm, "height_mm": h_mm,
                     "dpi": dpi, "width": w, "height": h},
            "grid": grid_rows[k],
            "dropout_color": "#{:02x}{:02x}{:02x}".format(*color),
            "cells": cells[k],
            "markers": _marker_layout(w, h, dpi),
        }
        _place_id_markers(manifest["markers"], sid)
        image = _render(manifest, spec, color, title)
        sheets.append(Sheet(image, sid, manifest))
        if prof is not None:
            prof.add_sheet(sid, manifest, save=False)
    if prof is not None:
        prof.save()
    return sheets


def _render(manifest: dict, spec: Optional[FontSpec], color,
            title: Optional[str]) -> PIL.Image.Image:
    page = manifest["page"]
    dpi = page["dpi"]
    w, h = page["width"], page["height"]

    def px(mm: float) -> int:
        return int(round(mm * dpi / 25.4))

    image = PIL.Image.new("RGB", (w, h), "white")
    draw = PIL.ImageDraw.Draw(image)
    grid = manifest["grid"]
    guide_color = _tint(color, 0.35)
    line = grid["line_width"]
    guide = max(1, px(_GUIDE))
    label_h = grid["label_height"]
    label_font = _font(spec, int(label_h * 0.72))
    has_glyph = _glyph_checker(spec, label_font)
    fallback = _latin(max(int(label_h * 0.42), 8))
    hints = 0
    for row, col, char in manifest["cells"]:
        box = cell_box(manifest, row, col)
        _draw_cell(draw, box, grid["guides"], color, guide_color, line,
                   guide)
        hints += _draw_hint(draw, char, box, grid.get("inset", line + 2),
                            guide_color, max(guide, line // 2))
        _draw_label(draw, char, box, label_h, label_font, has_glyph,
                    fallback)

    markers = manifest["markers"]
    for marker_id, x0, y0, x1, _ in markers["corners"]:
        image.paste(_marker_image(marker_id, x1 - x0), (x0, y0))
    for marker_id, x0, y0, x1, _, _, _ in markers["ids"]:
        image.paste(_marker_image(marker_id, x1 - x0), (x0, y0))

    # Header and footer text between the corner markers and the id strip.
    corner = markers["corner_side"]
    m = px(_MARGIN)
    left = m + corner + px(3.0)
    first_id = min(x0 for _, x0, _, _, _, _, _ in markers["ids"])
    right = first_id - px(3.0)
    width = max(right - left, px(20))
    sid = manifest["sheet_id"]
    n, count = manifest["page_index"] + 1, manifest["page_count"]
    heading = title or ("Handright 手写采样表" if spec else
                        "Handright handwriting sheet")
    if spec is None and not heading.isascii():  # no font for it
        heading = "Handright handwriting sheet"
    font = _fit(draw, heading, spec, px(4.2), width)
    draw.text((left, m + px(0.6)), heading, font=font, fill=_TEXT)
    id_line = "ID {}   {}/{}".format(sid, n, count)
    font = _fit(draw, id_line, spec, px(4.6), width)
    draw.text((left, m + corner - px(0.4)), id_line, font=font,
              fill=(0, 0, 0), anchor="ls", stroke_width=max(1, px(0.08)),
              stroke_fill=(0, 0, 0))

    y = m + corner + px(2.5)
    text_w = w - 2 * px(_SIDE)
    x = px(_SIDE)
    zh = INSTRUCTION_ZH + (PUNCT_ZH if hints else "")
    en = INSTRUCTION_EN + (PUNCT_EN if hints else "")
    if spec is not None:
        font = _fit(draw, zh, spec, px(3.3), text_w)
        draw.text((x, y), zh, font=font, fill=_TEXT)
        y += px(4.8)
    font = _fit(draw, en, spec, px(3.0), text_w)
    draw.text((x, y), en, font=font, fill=_TEXT)

    profile = manifest.get("profile") or "PROFILE"
    foot1 = "handright hand ingest {} photo.jpg".format(profile)
    foot2 = "sheet {} · page {}/{} · {} cells · {} · {}".format(
        sid, n, count, len(manifest["cells"]), manifest["created"][:10],
        ARUCO_DICT)
    base = h - m - corner
    font = _fit(draw, foot1, spec, px(3.0), width)
    draw.text((left, base + px(1.0)), foot1, font=font, fill=_TEXT)
    font = _fit(draw, foot2, spec, px(2.6), width)
    draw.text((left, h - m), foot2, font=font, fill=_TEXT, anchor="ls")
    return image


def save_sheets(sheets: Sequence[Sheet], path, *,
                manifest_json: bool = False) -> List[str]:
    """Write sheets to one multi-page PDF (``*.pdf``, page size from the
    dpi, so A4 sheets print at A4) or to images (``*.png``/``*.jpg``;
    ``name-1.png``, ``name-2.png``… for several pages). With
    ``manifest_json`` also write ``<name>.json`` holding the manifests.
    Returns the written paths."""
    sheets = list(sheets)
    if not sheets:
        raise ValueError("no sheets to save")
    path = os.fspath(path)
    stem, ext = os.path.splitext(path)
    ext = ext.lower()
    dpi = float(sheets[0].manifest["page"]["dpi"])
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    written = []
    if ext == ".pdf":
        images = [s.image.convert("RGB") for s in sheets]
        images[0].save(path, "PDF", save_all=True,
                       append_images=images[1:], resolution=dpi)
        written.append(path)
    elif ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
        for k, s in enumerate(sheets):
            out = path if len(sheets) == 1 else "{}-{}{}".format(
                stem, k + 1, ext)
            kwargs: Dict[str, object] = {"dpi": (dpi, dpi)}
            if ext in (".jpg", ".jpeg"):
                kwargs["quality"] = 95
            s.image.convert("RGB").save(out, **kwargs)
            written.append(out)
    else:
        raise ValueError("unsupported sheet format {!r}; use .pdf or "
                         ".png".format(ext))
    if manifest_json:
        out = stem + ".json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"sheets": [s.manifest for s in sheets]}, f,
                      ensure_ascii=False, indent=1)
        written.append(out)
    return written


def load_manifests(source) -> List[dict]:
    """Manifests from a dict, a list of dicts, a :class:`Sheet` or a JSON
    file written by :func:`save_sheets` (``{"sheets": [...]}``)."""
    if isinstance(source, Sheet):
        return [source.manifest]
    if isinstance(source, dict):
        if "sheets" in source and "cells" not in source:
            return list(source["sheets"])
        return [source]
    if isinstance(source, (list, tuple)):
        out: List[dict] = []
        for item in source:
            out.extend(load_manifests(item))
        return out
    with open(os.fspath(source), encoding="utf-8") as f:
        return load_manifests(json.load(f))

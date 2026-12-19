# coding: utf-8
"""Write characters the writer never wrote, built from the parts they did.

A profile holds a few hundred characters while texts need thousands. Most
Chinese characters are assembled from a small set of components (女 in
好妈她姐, 氵 in 河沐洗 ...), so a missing character is written in the
writer's own hand by cutting its components out of characters they *did*
write and arranging them the way a reference font arranges them. No machine
learning is involved:

* the decomposition data (``data/cjk-decomp.txt.gz``, a subset of
  amake/cjk-decomp, Apache-2.0, see ``data/cjk-decomp.LICENSE.txt``) says
  which components go where (left/right, top/bottom, outer/inner,
  repeats); the few entries that would assemble a wrong char (田 as ⺆
  over 土) are corrected in ``_OVERRIDES``;
* the reference font says roughly how big each part is and where it sits,
  and guides cutting the writer's chars apart;
* the writer's own chars say how *they* proportion the same arrangement
  (where the right part goes next to their 女, how much room their 门
  leaves), which pulls the layout towards their habits;
* the writer's samples supply every stroke: extracted pixels are scaled,
  and scaled or stretched parts get their strokes widened or thinned to
  the writer's pen width in chars that complex (some hands write complex
  chars with a thinner line), but nothing is redrawn.

A component is looked for, in order: in a written char that has it in the
*same role* (女 as the left part of 好 for the left part of 姐: radical forms
such as 亻 氵 讠 come out right by themselves), written standalone (which
may be squeezed further than a cut part: 日 flattened for 昌), and finally
assembled recursively from its own components. A part is only used when
it was cut out cleanly and looks like the component, either like the
reference's (a wrong cut fails that) or, as writers' forms differ from a
font's (阝 页 及), like the writer's other cuts of the same component.
Repeated components (林 森 品, 够's two 夕) are cut from different
samples or chars; when there is only one cut, its copies are bent apart
(a smooth non-affine warp), so no two are pixel copies.

Built glyphs are cached in the profile directory (``.synth-cache/``), so
rendering workers and later runs reuse them.

Public API: :class:`SynthGlyph`, :func:`decompose`, :func:`synthesize`,
:func:`can_synthesize`, :func:`report`, :func:`plan_components`,
:func:`review_sheet`. :meth:`HandProfile.synthesized` caches
:func:`synthesize` per profile stamp.
"""
import collections
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

MIN_SCORE = 0.2  # glyphs below this confidence are not returned

_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "data", "cjk-decomp.txt.gz")
_FREQ_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "data", "frequency.txt")
_lock = threading.RLock()

# Assembly tuning.
_SURROUNDS = frozenset(("s", "st", "sb", "sl", "sr", "stl", "str", "sbl",
                        "sbr"))
_MAX_DEPTH = 4  # levels of recursive assembly below the target char
_SPLIT = 0.93  # score factor per assembly level (seams cost realism)
_JOINED = 0.9  # parts that touch in print are harder to cut apart
_SEED = 64  # alpha level of the pixels that seed connected components
_ASPECT = 1.2  # parts may change aspect ratio this much for free
_STRETCH = 1.8  # and this much at most (strokes keep their width)
_STRETCH_WHOLE = 3.0  # standalone chars more (日 written flat in 昌)
_CANDIDATES = 12  # sources remembered per component
_MIN_QUALITY = 0.5  # cut quality below which a source part is not used
_MIN_SHAPE = 0.15  # parts correlating less with the reference's are wrong
_MIN_SHAPE_OTHER = 0.35  # the same for parts taken from another role
_CONSENSUS = 0.5  # or: correlation with the writer's other cuts of it
_CUT_COST = 0.3  # agreement given up per unit of cut quality lost
_CUT_SHARE = 0.15  # a stroke is cut when this share of a part lies past it
_REFINE = 0.03  # agreement gain needed to move a stroke to the other part
_MIN_SCALE, _MAX_SCALE = 0.3, 2.0  # how much a source part may be resized
_OWN = 1.0  # weight of each writer's own layout against the reference's
_VARY = 0.035  # bend of a repeated part's copy (rms, share of its size)
_COPY = 0.95  # score factor for such a copy

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_SQUARE = np.ones((3, 3), np.uint8)

# How well a source in one role stands in for a component in another.
_STANDALONE = {"right": 0.85, "bottom": 0.85, "inner": 0.85, "center": 0.75,
               "middle": 0.75, "left": 0.72, "top": 0.75, "outer": 0.72}
_ACROSS = frozenset(("left", "center", "right"))
_DOWN = frozenset(("top", "middle", "bottom"))

# Sides of the ink box the outer part of each surround touches; inner box
# (fractions of the ink box) used when a reference glyph cannot be split.
_OUTER_SIDES = {"s": "ltrb", "st": "ltr", "sb": "lrb", "sl": "ltb",
                "sr": "rtb", "stl": "lt", "str": "tr", "sbl": "lb",
                "sbr": "rb"}
_DEFAULT_INNER = {"s": (.22, .22, .78, .78), "st": (.25, .32, .75, .85),
                  "sb": (.22, 0., .78, .72), "sl": (.25, .18, 1., .82),
                  "sr": (0., .18, .75, .82), "stl": (.3, .3, 1., 1.),
                  "str": (0., .3, .7, 1.), "sbl": (.32, 0., 1., .72),
                  "sbr": (0., 0., .68, .72)}


_MISSING = object()


class _LRU(object):
    """A dict that forgets its least recently used entries, so caches of
    long-lived processes (a server writing many texts) stay bounded."""

    def __init__(self, size: int) -> None:
        self._data: "collections.OrderedDict" = collections.OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            value = self._data.get(key, _MISSING)
            if value is _MISSING:
                return default
            self._data.move_to_end(key)
            return value

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def values(self) -> list:
        with self._lock:
            return list(self._data.values())


class SynthGlyph(NamedTuple):
    """A glyph assembled from a writer's components."""
    alpha: np.ndarray  # uint8, 255 = ink, tight crop
    box: Tuple[int, int, int, int]  # x0, y0, x1, y1 in em px
    sources: Tuple[str, ...]  # e.g. "好/left", "想#1/top/left", "子"
    score: float  # 0..1 confidence


# -- decomposition data -------------------------------------------------------
_table: Optional[Dict[str, Tuple[str, Tuple[str, ...]]]] = None


def _decomp_table() -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    global _table
    if _table is None:
        with _lock:
            if _table is None:
                table = {}
                with gzip.open(_DATA_FILE, "rt", encoding="utf-8") as f:
                    for line in f:
                        key, sep, rest = line.rstrip("\n").partition(":")
                        code, _, kids = rest.partition("(")
                        if not sep or not kids.endswith(")"):
                            continue
                        table[key] = (code, tuple(
                            k for k in kids[:-1].split(",") if k))
                _table = table
    return _table


# Corrections to the data where following it assembles a wrong char. A
# code without parts makes a leaf (written whole or not at all): 田 is not
# ⺆ over 土 (that 土 closes the frame), 其's top is not 甘, 疒 is not 亠
# beside 广, 网's two 乂 sit side by side (not stacked as in 爻), and 止 斤
# 艮 用 have no parts that can be cut apart cleanly.
_LEAF = ("c", ())
_OVERRIDES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "周": ("st", ("⺆", "吉")), "田": _LEAF, "其": _LEAF, "疒": _LEAF,
    "网": _LEAF, "止": _LEAF, "斤": _LEAF, "艮": _LEAF, "用": _LEAF}


class Node(NamedTuple):
    """One level of a char's assembly tree."""
    label: Optional[str]  # char, 5-digit id of an unnamed part, or None
    op: Optional[str] = None  # "a", "d", a surround code; None: a leaf
    children: Tuple["Node", ...] = ()
    joined: bool = False  # the parts touch in print


_trees: Dict[str, Node] = {}


def _is_stroke(label: str) -> bool:
    return len(label) == 1 and 0x31C0 <= ord(label) <= 0x31EF


_TREE_DEPTH = 24  # the data nests 10 deep; deeper means broken data


def _tree(label: str) -> Node:
    """The assembly tree of ``label``: only arrangements whose parts can be
    cut apart (side by side, stacked, surrounding, repeated) are split;
    interlocking, overlapping or stroke-level analyses are leaves."""
    node = _trees.get(label)
    if node is None:
        with _lock:
            node = _build_tree(label, ())[0]
    return node


def _build_tree(label: str, active: Tuple[str, ...]) -> Tuple[Node, bool]:
    """(tree, complete): a subtree cut short by a cycle or the depth limit
    in broken data is not cached, so trees never depend on call order."""
    node = _trees.get(label)
    if node is not None:
        return node, True
    if label in active or len(active) >= _TREE_DEPTH:
        return Node(label), False
    node, complete = Node(label), True
    raw = _OVERRIDES.get(label, _decomp_table().get(label))
    if raw is not None:
        code, kids = raw
        base, _, join = code.partition("/")
        if (join not in ("o", "m") and kids
                and not any(_is_stroke(k) for k in kids)):
            sub = []
            for k in kids:
                child, ok = _build_tree(k, active + (label,))
                sub.append(child)
                complete = complete and ok
            node = _arrange(label, base, sub, join in ("t", "s"))
    if complete:
        _trees[label] = node
    return node, complete


def _arrange(label: str, base: str, sub: List[Node], joined: bool) -> Node:
    if base in ("a", "d") and len(sub) >= 2:
        return Node(label, base, tuple(sub), joined)
    if base in _SURROUNDS and len(sub) == 2:
        return Node(label, base, tuple(sub), joined)
    if len(sub) != 1:
        return Node(label)
    x = sub[0]
    pair = Node(None, "a", (x, x))
    if base == "ra":
        return Node(label, "a", (x, x), joined)
    if base == "rd":
        return Node(label, "d", (x, x), joined)
    if base == "r3a":
        return Node(label, "a", (x, x, x), joined)
    if base == "r3d":
        return Node(label, "d", (x, x, x), joined)
    if base == "r3tr":  # 品 森 晶: one on top of two
        return Node(label, "d", (x, pair), joined)
    if base == "r4sq":  # 㗊: two over two
        return Node(label, "d", (pair, pair), joined)
    if base == "rs":  # 回
        return Node(label, "s", (x, x), joined)
    return Node(label)


_REPEATS = {"ra": 2, "rd": 2, "r3a": 3, "r3d": 3, "r3tr": 3, "r4sq": 4,
            "r4a": 4, "rs": 2}
_stroke_counts: Dict[str, int] = {}


def _strokes(label: str, depth: int = 0) -> Optional[int]:
    """Number of strokes of a component, counted down the decomposition
    data (None when it does not reach single strokes)."""
    if _is_stroke(label):
        return 1
    found = _stroke_counts.get(label)
    if found is not None or depth > 12:
        return found
    raw = _decomp_table().get(label)
    if raw is None or not raw[1]:
        return None
    code, kids = raw
    counts = [_strokes(k, depth + 1) for k in kids]
    if any(c is None for c in counts):
        return None
    total = sum(counts)
    if len(kids) == 1:
        total *= _REPEATS.get(code.partition("/")[0], 1)
    _stroke_counts[label] = total
    return total


def _node_strokes(node: Node) -> int:
    if node.label is not None:
        count = _strokes(node.label)
        if count:
            return count
    if node.children:
        return sum(_node_strokes(c) for c in node.children)
    return 3


def decompose(char: str, depth: Optional[int] = None) -> Optional[tuple]:
    """How ``char`` is assembled: ``(code, (child, ...))``.

    Codes: ``a`` side by side (left to right), ``d`` stacked (top to
    bottom), ``s`` surround (first child encloses the second), ``st``
    ``sb`` ``sl`` ``sr`` ``stl`` ``str`` ``sbl`` ``sbr`` partial surrounds
    open towards the named sides' opposite (``sbl``: 辶 around the bottom
    left). Repeats are spelled out (森 → ``d(木, a(木, 木))``). A child that
    is itself assembled is a nested ``(code, (...))`` tuple (up to
    ``depth`` levels); leaves are chars, or 5-digit ids of unnamed parts.
    None when ``char`` is not assembled from separable parts.
    """
    node = _tree(char)
    if node.op is None:
        return None
    return _nested(node, depth if depth is not None else 99)


def _nested(node: Node, depth: int):
    kids = []
    for child in node.children:
        if child.op is not None and (depth > 1 or child.label is None):
            kids.append(_nested(child, depth - 1))
        else:
            kids.append(child.label)
    return (node.op, tuple(kids))


def _role(op: str, i: int, n: int) -> str:
    if op == "a":
        return "left" if i == 0 else "right" if i == n - 1 else "center"
    if op == "d":
        return "top" if i == 0 else "bottom" if i == n - 1 else "middle"
    return "outer" if i == 0 else "inner"


def _compat(target: str, source: str) -> float:
    """How well a part found in role ``source`` serves role ``target``."""
    if target == source:
        return 1.0
    if source == "whole":
        return _STANDALONE.get(target, 0.0)
    if target == "whole":
        return 0.6 if source in ("right", "bottom", "inner") else 0.5
    if "outer" in (target, source):
        return 0.0
    if ({target, source} <= _ACROSS or {target, source} <= _DOWN
            or {target, source} <= {"inner", "right", "bottom"}):
        return 0.5
    return 0.0


def _writable(label: Optional[str]) -> bool:
    """A component with a name of its own (not an unnamed 5-digit id)."""
    return bool(label) and len(label) == 1


def is_ideograph(char: str) -> bool:
    if len(char) != 1:
        return False
    cp = ord(char)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x3FFFF)


# -- reference font -----------------------------------------------------------
class _Region(NamedTuple):
    """A tight ink crop placed in em coordinates."""
    alpha: np.ndarray  # uint8
    x0: float
    y0: float

    @property
    def box(self) -> Tuple[float, float, float, float]:
        h, w = self.alpha.shape
        return (self.x0, self.y0, self.x0 + w, self.y0 + h)


def _tight(alpha: np.ndarray, x0: float = 0.0, y0: float = 0.0
           ) -> Optional[_Region]:
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(alpha.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return _Region(np.ascontiguousarray(alpha[r0:r1, c0:c1]),
                   x0 + float(c0), y0 + float(r0))


class _Reference(object):
    """A font rendered into the profile's em square."""

    def __init__(self, path: str, index: int, em: int, baseline: float):
        from handright import _fonts
        self.path, self.index = path, index
        self.em, self.baseline = em, baseline
        self.key = (path, index, em, baseline)
        self.font = PIL.ImageFont.truetype(path, em, index=index)
        self._state = _fonts.FontState(path, em, index, "", None)
        self._glyphs = _LRU(1024)  # char -> Optional[_Region]
        self._templates = _LRU(4096)  # -> Optional[signature]
        self.splits = _LRU(4096)  # (char, path) -> Optional[_Split]
        self.targets = _LRU(1024)  # (char, path) -> Optional[_Split]

    def has(self, label: Optional[str]) -> bool:
        if not label or len(label) != 1:
            return False
        from handright import _fonts
        try:
            return _fonts.has_glyph(self._state, label)
        except Exception:  # pragma: no cover - broken font tables
            return False

    def glyph(self, char: str) -> Optional[_Region]:
        found = self._glyphs.get(char, _MISSING)
        if found is not _MISSING:
            return found
        region = None
        if self.has(char):
            x0, y0, x1, y1 = self.font.getbbox(char, anchor="ls")
            if x1 > x0 and y1 > y0:
                image = PIL.Image.new("L", (x1 - x0 + 2, y1 - y0 + 2), 0)
                PIL.ImageDraw.Draw(image).text(
                    (1 - x0, 1 - y0), char, font=self.font, fill=255,
                    anchor="ls")
                region = _tight(np.asarray(image, dtype=np.uint8),
                                x0 - 1.0, self.baseline * self.em + y0 - 1.0)
        self._glyphs[char] = region
        return region

    def picture(self, node: Node) -> Optional[np.ndarray]:
        """The component drawn by the font, or for an unnamed arrangement
        (森's 林-like pair) its parts put side by side / stacked."""
        g = self.glyph(node.label) if node.label else None
        if g is not None:
            return g.alpha
        if node.op not in ("a", "d") or (node.label is not None
                                         and len(node.label) == 1):
            return None
        pics = [self.picture(c) for c in node.children]
        if any(p is None for p in pics):
            return None
        size = self.em // 2
        cells = []
        for pic in pics:
            h, w = pic.shape
            if node.op == "a":
                nw = max(1, int(round(w * size / float(h))))
                cells.append(cv2.resize(pic, (nw, size)))
            else:
                nh = max(1, int(round(h * size / float(w))))
                cells.append(cv2.resize(pic, (size, nh)))
        return np.hstack(cells) if node.op == "a" else np.vstack(cells)

    def template(self, node: Node) -> Optional[np.ndarray]:
        """Shape signature of :meth:`picture`."""
        key = node if node.label is None else node.label
        found = self._templates.get(key, _MISSING)
        if found is _MISSING:
            pic = self.picture(node)
            found = _signature(pic) if pic is not None else None
            self._templates[key] = found
        return found

    def mass(self, node: Node) -> float:
        """Prior for how much of a compound a part takes up: its number of
        strokes (a font draws 卄 or 口 standalone as big as any char, so
        their ink says little about their share inside 营)."""
        return float(_node_strokes(node))


_references: Dict[tuple, Optional[_Reference]] = {}


def _split_index(spec: str) -> Tuple[str, int]:
    """``"font.ttc#3"`` selects face 3 of a collection."""
    if "#" in spec and not os.path.exists(spec):
        path, _, idx = spec.rpartition("#")
        if idx.isdigit():
            return path, int(idx)
    return spec, 0


def _reference(reference, em: int, baseline: float) -> Optional[_Reference]:
    if reference is None:
        try:
            from handright import fontfinder
            info = fontfinder.default_font_info(prefer_handwriting=False)
            path, index = info.path, int(info.index)
        except Exception:
            return None
    else:
        path, index = _split_index(os.fspath(reference))
    key = (path, index, em, baseline)
    with _lock:
        if key in _references:
            return _references[key]
    try:
        ref = _Reference(path, index, em, baseline)
    except (OSError, ValueError):
        ref = None
    with _lock:
        _references[key] = ref
    return ref


# -- splitting a glyph into its parts -----------------------------------------
class _Split(NamedTuple):
    parts: Tuple[_Region, ...]
    geo: tuple  # ("axis", cuts...) or ("box", x0, y0, x1, y1), normalised
    fractions: Tuple[float, ...]  # ink share of each part
    quality: float  # 1: clean cut between strokes; lower: strokes were cut


def _components(alpha: np.ndarray):
    """Connected components: labels (fringe attached), count, seed boxes."""
    binary = (alpha >= _SEED).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary,
                                                           connectivity=8)
    if n <= 1:
        labels = (alpha > 0).astype(np.int32)
        h, w = alpha.shape
        return labels, 1, np.array([[0, 0, w, h], [0, 0, w, h]])
    labels = labels.astype(np.int32)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(3):
        todo = (labels == 0) & (alpha > 0)
        if not todo.any():
            break
        grown = cv2.dilate(labels.astype(np.float32), kernel)
        labels[todo] = grown[todo].astype(np.int32)
    return labels, n - 1, stats[:, :4]


def _smooth(p: np.ndarray) -> np.ndarray:
    if p.size < 3:
        return p.astype(np.float64)
    return np.convolve(p.astype(np.float64), np.ones(3) / 3.0, "same")


def _valley(ps: np.ndarray, lo: int, hi: int, cost: np.ndarray) -> float:
    """Best cut in ``[lo, hi)`` (``cost`` covers that range): the middle
    of the blank run around the cheapest column, if it is blank."""
    x = lo + int(np.argmin(cost))
    eps = 1e-6 * max(float(ps.max()), 1.0)
    if ps[x] <= eps:
        a = b = x
        while a - 1 >= lo and ps[a - 1] <= eps:
            a -= 1
        while b + 1 < hi and ps[b + 1] <= eps:
            b += 1
        return (a + b) / 2.0 + 0.5
    return x + 0.5


def _find_cuts(p: np.ndarray, targets: Sequence[float]) -> List[float]:
    """Cut positions along a projection ``p`` near cumulative ink shares
    ``targets``, preferring blank or thin columns."""
    n = len(p)
    ps = _smooth(p)
    peak = max(float(ps.max()), 1e-9)
    cum = np.cumsum(p) / max(float(p.sum()), 1e-9)
    gap = max(1, int(0.08 * n))
    cuts: List[float] = []
    prev = 0
    for k, f in enumerate(targets):
        lo = min(prev + gap, n - 1)
        hi = max(n - gap * (len(targets) - k), lo + 1)
        cost = ps[lo:hi] / peak + 1.5 * np.abs(cum[lo:hi] - f)
        cut = _valley(ps, lo, hi, cost)
        cuts.append(cut)
        prev = int(cut)
    return cuts


def _assign(alpha: np.ndarray, labels: np.ndarray, n: int,
            part: np.ndarray, k: int, coord: Optional[np.ndarray] = None,
            cuts: Optional[Sequence[float]] = None
            ) -> Tuple[Optional[List[np.ndarray]], float]:
    """Give every connected component (stroke) to the part holding most of
    it, so a stroke reaching past the cut stays whole; a component is cut
    only when the piece on the other side would be a sizeable share of that
    part (strokes the font or the pen joined across parts). ``part`` is
    the per-pixel part index by position. Quality falls with the number
    of strokes cut (``coord``/``cuts``) or the ink moved."""
    w = alpha.astype(np.float64)
    total = float(w.sum())
    if total <= 0:
        return None, 0.0
    mass = np.bincount((labels * k + part).ravel(), weights=w.ravel(),
                       minlength=(n + 1) * k).reshape(n + 1, k)
    pure = mass.sum(axis=0)
    best = mass.argmax(axis=1)
    minority = mass.copy()
    minority[np.arange(n + 1), best] = 0.0
    whole = ~(minority > _CUT_SHARE
              * np.maximum(pure, 1e-9)[None, :]).any(axis=1)
    whole[0] = False  # loose fringe pixels go by position
    owner = np.where(whole[labels], best[labels], part)
    got = np.bincount(owner.ravel(), weights=w.ravel(), minlength=k)
    if any(got[j] <= 0.02 * total for j in range(k)):
        return None, 0.0
    cut_cc = ~whole
    cut_cc[0] = False
    if coord is not None and cuts:
        from handright.hand.profile import _stroke_width
        sw = max(_stroke_width(alpha) or 2.0, 1.5)
        cut_px = cut_cc[labels]
        crossing = 0.0
        for c in cuts:
            band = cut_px & (coord >= c - 1.0) & (coord < c)
            crossing += float(w[band].sum()) / 255.0
        quality = max(0.0, 1.0 - 0.18 * crossing / sw)
    else:
        moved = float(minority[1:][cut_cc[1:]].sum())
        quality = max(0.0, 1.0 - 2.5 * moved / total)
    return [np.where(owner == j, alpha, 0).astype(np.uint8)
            for j in range(k)], quality


_SIG = 24  # side of the shape signatures compared when cutting
_WORK = 72  # px: size glyphs are shrunk to while looking for cuts


def _signature(alpha: np.ndarray) -> Optional[np.ndarray]:
    """A small normalised picture of a part's shape (ink box stretched to
    a square), for comparing parts by correlation."""
    r = _tight(alpha)
    if r is None or r.alpha.size < 4:
        return None
    a = cv2.resize(r.alpha, (_SIG, _SIG),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), 1.2)
    a = a.ravel() - a.mean()
    norm = float(np.linalg.norm(a))
    return a / norm if norm > 0 else None


def _shape_cuts(img: np.ndarray, axis: int,
                templates: Sequence[Optional[np.ndarray]],
                targets: Sequence[float], prior: Optional[Sequence[float]],
                grid: Optional[List[float]] = None
                ) -> Optional[List[float]]:
    """Cut positions (along the columns of ``img`` for ``axis`` 1, rows for
    0) whose parts look most like ``templates`` (shape signatures of the
    expected parts; None: unknown), helped by the expected ink shares and,
    for samples, the mapped reference cuts (``prior``).

    ``img`` is the glyph, sheared upright for slanted writing. Shapes are
    compared on a copy shrunk to at most ``_WORK`` px; the chosen cut then
    moves (a few px at most) to cross the least ink. ``grid``, if given,
    receives the cuts before that move."""
    k = len(templates)
    h, w = img.shape
    span = w if axis == 1 else h
    f = min(1.0, _WORK / float(max(h, w)))
    small = img if f >= 1.0 else cv2.resize(
        img, (max(1, int(round(w * f))), max(1, int(round(h * f)))),
        interpolation=cv2.INTER_AREA)
    to_small = (small.shape[1] if axis == 1 else small.shape[0]) / float(
        span)

    sigs: Dict[Tuple[int, int], Optional[np.ndarray]] = {}

    def signature(a: float, b: float) -> Optional[np.ndarray]:
        i0, i1 = int(round(a * to_small)), int(round(b * to_small))
        if (i0, i1) not in sigs:
            sigs[i0, i1] = _signature(small[:, i0:i1] if axis == 1
                                      else small[i0:i1, :])
        return sigs[i0, i1]

    p = img.sum(axis=0 if axis == 1 else 1).astype(np.float64)
    ps = _smooth(p)
    from handright.hand.profile import _stroke_width
    stroke = 255.0 * max(_stroke_width(img) or 2.0, 1.5)
    cum = np.cumsum(p) / max(float(p.sum()), 1e-9)
    # ink shares matter more when a part's shape is unknown
    # A stroke-count prior is weak evidence for the area of a radical.
    share_weight = 0.25 if all(t is not None for t in templates) else 2.0
    cuts: List[float] = []
    start = 0.0
    # every position on a fine grid: a coarse-to-fine search misses the
    # narrow gap above a top stroke (目's first stroke going to 冖)
    step = max(1.0, span / 40.0)
    for j in range(k - 1):
        lo = start + 0.06 * span
        hi = span * (1.0 - 0.06 * (k - 1 - j))
        if hi - lo < 2:
            return None
        cands = list(np.arange(lo, hi, step))
        if prior is not None:
            cands.append(min(max(prior[j], lo), hi - 1))
        best, best_score = None, -1e9
        for c in cands:
            c = float(int(c)) + 0.5
            pieces = [(templates[j], signature(start, c))]
            if j + 2 >= k:
                pieces.append((templates[j + 1], signature(c, span)))
            value, used = 0.0, 0
            for t, sig in pieces:
                if t is not None:
                    value += float(sig @ t) if sig is not None else -1.0
                    used += 1
            if not used:
                continue
            value /= used
            ci = min(max(int(c), 0), len(ps) - 1)
            value -= 0.08 * ps[ci] / stroke  # strokes the cut crosses
            value -= share_weight * abs(float(cum[ci]) - targets[j])
            if prior is not None:
                value -= 1.5 * abs(c - prior[j]) / span
            if value > best_score:
                best, best_score = c, value
        if best is None:
            return None
        if grid is not None:
            grid.append(best)
        # settle on the thinnest ink nearby (full resolution)
        r = int(math.ceil(step))
        a = max(int(best) - r, int(lo), 0)
        b = min(int(best) + r + 1, int(hi), len(ps))
        if b > a:
            best = a + int(np.argmin(ps[a:b])) + 0.5
        cuts.append(best)
        start = best
    return cuts


def _deslant(alpha: np.ndarray, slant: float) -> Tuple[np.ndarray, int]:
    """Shear forward-leaning writing upright: pixel (x, y) moves to column
    ``x + slant * (y - h / 2) + pad``. Returns the image and ``pad``."""
    if abs(slant) < 0.02:
        return alpha, 0
    h, w = alpha.shape
    pad = int(math.ceil(abs(slant) * h / 2.0)) + 1
    m = np.float32([[1, slant, pad - slant * h / 2.0], [0, 1, 0]])
    return cv2.warpAffine(alpha, m, (w + 2 * pad, h),
                          flags=cv2.INTER_LINEAR), pad


def _group(alpha: np.ndarray, labels: np.ndarray, n: int,
           coord: np.ndarray, span: float, k: int, targets: Sequence[float],
           prior: Optional[Sequence[float]]):
    """Split by giving whole connected components (strokes) to ``k`` parts
    in order along ``coord``: the boundaries whose ink shares best match
    ``targets`` (cumulative) with the least interpenetration (and nearest
    the ``prior`` cuts). Returns (per-pixel part, cuts, worst share
    error) or None."""
    from itertools import combinations
    w = alpha.astype(np.float64)
    total = float(w.sum())
    if total <= 0 or n < k:
        return None
    mass = np.bincount(labels.ravel(), weights=w.ravel(),
                       minlength=n + 1)[1:]
    cen = np.bincount(labels.ravel(), weights=(w * coord).ravel(),
                      minlength=n + 1)[1:] / np.maximum(mass, 1e-9)
    lo = np.full(n + 1, np.inf)
    hi = np.full(n + 1, -np.inf)
    np.minimum.at(lo, labels.ravel(), coord.ravel())
    np.maximum.at(hi, labels.ravel(), coord.ravel())
    lo, hi = lo[1:], hi[1:] + 1.0
    big = np.flatnonzero(mass >= 0.004 * total)
    if big.size < k:
        return None
    order = big[np.argsort(cen[big], kind="stable")]
    if order.size > 24:  # keep the search small: merge the lightest
        order = order[np.argsort(-mass[order], kind="stable")[:24]]
        order = order[np.argsort(cen[order], kind="stable")]
    m = mass[order]
    cum = np.cumsum(m) / m.sum()
    best = None
    for bounds in combinations(range(1, order.size), k - 1):
        cost, dev, cuts = 0.0, 0.0, []
        edges = (0,) + bounds + (order.size,)
        for j in range(k - 1):
            a = order[edges[j]:edges[j + 1]]
            b = order[edges[j + 1]:edges[j + 2]]
            hi_a, lo_b = float(hi[a].max()), float(lo[b].min())
            overlap = max(0.0, hi_a - lo_b) / span
            pos = (hi_a + lo_b) / 2.0
            err = abs(float(cum[edges[j + 1] - 1]) - targets[j])
            dev = max(dev, err)
            cost += 1.5 * err + 0.8 * overlap
            if prior is not None:
                cost += 2.0 * abs(pos - prior[j]) / span
            cuts.append(pos)
        if any(c2 <= c1 for c1, c2 in zip(cuts, cuts[1:])):
            continue
        if best is None or cost < best[0]:
            best = (cost, dev, cuts, edges)
    if best is None:
        return None
    _, dev, cuts, edges = best
    owner = np.zeros(n + 1, dtype=np.int64)
    by_position = np.ones(n + 1, dtype=bool)
    for j in range(k):
        owner[order[edges[j]:edges[j + 1]] + 1] = j
        by_position[order[edges[j]:edges[j + 1]] + 1] = False
    position = np.searchsorted(np.asarray(cuts), coord, side="right")
    # light components and loose fringe pixels go by their position
    light = np.flatnonzero(by_position[1:]) + 1
    owner_px = owner[labels]
    loose = by_position[labels]
    if light.size:
        light_part = np.searchsorted(np.asarray(cuts), cen[light - 1],
                                     side="right")
        table = owner.copy()
        table[light] = light_part
        owner_px = table[labels]
        loose = labels == 0
    part = np.where(loose, position, owner_px)
    got = np.bincount(part.ravel(), weights=w.ravel(), minlength=k)
    if any(got[j] <= 0.02 * total for j in range(k)):
        return None
    return part, cuts, dev


def _line_cuts(alpha: np.ndarray, coord: np.ndarray, span: float,
               targets: Sequence[float], prior: Optional[Sequence[float]]
               ) -> Optional[List[float]]:
    """Straight cuts through the thinnest ink near the targets (or near
    the ``prior`` cuts), for parts whose strokes are joined."""
    bins = np.clip(coord.astype(np.int64), 0, int(span) - 1)
    p = np.bincount(bins.ravel(), weights=alpha.ravel().astype(np.float64),
                    minlength=int(span))
    if prior is None:
        return _find_cuts(p, targets)
    ps = _smooth(p)
    peak = max(float(ps.max()), 1e-9)
    cuts: List[float] = []
    prev = 0.0
    for c0 in prior:
        win = max(2, int(0.12 * span))
        lo = int(max(prev + 1, c0 - win, 1))
        hi = int(min(span - 1, c0 + win + 1))
        if hi <= lo:
            return None
        xs = np.arange(lo, hi)
        cost = ps[lo:hi] / peak + 3.0 * np.abs(xs + 0.5 - c0) / span
        cut = _valley(ps, lo, hi, cost)
        cuts.append(cut)
        prev = cut
    return cuts


def _outer(kind: str, box, w: int, h: int) -> bool:
    """Whether a component with seed box ``box`` (x, y, bw, bh) belongs to
    the outer part of surround ``kind`` judging by the sides it touches."""
    x, y, bw, bh = (float(v) for v in box)
    mx, my = max(2.0, 0.06 * w), max(2.0, 0.06 * h)
    sides = set()
    if x <= mx:
        sides.add("l")
    if x + bw >= w - mx:
        sides.add("r")
    if y <= my:
        sides.add("t")
    if y + bh >= h - my:
        sides.add("b")
    if kind == "sb":
        return "b" in sides or (bool(sides & {"l", "r"})
                                and "t" not in sides)
    if sides & set(_OUTER_SIDES[kind]):
        return True
    if kind == "stl":
        return y + bh <= 0.25 * h
    if kind == "str":
        return y + bh <= 0.22 * h and x >= 0.5 * w
    if kind == "sbl":
        return x + bw <= 0.3 * w
    return False


def _loose(kind: str, labels: np.ndarray, n: int, boxes, w: int,
           h: int) -> np.ndarray:
    """Per label: a stroke inside a closed frame (囗 of 国) that does not
    reach its sides, which always belongs to the inner part (the dot of
    玉). Partial surrounds have no such rule (the dot of 广 is outer)."""
    loose = np.zeros(n + 1, dtype=bool)
    if kind == "s":
        loose[1:] = [not _outer(kind, boxes[i], w, h)
                     for i in range(1, n + 1)]
    loose[0] = False
    return loose


def _split(region: _Region, node: Node, ref: _Reference,
           guide: Optional[_Split] = None, slant: float = 0.0
           ) -> Optional[_Split]:
    """Split ``region`` into the parts of ``node``.

    Without ``guide`` the region is a reference glyph and cut positions come
    from its ink (helped by the parts' expected ink). With ``guide`` (the
    split of the same char in the reference) the region is the writer's
    sample: the reference cuts are mapped onto it and refined to the
    nearest gaps between strokes, along slanted lines for slanted writing.
    """
    alpha = region.alpha
    h, w = alpha.shape
    if h < 3 or w < 3:
        return None
    op, k = node.op, len(node.children)
    labels, n, boxes = _components(alpha)
    if op in ("a", "d"):
        across = op == "a"
        ys, xs = np.mgrid[0:h, 0:w]
        if across:
            coord = xs + slant * (ys - h / 2.0)
        else:
            coord = ys.astype(np.float64)
        lo_c = float(coord.min())
        span = float(coord.max()) - lo_c + 1.0
        coord = coord - lo_c
        if guide is None:
            masses = [ref.mass(c) for c in node.children]
            expected = [m / sum(masses) for m in masses]
            prior, tolerance = None, 0.22
        else:
            expected = list(guide.fractions)
            prior = [g * span for g in guide.geo[1:]]
            tolerance = 0.12
        targets = list(np.cumsum(expected)[:-1])
        if guide is None:
            templates = [ref.template(c) for c in node.children]
        else:
            templates = [_signature(r.alpha) for r in guide.parts]
        cuts, unsettled = None, None
        if any(t is not None for t in templates):
            img, pad = _deslant(alpha, slant)
            offset = pad + lo_c if across else 0.0  # img index - coord
            grid: List[float] = []
            found = _shape_cuts(
                img, 1 if across else 0, templates, targets,
                None if prior is None else [c + offset for c in prior],
                grid)
            if found is not None:
                cuts = [c - offset for c in found]
                unsettled = [c - offset for c in grid]
        blind = guide is None and any(t is None for t in templates)
        if cuts is None:
            grouped = _group(alpha, labels, n, coord, span, k, targets,
                             prior)
            if grouped is not None and grouped[2] <= tolerance:
                cuts = grouped[1]
            else:
                cuts = _line_cuts(alpha, coord, span, targets, prior)
        if cuts is None:
            return None
        part = np.searchsorted(np.asarray(cuts), coord, side="right")
        parts, quality = _assign(alpha, labels, n, part, k, coord, cuts)
        if unsettled is not None and (len(unsettled) != len(cuts) or max(
                abs(u - c) for u, c in zip(unsettled, cuts)) > 2.0):
            # (a cut that settled within 2 px gives the same parts)
            # the thinnest ink may lie inside a stroke the shapes kept
            # whole (受's 又): then the cut stays where the shapes put it,
            # if the parts look as much like theirs (strokes the font
            # joined across parts, as in 押, are still cut at the thinnest
            # ink)
            def fit(found: List[np.ndarray], q: float) -> float:
                values = []
                for p, t in zip(found, templates):
                    if t is not None:
                        sig = _signature(_deslant(p, slant)[0])
                        values.append(float(sig @ t) if sig is not None
                                      else -1.0)
                return float(np.mean(values)) - _CUT_COST * (1.0 - q)

            part = np.searchsorted(np.asarray(unsettled), coord,
                                   side="right")
            got = _assign(alpha, labels, n, part, k, coord, unsettled)
            if got[0] is not None and (parts is None or (
                    got[1] > quality + 0.05
                    and fit(*got) > fit(parts, quality) + 0.01)):
                cuts, (parts, quality) = unsettled, got
        if parts is None or (blind and quality < 0.8):
            return None  # strokes interleave and a part's shape is unknown
        if guide is None:  # a part far lighter than expected: a bad cut
            total = float(alpha.sum())
            for j, part_alpha in enumerate(parts):
                if float(part_alpha.sum()) < 0.3 * expected[j] * total:
                    return None
        geo = ("axis",) + tuple(c / span for c in cuts)
    elif op in _SURROUNDS:
        if k != 2:
            return None
        if guide is None:
            templates = [ref.template(c) for c in node.children]
            options = []
            outer = np.array([False] + [_outer(op, boxes[i], w, h)
                                        for i in range(1, n + 1)])
            if outer[1:].any() and not outer[1:].all():
                owner = np.where(outer[labels] | (labels == 0), 0, 1)
                options.append((owner, 1.0))
            overlay = _overlay(alpha, labels, n, ref.picture(
                node.children[0]))
            if overlay is not None:
                options.append(overlay)
            searched = _search_inner(alpha, labels, n, boxes, op,
                                     templates)
            if searched is not None:
                options.append((searched[0], searched[2]))
            if not options:
                return None  # no way to tell the parts apart
            masses = [ref.mass(c) for c in node.children]
            inner_share = masses[1] / sum(masses)
            total = float(alpha.sum())
            loose = _loose(op, labels, n, boxes, w, h)
            movable = {i for i in range(1, n + 1) if not loose[i]}
            best = None
            for owner, quality in options:
                owner = _refine(alpha, labels, n,
                                np.where(loose[labels], 1, owner),
                                movable, templates)
                if owner is None:
                    continue
                inner_mass = float(alpha[owner == 1].sum())
                if not 0.3 * inner_share * total <= inner_mass < total:
                    continue  # an inner part far lighter than expected
                value = _agreement(alpha, owner, templates) \
                    - _CUT_COST * (1.0 - quality)
                if best is None or value > best[0]:
                    best = (value, owner, quality)
            if best is None:
                return None
            _, owner, quality = best
            parts = [np.where(owner == j, alpha, 0).astype(np.uint8)
                     for j in range(2)]
            inner = _tight(parts[1])
            if inner is None:
                return None
            ix0, iy0, ix1, iy1 = inner.box
            geo = ("box", ix0 / w, iy0 / h, ix1 / w, iy1 / h)
        else:
            templates = [_signature(r.alpha) for r in guide.parts]
            got = _search_inner(alpha, labels, n, boxes, op, templates,
                                guide.geo[1:], slant)
            if got is None:
                return None
            owner, whole, quality = got
            loose = _loose(op, labels, n, boxes, w, h)
            owner = _refine(alpha, labels, n,
                            np.where(loose[labels], 1, owner),
                            {i for i in whole if not loose[i]}, templates,
                            slant)
            if owner is None:
                return None
            parts = [np.where(owner == j, alpha, 0).astype(np.uint8)
                     for j in range(2)]
            geo = guide.geo
        expected = None
    else:
        return None
    regions = []
    for p in parts:
        r = _tight(p, region.x0, region.y0)
        if r is None:
            return None
        regions.append(r)
    if guide is not None:
        quality *= _consistency(region, regions, guide)
    masses = [float(r.alpha.sum()) for r in regions]
    total = max(sum(masses), 1e-9)
    return _Split(tuple(regions), geo, tuple(m / total for m in masses),
                  quality)


def _rough_split(region: _Region, node: Node, ref: _Reference
                 ) -> Optional[_Split]:
    """Straight cuts at the parts' expected ink shares (side by side,
    stacked), or the usual inner box of a surround."""
    alpha = region.alpha
    h, w = alpha.shape
    op, k = node.op, len(node.children)
    if h < 3 or w < 3 or op is None:
        return None
    if op in ("a", "d"):
        masses = [ref.mass(c) for c in node.children]
        targets = list(np.cumsum(masses)[:-1] / sum(masses))
        p = alpha.sum(axis=0 if op == "a" else 1).astype(np.float64)
        cuts = _find_cuts(p, targets)
        coord = np.arange(w if op == "a" else h) + 0.5
        part = np.searchsorted(np.asarray(cuts), coord, side="right")
        owner = part[None, :] if op == "a" else part[:, None]
        owner = np.broadcast_to(owner, alpha.shape)
        geo = ("axis",) + tuple(c / float(len(p)) for c in cuts)
    elif op in _DEFAULT_INNER and k == 2:
        x0, y0, x1, y1 = _DEFAULT_INNER[op]
        owner = _in_box(h, w, (x0 * w, y0 * h, x1 * w, y1 * h)).astype(
            np.int64)
        geo = None
    else:
        return None
    regions = []
    for j in range(k):
        r = _tight(np.where(owner == j, alpha, 0).astype(np.uint8),
                   region.x0, region.y0)
        if r is None:
            return None
        regions.append(r)
    if geo is None:
        ix0, iy0, ix1, iy1 = regions[1].box
        geo = ("box", (ix0 - region.x0) / w, (iy0 - region.y0) / h,
               (ix1 - region.x0) / w, (iy1 - region.y0) / h)
    masses = [float(r.alpha.sum()) for r in regions]
    total = max(sum(masses), 1e-9)
    return _Split(tuple(regions), geo, tuple(m / total for m in masses),
                  0.0)


def _consistency(region: _Region, parts: Sequence[_Region],
                 guide: _Split) -> float:
    """1 when the sample's parts take the share of their char the
    reference's parts take, falling towards 0 for fragments or parts that
    swallowed their neighbours."""
    rx0, ry0, rx1, ry1 = _union(guide.parts)
    sx0, sy0, sx1, sy1 = region.box
    worst = 1.0
    for smp, ref in zip(parts, guide.parts):
        a = (smp.box[2] - smp.box[0]) / max(sx1 - sx0, 1.0)
        b = (ref.box[2] - ref.box[0]) / max(rx1 - rx0, 1.0)
        c = (smp.box[3] - smp.box[1]) / max(sy1 - sy0, 1.0)
        d = (ref.box[3] - ref.box[1]) / max(ry1 - ry0, 1.0)
        value = min(a / b, b / a) * min(c / d, d / c)
        worst = min(worst, value)
    return min(1.0, worst / 0.7)


def _union(regions: Sequence[_Region]) -> Tuple[float, float, float, float]:
    boxes = [r.box for r in regions]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _in_box(h: int, w: int, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    ys = (np.arange(h) + 0.5)[:, None]
    xs = (np.arange(w) + 0.5)[None, :]
    return (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)


def _assign_surround(alpha, labels, n, boxes, kind, box, pen=None,
                     edge=None, base=None):
    """Outer/inner owner of every pixel of a written surround char, guided
    by the inner box mapped from the reference. Strokes that straddle the
    box are cut by it; quality falls with the number of strokes cut.
    ``base`` caches what does not depend on the box (:func:`_surround_base`)
    across the many boxes a search tries. Returns (owner, labels that may
    still move, quality) or None."""
    h, w = alpha.shape
    if base is None:
        base = _surround_base(alpha, labels, n, boxes, kind, pen, edge)
    wt, mass, total, edge, pen = base
    # the inner part runs to the glyph's edge where the outer is open
    sides = _OUTER_SIDES[kind]
    x0, y0, x1, y1 = (box[0] if "l" in sides else 0.0,
                      box[1] if "t" in sides else 0.0,
                      box[2] if "r" in sides else float(w),
                      box[3] if "b" in sides else float(h))
    ex, ey = 0.06 * w, 0.06 * h
    lx0, ly0, lx1, ly1 = _box_slices(h, w, (x0 - ex, y0 - ey, x1 + ex,
                                            y1 + ey))
    inside = np.bincount(labels[ly0:ly1, lx0:lx1].ravel(),
                         weights=wt[ly0:ly1, lx0:lx1].ravel(),
                         minlength=n + 1)
    frac = inside / np.maximum(mass, 1e-9)
    side = np.where(edge, (frac >= 0.9).astype(np.int64),
                    (frac >= 0.45).astype(np.int64))
    cut = edge & (frac < 0.9) & (frac >= 0.3) & (mass > 0.05 * total)
    sx0, sy0, sx1, sy1 = _box_slices(h, w, (x0, y0, x1, y1))
    strict = np.zeros((h, w), dtype=np.int64)
    strict[sy0:sy1, sx0:sx1] = 1
    by_box = cut.copy()
    by_box[0] = True  # fringe pixels go by the box too
    owner = np.where(by_box[labels], strict, side[labels])
    whole = set(range(1, n + 1))  # strokes that may still move
    got = np.bincount(owner.ravel(), weights=wt.ravel(), minlength=2)
    if got.min() <= 0.02 * total:
        return None
    quality = 1.0
    if cut.any():
        # the box's border pixels, not along the glyph's edges
        ring = np.zeros((h, w), dtype=bool)
        ring[sy0:sy1, sx0:sx1] = True
        ring[sy0 + (sy0 > 0):sy1 - (sy1 < h),
             sx0 + (sx0 > 0):sx1 - (sx1 < w)] = False
        crossing = float(wt[ring & cut[labels]].sum()) / 255.0
        quality = max(0.0, 1.0 - 0.18 * crossing / max(pen, 1.5))
    return owner, whole, quality


def _surround_base(alpha, labels, n, boxes, kind, pen=None, edge=None):
    from handright.hand.profile import _stroke_width
    h, w = alpha.shape
    wt = alpha.astype(np.float64)
    mass = np.bincount(labels.ravel(), weights=wt.ravel(), minlength=n + 1)
    if edge is None:
        edge = [_outer(kind, boxes[i], w, h) for i in range(1, n + 1)]
    if pen is None:
        pen = _stroke_width(alpha) or 2.0
    return (wt, mass, float(wt.sum()), np.array([False] + list(edge)),
            float(pen))


def _box_slices(h: int, w: int, box) -> Tuple[int, int, int, int]:
    """Index ranges of the pixels whose centres lie in ``box``."""
    x0, y0, x1, y1 = box

    def first(v: float, n: int) -> int:
        return min(max(int(math.ceil(v - 0.5)), 0), n)

    return first(x0, w), first(y0, h), first(x1, w), first(y1, h)


_EDGES = {"l": 0, "t": 1, "r": 2, "b": 3}


_SEARCH = 96  # px: size glyphs are shrunk to while searching inner boxes


def _search_inner(alpha: np.ndarray, labels: np.ndarray, n: int, boxes,
                  kind: str, templates: Sequence[Optional[np.ndarray]],
                  start: Optional[Sequence[float]] = None,
                  slant: float = 0.0):
    """Outer/inner owner from the inner box that makes both parts look
    most like their ``templates`` while cutting few strokes: the edges of
    the box that face the outer part move one at a time, from ``start``
    (fractions of the glyph box; default: usual proportions) or anywhere
    plausible without it. Searches on a shrunk copy. Returns (owner,
    labels that may still move, quality) or None."""
    if all(t is None for t in templates):
        return None
    h, w = alpha.shape
    f = min(1.0, _SEARCH / float(max(h, w)))
    if f < 1.0:
        small = cv2.resize(alpha, (max(1, int(round(w * f))),
                                   max(1, int(round(h * f)))),
                           interpolation=cv2.INTER_AREA)
        s_labels, s_n, s_boxes = _components(small)
    else:
        small, s_labels, s_n, s_boxes = alpha, labels, n, boxes
    sh, sw_ = small.shape
    size = (sw_, sh, sw_, sh)
    origin = list(start if start is not None else _DEFAULT_INNER[kind])
    box = [v * size[i] for i, v in enumerate(origin)]
    base = _surround_base(small, s_labels, s_n, s_boxes, kind)

    def value(b):
        got = _assign_surround(small, s_labels, s_n, s_boxes, kind, b,
                               base=base)
        if got is None:
            return -1e9
        v = _agreement(small, got[0], templates, slant) \
            - _CUT_COST * (1.0 - got[2])
        if start is not None:  # stay near where the reference puts it
            v -= 0.4 * sum(abs(b[i] / size[i] - origin[i])
                           for i in range(4))
        return v

    best = value(box)
    free = [_EDGES[side] for side in _OUTER_SIDES[kind]]
    for _ in range(2):
        moved = False
        for e in free:
            if start is not None:
                lo, hi = origin[e] - 0.2, origin[e] + 0.2
            else:
                lo, hi = (0.04, 0.6) if e < 2 else (0.4, 0.96)
            # every position (coarse to fine misses narrow optima and
            # cut 骨's frame)
            for frac in np.linspace(max(lo, 0.02), min(hi, 0.98), 11):
                trial = list(box)
                trial[e] = frac * size[e]
                if trial[2] - trial[0] < 0.15 * sw_ or \
                        trial[3] - trial[1] < 0.15 * sh:
                    continue
                v = value(trial)
                if v > best + 1e-3:
                    best, box, moved = v, trial, True
        if not moved:
            break
    if best <= -1e9:
        return None
    full = [box[i] / size[i] * (w, h, w, h)[i] for i in range(4)]
    if f < 1.0:
        base = _surround_base(alpha, labels, n, boxes, kind)
    best = _assign_surround(alpha, labels, n, boxes, kind, full, base=base)
    if f < 1.0:  # settle the edges between strokes at full resolution
        for e in free:
            for d in (-2.0, -1.0, 1.0, 2.0):
                trial = list(full)
                trial[e] += d * 0.5 / f
                got = _assign_surround(alpha, labels, n, boxes, kind, trial,
                                       base=base)
                if got is not None and (best is None
                                        or got[2] > best[2] + 0.02):
                    best, full = got, trial
    return best


def _overlay(alpha: np.ndarray, labels: np.ndarray, n: int,
             outer: Optional[np.ndarray]):
    """Outer/inner owner by laying the outer component, as the font draws
    it alone, over the whole glyph (catches inner strokes the font joins
    to the outer one). Returns (owner, quality) or None."""
    if outer is None:
        return None
    h, w = alpha.shape
    from handright.hand.profile import _stroke_width
    grow = int(round(max(_stroke_width(alpha) or 4.0, 4.0) * 0.6))
    mask = cv2.resize(outer, (w, h), interpolation=cv2.INTER_AREA) >= 64
    mask = cv2.dilate(mask.astype(np.uint8),
                      np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    wt = alpha.astype(np.float64)
    mass = np.bincount(labels.ravel(), weights=wt.ravel(), minlength=n + 1)
    inside = np.bincount(labels[mask], weights=wt[mask], minlength=n + 1)
    frac = inside / np.maximum(mass, 1e-9)
    owner = np.where(mask, 0, 1)  # straddling strokes are cut by the mask
    moved = 0.0
    for i in range(1, n + 1):
        if frac[i] >= 0.75:
            owner[labels == i] = 0
        elif frac[i] <= 0.25:
            owner[labels == i] = 1
        else:
            moved += min(inside[i], mass[i] - inside[i])
    total = max(float(wt.sum()), 1e-9)
    return owner, max(0.0, 1.0 - 2.5 * moved / total)


def _agreement(alpha: np.ndarray, owner: np.ndarray,
               templates: Sequence[Optional[np.ndarray]],
               slant: float = 0.0) -> float:
    """How much the parts look like their templates (mean correlation;
    slanted writing is sheared upright first)."""
    values = []
    for j, t in enumerate(templates):
        if t is None:
            continue
        sig = _signature(_deslant(np.where(owner == j, alpha, 0).astype(
            np.uint8), slant)[0])
        values.append(float(sig @ t) if sig is not None else -1.0)
    return float(np.mean(values)) if values else 0.0


def _refine(alpha, labels, n, owner, flexible, templates, slant=0.0):
    """Move whole strokes (or strokes cut by a box) to the outer or the
    inner part while that makes both look more like their ``templates``
    (the dot of 辶, the sweep of 广 reaching under the inner part)."""
    if all(t is None for t in templates):
        return owner
    wt = alpha.astype(np.float64)
    total = float(wt.sum())
    mass = np.bincount(labels.ravel(), weights=wt.ravel(), minlength=n + 1)

    known = sum(t is not None for t in templates)

    def score(own):
        value = 0.0
        for j, t in enumerate(templates):
            if t is None:
                continue
            sig = _signature(_deslant(np.where(own == j, alpha, 0),
                                      slant)[0])
            if sig is None:
                return -1e9
            value += float(sig @ t)
        return value / known

    best = score(owner)
    if best <= -1e9:
        return None
    candidates = sorted((i for i in flexible if mass[i] < 0.4 * total),
                        key=lambda i: mass[i])
    for _ in range(2):
        improved = False
        for i in candidates:
            sel = labels == i
            for side in (0, 1):
                if (owner[sel] == side).all():
                    continue
                trial = owner.copy()
                trial[sel] = side
                value = score(trial)
                if value > best + _REFINE:
                    owner, best, improved = trial, value, True
        if not improved:
            break
    return owner


# -- per-profile state --------------------------------------------------------
class _Occurrence(NamedTuple):
    char: str  # written char
    path: Tuple[int, ...]  # child indices from the char's root
    roles: Tuple[str, ...]  # role at each step
    ctx: Tuple[str, int]  # (op, number of siblings) of the parent


class _Source(NamedTuple):
    occ: _Occurrence
    sample: object  # handright.hand.profile.Sample
    number: int  # index among the char's samples
    score: float

    def describe(self) -> str:
        head = self.occ.char + ("#{}".format(self.number) if self.number
                                else "")
        return "/".join((head,) + self.occ.roles)


class _Plan(NamedTuple):
    node: Node
    role: str
    score: float
    sources: Tuple[_Source, ...]  # write the node whole from one of these
    parts: Tuple["_Plan", ...]  # or assemble it from these
    missing: Tuple[Tuple[str, str], ...]  # (component, role) not found


class _Viable(NamedTuple):
    plan: _Plan
    targets: Optional[Dict[Tuple[int, ...], _Region]]  # None: not viable
    usable: Dict[Tuple[int, ...], List[Tuple[int, float, float, float]]]
    score: float  # of the best variant: plan score x fit x cut quality


def _finish(fit: float, quality: float, shape: float = 1.0) -> float:
    """Score factor for distortion, cut quality and shape agreement (with
    the reference's part) of the parts."""
    agree = min(max((shape - _MIN_SHAPE) / 0.45, 0.0), 1.0)
    return (0.85 + 0.15 * fit) * (0.4 + 0.6 * quality) * (0.6 + 0.4 * agree)


def _limit(source: "_Source") -> float:
    """How much a source part may change its aspect ratio."""
    return _STRETCH_WHOLE if source.occ.roles[-1] == "whole" else _STRETCH


def _value(leaf: "_Plan", usable: Tuple[int, float, float, float]
           ) -> float:
    """Worth of a usable source ``(index, fit, quality, shape)``."""
    return leaf.sources[usable[0]].score * _finish(*usable[1:])


class _Frame(NamedTuple):
    """Maps reference em coordinates to the writer's (x' = sx*x + bx)."""
    sx: float
    sy: float
    bx: float
    by: float
    slant: float  # writer's extra forward lean (shear) over the reference
    stroke: float  # writer's median stroke width, em px


class _State(object):
    """Everything synthesis needs about one profile + reference font."""

    def __init__(self, profile, ref: _Reference) -> None:
        self.profile = profile
        self.ref = ref
        self.em = profile.em
        self.index: Dict[str, List[_Occurrence]] = collections.defaultdict(
            list)
        self.plans = _LRU(65536)  # symbolic, small
        self.viables = _LRU(1024)  # char -> _Viable
        self.parts: Dict[tuple, Optional[Tuple[_Region, float]]] = {}
        self.sample_splits: Dict[tuple, Optional[_Split]] = {}
        self.widths: Dict[str, float] = {}
        self.signatures: Dict[tuple, Optional[np.ndarray]] = {}
        for ch in sorted(profile.chars()):
            self._index(ch)
        self.frame = self._fit_frame()
        self.pen_fit = self._fit_pen()

    def _index(self, char: str) -> None:
        root = _tree(char)
        self.index[char].append(_Occurrence(char, (), ("whole",), ("", 0)))
        if root.op is None or not self.ref.has(char):
            return
        stack = [(root, (), ())]
        while stack:
            node, path, roles = stack.pop()
            n = len(node.children)
            for i, child in enumerate(node.children):
                role = _role(node.op, i, n)
                p, r = path + (i,), roles + (role,)
                if child.label is not None:
                    self.index[child.label].append(
                        _Occurrence(char, p, r, (node.op, n)))
                if child.op is not None:
                    stack.append((child, p, r))

    def _fit_frame(self) -> _Frame:
        from handright.hand.profile import _slant
        rx, ry, us, ref_sl, user_sl = [], [], [], [], []
        chars = sorted(c for c in self.profile.chars() if is_ideograph(c))
        step = max(1, len(chars) // 200)
        for ch in chars[::step]:
            g = self.ref.glyph(ch)
            if g is None:
                continue
            gx0, gy0, gx1, gy1 = g.box
            for s in self.profile.samples(ch)[:2]:
                x0, y0, x1, y1 = s.box
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                rx.append((gx1 - gx0, (gx0 + gx1) / 2.0))
                ry.append((gy1 - gy0, (gy0 + gy1) / 2.0))
                us.append((x1 - x0, y1 - y0, (x0 + x1) / 2.0,
                           (y0 + y1) / 2.0))
                sl = _slant(self.profile.alpha(s))
                if sl is not None:
                    user_sl.append(sl)
            sl = _slant(g.alpha)
            if sl is not None:
                ref_sl.append(sl)
        stats = self.profile.stats()
        stroke = stats.get("stroke_width") or None
        if stroke is None:
            widths = [self.width(s) for ch in chars[:50]
                      for s in self.profile.samples(ch)[:1]]
            widths = [v for v in widths if v]
            stroke = float(np.median(widths)) if widths else 0.04 * self.em
        if not us:  # no written ideograph the reference also has
            return self._default_frame(float(stroke))
        u = np.array(us, dtype=np.float64)
        rxa = np.array(rx, dtype=np.float64)
        rya = np.array(ry, dtype=np.float64)
        sx = float(np.median(u[:, 0] / np.maximum(rxa[:, 0], 1.0)))
        sy = float(np.median(u[:, 1] / np.maximum(rya[:, 0], 1.0)))
        sx = min(max(sx, 0.5), 1.6)
        sy = min(max(sy, 0.5), 1.6)
        bx = float(np.median(u[:, 2] - sx * rxa[:, 1]))
        by = float(np.median(u[:, 3] - sy * rya[:, 1]))
        slant = 0.0
        if user_sl and ref_sl:
            slant = float(np.median(user_sl) - np.median(ref_sl))
            slant = min(max(slant, -0.3), 0.3)
        return _Frame(sx, sy, bx, by, slant, float(stroke))

    def _fit_pen(self) -> Tuple[float, float]:
        """(strokes, width change per stroke): how the writer's stroke
        width changes with a char's number of strokes, fitted to the
        medians of their chars grouped by stroke count."""
        chars = sorted(c for c in self.profile.chars() if is_ideograph(c))
        step = max(1, len(chars) // 150)
        counts, widths = [], []
        for ch in chars[::step]:
            n = _strokes(ch)
            w = self.width(self.profile.samples(ch)[0])
            if n and w > 0:
                counts.append(min(n, 20))
                widths.append(w)
        if len(counts) < 20:
            return 8.0, 0.0
        n, wd = np.array(counts, float), np.array(widths)
        xs, ys, ws = [], [], []
        for lo, hi in ((1, 4), (4, 7), (7, 10), (10, 13), (13, 21)):
            m = (n >= lo) & (n < hi)
            if m.sum() >= 3:
                xs.append(float(n[m].mean()))
                ys.append(float(np.median(wd[m])))
                ws.append(math.sqrt(m.sum()))
        if len(xs) < 2:
            return float(np.median(n)), 0.0
        slope = float(np.polyfit(xs, ys, 1, w=ws)[0])
        stroke = self.frame.stroke
        slope = min(max(slope, -0.025 * stroke), 0.01 * stroke)
        return float(np.median(n)), slope

    def pen(self, strokes: int) -> float:
        """The writer's stroke width (em px) in a char of ``strokes``."""
        center, slope = self.pen_fit
        stroke = self.frame.stroke
        return min(max(stroke + slope * (min(strokes, 20) - center),
                       0.7 * stroke), 1.3 * stroke)

    def _default_frame(self, stroke: float) -> _Frame:
        """Reference glyphs scaled to the writer's usual ink height (or
        0.8 em) and centred in the em square."""
        boxes = [g.box for g in map(self.ref.glyph, "永国中的我是人有大")
                 if g is not None]
        if not boxes:
            return _Frame(1.0, 1.0, 0.0, 0.0, 0.0, stroke)
        b = np.array(boxes, dtype=np.float64)
        ink = self.profile.stats().get("ink_height") or 0.8
        s = min(max(ink * self.em / float(np.median(b[:, 3] - b[:, 1])),
                    0.5), 1.6)
        half = self.em / 2.0
        bx = half - s * float(np.median(b[:, 0] + b[:, 2])) / 2.0
        by = half - s * float(np.median(b[:, 1] + b[:, 3])) / 2.0
        return _Frame(s, s, bx, by, 0.0, stroke)

    def width(self, sample) -> float:
        """Stroke width of a sample (em px)."""
        from handright.hand.profile import _stroke_width
        w = self.widths.get(sample.file)
        if w is None:
            w = _stroke_width(self.profile.alpha(sample)) or 0.0
            self.widths[sample.file] = w
        return w

    # -- planning (symbolic, no rendering) ------------------------------------
    def candidates(self, label: str, role: str, ctx: Tuple[str, int],
                   exclude: Optional[str]) -> Tuple[_Source, ...]:
        out = []
        for occ in self.index.get(label, ()):
            if occ.char == exclude:
                continue
            c = _compat(role, occ.roles[-1])
            if c <= 0:
                continue
            if occ.roles[-1] == role and occ.ctx != ctx and role != "whole":
                c *= 0.95
            c *= 0.9 ** max(len(occ.path) - 1, 0)
            for k, s in enumerate(self.profile.samples(occ.char)):
                out.append(_Source(occ, s, k, c * (0.7 + 0.3 * s.quality)))
        out.sort(key=lambda s: (-s.score, len(s.occ.path), s.sample.file))
        return tuple(out[:_CANDIDATES])

    def plan(self, node: Node, role: str, ctx: Tuple[str, int],
             exclude: Optional[str], depth: int,
             blocked: frozenset = frozenset()) -> _Plan:
        """Best way to write ``node`` in ``role``: whole from a source, or
        assembled from its parts (``blocked`` disables options that failed
        when tried on pixels)."""
        key = (node, role, ctx, exclude, depth, blocked)
        found = self.plans.get(key)
        if found is not None:
            return found
        sources = ()
        if node.label is not None and \
                (node.label, role, "leaf") not in blocked:
            sources = self.candidates(node.label, role, ctx, exclude)
        leaf = sources[0].score if sources else 0.0
        split, parts, missing = 0.0, (), ()
        if (node.op is not None and depth < _MAX_DEPTH and leaf < 0.97
                and (node.label, role, "split") not in blocked):
            n = len(node.children)
            parts = tuple(
                self.plan(c, _role(node.op, i, n), (node.op, n), exclude,
                          depth + 1, blocked)
                for i, c in enumerate(node.children))
            if all(p.score > 0 for p in parts):
                masses = [self.ref.mass(c) for c in node.children]
                total = sum(masses)
                split = math.exp(sum(m / total * math.log(p.score)
                                     for m, p in zip(masses, parts)))
                split *= _SPLIT * (_JOINED if node.joined else 1.0)
            else:
                # name what to write: this component itself when none of
                # its parts was found or a missing part has no name of
                # its own (5-digit ids), else the missing parts
                named = depth > 0 and _writable(node.label)
                if named and all(p.score <= 0 for p in parts):
                    missing = ((node.label, role),)
                else:
                    seen: List[Tuple[str, str]] = []
                    for p in parts:
                        for m in p.missing:
                            if named and not _writable(m[0]):
                                m = (node.label, role)
                            if m not in seen:
                                seen.append(m)
                    missing = tuple(seen)
        if leaf > 0 and leaf >= split:
            result = _Plan(node, role, leaf, sources, (), ())
        elif split > 0:
            result = _Plan(node, role, split, (), parts, ())
        else:
            if not missing:
                missing = ((node.label or "?", role),)
            result = _Plan(node, role, 0.0, (), (), missing)
        self.plans[key] = result
        return result

    def plan_char(self, char: str, blocked: frozenset = frozenset()
                  ) -> _Plan:
        exclude = char if char in self.profile else None
        node = _tree(char)
        if not self.ref.has(char):
            return _Plan(node, "whole", 0.0, (), (), ())
        return self.plan(node, "whole", ("", 0), exclude, 0, blocked)

    def viable(self, char: str) -> "_Viable":
        """The best plan whose every part was actually cut out cleanly and
        fits its place (symbolic plans are re-made without what failed)."""
        found = self.viables.get(char)
        if found is not None:
            return found
        blocked: frozenset = frozenset()
        result = None
        for _ in range(10):
            plan = self.plan_char(char, blocked)
            if plan.score < MIN_SCORE:
                result = _Viable(plan, None, {}, 0.0)
                break
            targets, failed = _target_regions(self, char, plan)
            if targets is None:
                blocked = blocked | {failed}
                continue
            usable: Dict[Tuple[int, ...],
                         List[Tuple[int, float, float, float]]] = {}
            for path, leaf in _leaves(plan):
                ok = self.usable(plan, path, leaf, targets[path])
                if not ok:
                    failed = (leaf.node.label, leaf.role, "leaf")
                    break
                usable[path] = ok
            else:
                fit = min(u[0][1] for u in usable.values())
                quality = min(u[0][2] for u in usable.values())
                shape = min(u[0][3] for u in usable.values())
                result = _Viable(plan, targets, usable,
                                 plan.score * _finish(fit, quality, shape))
                break
            blocked = blocked | {failed}
        if result is None:
            result = _Viable(self.plan_char(char, blocked), None, {}, 0.0)
        self.viables[char] = result
        return result

    def usable(self, plan: _Plan, path: Tuple[int, ...], leaf: _Plan,
               target: _Region) -> List[Tuple[int, float, float, float]]:
        """``(source index, fit, cut quality, shape)`` of the sources of a
        leaf that can be used, best first.

        A part must look like the reference's part, or, since writers'
        forms of a component differ from a font's (阝 页 及), like the same
        component cut from the writer's other chars."""
        parent = _leaf_at(plan, path[:-1]) if path else None
        ctx = (parent.node.op, len(parent.parts)) if parent else ("", 0)
        measured = []
        for j, src in enumerate(leaf.sources):
            m = self.measure(src, target, leaf.role, ctx)
            if m is not None:
                measured.append((j,) + m)
        ok = []
        for j, fit, quality, shape, sig in measured:
            # agreement with the writer's cuts of this component from
            # other chars (another sample of the same char would repeat
            # the same cut)
            char = leaf.sources[j].occ.char
            others = sorted((float(sig @ m[4]) for m in measured
                             if leaf.sources[m[0]].occ.char != char),
                            reverse=True)
            consensus = others[1] if len(others) >= 2 else \
                others[0] - 0.1 if others else -1.0
            same = leaf.sources[j].occ.roles[-1] in (leaf.role, "whole")
            if shape < (_MIN_SHAPE if same else _MIN_SHAPE_OTHER) and \
                    consensus < _CONSENSUS:
                continue
            ok.append((j, fit, quality, max(shape, consensus - 0.1)))
        ok.sort(key=lambda u: -_value(leaf, u))
        return ok

    def measure(self, source: _Source, target: _Region, target_role: str,
                ctx: Tuple[str, int]
                ) -> Optional[Tuple[float, float, float, np.ndarray]]:
        """(fit, cut quality, shape agreement with the reference's part,
        shape signature) of a source part for a target region; None when
        it cannot be cut out cleanly or would be badly distorted."""
        got = self.extract(source)
        if got is None or got[1] < _MIN_QUALITY:
            return None
        part, quality = got
        ph, pw = part.alpha.shape
        tx0, ty0, tx1, ty1 = target.box
        fr = self.frame
        sx, sy = fr.sx * (tx1 - tx0) / pw, fr.sy * (ty1 - ty0) / ph
        if not _MIN_SCALE <= math.sqrt(sx * sy) <= _MAX_SCALE:
            return None
        stretch = abs(math.log(sx / sy))
        if source.occ.roles[-1] == target_role and source.occ.ctx == ctx:
            stretch *= 0.5  # the layout follows the writer's proportions
        if stretch > math.log(_limit(source)):
            return None
        fit = math.exp(-1.2 * max(0.0, stretch - math.log(_ASPECT)))
        key = (source.sample.file, source.occ.path)
        sig = self.signatures.get(key, False)
        if sig is False:
            sig = self.signatures[key] = _signature(
                _deslant(part.alpha, fr.slant)[0])
        target_sig = _signature(target.alpha)
        if sig is None or target_sig is None:
            return None
        return fit, quality, float(sig @ target_sig), sig

    # -- extraction -----------------------------------------------------------
    def sample_split(self, sample, path: Tuple[int, ...]
                     ) -> Optional[Tuple[_Split, _Split]]:
        """(reference split, sample split) of the node at ``path``."""
        key = (sample.file, path)
        if key in self.sample_splits:
            return self.sample_splits[key]
        result = None
        node = _tree(sample.char)
        for i in path:
            node = node.children[i]
        if path:
            parent = self.sample_split(sample, path[:-1])
            if parent is not None:
                ref_region = parent[0].parts[path[-1]]
                smp_region = parent[1].parts[path[-1]]
            else:
                ref_region = smp_region = None
        else:
            ref_region = self.ref.glyph(sample.char)
            smp_region = _Region(self.profile.alpha(sample),
                                 float(sample.box[0]), float(sample.box[1]))
        if ref_region is not None and smp_region is not None \
                and node.op is not None:
            ref_split = self.ref_split(sample.char, path, ref_region, node)
            if ref_split is not None:
                smp_split = _split(smp_region, node, self.ref, ref_split,
                                   self.frame.slant)
                if smp_split is not None:
                    result = (ref_split, smp_split)
        self.sample_splits[key] = result
        return result

    def ref_split(self, char: str, path: Tuple[int, ...], region: _Region,
                  node: Node) -> Optional[_Split]:
        """The reference's clean split of a node of ``char``, which guides
        cutting the same node out of the writer's samples."""
        key = (char, path)
        found = self.ref.splits.get(key, _MISSING)
        if found is _MISSING:
            found = _split(region, node, self.ref)
            self.ref.splits[key] = found
        return found

    def target_split(self, char: str, path: Tuple[int, ...],
                     region: _Region, node: Node) -> Optional[_Split]:
        """The reference's split of a node of a char being built: only its
        geometry is used, so where strokes cannot be told apart cuts fall
        where the parts' ink shares (or usual proportions) put them."""
        key = (char, path)
        found = self.ref.targets.get(key, _MISSING)
        if found is _MISSING:
            found = _split(region, node, self.ref)
            if found is None:
                found = _rough_split(region, node, self.ref)
            self.ref.targets[key] = found
        return found

    def extract(self, source: _Source) -> Optional[Tuple[_Region, float]]:
        """The writer's pixels of a source part, with a cut quality."""
        key = (source.sample.file, source.occ.path)
        if key in self.parts:
            return self.parts[key]
        path = source.occ.path
        result = None
        if not path:
            result = (_Region(self.profile.alpha(source.sample),
                              float(source.sample.box[0]),
                              float(source.sample.box[1])), 1.0)
        else:
            q = 1.0
            ok = True
            for d in range(len(path)):
                pair = self.sample_split(source.sample, path[:d])
                if pair is None:
                    ok = False
                    break
                q *= pair[1].quality
            if ok:
                region = pair[1].parts[path[-1]]
                result = (region, q)
        self.parts[key] = result
        return result


def _state(profile, reference) -> Optional[_State]:
    ref = _reference(reference, profile.em, profile.baseline)
    if ref is None:
        return None
    key = (profile.stamp, ref.key)
    with _lock:
        states = getattr(profile, "_synth_states", None)
        if states is None or states.get("stamp") != profile.stamp:
            states = {"stamp": profile.stamp}
            profile._synth_states = states
        state = states.get(key)
        if state is None:
            state = _State(profile, ref)
            states[key] = state
    return state


# -- rendering ----------------------------------------------------------------
def _leaves(plan: _Plan, path: Tuple[int, ...] = ()
            ) -> List[Tuple[Tuple[int, ...], _Plan]]:
    if plan.sources:
        return [(path, plan)]
    out = []
    for i, p in enumerate(plan.parts):
        out.extend(_leaves(p, path + (i,)))
    return out


def _weight(alpha: np.ndarray, delta: float) -> Tuple[np.ndarray, int]:
    """Thicken (``delta`` > 0) or thin every stroke by about ``delta`` px
    per side with grey-level max/min filters (alternating cross and square
    kernels for roundness; a fractional step is a blend), so edges keep
    their anti-aliasing. Returns the image and its padding."""
    if abs(delta) < 0.3:
        return alpha, 0
    steps = int(math.floor(abs(delta)))
    frac = abs(delta) - steps
    pad = steps + 2 if delta > 0 else 0
    a = np.pad(alpha, pad) if pad else alpha
    morph = cv2.dilate if delta > 0 else cv2.erode
    kernels = (_CROSS, _SQUARE)
    for i in range(steps):
        a = morph(a, kernels[i % 2])
    if frac > 0.05:
        b = morph(a, kernels[steps % 2])
        a = (a.astype(np.float32) * (1.0 - frac)
             + b.astype(np.float32) * frac + 0.5).astype(np.uint8)
    return a, pad


def _morph1d(alpha: np.ndarray, delta: float, axis: int) -> np.ndarray:
    """Grey dilation (``delta`` > 0) or erosion along one axis (1: x) by
    about ``delta`` px per side; a fractional step is a blend."""
    if abs(delta) < 0.25:
        return alpha
    steps = int(math.floor(abs(delta)))
    frac = abs(delta) - steps
    morph = cv2.dilate if delta > 0 else cv2.erode

    def kernel(k: int) -> np.ndarray:
        shape = (1, 2 * k + 1) if axis == 1 else (2 * k + 1, 1)
        return np.ones(shape, np.uint8)

    out = morph(alpha, kernel(steps)) if steps else alpha
    if frac > 0.05:
        more = morph(alpha, kernel(steps + 1))
        out = (out.astype(np.float32) * (1.0 - frac)
               + more.astype(np.float32) * frac + 0.5).astype(np.uint8)
    return out


def _stretch(alpha: np.ndarray, sx: float, sy: float, width: float,
             pen: float) -> np.ndarray:
    """``alpha`` resized by ``sx`` x ``sy`` with strokes kept ``pen`` wide:
    a part squeezed into a narrow slot would otherwise get thin verticals
    and fat horizontals. Resizing scales vertical strokes by ``sx`` and
    horizontal ones by ``sy``; each axis is then grown or thinned on its
    own. The result has a margin around the ink."""
    h, w = alpha.shape
    nw, nh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
    dx = max((pen - width * sx) / 2.0, -0.35 * width * sx)
    dy = max((pen - width * sy) / 2.0, -0.35 * width * sy)
    pad = int(math.ceil(max(dx, dy, 0.0))) + 1
    out = np.pad(_resize(alpha, nw, nh), pad)
    return _morph1d(_morph1d(out, dx, 1), dy, 0)


def _resize(alpha: np.ndarray, w: int, h: int) -> np.ndarray:
    if alpha.shape == (h, w):
        return alpha
    image = PIL.Image.fromarray(alpha).resize((w, h), PIL.Image.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def _vary(alpha: np.ndarray, rng) -> np.ndarray:
    """``alpha`` bent by a smooth non-affine displacement (its affine part
    removed, so size and place stay), for a component used twice from the
    only cut there is: the copies differ the way a writer's do. The
    result has a margin around the ink."""
    from handright import _glyph
    h, w = alpha.shape
    rms = _VARY * max(h, w)
    bend = _glyph.make_allograph(rng, 0.0, 0.0, float(w), float(h), rms)
    if bend is None:
        return alpha
    pad = int(math.ceil(3.0 * rms)) + 1
    ys, xs = np.mgrid[0:h + 2 * pad, 0:w + 2 * pad].astype(np.float32)
    px, py = xs - pad, ys - pad
    # p' = p + A(p): one fixed-point step inverts the small field
    ax, ay = _glyph.allograph_offset(bend, px, py)
    ax, ay = _glyph.allograph_offset(bend, px - ax, py - ay)
    return cv2.remap(alpha, (px - ax).astype(np.float32),
                     (py - ay).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _target_regions(state: _State, char: str, plan: _Plan):
    """Reference regions of every leaf of ``plan`` inside ``char``, or
    (None, the blocked option to retry without) when a split fails."""
    out: Dict[Tuple[int, ...], _Region] = {}
    root = state.ref.glyph(char)
    if root is None:
        return None, (plan.node.label, plan.role, "split")
    stack = [(plan, (), root)]
    while stack:
        p, path, region = stack.pop()
        if p.sources:
            out[path] = region
            continue
        split = state.target_split(char, path, region, p.node)
        if split is None:
            return None, (p.node.label, p.role, "split")
        for i, child in enumerate(p.parts):
            stack.append((child, path + (i,), split.parts[i]))
    return out, None


Box = Tuple[float, float, float, float]


def _rel(box: Box, parent: Box) -> Box:
    """``box`` in fractions of ``parent``."""
    w = max(parent[2] - parent[0], 1e-6)
    h = max(parent[3] - parent[1], 1e-6)
    return ((box[0] - parent[0]) / w, (box[1] - parent[1]) / h,
            (box[2] - parent[0]) / w, (box[3] - parent[1]) / h)


def _unrel(rel: Box, parent: Box) -> Box:
    w, h = parent[2] - parent[0], parent[3] - parent[1]
    return (parent[0] + rel[0] * w, parent[1] + rel[1] * h,
            parent[0] + rel[2] * w, parent[1] + rel[3] * h)


def _mean_box(weighted: Sequence[Tuple[float, Box]]) -> Box:
    total = sum(w for w, _ in weighted)
    return tuple(sum(w * b[k] for w, b in weighted) / total
                 for k in range(4))


def _layout(state: _State, char: str, plan: _Plan,
            chosen: Dict[Tuple[int, ...], _Source]
            ) -> Dict[Tuple[int, ...], Box]:
    """Writer em box of every leaf of ``plan``.

    Each arrangement is laid out like the reference font lays it out in
    ``char``, pulled towards how the writer laid out the same arrangement
    in the chars the parts were cut from (好 shows where this writer puts
    the right part next to a left 女, 问 how much room their 门 leaves)."""
    fr = state.frame
    glyph = state.ref.glyph(char)
    char_cy = fr.sy * (glyph.box[1] + glyph.box[3]) / 2.0 + fr.by

    def user(box: Box) -> Box:
        cy = fr.sy * (box[1] + box[3]) / 2.0 + fr.by
        shift = fr.slant * (char_cy - cy)
        return (fr.sx * box[0] + fr.bx + shift, fr.sy * box[1] + fr.by,
                fr.sx * box[2] + fr.bx + shift, fr.sy * box[3] + fr.by)

    def own(node_plan: _Plan, path: Tuple[int, ...], root: bool = False):
        """Sibling layouts (and their parent boxes) from the sources of
        the children of ``node_plan`` written in the same arrangement
        (``root``: as the whole of a written char)."""
        n = len(node_plan.parts)
        ctx = (node_plan.node.op, n)
        out, seen = [], set()
        for i, child in enumerate(node_plan.parts):
            src = chosen.get(path + (i,))
            if src is None or src.occ.ctx != ctx or \
                    src.occ.roles[-1] != child.role or \
                    (root and len(src.occ.path) != 1):
                continue
            key = (src.sample.file, src.occ.path[:-1])
            if key in seen:
                continue
            seen.add(key)
            pair = state.sample_split(src.sample, src.occ.path[:-1])
            if pair is None or len(pair[1].parts) != n:
                continue
            parent = _union(pair[1].parts)
            out.append(([_rel(r.box, parent) for r in pair[1].parts],
                        parent))
        return out

    root = user(glyph.box)
    if plan.parts:  # the size this writer gives chars built this way
        root = _mean_box([(1.0, root)] + [(_OWN, parent) for _, parent
                                          in own(plan, (), True)])
    out: Dict[Tuple[int, ...], Box] = {}
    stack = [(plan, (), root, glyph)]
    while stack:
        p, path, box, region = stack.pop()
        if p.sources:
            out[path] = box
            continue
        split = state.target_split(char, path, region, p.node)
        parent = user(region.box)
        layouts = [(1.0, [_rel(user(r.box), parent) for r in split.parts])]
        layouts += [(_OWN, rels) for rels, _ in own(p, path)]
        for i, child in enumerate(p.parts):
            rel = _mean_box([(w, rels[i]) for w, rels in layouts])
            stack.append((child, path + (i,), _unrel(rel, box),
                          split.parts[i]))
    return out


def _choose(viable: _Viable, choice: Dict[Tuple[int, ...], int]):
    """The source of every leaf: ``choice`` maps a leaf to the position in
    its usable sources to take (default: the best). A repeated part (林 森
    品, 够's two 夕) is cut from another sample or place whenever there is
    one, as nobody writes the same component twice exactly alike. Returns
    (sources by leaf, leaves that reuse a cut another leaf uses, how much
    worse than its best source each leaf's is)."""
    chosen: Dict[Tuple[int, ...], _Source] = {}
    taken = set()
    copies = set()
    ratio = []
    # parts with the fewest options choose first
    for path, leaf in sorted(_leaves(viable.plan), key=lambda pl: len(
            viable.usable[pl[0]])):
        usable = viable.usable[path]
        k = min(choice.get(path, 0), len(usable) - 1)

        def cut(i: int, leaf: _Plan = leaf, usable=usable) -> tuple:
            src = leaf.sources[usable[i][0]]
            return src.sample.file, src.occ.path

        fresh = [i for i in range(len(usable)) if cut(i) not in taken]
        if fresh and k not in fresh:
            k = next((i for i in fresh if i > k), fresh[0])
        if cut(k) in taken:
            copies.add(path)  # the only cut there is: bent when drawn
        pick = usable[k]
        chosen[path] = leaf.sources[pick[0]]
        taken.add(cut(k))
        ratio.append(_value(leaf, pick) / _value(leaf, usable[0])
                     * (_COPY if path in copies else 1.0))
    return chosen, copies, ratio


def _render(state: _State, char: str, viable: _Viable,
            choice: Dict[Tuple[int, ...], int], rng) -> Optional[SynthGlyph]:
    """Compose the glyph from the sources :func:`_choose` picks."""
    plan = viable.plan
    em = state.em
    off = em  # the canvas covers [-em, 2em) in both directions
    canvas = np.zeros((3 * em, 3 * em), dtype=np.uint8)
    sources = []
    leaves = _leaves(plan)
    chosen, copies, ratio = _choose(viable, choice)
    boxes = _layout(state, char, plan, chosen)
    # one pen for the whole glyph, as wide as the writer's in chars this
    # complex (some hands write complex chars with thinner strokes)
    pen = state.pen(_node_strokes(plan.node))
    for path, _ in leaves:
        src = chosen[path]
        part = state.extract(src)[0]
        ux0, uy0, ux1, uy1 = boxes[path]
        ucx, ucy = (ux0 + ux1) / 2.0, (uy0 + uy1) / 2.0
        ph, pw = part.alpha.shape
        sx, sy = (ux1 - ux0) / pw, (uy1 - uy0) / ph
        limit = _limit(src)
        sx, sy = min(sx, sy * limit), min(sy, sx * limit)
        if rng is not None:
            g = math.exp(rng.normal(0.0, 0.025))
            sx, sy = sx * g, sy * g
            ucx += rng.normal(0.0, 0.008 * em)
            ucy += rng.normal(0.0, 0.008 * em)
        own = state.width(src.sample)
        if own > 0 and abs(math.log(sx / sy)) > math.log(1.12):
            # stretched: keep vertical and horizontal strokes alike
            scaled = _stretch(part.alpha, sx, sy, own, pen)
        else:
            nw = max(1, int(round(pw * sx)))
            nh = max(1, int(round(ph * sy)))
            width = own * math.sqrt(sx * sy)
            delta = (pen - width) / 2.0 if width > 0 else 0.0
            delta = min(max(delta, -0.35 * width), 3.0)
            scaled = _weight(_resize(part.alpha, nw, nh), delta)[0]
        if path in copies:  # bent, so the copies differ
            bend = np.random.default_rng(
                [ord(char)] + list(path)
                + ([int(rng.integers(1 << 30))] if rng is not None else []))
            scaled = _vary(scaled, bend)
        h, w = scaled.shape
        x = int(round(ucx - w / 2.0)) + off
        y = int(round(ucy - h / 2.0)) + off
        x = min(max(x, 0), canvas.shape[1] - w)
        y = min(max(y, 0), canvas.shape[0] - h)
        np.maximum(canvas[y:y + h, x:x + w], scaled,
                   out=canvas[y:y + h, x:x + w])
        sources.append(src.describe())
    region = _tight(canvas, -off, -off)
    if region is None:
        return None
    alpha, (x0, y0, x1, y1) = region.alpha, region.box
    if x1 - x0 > em or y1 - y0 > em:
        f = min(em / (x1 - x0), em / (y1 - y0))
        nw = max(1, int((x1 - x0) * f))
        nh = max(1, int((y1 - y0) * f))
        alpha = _resize(alpha, nw, nh)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        x0, y0 = cx - nw / 2.0, cy - nh / 2.0
    h, w = alpha.shape
    x0 = min(max(int(round(x0)), 0), em - w)
    y0 = min(max(int(round(y0)), 0), em - h)
    score = viable.score * min(ratio)
    return SynthGlyph(alpha, (x0, y0, x0 + w, y0 + h), tuple(sources),
                      round(float(min(max(score, 0.0), 1.0)), 4))


# -- public API ---------------------------------------------------------------
def synthesize(profile, char: str, *, reference=None, variants: int = 3,
               seed: int = 0) -> List[SynthGlyph]:
    """Write ``char`` in the profile's hand from components it contains.

    ``reference`` is a font file (``"path.ttc#index"`` picks a face of a
    collection) whose layout the parts follow; None picks the system's
    default non-handwriting CJK font, and without one nothing is built.
    Returns up to ``variants`` glyphs (other source samples, slight
    placement jitter), deterministic for ``seed``; empty when the char
    cannot be built well enough (score below :data:`MIN_SCORE`). A char the
    writer did write is rebuilt without its own samples, which makes this
    usable for leave-one-out checks. Results are cached on disk in the
    profile directory (``.synth-cache/``, dropped when the profile
    changes).
    """
    if not is_ideograph(char) or variants <= 0:
        return []
    ref = _reference(reference, profile.em, profile.baseline)
    if ref is None:
        return []
    cache = _cache_file(profile, ref, char, variants, seed)
    cached = _load(cache)
    if cached is not None:
        return cached
    out = _synthesize(_state(profile, reference), char, variants, seed)
    _store(cache, out)
    return out


def _synthesize(state: _State, char: str, variants: int, seed: int
                ) -> List[SynthGlyph]:
    viable = state.viable(char)
    if viable.targets is None or viable.score < MIN_SCORE:
        return []
    alternatives = []
    for path, usable in viable.usable.items():
        leaf = _leaf_at(viable.plan, path)
        top = _value(leaf, usable[0])
        for k, pick in enumerate(usable[1:], 1):
            r = _value(leaf, pick) / top
            if r >= 0.8:
                alternatives.append((-r, k, path))
    alternatives.sort()
    out: List[SynthGlyph] = []
    seen = set()
    for v in range(variants + 4):
        choice: Dict[Tuple[int, ...], int] = {}
        rng = None
        if v:
            if v - 1 < len(alternatives):
                _, k, path = alternatives[v - 1]
                choice[path] = k
            rng = np.random.default_rng([int(seed) & 0xFFFFFFFF,
                                         ord(char), v])
        glyph = _render(state, char, viable, choice, rng)
        if glyph is None or glyph.score < MIN_SCORE or (
                out and glyph.score < 0.75 * out[0].score):
            continue
        sig = (glyph.box, glyph.alpha.tobytes())
        if sig in seen:
            continue
        seen.add(sig)
        out.append(glyph)
        if len(out) >= variants:
            break
    return out


# -- disk cache ---------------------------------------------------------------
# Rendering workers and repeated runs reuse what was built: glyphs are kept
# in the profile directory, keyed by everything they depend on.
_CACHE_DIR = ".synth-cache"
_CACHE_VERSION = 3  # bump when the algorithm changes its output


def _cache_file(profile, ref: _Reference, char: str, variants: int,
                seed: int) -> Optional[str]:
    path = getattr(profile, "path", None)
    stamp = getattr(profile, "stamp", None)
    if not isinstance(path, str) or not stamp:
        return None
    try:
        info = os.stat(ref.path)
    except OSError:
        return None
    ident = repr((_CACHE_VERSION, stamp, os.path.abspath(ref.path),
                  ref.index, ref.em, ref.baseline, info.st_size,
                  info.st_mtime_ns))
    key = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:16]
    return os.path.join(path, _CACHE_DIR, "{}-{}".format(stamp, key),
                        "{:x}-{}-{}.npz".format(ord(char), variants,
                                                int(seed)))


def _load(file: Optional[str]) -> Optional[List[SynthGlyph]]:
    if file is None or not os.path.exists(file):
        return None
    try:
        with np.load(file, allow_pickle=False) as data:
            boxes = data["boxes"]
            scores = data["scores"]
            sources = json.loads(str(data["sources"]))
            return [SynthGlyph(np.ascontiguousarray(data["alpha%d" % i],
                                                    dtype=np.uint8),
                               tuple(int(v) for v in boxes[i]),
                               tuple(sources[i]), float(scores[i]))
                    for i in range(len(scores))]
    except Exception:  # unreadable or from an older layout: rebuild
        return None


def _store(file: Optional[str], glyphs: Sequence[SynthGlyph]) -> None:
    """Write atomically (workers may race); a profile edit changes the
    stamp, so other stamps' folders are dropped. Failures are ignored."""
    if file is None:
        return
    folder = os.path.dirname(file)
    try:
        if not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)
            stamp = os.path.basename(folder).split("-")[0]
            root = os.path.dirname(folder)
            for name in os.listdir(root):
                if name.split("-")[0] != stamp:
                    shutil.rmtree(os.path.join(root, name),
                                  ignore_errors=True)
        arrays = {"alpha%d" % i: g.alpha for i, g in enumerate(glyphs)}
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".npz")
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(
                f, boxes=np.array([g.box for g in glyphs],
                                  dtype=np.int64).reshape(-1, 4),
                scores=np.array([g.score for g in glyphs],
                                dtype=np.float64),
                sources=np.array(json.dumps([list(g.sources)
                                             for g in glyphs],
                                            ensure_ascii=False)),
                **arrays)
        os.replace(tmp, file)
    except Exception:  # read-only profile, full disk ...: no cache
        pass


def _leaf_at(plan: _Plan, path: Tuple[int, ...]) -> _Plan:
    for i in path:
        plan = plan.parts[i]
    return plan


def can_synthesize(profile, char: str, reference=None) -> bool:
    """Whether :func:`synthesize` can build ``char``: plans the assembly
    and checks every part cuts out cleanly, without composing pixels."""
    if not is_ideograph(char):
        return False
    state = _state(profile, reference)
    if state is None:
        return False
    if state.plan_char(char).score < MIN_SCORE:
        return False
    viable = state.viable(char)
    return viable.targets is not None and viable.score >= MIN_SCORE


# -- coverage review and planning ---------------------------------------------
_freq: Optional[List[str]] = None


def _frequency() -> List[str]:
    """Common chars, most frequent first (the vendored frequency list)."""
    global _freq
    if _freq is None:
        chars = []
        try:
            with open(_FREQ_FILE, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    ch = line.split("\t", 1)[0].strip()
                    if len(ch) == 1:
                        chars.append(ch)
        except OSError:  # pragma: no cover - data file missing
            pass
        _freq = chars
    return _freq


def _provides(char: str) -> List[Tuple[str, str]]:
    """(component, role) pairs a written ``char`` would supply."""
    out = [(char, "whole")]
    root = _tree(char)
    stack = [root] if root.op is not None else []
    while stack:
        node = stack.pop()
        n = len(node.children)
        for i, child in enumerate(node.children):
            if child.label is not None:
                out.append((child.label, _role(node.op, i, n)))
            if child.op is not None:
                stack.append(child)
    return out


_examples: Optional[Dict[Tuple[str, str], List[str]]] = None


def _example_index() -> Dict[Tuple[str, str], List[str]]:
    """(component, role) -> common chars containing it that way."""
    global _examples
    if _examples is None:
        index: Dict[Tuple[str, str], List[str]] = collections.defaultdict(
            list)
        for ch in _frequency()[:3500]:
            for need in set(_provides(ch)):
                if need[1] != "whole" and len(index[need]) < 8:
                    index[need].append(ch)
        _examples = index
    return _examples


def _satisfies(need: Tuple[str, str], have: Tuple[str, str]) -> bool:
    return need[0] == have[0] and _compat(need[1], have[1]) >= 0.7


def _describe_missing(missing, written=frozenset(),
                      char: Optional[str] = None) -> List[dict]:
    """What to write for each missing (component, role): chars that have
    it that way, and the component written alone where that stands in
    (first for the parts never cut apart: 田 serves 思 男 胃 苗 alike).
    A part of ``char`` without a name of its own (a 5-digit id) is named
    as ``char`` itself, with the chars that have the part after it; so
    is a part no common char has that way (旗's 𠂉)."""
    merged: Dict[Tuple[str, str], List[str]] = {}
    for label, role in missing:
        examples = [c for c in _example_index().get((label, role), ())
                    if c not in written]
        if char is not None and not (_writable(label) and label != "?"):
            label, role = char, "whole"
            examples = [char] + [c for c in examples if c != char]
        elif (_writable(label) and 0x4E00 <= ord(label) <= 0x9FFF
              and label not in written and _compat(role, "whole") >= 0.7):
            # written alone (a char every font has, not 𠂉)
            others = [c for c in examples if c != label]
            examples = [label] + others if _OVERRIDES.get(label) == _LEAF \
                else others[:3] + [label]
        if not examples and char is not None and char not in written:
            examples = [char]
        known = merged.setdefault((label, role), [])
        known.extend(c for c in examples if c not in known)
    return [{"component": label if _writable(label) else "#" + label,
             "role": role, "write": write[:4]}
            for (label, role), write in merged.items()]


def report(profile, chars, reference=None) -> dict:
    """Coverage of ``chars`` (a text or iterable) for agents to review.

    Returns ``{"chars": {char: {"status", "score", "sources",
    "missing_components"}}, "totals": {...}}`` where status is
    ``"written"`` (the writer's own samples), ``"synthesized"`` (assembled
    by :func:`synthesize`) or ``"fallback"`` (a font will draw it).
    ``missing_components`` lists what to write to unlock a fallback char:
    ``{"component", "role", "write": [chars containing it that way]}``.
    """
    state = _state(profile, reference)
    written = profile.chars()
    per: Dict[str, dict] = {}
    totals = collections.Counter()
    for ch in chars:
        if ch in per or ch.isspace():
            continue
        if ch in written:
            entry = {"status": "written", "score": 1.0, "sources": [ch],
                     "missing_components": []}
        else:
            glyphs = ()
            plan = None
            if state is not None and is_ideograph(ch):
                viable = state.viable(ch)
                plan = viable.plan
                if viable.score >= MIN_SCORE:
                    glyphs = profile.synthesized(ch, reference) \
                        if hasattr(profile, "synthesized") else \
                        tuple(synthesize(profile, ch, reference=reference))
            if glyphs:
                entry = {"status": "synthesized",
                         "score": round(float(glyphs[0].score), 3),
                         "sources": list(glyphs[0].sources),
                         "missing_components": []}
            else:
                missing = plan.missing if plan is not None else ()
                if not missing:
                    missing = ((ch, "whole"),)
                entry = {"status": "fallback",
                         "score": round(float(plan.score), 3) if plan
                         else 0.0, "sources": [],
                         "missing_components": _describe_missing(
                             missing, written, ch)}
        per[ch] = entry
        totals[entry["status"]] += 1
    n = len(per)
    return {"chars": per, "totals": {
        "chars": n, "written": totals["written"],
        "synthesized": totals["synthesized"],
        "fallback": totals["fallback"],
        "coverage": round((totals["written"] + totals["synthesized"])
                          / n, 4) if n else 1.0}}


def plan_components(profile, target_chars, batch: int = 40,
                    reference=None) -> List[str]:
    """Chars the writer should write next to unlock the most targets.

    Greedy weighted set cover over the components missing from
    ``target_chars`` (weight: occurrences in the targets, credited to a
    target's components in proportion so that finishing a target counts
    most); among equal gains common chars that supply several needed
    components in the right structural role win.
    """
    counts = collections.Counter(c for c in target_chars if is_ideograph(c))
    state = _state(profile, reference)
    written = profile.chars()
    needs: Dict[str, set] = {}
    for ch, _ in counts.most_common():
        if ch in written:
            continue
        if state is not None:
            viable = state.viable(ch)
            if viable.score >= MIN_SCORE:
                continue
            missing = set(viable.plan.missing) or {(ch, "whole")}
        else:
            missing = {(ch, "whole")}
        needs[ch] = missing
    if not needs:
        return []
    freq = _frequency()
    rank = {c: i for i, c in enumerate(freq)}
    pool = [c for c in freq[:4000] if c not in written]
    pool += [c for c in needs if c not in rank]
    provides = {c: _provides(c) for c in pool}
    by_label: Dict[str, List[str]] = collections.defaultdict(list)
    for t, ms in needs.items():
        for label, _ in ms:
            by_label[label].append(t)
    chosen: List[str] = []
    taken = set()
    while len(chosen) < batch and needs:
        best, best_gain = None, 0.0
        for w in pool:
            if w in taken:
                continue
            gain = 0.0
            if w in needs:
                gain += counts[w]
            hit_targets = set()
            for have in provides[w]:
                for t in by_label.get(have[0], ()):
                    if t == w or t not in needs:
                        continue
                    for need in needs[t]:
                        if _satisfies(need, have):
                            gain += counts[t] / len(needs[t])
                            hit_targets.add(t)
            if gain <= 0:
                continue
            # writers know common chars by heart: rare donors (磐 for 般)
            # only win by a wide margin
            r = rank.get(w, len(freq))
            gain *= 1.0 if r < 2000 else max(0.3, 1.0 - 0.7 * (r - 2000)
                                             / 4500.0)
            gain *= 1.0 + 0.05 * len(hit_targets)
            if gain > best_gain:
                best, best_gain = w, gain
        if best is None:
            break
        chosen.append(best)
        taken.add(best)
        needs.pop(best, None)
        for have in provides[best]:
            for t in by_label.get(have[0], ()):
                if t in needs:
                    needs[t] = {n for n in needs[t]
                                if not _satisfies(n, have)}
                    if not needs[t]:
                        del needs[t]
    return chosen


def review_sheet(profile, chars, reference=None, cell: int = 96
                 ) -> PIL.Image.Image:
    """Each synthesized char next to the written samples it was cut from
    (the used part in red) and the reference glyph, for visual QA."""
    state = _state(profile, reference)
    rows = []
    for ch in chars:
        if ch.isspace():
            continue
        glyphs = synthesize(profile, ch, reference=reference, variants=1) \
            if state is not None else []
        rows.append((ch, glyphs[0] if glyphs else None))
    max_src = max([len(g.sources) for _, g in rows if g] + [1])
    cols = max_src + 2
    label_h = max(cell // 5, 12)
    sheet = PIL.Image.new("RGB", (cols * cell, max(len(rows), 1)
                                  * (cell + label_h)), "white")
    draw = PIL.ImageDraw.Draw(sheet)
    fonts: Dict[int, object] = {}

    def label_font(size: int):
        if size not in fonts:
            try:
                fonts[size] = PIL.ImageFont.truetype(
                    state.ref.path, size, index=state.ref.index)
            except (AttributeError, OSError):
                fonts[size] = PIL.ImageFont.load_default()
        return fonts[size]

    def write(x: int, y: int, text: str) -> None:
        """A label shrunk (then cut) to fit under its cell."""
        size = label_h - 2
        font = label_font(size)
        dots = "\u2026"
        try:
            draw.textlength(text + dots, font=font)
        except (UnicodeError, ValueError):  # Pillow < 10 bitmap font
            text = "".join(c if ord(c) < 128 else "U+{:04X}".format(ord(c))
                           for c in text)
            dots = "..."
        while size > 8 and draw.textlength(text, font=font) > cell - 4:
            size -= 1
            font = label_font(size)
        while len(text) > len(dots) and \
                draw.textlength(text, font=font) > cell - 4:
            text = text[:-len(dots) - 1] + dots
        draw.text((x + 2, y), text, fill=(80, 80, 80), font=font)

    em = profile.em
    for r, (ch, glyph) in enumerate(rows):
        y = r * (cell + label_h)
        cells = []
        if glyph is not None:
            cells.append((_em_image(em, [(glyph.alpha, glyph.box[:2],
                                          (20, 30, 80))], cell),
                          "{} {:.2f}".format(ch, glyph.score)))
            plan = state.viable(ch).plan
            used = {s: None for s in glyph.sources}
            for _, leaf in _leaves(plan):
                for src in leaf.sources:
                    if src.describe() in used and used[src.describe()] \
                            is None:
                        used[src.describe()] = src
            for desc, src in used.items():
                if src is None:
                    continue
                layers = [(state.profile.alpha(src.sample),
                           src.sample.box[:2], (190, 190, 190))]
                got = state.extract(src)
                if got is not None:  # the part used, or the whole sample
                    part = got[0]
                    layers.append((part.alpha, (int(part.x0), int(part.y0)),
                                   (200, 30, 30)))
                cells.append((_em_image(em, layers, cell), desc))
        else:
            cells.append((PIL.Image.new("RGB", (cell, cell), "white"),
                          "{} -".format(ch)))
        g = state.ref.glyph(ch) if state is not None else None
        ref_img = _em_image(em, [(g.alpha, (int(g.x0), int(g.y0)),
                                  (150, 150, 150))], cell) if g is not None \
            else PIL.Image.new("RGB", (cell, cell), "white")
        cells = cells[:cols - 1] + [(ref_img, "ref")]
        for c, (img, label) in enumerate(cells):
            x = (c if c < len(cells) - 1 else cols - 1) * cell
            sheet.paste(img, (x, y))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1],
                           outline=(220, 220, 220))
            write(x, y + cell, label)
    return sheet


def _em_image(em: int, layers, cell: int) -> PIL.Image.Image:
    image = PIL.Image.new("RGB", (em, em), "white")
    for alpha, (x, y), color in layers:
        mask = PIL.Image.fromarray(np.asarray(alpha, dtype=np.uint8))
        image.paste(PIL.Image.new("RGB", mask.size, color),
                    (int(round(x)), int(round(y))), mask)
    return image.resize((cell, cell), PIL.Image.LANCZOS)

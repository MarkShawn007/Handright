# coding: utf-8
"""Text normalisation, character classes and tokenisation."""
import re
import unicodedata
from typing import Iterator, List, NamedTuple

LF = "\n"
FF = "\f"  # form feed: explicit page break
TAB = "\t"
IDEOGRAPHIC_SPACE = "　"

# Token kinds
CHAR = 0  # a single visible character that may stand alone on a line edge
WORD = 1  # an unbreakable run of Latin letters / digits
SPACE = 2  # a breakable blank
NEWLINE = 3
PAGEBREAK = 4
BOUNDARY = 5  # a word boundary (U+200B in the text, or found by segmenting)

WORD_MARK = "\u200b"


class Token(NamedTuple):
    kind: int
    text: str


_CJK_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x2E80, 0x2FDF),  # CJK radicals
    (0x2FF0, 0x303F),  # ideographic description, CJK symbols & punctuation
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3100, 0x312F),  # Bopomofo
    (0x3130, 0x318F),  # Hangul compatibility Jamo
    (0x3190, 0x31FF),
    (0x3200, 0x33FF),  # enclosed CJK, compatibility
    (0x3400, 0x4DBF),  # Ext A
    (0x4E00, 0x9FFF),  # Unified ideographs
    (0xA960, 0xA97F),
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # compatibility ideographs
    (0xFE10, 0xFE1F),  # vertical forms
    (0xFE30, 0xFE4F),  # CJK compatibility forms
    (0xFF00, 0xFFEF),  # half/full width forms
    (0x20000, 0x3FFFF),  # Ext B and beyond
)


def is_cjk(char: str) -> bool:
    cp = ord(char)
    for lo, hi in _CJK_RANGES:
        if lo <= cp <= hi:
            return True
    return False


# Full-width punctuation that sits in a corner of its em box and should keep
# its typographic position (e.g. inside a grid cell).
CJK_PUNCTUATION = frozenset(
    "，。、；：？！…—～·‥〜「」『』（）《》〈〉【】〔〕〖〗［］｛｝“”‘’"
    "﹁﹂﹃﹄︵︶︽︾︿﹀︻︼︷︸︹︺︐︑︒︓︔︕︖︙︱"
)

# Punctuation that is written small and low (period-like); handwriters often
# squeeze these.
SMALL_PUNCTUATION = frozenset("，。、．,.")

_WORD_CHAR_CATEGORIES = ("Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Mn", "Mc")
_WORD_JOINERS = frozenset("'’-‐.")
# no-break spaces stay inside the word (and show as a space); zero-width
# joiners glue the word and vanish
_GLUE_SPACES = frozenset("\u00a0\u2007\u202f")
_GLUE_INVISIBLE = frozenset("\u2060\ufeff")


def is_word_char(char: str) -> bool:
    """Characters that glue together into an unbreakable Latin-like word."""
    if is_cjk(char) or char.isspace():
        return False
    return unicodedata.category(char) in _WORD_CHAR_CATEGORIES


def is_invisible(char: str) -> bool:
    """Zero-width and control characters that should not be drawn."""
    if char in (LF, FF, TAB):
        return False
    category = unicodedata.category(char)
    return category in ("Cc", "Cf", "Zl", "Zp")


def normalize(text: str) -> str:
    """Unify line separators."""
    return (text.replace("\r\n", LF)
            .replace("\r", LF)
            .replace(" ", LF)
            .replace(" ", LF))


_SPACE_RE = re.compile(r"[   -   ]")


def tokenize(text: str) -> List[Token]:
    """Split normalised text into layout tokens.

    Latin words (letters/digits, joined by apostrophes, hyphens or dots between
    letters) become single WORD tokens so the layout never breaks inside them
    unless a word is longer than a whole line.
    """
    tokens: List[Token] = []
    text = normalize(text)
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == LF:
            tokens.append(Token(NEWLINE, ch))
            i += 1
        elif ch == FF:
            tokens.append(Token(PAGEBREAK, ch))
            i += 1
        elif ch == TAB or ch == IDEOGRAPHIC_SPACE or _SPACE_RE.match(ch):
            tokens.append(Token(SPACE, ch))
            i += 1
        elif ch == WORD_MARK:
            tokens.append(Token(BOUNDARY, ch))
            i += 1
        elif is_invisible(ch):
            i += 1
        elif is_word_char(ch):
            j = i + 1
            parts = [ch]
            while j < n:
                c = text[j]
                follows = j + 1 < n and is_word_char(text[j + 1])
                if is_word_char(c):
                    parts.append(c)
                    j += 1
                elif c in _WORD_JOINERS and follows:
                    parts.append(c + text[j + 1])
                    j += 2
                elif c in _GLUE_SPACES and follows:
                    parts.append(c)
                    j += 1
                elif c in _GLUE_INVISIBLE and follows:
                    j += 1
                else:
                    break
            tokens.append(Token(WORD, "".join(parts)))
            i = j
        else:
            tokens.append(Token(CHAR, ch))
            i += 1
    return tokens


_FULLWIDTH = {",": "，", ".": "。", ";": "；", ":": "：", "?": "？",
              "!": "！", "(": "（", ")": "）"}


def normalize_punctuation(tokens: List[Token]) -> List[Token]:
    """Half-width punctuation between CJK characters becomes full-width,
    as a Chinese writer would write it; inside Latin text it stays."""
    out = list(tokens)

    def cjk_at(i: int, step: int) -> bool:
        while 0 <= i < len(out):
            t = out[i]
            if t.kind == SPACE:
                i += step
                continue
            return (t.kind == CHAR and is_cjk(t.text)
                    and t.text not in _FULLWIDTH.values())
        return False

    for i, t in enumerate(out):
        if t.kind == CHAR and t.text in _FULLWIDTH:
            if cjk_at(i - 1, -1) or (cjk_at(i + 1, 1) and t.text in "("):
                out[i] = Token(CHAR, _FULLWIDTH[t.text])
    return out


# Single-character function words: a writer's word groups usually break
# around them (heuristic when no segmenter is available).
_FUNCTION_WORDS = frozenset("的了着过从在和与及是把被给对向往到也都就还又很不没"
                            "吗呢吧啊呀而且但或")


def _jieba():
    try:
        import jieba  # optional
    except ImportError:
        return None
    try:
        jieba.setLogLevel(60)
    except Exception:  # pragma: no cover
        pass
    return jieba


def _words(run: str) -> List[str]:
    """Split a run of CJK characters into words."""
    jieba = _jieba()
    if jieba is not None:
        return [w for w in jieba.lcut(run) if w]
    words: List[str] = []
    chunk = ""
    for ch in run:
        if ch in _FUNCTION_WORDS:
            if chunk:
                words.extend(_pairs(chunk))
                chunk = ""
            words.append(ch)
        else:
            chunk += ch
    if chunk:
        words.extend(_pairs(chunk))
    return words


def _pairs(chunk: str) -> List[str]:
    """Most Chinese words have two characters."""
    out = [chunk[i:i + 2] for i in range(0, len(chunk), 2)]
    if len(out) > 1 and len(out[-1]) == 1:
        last = out.pop()  # (out[-2] += out.pop() indexes before popping)
        out[-1] += last
    return out


def mark_words(tokens: List[Token]) -> List[Token]:
    """Insert BOUNDARY tokens between the words of CJK runs, unless the
    text already marks its words."""
    if any(t.kind == BOUNDARY for t in tokens):
        return tokens
    out: List[Token] = []
    run: List[Token] = []

    def flush():
        if not run:
            return
        text = "".join(t.text for t in run)
        first = True
        for word in _words(text):
            if not first:
                out.append(Token(BOUNDARY, WORD_MARK))
            first = False
            out.extend(Token(CHAR, c) for c in word)
        run.clear()

    for t in tokens:
        if t.kind == CHAR and is_cjk(t.text) and t.text not in CJK_PUNCTUATION:
            run.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return out


def iter_visible_chars(text: str) -> Iterator[str]:
    for ch in normalize(text):
        if not ch.isspace() and not is_invisible(ch):
            yield ch


# Vertical presentation forms used in 竖排 layout.
VERTICAL_FORMS = {
    "，": "︐", "、": "︑", "。": "︒", "：": "︓", "；": "︔", "！": "︕",
    "？": "︖", "…": "︙", "‥": "︰", "—": "︱", "–": "︲", "（": "︵",
    "）": "︶", "｛": "︷", "｝": "︸", "〔": "︹", "〕": "︺", "【": "︻",
    "】": "︼", "《": "︽", "》": "︾", "〈": "︿", "〉": "﹀", "「": "﹁",
    "」": "﹂", "『": "﹃", "』": "﹄", "“": "﹁", "”": "﹂", "‘": "﹃",
    "’": "﹄", "［": "﹇", "］": "﹈", "(": "︵", ")": "︶",
}

# Characters that are rotated 90° in vertical layout when the font has no
# vertical presentation form for them.
VERTICAL_ROTATE = frozenset("（）《》〈〉【】〔〕「」『』“”‘’［］｛｝—–…‥~～()[]{}<>-")

# Characters that move to the upper-right quadrant in vertical layout when no
# vertical form is available.
VERTICAL_SHIFT = frozenset("，、。．：；！？")


# Plausible slips of a native writer: homophones and look-alikes that are
# commonly confused (spec FX5). Used for crossed-out substitutions.
_CONFUSABLE_GROUPS = (
    "的地得", "在再", "做作坐", "已以己", "象像相", "那哪", "他她它",
    "及即既", "份分", "座坐", "带戴", "必毕", "历厉", "辨辩辫", "竟境竞",
    "帐账", "侯候", "未末", "买卖", "拔拨", "栽裁载", "须需", "练炼",
    "副付", "型形刑", "圆园元", "迹记", "渡度", "截劫", "即急", "常长",
    "和合", "向象", "到道", "进近", "做座", "期其", "意义", "情清请",
    "晴睛", "待侍", "第弟", "辆量", "惊京", "精睛", "经径", "现显",
    "暴爆", "般班", "辛幸", "幻幼", "密蜜", "既即", "峰锋蜂", "历力",
    "作做", "反返", "直值植", "构购", "证正", "治制", "致至", "适式",
    "严言", "优忧", "仿访", "况光", "热然", "满慢", "眼跟", "折拆",
    "持特", "末未", "治冶", "场厂", "很狠", "根跟", "体休", "会回",
    "地他", "这还", "们门", "想相", "看着", "里理", "后候", "觉觅",
)
CONFUSABLES = {}
for _group in _CONFUSABLE_GROUPS:
    for _c in _group:
        CONFUSABLES.setdefault(_c, [])
        CONFUSABLES[_c].extend(o for o in _group if o != _c
                               and o not in CONFUSABLES[_c])

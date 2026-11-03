# coding: utf-8
"""Find installed fonts and fetch free Chinese handwriting fonts.

:func:`default_font` picks the most handwriting-like Chinese font on the
machine so Handright works with zero setup; :func:`fetch_font` downloads a
free (SIL OFL 1.1) handwriting font into :func:`fonts_dir` when nothing
suitable is installed. Nothing is ever downloaded implicitly.

Environment variables:

``HANDRIGHT_FONT``
    a font file (or an installed family name) that :func:`default_font`
    always returns
``HANDRIGHT_FONT_DIRS``
    extra font directories, separated by ``os.pathsep``
``HANDRIGHT_DATA_DIR``, ``HANDRIGHT_CACHE_DIR``
    override the base of :func:`fonts_dir` and :func:`cache_dir`
"""
import http.client
import io
import json
import os
import re
import sys
import threading
import urllib.request
from typing import (Callable, Dict, Iterable, Iterator, List, NamedTuple,
                    Optional, Tuple)

import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

from handright._exceptions import Error
from handright.io import _mkstemp

__all__ = (
    "FontInfo",
    "FETCHABLE",
    "find_fonts",
    "find_font",
    "rank_fonts",
    "default_font",
    "default_font_info",
    "handwriting_score",
    "fetch_font",
    "fonts_dir",
    "cache_dir",
)

FONT_EXTENSIONS = (".ttf", ".otf", ".ttc", ".otc")
SOURCES = ("env", "fetched", "user", "system")

_MAX_FACES = 32
_CJK_PROBE = "永的国我"
_HANS_PROBE = "们这说"  # simplified-only forms (們這說)
_NOTDEF_PROBE = "\U0010FFFD"
_CACHE_VERSION = 1
_CACHE_NAME = "fonts.json"
_HIDDEN_FAMILIES = frozenset(("lastresort",))
_TIMEOUT = 60
_MAX_DOWNLOAD = 200 * 1024 * 1024
_USER_AGENT = "handright-fontfinder (+https://github.com/shoal-rat/Handright)"

_GOOGLE_RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
_GOOGLE_CDN = "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/"
_OFL = "SIL Open Font License 1.1"


def _google(key: str, folder: str, filename: str, family: str, zh: str,
            en: str, size_mb: int) -> Tuple[str, dict]:
    return key, {
        "name": family,
        "description": {"zh": zh, "en": en},
        "license": _OFL,
        "homepage": "https://fonts.google.com/specimen/"
                    + family.replace(" ", "+"),
        "filename": filename,
        "size_mb": size_mb,
        "urls": (_GOOGLE_RAW + folder + "/" + filename,
                 _GOOGLE_CDN + folder + "/" + filename),
        "license_urls": (_GOOGLE_RAW + folder + "/OFL.txt",
                         _GOOGLE_CDN + folder + "/OFL.txt"),
    }


#: Free handwriting fonts :func:`fetch_font` can download, by key.
FETCHABLE: Dict[str, dict] = dict((
    ("lxgw-wenkai", {
        "name": "LXGW WenKai",
        "description": {
            "zh": "霞鹜文楷：带手写感的开源楷体，清秀易读，适合整页正文。",
            "en": "LXGW WenKai: an open-source Kai typeface with a "
                  "handwritten feel; clean and easy to read on full pages.",
        },
        "license": _OFL,
        "homepage": "https://github.com/lxgw/LxgwWenKai",
        "filename": "LXGWWenKai-Regular.ttf",
        "size_mb": 26,
        "urls": (
            "https://github.com/lxgw/LxgwWenKai/releases/latest/download/"
            "LXGWWenKai-Regular.ttf",
            "https://github.com/lxgw/LxgwWenKai/releases/download/v1.530/"
            "LXGWWenKai-Regular.ttf",
        ),
        "github_asset": ("lxgw/LxgwWenKai", r"^LXGWWenKai-Regular.*\.ttf$"),
        "license_urls": (
            "https://raw.githubusercontent.com/lxgw/LxgwWenKai/main/OFL.txt",
        ),
    }),
    _google("ma-shan-zheng", "mashanzheng", "MaShanZheng-Regular.ttf",
            "Ma Shan Zheng", "马善政毛笔楷书：毛笔写的楷书，端正有力。",
            "Ma Shan Zheng: brush-written regular script, upright and "
            "strong.", 6),
    _google("zhi-mang-xing", "zhimangxing", "ZhiMangXing-Regular.ttf",
            "Zhi Mang Xing", "智莽行：毛笔行书，流畅随性。",
            "Zhi Mang Xing: brush running script, fluid and casual.", 4),
    _google("long-cang", "longcang", "LongCang-Regular.ttf", "Long Cang",
            "龙藏体：自然随意的手写行书。",
            "Long Cang: natural, casual handwritten running script.", 5),
    _google("liu-jian-mao-cao", "liujianmaocao", "LiuJianMaoCao-Regular.ttf",
            "Liu Jian Mao Cao", "刘建毛草：狂放的毛笔草书，适合标题和艺术效果。",
            "Liu Jian Mao Cao: wild brush cursive; best for titles and "
            "artistic pages.", 5),
))


class FontInfo(NamedTuple):
    """One installed font face."""
    name: str  # family name
    style: str
    path: str
    index: int  # face index inside a .ttc/.otc collection
    cjk: bool  # has common CJK ideographs
    handwriting: bool  # family or file name looks like handwriting
    source: str  # "env", "fetched", "user" or "system"
    simplified: bool = False  # also has simplified-only forms (们这说)

    @property
    def score(self) -> int:
        """:func:`handwriting_score` of this face."""
        return handwriting_score(self.name, self.path)

    def load(self, size: int = 96) -> PIL.ImageFont.FreeTypeFont:
        """Open this face with Pillow."""
        return PIL.ImageFont.truetype(self.path, size, index=self.index)


# -- handwriting heuristic ----------------------------------------------------
# (score, whole ASCII words, substrings of the squashed lower-case name)
_KEYWORDS = (
    (3, frozenset(("hand", "handwriting", "handwritten", "handwrite",
                   "roundhand", "write", "writing", "pen", "script")),
     ("hanzipen", "hannotate", "shouxie", "wawa", "yuppy", "longcang",
      "yozai", "bolehuaishu", "手写", "手書", "钢笔", "硬笔", "娃娃", "槐树",
      "龙藏")),
    (2, frozenset(), ("wenkai", "文楷")),
    (1, frozenset(("kai", "kaiti", "kaishu", "xing", "xingshu", "cao",
                   "caoshu", "brush")),
     ("xingkai", "mashanzheng", "zhimangxing", "liujianmaocao", "libian",
      "weibei", "楷", "行", "草", "毛笔", "马善政", "隶变", "魏碑")),
)
# Realistic pen handwriting first; breaks ties between equal scores.
_FAVORITES = ("hanzipen", "hannotate", "lxgwwenkai", "bolehuaishu",
              "longcang")
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_SEP_RE = re.compile(r"[\W_]+")
_STYLE_RANK = {"regular": 3, "normal": 3, "book": 3, "roman": 3, "": 3,
               "medium": 2, "w3": 2, "w4": 2, "w5": 2, "light": 1,
               "demibold": 1, "semibold": 1, "w2": 1, "w6": 1}
_SOURCE_RANK = {"env": 3, "fetched": 2, "user": 1, "system": 0}
_HANS_WORDS = frozenset(("sc", "gb", "cn", "hans", "prc", "简"))
_HANT_WORDS = frozenset(("tc", "hk", "mo", "tw", "hant", "jp", "kr", "繁"))


def _squash(text: str) -> str:
    return _SEP_RE.sub("", text).casefold()


def handwriting_score(family: str, path: str = "") -> int:
    """How handwriting-like a font looks from its family and file name.

    3: handwriting (HanziPen, Hannotate, 手写, ...), 2: handwriting-like Kai
    (LXGW WenKai), 1: Kai, brush or calligraphy, 0: no hint.
    """
    stem = os.path.splitext(os.path.basename(path))[0] if path else ""
    text = "{} {}".format(family, stem)
    squashed = _squash(text)
    words = set()
    for part in _SEP_RE.split(text):
        words.update(w.lower() for w in _WORD_RE.findall(part))
    for score, whole, subs in _KEYWORDS:
        if words & whole or any(s in squashed for s in subs):
            return score
    return 0


def _favorite(info: FontInfo) -> int:
    name = _squash(info.name)
    for i, fav in enumerate(_FAVORITES):
        if fav in name:
            return len(_FAVORITES) - i
    return 0


def _region(info: FontInfo) -> int:
    words = {w.lower() for w in _SEP_RE.split(info.name)}
    if words & _HANS_WORDS:
        return 1
    if words & _HANT_WORDS:
        return -1
    return 0


def _rank_key(info: FontInfo, prefer_handwriting: bool) -> tuple:
    return (
        info.cjk,
        info.source == "env",
        info.simplified,
        info.source == "fetched",
        info.score if prefer_handwriting else 0,
        _favorite(info) if prefer_handwriting else 0,
        _region(info),
        _STYLE_RANK.get(info.style.casefold(), 0),
        _SOURCE_RANK.get(info.source, 0),
    )


def rank_fonts(fonts: Iterable[FontInfo], prefer_handwriting: bool = True
               ) -> List[FontInfo]:
    """Sort fonts best-first for writing Chinese.

    Order: CJK coverage, ``HANDRIGHT_FONT_DIRS`` fonts, simplified Chinese
    coverage, fetched fonts, handwriting score, SC over TC/JP names, regular
    style; ties keep their order.
    """
    return sorted(fonts, key=lambda f: _rank_key(f, prefer_handwriting),
                  reverse=True)


# -- directories --------------------------------------------------------------
def _home(*parts: str) -> str:
    return os.path.join(os.path.expanduser("~"), *parts)


def _env_dir(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return os.path.abspath(os.path.expanduser(value)) if value else None


def _data_home() -> str:
    env = _env_dir("HANDRIGHT_DATA_DIR")
    if env:
        return env
    if sys.platform == "darwin":
        return _home("Library", "Application Support", "handright")
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or _home("AppData", "Roaming")
        return os.path.join(base, "handright")
    base = os.environ.get("XDG_DATA_HOME") or _home(".local", "share")
    return os.path.join(base, "handright")


def fonts_dir() -> str:
    """Where :func:`fetch_font` stores fonts (not created by this call)."""
    return os.path.join(_data_home(), "fonts")


def cache_dir() -> str:
    """Handright's cache directory (not created by this call)."""
    env = _env_dir("HANDRIGHT_CACHE_DIR")
    if env:
        return env
    if sys.platform == "darwin":
        return _home("Library", "Caches", "handright")
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or _home("AppData", "Local")
        return os.path.join(base, "handright", "Cache")
    base = os.environ.get("XDG_CACHE_HOME") or _home(".cache")
    return os.path.join(base, "handright")


_MAC_ASSETS = "/System/Library/AssetsV2"


def _listdir(path: str) -> List[str]:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _mac_asset_dirs(root: str = _MAC_ASSETS) -> List[str]:
    """``AssetData`` folders of macOS downloadable fonts."""
    containers = []
    bases = [root]
    pre = os.path.join(root, "PreinstalledAssetsV2")
    bases.extend(os.path.join(pre, n) for n in _listdir(pre))
    for base in bases:
        for name in _listdir(base):
            if name.startswith("com_apple_MobileAsset_Font"):
                containers.append(os.path.join(base, name))
    dirs = []
    for container in containers:
        for asset in _listdir(container):
            data = os.path.join(container, asset, "AssetData")
            if os.path.isdir(data):
                dirs.append(data)
    return dirs


def _os_font_dirs() -> List[Tuple[str, str]]:
    """Per-user ("user") and machine-wide ("system") font directories."""
    if sys.platform == "darwin":
        return ([(_home("Library", "Fonts"), "user"),
                 ("/System/Library/Fonts", "system"),
                 ("/Library/Fonts", "system")]
                + [(d, "system") for d in _mac_asset_dirs()])
    if sys.platform == "win32":
        dirs = []
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append((os.path.join(local, "Microsoft", "Windows", "Fonts"),
                         "user"))
        windir = (os.environ.get("WINDIR") or os.environ.get("SystemRoot")
                  or r"C:\Windows")
        dirs.append((os.path.join(windir, "Fonts"), "system"))
        return dirs
    data_home = os.environ.get("XDG_DATA_HOME") or _home(".local", "share")
    dirs = [(os.path.join(data_home, "fonts"), "user"),
            (_home(".fonts"), "user")]
    data_dirs = (os.environ.get("XDG_DATA_DIRS")
                 or "/usr/local/share:/usr/share")
    for d in data_dirs.split(":"):
        if d:
            dirs.append((os.path.join(d, "fonts"), "system"))
    return dirs


def _font_dirs() -> List[Tuple[str, str]]:
    dirs = []
    env = os.environ.get("HANDRIGHT_FONT_DIRS", "")
    for d in env.split(os.pathsep):
        if d.strip():
            dirs.append((os.path.expanduser(d.strip()), "env"))
    dirs.append((fonts_dir(), "fetched"))
    dirs.extend(_os_font_dirs())
    return dirs


def _is_font_file(name: str) -> bool:
    return name.lower().endswith(FONT_EXTENSIONS) and not name.startswith(".")


def _walk(directory: str) -> Iterator[str]:
    seen = set()
    for root, dirs, files in os.walk(directory, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            dirs[:] = []
            continue
        seen.add(real)
        dirs.sort()
        for name in sorted(files):
            if _is_font_file(name):
                yield os.path.join(root, name)


def _candidates() -> Iterator[Tuple[str, str]]:
    env = os.environ.get("HANDRIGHT_FONT", "").strip()
    if env:
        path = os.path.abspath(os.path.expanduser(env))
        if os.path.isfile(path):
            yield path, "env"
        elif os.path.isdir(path):
            for p in _walk(path):
                yield p, "env"
    seen = set()
    for directory, source in _font_dirs():
        directory = os.path.abspath(directory)
        real = os.path.realpath(directory)
        if real in seen or not os.path.isdir(directory):
            continue
        seen.add(real)
        for p in _walk(directory):
            yield p, source


# -- reading fonts ------------------------------------------------------------
def _ink(font: PIL.ImageFont.FreeTypeFont, char: str) -> bytes:
    box = font.getbbox(char, anchor="ls")
    key = repr(box).encode()
    if box[2] <= box[0] or box[3] <= box[1]:
        return key
    image = PIL.Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
    PIL.ImageDraw.Draw(image).text((-box[0], -box[1]), char, font=font,
                                   fill=255, anchor="ls")
    return key + image.tobytes()


def _covers(font: PIL.ImageFont.FreeTypeFont, chars: str) -> bool:
    """Whether every char has a real glyph (not .notdef, not blank)."""
    notdef_box = font.getbbox(_NOTDEF_PROBE, anchor="ls")
    notdef = None
    for char in chars:
        box = font.getbbox(char, anchor="ls")
        if box[2] <= box[0] or box[3] <= box[1]:
            return False
        if box == notdef_box:
            if notdef is None:
                notdef = _ink(font, _NOTDEF_PROBE)
            if _ink(font, char) == notdef:
                return False
    return True


def _read_faces(path: str) -> List[list]:
    """``[family, style, index, cjk, simplified]`` for every face."""
    faces = []
    count = _MAX_FACES if path.lower().endswith((".ttc", ".otc")) else 1
    for index in range(count):
        try:
            font = PIL.ImageFont.truetype(
                path, 32, index=index,
                layout_engine=PIL.ImageFont.Layout.BASIC)
            family, style = font.getname()
        except Exception:  # end of a collection or a broken file
            break
        family = family or os.path.splitext(os.path.basename(path))[0]
        try:
            cjk = _covers(font, _CJK_PROBE)
            hans = cjk and _covers(font, _HANS_PROBE)
        except Exception:  # FreeType errors on odd glyph programs
            cjk = hans = False
        faces.append([family, style or "", index, cjk, hans])
    return faces


def _cache_path() -> str:
    return os.path.join(cache_dir(), _CACHE_NAME)


def _cache_signature() -> str:
    return "{}|{}|{}".format(_CACHE_VERSION, _CJK_PROBE, _HANS_PROBE)


def _load_cache() -> Dict[str, list]:
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        if data.get("signature") == _cache_signature():
            files = data.get("files")
            if isinstance(files, dict):
                return files
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def _save_cache(files: Dict[str, list]) -> None:
    path = _cache_path()
    tmp = None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = _mkstemp(os.path.dirname(path), ".fonts-", ".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"signature": _cache_signature(), "files": files}, f,
                      ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
    except OSError:  # read-only or full disk: the cache is optional
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass


def _valid_faces(entry, stamp: list) -> Optional[list]:
    if (isinstance(entry, list) and len(entry) == 3 and entry[:2] == stamp
            and isinstance(entry[2], list)):
        return entry[2]
    return None


def _scan(refresh: bool) -> List[FontInfo]:
    cache = {} if refresh else _load_cache()
    files = dict(cache)
    changed = refresh
    fonts = []
    seen_files = set()
    seen_faces = set()
    for path, source in _candidates():
        real = os.path.realpath(path)
        if real in seen_files:
            continue
        seen_files.add(real)
        try:
            st = os.stat(path)
        except OSError:
            continue
        stamp = [st.st_mtime_ns, st.st_size]
        faces = _valid_faces(cache.get(path), stamp)
        if faces is None:
            faces = _read_faces(path)
            files[path] = stamp + [faces]
            changed = True
        for face in faces:
            try:
                family, style, index, cjk, hans = face
            except (TypeError, ValueError):
                continue
            if (family.startswith(".")
                    or family.casefold() in _HIDDEN_FAMILIES):
                continue
            key = (family.casefold(), style.casefold())
            if key in seen_faces:
                continue
            seen_faces.add(key)
            fonts.append(FontInfo(
                family, style, path, int(index), bool(cjk),
                handwriting_score(family, path) > 0, source, bool(hans)))
    if changed:
        _save_cache(files)
    return fonts


_lock = threading.RLock()
_memo: Dict[tuple, List[FontInfo]] = {}


def _memo_key() -> tuple:
    return (os.environ.get("HANDRIGHT_FONT", ""),
            os.environ.get("HANDRIGHT_FONT_DIRS", ""), fonts_dir(),
            cache_dir(), sys.platform)


def _forget() -> None:
    with _lock:
        _memo.clear()


def find_fonts(cjk_only: bool = False, refresh: bool = False
               ) -> List[FontInfo]:
    """List the installed font faces.

    Scans ``$HANDRIGHT_FONT``, ``$HANDRIGHT_FONT_DIRS``, :func:`fonts_dir`
    and the platform's user and system font directories, in that order,
    keeping the first face of every (family, style). Results are cached on
    disk by file path, mtime and size and in memory for this process;
    ``refresh`` re-reads every font. Broken font files are skipped.
    """
    key = _memo_key()
    with _lock:
        fonts = None if refresh else _memo.get(key)
        if fonts is None:
            fonts = _scan(refresh)
            _memo.clear()
            _memo[key] = fonts
    if cjk_only:
        return [f for f in fonts if f.cjk]
    return list(fonts)


def _faces_of(path: str, source: str = "env") -> List[FontInfo]:
    path = os.path.abspath(path)
    real = os.path.realpath(path)
    found = [f for f in find_fonts() if os.path.realpath(f.path) == real]
    if found:
        return found
    return [FontInfo(family, style, path, index, cjk,
                     handwriting_score(family, path) > 0, source, hans)
            for family, style, index, cjk, hans in _read_faces(path)]


def find_font(query: str) -> FontInfo:
    """Look up a font by file path, family name or :data:`FETCHABLE` key.

    Family names match case-, space- and punctuation-insensitively, with or
    without the style ("HanziPen SC", "hanzipensc", "Kaiti SC Bold");
    otherwise the best-ranked family containing ``query`` ("kaiti") is
    returned. Raises :class:`handright.Error` when nothing matches.
    """
    path = os.path.abspath(os.path.expanduser(query))
    if os.path.isfile(path):
        faces = _faces_of(path)
        if not faces:
            raise Error("{} is not a readable font file".format(path))
        return rank_fonts(faces)[0]
    fonts = find_fonts()
    q = _squash(query)
    exact = [f for f in fonts
             if q in (_squash(f.name), _squash(f.name + f.style))]
    if exact:
        return rank_fonts(exact)[0]
    key = _fetch_key(query, strict=False)
    if key is not None:
        dest = os.path.join(fonts_dir(), FETCHABLE[key]["filename"])
        faces = _faces_of(dest, "fetched") if os.path.isfile(dest) else []
        if faces:
            return rank_fonts(faces)[0]
    partial = [f for f in fonts if q and q in _squash(f.name)]
    if partial:
        return rank_fonts(partial)[0]
    if key is not None:
        raise Error('font {!r} is not downloaded yet; run "handright fonts '
                    '--fetch {}" or call handright.fontfinder.fetch_font({!r})'
                    .format(query, key, key))
    raise Error('no installed font matches {!r}; "handright fonts" lists '
                "them".format(query))


_NO_FONT_HELP = (
    "Handright could not find a Chinese font. Do one of:\n"
    "  - pass font=... (a .ttf/.otf/.ttc path or a PIL.ImageFont.truetype "
    "font)\n"
    "  - set the HANDRIGHT_FONT environment variable to a font file\n"
    '  - run "handright fonts --fetch lxgw-wenkai" (or call '
    'handright.fontfinder.fetch_font("lxgw-wenkai")) to download a free '
    "handwriting font"
)


def _env_font() -> Optional[FontInfo]:
    value = os.environ.get("HANDRIGHT_FONT", "").strip()
    if not value:
        return None
    path = os.path.abspath(os.path.expanduser(value))
    if os.path.isdir(path):
        inside = os.path.join(path, "")
        faces = [f for f in find_fonts()
                 if f.source == "env" and f.path.startswith(inside)]
        if not faces:
            raise Error("HANDRIGHT_FONT={} is a directory without usable "
                        "fonts".format(value))
        return rank_fonts(faces)[0]
    if os.path.isfile(path):
        faces = _faces_of(path)
        if not faces:
            raise Error("HANDRIGHT_FONT={} is not a readable font file"
                        .format(value))
        return rank_fonts(faces)[0]
    try:
        return find_font(value)
    except Error as e:
        raise Error("HANDRIGHT_FONT={} is neither a font file nor an "
                    "installed font family ({})".format(value, e)) from None


def default_font_info(prefer_handwriting: bool = True, *, cjk: bool = True
                      ) -> FontInfo:
    """The best installed font face for handwriting Chinese.

    ``$HANDRIGHT_FONT`` always wins. Otherwise fonts are ranked by
    :func:`rank_fonts`. With ``cjk=False`` fonts without Chinese glyphs are
    acceptable too. Raises :class:`handright.Error` with setup instructions
    when nothing fits.
    """
    env = _env_font()
    if env is not None:
        return env
    fonts = find_fonts(cjk_only=cjk)
    if not fonts:
        raise Error(_NO_FONT_HELP)
    return rank_fonts(fonts, prefer_handwriting)[0]


def default_font(prefer_handwriting: bool = True, *, cjk: bool = True) -> str:
    """Path of :func:`default_font_info`; see there for the face index."""
    return default_font_info(prefer_handwriting, cjk=cjk).path


# -- fetching -----------------------------------------------------------------
Progress = Callable[[int, Optional[int]], None]


def _fetch_key(name: str, strict: bool = True) -> Optional[str]:
    key = re.sub(r"[\s_]+", "-", name.strip().lower())
    if key in FETCHABLE:
        return key
    squashed = _squash(name)
    for k, spec in FETCHABLE.items():
        if squashed in (_squash(k), _squash(spec["name"])):
            return k
    if strict:
        raise Error("unknown font {!r}; fetchable fonts: {}".format(
            name, ", ".join(FETCHABLE)))
    return None


def _open_url(url: str, accept: Optional[str] = None):
    if not url.startswith("https://"):
        raise Error("refusing non-HTTPS URL {}".format(url))
    headers = {"User-Agent": _USER_AGENT}
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=_TIMEOUT)


def _content_length(response) -> Optional[int]:
    value = response.headers.get("Content-Length")
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _download(url: str, dest: str, progress: Optional[Progress],
              limit: Optional[int] = None) -> None:
    """Download into a temp file next to ``dest``, check, then rename."""
    if limit is None:
        limit = _MAX_DOWNLOAD
    fd, tmp = _mkstemp(os.path.dirname(dest), ".download-", ".part")
    try:
        with os.fdopen(fd, "wb") as out, _open_url(url) as response:
            total = _content_length(response)
            if total is not None and total > limit:
                raise Error("{} is too large ({} bytes)".format(url, total))
            done = 0
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                done += len(chunk)
                if done > limit:
                    raise Error("{} is too large".format(url))
                out.write(chunk)
                if progress is not None:
                    progress(done, total)
        if total is not None and done != total:
            raise Error("incomplete download ({} of {} bytes)".format(
                done, total))
        if dest.lower().endswith(FONT_EXTENSIONS):
            _check_font(tmp)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _check_font(path: str) -> None:
    # Load from memory: a font FreeType opened by path stays open while a
    # traceback references it, and Windows can not delete open files.
    try:
        with open(path, "rb") as f:
            font = PIL.ImageFont.truetype(io.BytesIO(f.read()), 32)
        ok = _covers(font, _CJK_PROBE)
    except Exception as e:
        raise Error("the downloaded file is not a font ({})".format(e))
    if not ok:
        raise Error("the downloaded font has no Chinese glyphs")


def _github_asset_urls(repo: str, pattern: str) -> Iterator[str]:
    url = "https://api.github.com/repos/{}/releases/latest".format(repo)
    with _open_url(url, "application/vnd.github+json") as response:
        release = json.loads(response.read().decode("utf-8"))
    for asset in release.get("assets", ()):
        if re.match(pattern, asset.get("name", "")):
            yield asset["browser_download_url"]


_NET_ERRORS = (OSError, ValueError, http.client.HTTPException, Error)


def fetch_font(name: str, force: bool = False,
               progress: Optional[Progress] = None) -> str:
    """Download a :data:`FETCHABLE` font into :func:`fonts_dir`.

    Returns the font path; an existing download is reused unless ``force``.
    ``progress(done_bytes, total_bytes_or_None)`` is called while
    downloading. The font's license text is saved next to it. Raises
    :class:`handright.Error` for unknown names and network failures.
    """
    key = _fetch_key(name)
    spec = FETCHABLE[key]
    directory = fonts_dir()
    dest = os.path.join(directory, spec["filename"])
    if not force and os.path.isfile(dest):
        try:
            _check_font(dest)
            return dest
        except Error:
            pass
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as e:
        raise Error("can not create {}: {}".format(directory, e)) from None
    errors = []

    def urls() -> Iterator[str]:
        yield from spec["urls"]
        if "github_asset" in spec:
            try:
                yield from _github_asset_urls(*spec["github_asset"])
            except _NET_ERRORS as e:
                errors.append("GitHub API: {}".format(e))

    for url in urls():
        try:
            _download(url, dest, progress)
            break
        except _NET_ERRORS as e:
            errors.append("{}: {}".format(url, e))
    else:
        raise Error(
            "could not download {} ({}). Check the network, or download it "
            "from {} and put it in {} or set HANDRIGHT_FONT.\n  {}".format(
                spec["name"], key, spec["homepage"], directory,
                "\n  ".join(errors)))
    license_path = os.path.splitext(dest)[0] + "-OFL.txt"
    for url in spec.get("license_urls", ()):
        try:
            _download(url, license_path, None, limit=1 << 20)
            break
        except _NET_ERRORS:
            continue
    _forget()
    return dest

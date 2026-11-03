# coding: utf-8
import gc
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.request

import PIL.ImageFont
import pytest

import handright
from handright import fontfinder
from handright.fontfinder import FontInfo
from tests.util import abs_path

TEST_FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                              "Font-Simplified Chinese Fonts.ttf")
TEST_FAMILY = "BoLeHuaiShuti"
REAL_OS_FONT_DIRS = fontfinder._os_font_dirs


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Keep every test away from the real font, data and cache dirs."""
    for name in ("HANDRIGHT_FONT", "HANDRIGHT_FONT_DIRS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HANDRIGHT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HANDRIGHT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(fontfinder, "_os_font_dirs", lambda: [])
    fontfinder._forget()
    yield
    fontfinder._forget()


def font_dir(tmp_path, name="fonts", copies=("handwriting.ttf",)):
    directory = tmp_path / name
    directory.mkdir()
    for copy in copies:
        shutil.copyfile(TEST_FONT, str(directory / copy))
    return directory


def latin_font_bytes() -> bytes:
    try:
        font = PIL.ImageFont.load_default(16)
    except TypeError:  # Pillow < 10.1 has no sized default font
        pytest.skip("needs Pillow >= 10.1 for a bundled FreeType font")
    data = getattr(font, "font_bytes", None)
    if not isinstance(font, PIL.ImageFont.FreeTypeFont) or not data:
        pytest.skip("needs Pillow >= 10.1 for a bundled FreeType font")
    return bytes(data)


def renamed_font(path, family):
    """Copy of the test font with every family name set to ``family``."""
    ttlib = pytest.importorskip("fontTools.ttLib")
    font = ttlib.TTFont(TEST_FONT)
    for record in font["name"].names:
        if record.nameID in (1, 4, 16):
            record.string = family
    font.save(str(path))
    return path


def symlink(target, link):
    try:
        os.symlink(str(target), str(link))
    except (OSError, NotImplementedError, AttributeError):
        pytest.skip("symbolic links are not available")


def use_dirs(monkeypatch, *dirs):
    monkeypatch.setenv("HANDRIGHT_FONT_DIRS",
                       os.pathsep.join(str(d) for d in dirs))


def test_scan_env_dir(monkeypatch, tmp_path):
    use_dirs(monkeypatch, font_dir(tmp_path))
    fonts = fontfinder.find_fonts()
    assert len(fonts) == 1
    info = fonts[0]
    assert info.name == TEST_FAMILY
    assert info.path == str(tmp_path / "fonts" / "handwriting.ttf")
    assert info.index == 0
    assert info.cjk and info.simplified and info.handwriting
    assert info.source == "env"
    assert info.score == 3
    assert info.load(24).getname()[0] == TEST_FAMILY


def test_no_fonts():
    assert fontfinder.find_fonts() == []
    with pytest.raises(handright.Error) as e:
        fontfinder.default_font()
    message = str(e.value)
    assert "font=" in message and "HANDRIGHT_FONT" in message
    assert "handright fonts --fetch lxgw-wenkai" in message


def test_latin_font_is_not_cjk(monkeypatch, tmp_path):
    directory = tmp_path / "latin"
    directory.mkdir()
    (directory / "latin.ttf").write_bytes(latin_font_bytes())
    use_dirs(monkeypatch, directory)
    fonts = fontfinder.find_fonts()
    assert len(fonts) == 1
    assert not fonts[0].cjk and not fonts[0].simplified
    assert fontfinder.find_fonts(cjk_only=True) == []
    with pytest.raises(handright.Error):
        fontfinder.default_font()
    assert fontfinder.default_font(cjk=False) == str(directory / "latin.ttf")


def test_default_font_prefers_cjk(monkeypatch, tmp_path):
    latin = tmp_path / "latin"
    latin.mkdir()
    (latin / "latin.ttf").write_bytes(latin_font_bytes())
    cjk = font_dir(tmp_path)
    use_dirs(monkeypatch, latin, cjk)
    expected = str(cjk / "handwriting.ttf")
    assert fontfinder.default_font() == expected
    assert fontfinder.default_font(prefer_handwriting=False) == expected
    assert fontfinder.default_font_info().name == TEST_FAMILY


def test_dedupe_keeps_first(monkeypatch, tmp_path):
    first = font_dir(tmp_path, "a", ("x.ttf", "y.ttf"))
    second = font_dir(tmp_path, "b")
    use_dirs(monkeypatch, first, second)
    fonts = fontfinder.find_fonts()
    assert [f.path for f in fonts] == [str(first / "x.ttf")]


def test_hidden_families_are_skipped(monkeypatch, tmp_path):
    directory = tmp_path / "hidden"
    directory.mkdir()
    renamed_font(directory / "a.ttf", ".Hidden System Font")
    renamed_font(directory / "b.ttf", "LastResort")
    shutil.copyfile(TEST_FONT, str(directory / "c.ttf"))
    use_dirs(monkeypatch, directory)
    assert [f.name for f in fontfinder.find_fonts()] == [TEST_FAMILY]


def test_symlinked_fonts_and_loops(monkeypatch, tmp_path):
    store = font_dir(tmp_path, "store", ("real.ttf",))
    linked = tmp_path / "linked"
    linked.mkdir()
    symlink(store / "real.ttf", linked / "f.ttf")
    symlink(linked, linked / "loop")  # must not recurse forever
    use_dirs(monkeypatch, linked)
    (info,) = fontfinder.find_fonts()
    assert info.path == str(linked / "f.ttf")


def test_fetched_dir_is_scanned(tmp_path):
    fetched = tmp_path / "data" / "fonts"
    fetched.mkdir(parents=True)
    shutil.copyfile(TEST_FONT, str(fetched / "f.ttf"))
    assert fontfinder.fonts_dir() == str(fetched)
    (info,) = fontfinder.find_fonts()
    assert info.source == "fetched"


def test_broken_fonts_are_skipped(monkeypatch, tmp_path):
    directory = font_dir(tmp_path)
    (directory / "garbage.ttf").write_bytes(b"not a font" * 100)
    (directory / "empty.otf").write_bytes(b"")
    (directory / "collection.ttc").write_bytes(b"ttcf" + b"\0" * 64)
    with open(TEST_FONT, "rb") as f:
        (directory / "truncated.ttf").write_bytes(f.read(2048))
    (directory / "notes.txt").write_text("not scanned")
    use_dirs(monkeypatch, directory)
    fonts = fontfinder.find_fonts()
    assert [os.path.basename(f.path) for f in fonts] == ["handwriting.ttf"]
    fontfinder._forget()
    assert len(fontfinder.find_fonts()) == 1  # also from the cache


def test_collection_faces(monkeypatch, tmp_path):
    ttlib = pytest.importorskip("fontTools.ttLib")
    latin = tmp_path / "latin.ttf"
    latin.write_bytes(latin_font_bytes())
    directory = tmp_path / "ttc"
    directory.mkdir()
    collection = ttlib.TTCollection()
    collection.fonts = [ttlib.TTFont(str(latin)), ttlib.TTFont(TEST_FONT)]
    collection.save(str(directory / "both.ttc"))
    use_dirs(monkeypatch, directory)
    fonts = fontfinder.find_fonts()
    assert [(f.index, f.cjk) for f in fonts] == [(0, False), (1, True)]
    info = fontfinder.default_font_info()
    assert (info.name, info.index) == (TEST_FAMILY, 1)
    assert info.load(20).getname()[0] == TEST_FAMILY


def test_cache(monkeypatch, tmp_path):
    directory = font_dir(tmp_path)
    use_dirs(monkeypatch, directory)
    fonts = fontfinder.find_fonts()
    cache_file = tmp_path / "cache" / "fonts.json"
    assert cache_file.is_file()
    assert str(directory / "handwriting.ttf") in json.loads(
        cache_file.read_text(encoding="utf-8"))["files"]

    def boom(path):
        raise AssertionError("font re-read: " + path)
    real_read = fontfinder._read_faces
    monkeypatch.setattr(fontfinder, "_read_faces", boom)
    fontfinder._forget()
    assert fontfinder.find_fonts() == fonts  # served by the disk cache

    calls = []

    def counting(path):
        calls.append(path)
        return real_read(path)
    monkeypatch.setattr(fontfinder, "_read_faces", counting)
    font = directory / "handwriting.ttf"
    st = os.stat(str(font))
    os.utime(str(font), ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    fontfinder._forget()
    assert fontfinder.find_fonts() == fonts
    assert calls == [str(font)]  # a changed file is read again
    fontfinder.find_fonts()
    assert len(calls) == 1  # in-memory memo
    fontfinder.find_fonts(refresh=True)
    assert len(calls) == 2


def test_unwritable_cache_is_ignored(monkeypatch, tmp_path):
    use_dirs(monkeypatch, font_dir(tmp_path))
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("HANDRIGHT_CACHE_DIR", str(blocker))
    assert len(fontfinder.find_fonts()) == 1


def test_corrupt_cache_is_ignored(monkeypatch, tmp_path):
    use_dirs(monkeypatch, font_dir(tmp_path))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "fonts.json").write_text("{not json", encoding="utf-8")
    assert len(fontfinder.find_fonts()) == 1
    for junk in ('{"signature": 1, "files": []}', "[]",
                 json.dumps({"signature": fontfinder._cache_signature(),
                             "files": {str(tmp_path / "fonts" /
                                           "handwriting.ttf"): "junk"}})):
        (cache / "fonts.json").write_text(junk, encoding="utf-8")
        fontfinder._forget()
        assert len(fontfinder.find_fonts()) == 1


def test_env_font_file(monkeypatch, tmp_path):
    latin = tmp_path / "latin"
    latin.mkdir()
    (latin / "latin.ttf").write_bytes(latin_font_bytes())
    use_dirs(monkeypatch, font_dir(tmp_path))
    monkeypatch.setenv("HANDRIGHT_FONT", str(latin / "latin.ttf"))
    info = fontfinder.default_font_info()
    assert info.path == str(latin / "latin.ttf")  # explicit choice wins
    assert info.source == "env"


def test_env_font_directory(monkeypatch, tmp_path):
    other = font_dir(tmp_path, "other", ("other.ttf",))
    plain = font_dir(tmp_path, "plain", ("f.ttf",))
    use_dirs(monkeypatch, other)
    monkeypatch.setenv("HANDRIGHT_FONT", str(plain))
    info = fontfinder.default_font_info()
    assert (info.path, info.source) == (str(plain / "f.ttf"), "env")
    # a symlinked font, or one under a symlinked folder, still counts
    linked = tmp_path / "linked"
    linked.mkdir()
    symlink(plain / "f.ttf", linked / "f.ttf")
    monkeypatch.setenv("HANDRIGHT_FONT", str(linked))
    assert fontfinder.default_font() == str(linked / "f.ttf")
    outer = tmp_path / "outer"
    outer.mkdir()
    symlink(plain, outer / "sub")
    monkeypatch.setenv("HANDRIGHT_FONT", str(outer))
    assert fontfinder.default_font() == str(outer / "sub" / "f.ttf")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HANDRIGHT_FONT", str(empty))
    with pytest.raises(handright.Error, match="directory without usable"):
        fontfinder.default_font()


def test_env_font_family_name(monkeypatch, tmp_path):
    directory = font_dir(tmp_path)
    use_dirs(monkeypatch, directory)
    monkeypatch.setenv("HANDRIGHT_FONT", "bolehuaishuti")
    assert fontfinder.default_font() == str(directory / "handwriting.ttf")


def test_env_font_errors(monkeypatch, tmp_path):
    broken = tmp_path / "broken.ttf"
    broken.write_bytes(b"\0" * 100)
    monkeypatch.setenv("HANDRIGHT_FONT", str(broken))
    with pytest.raises(handright.Error, match="HANDRIGHT_FONT"):
        fontfinder.default_font()
    monkeypatch.setenv("HANDRIGHT_FONT", "No Such Font Family")
    with pytest.raises(handright.Error, match="HANDRIGHT_FONT"):
        fontfinder.default_font()


def test_find_font(monkeypatch, tmp_path):
    directory = font_dir(tmp_path)
    use_dirs(monkeypatch, directory)
    path = str(directory / "handwriting.ttf")
    assert fontfinder.find_font("BoLeHuaiShuti").path == path
    assert fontfinder.find_font("bole huaishuti regular").path == path
    assert fontfinder.find_font("huaishu").path == path
    assert fontfinder.find_font(TEST_FONT).name == TEST_FAMILY
    broken = tmp_path / "broken.ttf"
    broken.write_bytes(b"\0" * 100)
    with pytest.raises(handright.Error, match="not a readable font"):
        fontfinder.find_font(str(broken))
    with pytest.raises(handright.Error, match="fetch"):
        fontfinder.find_font("lxgw-wenkai")
    with pytest.raises(handright.Error):
        fontfinder.find_font("no such font")


def test_find_font_prefers_installed_over_fetch_hint(monkeypatch, tmp_path):
    directory = tmp_path / "renamed"
    directory.mkdir()
    path = str(renamed_font(directory / "w.ttf", "LXGW WenKai Screen"))
    use_dirs(monkeypatch, directory)
    for query in ("LXGW WenKai Screen", "WenKai", "LXGW WenKai",
                  "lxgw-wenkai"):
        assert fontfinder.find_font(query).path == path, query
    monkeypatch.setenv("HANDRIGHT_FONT", "LXGW WenKai")
    assert fontfinder.default_font() == path
    with pytest.raises(handright.Error, match="not downloaded yet"):
        fontfinder.find_font("ma-shan-zheng")


def info(name, style="Regular", source="system", cjk=True, simplified=True):
    return FontInfo(name, style, "/fonts/" + name.replace(" ", "") + ".ttf",
                    0, cjk, fontfinder.handwriting_score(name) > 0, source,
                    simplified)


def test_rank_fonts():
    fonts = [
        info("Bradley Hand", cjk=False, simplified=False),
        info("PingFang SC"),
        info("Kaiti SC"),
        info("Kaiti TC"),
        info("Hannotate TC", simplified=False),
        info("HanziPen SC", "Bold"),
        info("HanziPen SC"),
        info("LXGW WenKai"),
    ]
    ranked = [(f.name, f.style) for f in fontfinder.rank_fonts(fonts)]
    assert ranked == [
        ("HanziPen SC", "Regular"),
        ("HanziPen SC", "Bold"),
        ("LXGW WenKai", "Regular"),
        ("Kaiti SC", "Regular"),
        ("Kaiti TC", "Regular"),
        ("PingFang SC", "Regular"),
        ("Hannotate TC", "Regular"),
        ("Bradley Hand", "Regular"),
    ]
    plain = fontfinder.rank_fonts(fonts, prefer_handwriting=False)
    assert plain[0].name == "PingFang SC"
    # a font the user fetched or pointed HANDRIGHT_FONT_DIRS at comes first
    fetched = info("Ma Shan Zheng", source="fetched")
    env = info("Some Plain Font", source="env")
    assert fontfinder.rank_fonts(fonts + [fetched])[0] == fetched
    assert fontfinder.rank_fonts(fonts + [fetched, env])[0] == env


@pytest.mark.parametrize("family, path, score", [
    ("HanziPen SC", "", 3),
    ("Hannotate SC", "Hannotate.ttc", 3),
    ("Bradley Hand", "", 3),
    ("Snell Roundhand", "", 3),
    ("Nanum Pen Script", "", 3),
    (TEST_FAMILY, "", 3),
    ("Wawati SC", "", 3),
    ("", "/x/方正硬笔行书.ttf", 3),
    ("LXGW WenKai", "", 2),
    ("霞鹜文楷", "", 2),
    ("Kaiti SC", "", 1),
    ("STKaiti", "", 1),
    ("BiauKaiTC", "", 1),
    ("Ma Shan Zheng", "", 1),
    ("Zhi Mang Xing", "", 1),
    ("Liu Jian Mao Cao", "", 1),
    ("Xingkai SC", "", 1),
    ("PingFang SC", "", 0),
    ("Kailasa", "", 0),
    ("Open Sans", "OpenSans-Regular.ttf", 0),
    ("Chandas", "", 0),
    ("Noto Sans Hanunoo", "", 0),
    ("Arial", "/Users/handsome/pen/Arial.ttf", 0),
])
def test_handwriting_score(family, path, score):
    assert fontfinder.handwriting_score(family, path) == score


def test_dirs_default_locations(monkeypatch, tmp_path):
    for name in ("HANDRIGHT_DATA_DIR", "HANDRIGHT_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    home = str(tmp_path / "home")
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert fontfinder.fonts_dir() == os.path.join(
        home, "Library", "Application Support", "handright", "fonts")
    assert fontfinder.cache_dir() == os.path.join(
        home, "Library", "Caches", "handright")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", os.path.join(home, "roaming"))
    monkeypatch.setenv("LOCALAPPDATA", os.path.join(home, "local"))
    assert fontfinder.fonts_dir() == os.path.join(
        home, "roaming", "handright", "fonts")
    assert fontfinder.cache_dir() == os.path.join(
        home, "local", "handright", "Cache")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", os.path.join(home, "xdg-data"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert fontfinder.fonts_dir() == os.path.join(
        home, "xdg-data", "handright", "fonts")
    assert fontfinder.cache_dir() == os.path.join(home, ".cache", "handright")
    monkeypatch.setenv("HANDRIGHT_DATA_DIR", str(tmp_path / "d"))
    assert fontfinder.fonts_dir() == str(tmp_path / "d" / "fonts")


def test_os_font_dirs_listed(monkeypatch):
    for platform in ("darwin", "win32", "linux"):
        monkeypatch.setattr(sys, "platform", platform)
        dirs = REAL_OS_FONT_DIRS()
        assert dirs
        assert {source for _, source in dirs} <= {"user", "system"}


def test_mac_asset_dirs(tmp_path):
    root = tmp_path / "AssetsV2"
    a = root / "com_apple_MobileAsset_Font8" / "abc.asset" / "AssetData"
    b = (root / "PreinstalledAssetsV2" / "InstallWithOs"
         / "com_apple_MobileAsset_Font7" / "def.asset" / "AssetData")
    other = root / "com_apple_MobileAsset_TimeZone" / "x.asset" / "AssetData"
    for d in (a, b, other):
        d.mkdir(parents=True)
    assert sorted(fontfinder._mac_asset_dirs(str(root))) == sorted(
        [str(a), str(b)])


# -- fetching -----------------------------------------------------------------
class FakeResponse(object):
    def __init__(self, data: bytes, length=True) -> None:
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))} if length else {}

    def read(self, n=-1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._buf.close()


def fake_urlopen(monkeypatch, routes):
    """Serve ``routes[url]`` (bytes or an exception); record the URLs."""
    requested = []

    def urlopen(request, timeout=None):
        url = request.full_url
        requested.append(url)
        result = routes.get(url)
        if result is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if isinstance(result, BaseException):
            raise result
        return FakeResponse(result)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requested


@pytest.fixture
def windows_remove(monkeypatch):
    """Make ``os.remove`` fail like Windows on files FreeType holds open."""
    real_remove = os.remove

    def remove(path):
        target = os.path.abspath(path)
        for obj in gc.get_objects():
            if (isinstance(obj, PIL.ImageFont.FreeTypeFont)
                    and isinstance(obj.path, str)
                    and os.path.abspath(obj.path) == target):
                raise PermissionError("{} is open".format(path))
        real_remove(path)
    monkeypatch.setattr(os, "remove", remove)


def font_bytes() -> bytes:
    with open(TEST_FONT, "rb") as f:
        return f.read()


def test_fetch_font(monkeypatch, tmp_path):
    spec = fontfinder.FETCHABLE["ma-shan-zheng"]
    requested = fake_urlopen(monkeypatch, {
        spec["urls"][0]: font_bytes(),
        spec["license_urls"][0]: b"SIL OPEN FONT LICENSE Version 1.1",
    })
    progress = []
    path = fontfinder.fetch_font("Ma Shan Zheng",
                                 progress=lambda d, t: progress.append((d, t)))
    assert path == os.path.join(fontfinder.fonts_dir(), spec["filename"])
    assert PIL.ImageFont.truetype(path, 20).getname()[0] == TEST_FAMILY
    license_path = os.path.splitext(path)[0] + "-OFL.txt"
    with open(license_path, "rb") as f:
        assert f.read().startswith(b"SIL OPEN FONT LICENSE")
    size = len(font_bytes())
    assert progress[-1] == (size, size)
    assert requested == [spec["urls"][0], spec["license_urls"][0]]
    assert sorted(os.listdir(fontfinder.fonts_dir())) == sorted(
        [spec["filename"], os.path.basename(license_path)])
    # the fetched font is found and preferred right away
    assert fontfinder.default_font() == path
    assert fontfinder.default_font_info().source == "fetched"
    assert fontfinder.find_font("ma-shan-zheng").path == path
    # cached download: no network
    fake_urlopen(monkeypatch, {})
    assert fontfinder.fetch_font("ma-shan-zheng") == path
    assert fontfinder.fetch_font("MaShanZheng") == path
    requested = fake_urlopen(monkeypatch, {spec["urls"][1]: font_bytes()})
    assert fontfinder.fetch_font("ma-shan-zheng", force=True) == path
    assert requested[:2] == list(spec["urls"])  # mirror used after a 404


def test_fetch_unknown_font():
    with pytest.raises(handright.Error, match="lxgw-wenkai"):
        fontfinder.fetch_font("comic-sans")


def test_fetch_network_failure(monkeypatch):
    spec = fontfinder.FETCHABLE["long-cang"]
    error = urllib.error.URLError("no network")
    fake_urlopen(monkeypatch, {url: error for url in spec["urls"]})
    with pytest.raises(handright.Error) as e:
        fontfinder.fetch_font("long-cang")
    assert spec["homepage"] in str(e.value)
    assert "no network" in str(e.value)
    assert os.listdir(fontfinder.fonts_dir()) == []  # no partial files


def test_fetch_rejects_non_fonts(monkeypatch, tmp_path, windows_remove):
    spec = fontfinder.FETCHABLE["zhi-mang-xing"]
    latin = latin_font_bytes()
    fake_urlopen(monkeypatch, {spec["urls"][0]: b"<html>rate limited</html>",
                               spec["urls"][1]: latin})
    with pytest.raises(handright.Error) as e:
        fontfinder.fetch_font("zhi-mang-xing")
    assert "not a font" in str(e.value)
    assert "no Chinese glyphs" in str(e.value)
    assert os.listdir(fontfinder.fonts_dir()) == []


def test_fetch_truncated_download(monkeypatch, windows_remove):
    spec = fontfinder.FETCHABLE["liu-jian-mao-cao"]

    def urlopen(request, timeout=None):
        response = FakeResponse(font_bytes()[:1000])
        response.headers = {"Content-Length": "5000"}
        return response
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(handright.Error, match="incomplete"):
        fontfinder.fetch_font(spec["name"])
    assert os.listdir(fontfinder.fonts_dir()) == []


def test_fetch_github_release_fallback(monkeypatch):
    spec = fontfinder.FETCHABLE["lxgw-wenkai"]
    asset = ("https://github.com/lxgw/LxgwWenKai/releases/download/v9.9/"
             "LXGWWenKai-Regular.ttf")
    release = {"assets": [
        {"name": "lxgw-wenkai-v9.9.zip",
         "browser_download_url": "https://x/z"},
        {"name": "LXGWWenKai-Regular.ttf", "browser_download_url": asset},
    ]}
    api = "https://api.github.com/repos/lxgw/LxgwWenKai/releases/latest"
    requested = fake_urlopen(monkeypatch, {
        api: json.dumps(release).encode(),
        asset: font_bytes(),
    })
    path = fontfinder.fetch_font("lxgw-wenkai")
    assert os.path.basename(path) == "LXGWWenKai-Regular.ttf"
    assert requested[:len(spec["urls"]) + 2] == list(spec["urls"]) + [
        api, asset]


def test_fetchable_entries():
    assert {"lxgw-wenkai", "ma-shan-zheng", "zhi-mang-xing", "long-cang",
            "liu-jian-mao-cao"} <= set(fontfinder.FETCHABLE)
    for key, spec in fontfinder.FETCHABLE.items():
        assert spec["name"] and spec["filename"].endswith(".ttf")
        assert spec["description"]["zh"] and spec["description"]["en"]
        assert "Open Font License" in spec["license"]
        assert spec["homepage"].startswith("https://")
        assert spec["urls"]
        for url in spec["urls"] + spec["license_urls"]:
            assert url.startswith("https://")
        assert fontfinder.handwriting_score(spec["name"], spec["filename"])


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_fetched_files_follow_umask(monkeypatch):
    spec = fontfinder.FETCHABLE["long-cang"]
    fake_urlopen(monkeypatch, {spec["urls"][0]: font_bytes(),
                               spec["license_urls"][0]: b"OFL"})
    old = os.umask(0o022)
    try:
        path = fontfinder.fetch_font("long-cang")
    finally:
        os.umask(old)
    for name in os.listdir(fontfinder.fonts_dir()):
        mode = os.stat(os.path.join(fontfinder.fonts_dir(), name)).st_mode
        assert mode & 0o777 == 0o644, name
    assert os.path.basename(path) in os.listdir(fontfinder.fonts_dir())


def test_fetch_size_limit(monkeypatch, windows_remove):
    spec = fontfinder.FETCHABLE["long-cang"]
    monkeypatch.setattr(fontfinder, "_MAX_DOWNLOAD", 1000)
    data = font_bytes()

    def urlopen(request, timeout=None):  # first with, then without a length
        return FakeResponse(data, length=request.full_url == spec["urls"][0])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(handright.Error) as e:
        fontfinder.fetch_font("long-cang")
    message = str(e.value)
    assert "too large ({} bytes)".format(len(data)) in message
    assert "{}: {} is too large\n".format(spec["urls"][1], spec["urls"][1]) \
        in message + "\n"
    assert os.listdir(fontfinder.fonts_dir()) == []


def test_fetch_refuses_plain_http(monkeypatch):
    spec = dict(fontfinder.FETCHABLE["long-cang"],
                urls=("http://example.com/LongCang-Regular.ttf",))
    monkeypatch.setitem(fontfinder.FETCHABLE, "long-cang", spec)
    requested = fake_urlopen(monkeypatch, {spec["urls"][0]: font_bytes()})
    with pytest.raises(handright.Error, match="refusing non-HTTPS"):
        fontfinder.fetch_font("long-cang")
    assert requested == []


def test_fetch_replaces_corrupt_download(monkeypatch):
    spec = fontfinder.FETCHABLE["ma-shan-zheng"]
    directory = fontfinder.fonts_dir()
    os.makedirs(directory)
    dest = os.path.join(directory, spec["filename"])
    with open(dest, "wb") as f:
        f.write(b"<html>half a font</html>")
    requested = fake_urlopen(monkeypatch, {spec["urls"][0]: font_bytes()})
    assert fontfinder.fetch_font("ma-shan-zheng") == dest
    assert requested[0] == spec["urls"][0]
    with open(dest, "rb") as f:
        assert f.read() == font_bytes()


def test_fetch_github_api_failure(monkeypatch):
    spec = fontfinder.FETCHABLE["lxgw-wenkai"]
    api = "https://api.github.com/repos/lxgw/LxgwWenKai/releases/latest"
    requested = fake_urlopen(monkeypatch, {
        api: urllib.error.URLError("rate limited")})
    with pytest.raises(handright.Error) as e:
        fontfinder.fetch_font("lxgw-wenkai")
    assert "GitHub API: <urlopen error rate limited>" in str(e.value)
    assert requested == list(spec["urls"]) + [api]

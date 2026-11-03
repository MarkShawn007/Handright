# coding: utf-8
"""handright.api: the one-call, agent-facing front end."""
import json
import os
import re

import PIL.Image
import pytest

from handright import api
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                "Font-Simplified Chinese Fonts.ttf")
TEXT = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
FAST = dict(dpi=60, size="A5")  # ~350x500 px pages


@pytest.fixture(scope="session")
def font_home(tmp_path_factory):
    return tmp_path_factory.mktemp("handright-home")


@pytest.fixture(autouse=True)
def test_font(monkeypatch, font_home):
    monkeypatch.setenv("HANDRIGHT_FONT", FONT)
    monkeypatch.setenv("HANDRIGHT_DATA_DIR", str(font_home / "data"))
    monkeypatch.setenv("HANDRIGHT_CACHE_DIR", str(font_home / "cache"))


def pdf_pages(path) -> int:
    with open(path, "rb") as f:
        data = f.read()
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data))


def test_defaults_report_everything():
    result = api.write(TEXT, **FAST)
    assert result.pages and all(isinstance(p, PIL.Image.Image)
                                for p in result.pages)
    assert isinstance(result.seed, int)
    assert result.font == os.path.abspath(FONT)
    assert result.font_index == 0
    assert result.paper == "lined"
    s = result.settings
    assert s["style"] == "casual"
    assert s["ink"] == "blue-black"
    assert s["pen"] == "ballpoint"
    assert s["seed"] == result.seed
    assert s["font_auto"] is True
    assert s["pages"] == len(result.pages)
    assert s["page_size_px"] == list(result.pages[0].size)
    assert set(result.timing) >= {"render_s", "total_s"}
    assert isinstance(result.warnings, list)
    json.dumps(result.to_dict())  # JSON safe


def test_seed_reproduces_pages():
    a = api.write(TEXT, seed=42, **FAST)
    b = api.write(TEXT, seed=42, **FAST)
    c = api.write(TEXT, seed=43, **FAST)
    assert a.seed == b.seed == 42
    assert [p.tobytes() for p in a.pages] == [p.tobytes() for p in b.pages]
    assert a.pages[0].tobytes() != c.pages[0].tobytes()


def test_random_seed_is_reported_and_replayable():
    first = api.write(TEXT, **FAST)
    again = api.write(TEXT, seed=first.seed, **FAST)
    assert first.pages[0].tobytes() == again.pages[0].tobytes()


def test_string_seed():
    a = api.write("你好", seed="essay-1", **FAST)
    b = api.write("你好", seed="essay-1", **FAST)
    assert a.seed == "essay-1"
    assert a.pages[0].tobytes() == b.pages[0].tobytes()


def test_explicit_font_path_and_family_name():
    by_path = api.write("你好", font=FONT, seed=1, **FAST)
    assert by_path.font == os.path.abspath(FONT)
    assert by_path.settings["font_auto"] is False
    by_name = api.write("你好", font="BoLeHuaiShuti", seed=1, **FAST)
    assert by_name.font == os.path.abspath(FONT)


def test_font_list_mixes_fonts():
    result = api.write("你好世界", font=[FONT, FONT], seed=1, **FAST)
    assert len(result.settings["fonts"]) == 2


def test_plain_white_paper():
    result = api.write("你好", paper="none", effect=None, seed=1, **FAST)
    assert result.paper == "none"
    page = result.pages[0].convert("RGB")
    w, h = page.size
    assert page.getpixel((2, 2)) == (255, 255, 255)
    assert page.getpixel((w - 3, h - 3)) == (255, 255, 255)


def test_background_image_overrides_paper():
    bg = PIL.Image.new("RGB", (400, 300), (250, 248, 240))
    result = api.write("你好世界", background=bg, seed=1, dpi=72)
    assert result.paper == "background"
    assert result.pages[0].size == (400, 300)


def test_every_page_gets_its_own_sheet():
    result = api.write(TEXT * 30, paper="grid", seed=3, **FAST)
    assert len(result.pages) >= 2
    assert result.settings["distinct_sheets"] == len(result.pages)
    # the blank paper texture differs between pages
    corner = (0, 0, 40, 40)
    assert (result.pages[0].crop(corner).tobytes()
            != result.pages[1].crop(corner).tobytes())


def test_template_overrides_pass_through():
    result = api.write("你好", slant=0.2, line_spacing=40, seed=1, **FAST)
    assert result.settings["template_overrides"] == {"slant": 0.2,
                                                     "line_spacing": 40}
    assert result.settings["line_spacing"] == 40


def test_missing_glyphs_are_reported():
    result = api.write("你好\U0001F600", fallback_fonts=[], seed=1, **FAST)
    assert any("\U0001F600" in w for w in result.warnings)


def test_missing_glyphs_fall_back_or_warn():
    result = api.write("你好\U00030EDD", seed=1, **FAST)  # 𰻝 (biáng)
    if result.settings["fallback_auto"]:
        assert result.settings["fallback_fonts"]
        assert "fallback_fonts" in result.warnings[0]
    else:
        assert any("\U00030EDD" in w for w in result.warnings)


def test_persona_changes_the_writer():
    a = api.write(TEXT, seed=4, persona="小明", **FAST)
    b = api.write(TEXT, seed=4, persona="小红", **FAST)
    assert a.settings["persona"] == "小明"
    assert a.pages[0].tobytes() != b.pages[0].tobytes()


def test_personal_hand_profile(tmp_path):
    from PIL import ImageDraw, ImageFont
    from handright.hand import HandProfile
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    font = ImageFont.truetype(FONT, 200)
    for ch in "你好":
        cell = PIL.Image.new("L", (256, 256), 255)
        ImageDraw.Draw(cell).text((28, 20), ch, font=font, fill=0)
        assert profile.add_cell(ch, cell, source="test") is not None
    result = api.write("你好世界", hand=profile.path, seed=1, **FAST)
    assert result.settings["hand"] == profile.path
    plain = api.write("你好世界", seed=1, **FAST)
    assert result.pages[0].tobytes() != plain.pages[0].tobytes()


def test_progress_callback():
    calls = []
    api.write("你好", progress=lambda d, t: calls.append((d, t)), **FAST)
    assert calls and calls[-1][0] == calls[-1][1]


@pytest.mark.parametrize("kwargs, needle", [
    (dict(style="mesy"), "did you mean 'messy'"),
    (dict(paper="tianzig"), "did you mean 'tianzige'"),
    (dict(pen="pencl"), "unknown pen"),
    (dict(ink="not-a-colour"), "unknown ink"),
    (dict(size="A9"), "unknown size"),
    (dict(no_such_option=1), "unknown option"),
    (dict(typo_rate=2), "typo_rate"),
    (dict(dpi=10), "dpi"),
    (dict(layout="spiral"), "unknown layout"),
    (dict(seed=1.5), "seed"),
    (dict(font="definitely not a font 123"), "no installed font"),
    (dict(paper_options={"edgee": "torn"}), "unknown paper option"),
    (dict(background="/no/such/image.png"), "not found"),
    (dict(hand="/no/such/profile"), "no handwriting profile"),
])
def test_invalid_options_raise_option_error(kwargs, needle):
    with pytest.raises(api.OptionError) as info:
        api.write("你好", **kwargs)
    assert needle in str(info.value)
    assert api.hint_for(info.value)


def test_empty_text():
    with pytest.raises(api.OptionError):
        api.write("   ")


def test_write_files_outputs_and_pdf(tmp_path):
    out = tmp_path / "out"
    data = api.write_files(TEXT * 30, out=str(out), pdf=True,
                           paper="grid", seed=5, **FAST)
    json.dumps(data)
    assert data["page_count"] >= 2
    assert len(data["pages"]) == data["page_count"]
    for path in data["pages"]:
        assert os.path.isabs(path) and os.path.isfile(path)
        assert path.endswith(".jpg")  # the default scan ends in a JPEG
    assert data["format"] == "jpg"
    assert data["pdf"] == str(out / "handwriting.pdf")
    assert pdf_pages(data["pdf"]) == data["page_count"]
    assert data["seed"] == 5
    assert data["font"] == os.path.abspath(FONT)
    assert data["paper"] == "grid"
    assert data["style"] == "casual"
    assert data["effect"] == api.AUTO_EFFECT
    assert isinstance(data["warnings"], list)
    assert data["settings"]["paper"] == "grid"
    assert data["elapsed_s"] >= 0


def test_write_files_formats_and_patterns(tmp_path):
    data = api.write_files("你好", out=str(tmp_path / "p{n:02d}"),
                           fmt="jpg", seed=1, **FAST)
    assert data["pages"] == [str(tmp_path / "p01.jpg")]
    with PIL.Image.open(data["pages"][0]) as im:
        assert im.format == "JPEG"


def test_save_pdf_only(tmp_path):
    result = api.write("你好", seed=1, **FAST)
    saved = result.save(str(tmp_path / "doc.pdf"))
    assert saved["pages"] == []
    assert saved["pdf"] == str(tmp_path / "doc.pdf")
    assert pdf_pages(saved["pdf"]) == 1


def test_save_named_pdf(tmp_path):
    result = api.write("你好", seed=1, **FAST)
    saved = result.save(str(tmp_path), pdf=str(tmp_path / "x" / "a.pdf"))
    assert os.path.isfile(saved["pdf"]) and saved["pages"]


def test_parallel_jobs_match_serial():
    text = TEXT * 30
    serial = api.write(text, paper="grid", seed=9, **FAST)
    parallel = api.write(text, paper="grid", seed=9, jobs=2, **FAST)
    assert len(serial.pages) >= 2
    assert [p.tobytes() for p in serial.pages] == \
        [p.tobytes() for p in parallel.pages]


def test_effect_preset():
    pytest.importorskip("handright.effects")
    result = api.write("你好", effect="scan", seed=1, **FAST)
    assert result.settings["effect"] == "scan"
    with pytest.raises(api.OptionError) as info:
        api.write("你好", effect="scna", **FAST)
    assert "did you mean 'scan'" in str(info.value)


def test_options_lists_choices():
    opts = api.options(refresh=True)
    json.dumps(opts)
    assert api.options() is opts  # cached
    kinds = [p["kind"] for p in opts["papers"]]
    assert "none" in kinds and "lined" in kinds
    assert "casual" in [s["name"] for s in opts["styles"]]
    assert "blue-black" in opts["inks"]
    assert "ballpoint" in [p["name"] for p in opts["pens"]]
    assert "slant" in opts["template_parameters"]
    assert "lxgw-wenkai" in opts["fetchable_fonts"]
    assert "A4" in opts["sizes"]
    assert isinstance(opts["effects"], list)
    paths = [f["path"] for f in opts["fonts"]]
    assert os.path.abspath(FONT) in paths
    default = [f for f in opts["fonts"] if f["default"]]
    assert default and default[0]["path"] == os.path.abspath(FONT)


def test_doctor():
    report = api.doctor()
    json.dumps(report)
    assert report["ok"] is True
    assert report["default_font"]["found"]
    assert report["default_font"]["path"] == os.path.abspath(FONT)
    assert report["render_test"]["ok"]
    assert set(report["versions"]) >= {"handright", "Pillow", "numpy",
                                       "augraphy", "cv2"}
    assert "augraphy" in report and "cache" in report
    assert isinstance(report["suggestions"], list)


# -- agent defaults -----------------------------------------------------------
def pdf_media_boxes(path):
    with open(path, "rb") as f:
        data = f.read()
    return [tuple(float(v) for v in m.split()) for m in
            re.findall(rb"/MediaBox\s*\[([^\]]*)\]", data)]


def test_default_effect_is_a_scan_of_printed_paper():
    pytest.importorskip("handright.effects")
    result = api.write("你好", seed=1, **FAST)
    assert result.settings["effect"] == api.AUTO_EFFECT == "print-scan"
    assert result.settings["effect_auto"] is True
    assert result.format == "jpg"
    clean = api.write("你好", seed=1, effect=None, **FAST)
    assert clean.settings["effect"] is None and clean.format == "png"
    assert clean.settings["effect_auto"] is False
    for off in ("none", "NONE", "off", ""):
        assert api.write("你好", seed=1, effect=off,
                         **FAST).settings["effect"] is None
    assert result.pages[0].tobytes() != clean.pages[0].tobytes()


def test_auto_effect_leaves_a_background_photo_alone():
    bg = PIL.Image.new("RGB", (400, 300), (250, 248, 240))
    result = api.write("你好世界", background=bg, seed=1, dpi=72)
    assert result.settings["effect"] is None
    assert result.pages[0].size == (400, 300)
    with pytest.raises(api.OptionError):  # options for no effect
        api.write("你好", background=bg, effect_options={"noise": 0.1})


def test_files_keep_the_capture_resolution(tmp_path):
    """A 200 dpi scan-to-PDF or a phone photo still gives paper-sized PDF
    pages; image files carry the device's dpi."""
    pytest.importorskip("handright.effects")
    a4 = (595.3, 841.9)  # pt
    data = api.write_files("你好", out=str(tmp_path / "mfp"), pdf=True,
                           effect="mfp-pdf", seed=1, dpi=100)
    assert data["format"] == "jpg"
    with PIL.Image.open(data["pages"][0]) as im:
        assert round(im.info["dpi"][0]) == 200  # the scanner's, not 100
        assert abs(im.size[0] - 1654) < 4  # A4 at 200 dpi
    box = pdf_media_boxes(data["pdf"])[0]
    assert abs(box[2] - a4[0]) < 3 and abs(box[3] - a4[1]) < 3, box

    data = api.write_files("你好", out=str(tmp_path / "phone"), pdf=True,
                           effect="phone", seed=1, dpi=60)
    assert data["format"] == "jpg"
    with PIL.Image.open(data["pages"][0]) as im:
        assert round(im.info["dpi"][0]) == 72  # as phone cameras write
    box = pdf_media_boxes(data["pdf"])[0]
    assert abs(box[2] - a4[0]) < 3  # the photo spans the paper width

    data = api.write_files("你好", out=str(tmp_path / "fax"), effect="fax",
                           seed=1, **FAST)
    assert data["format"] == "png"  # bilevel: no JPEG in the chain
    assert data["pages"][0].endswith(".png")


def test_explicit_format_and_extension_win(tmp_path):
    data = api.write_files("你好", out=str(tmp_path / "a"), fmt="png",
                           seed=1, **FAST)
    assert data["format"] == "png" and data["pages"][0].endswith(".png")
    data = api.write_files("你好", out=str(tmp_path / "b" / "page.webp"),
                           seed=1, **FAST)
    assert data["format"] == "webp"


def test_preview_files(tmp_path):
    data = api.write_files(TEXT, out=str(tmp_path / "out"), preview=True,
                           seed=1, **FAST)
    preview = data["preview"]
    assert os.path.dirname(preview["page"]) != str(tmp_path / "out")
    with PIL.Image.open(preview["page"]) as im:
        assert im.format == "JPEG" and max(im.size) <= 1600
    x0, y0, x1, y1 = preview["detail_box"]
    with PIL.Image.open(preview["detail"]) as im:
        assert im.size == (x1 - x0, y1 - y0)
    assert sorted(os.listdir(str(tmp_path / "out"))) == ["page001.jpg"]


def test_detail_box_finds_the_writing():
    page = PIL.Image.new("RGB", (2400, 3400), (246, 244, 238))
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype(FONT, 80)
    draw = ImageDraw.Draw(page)
    for row in range(3):
        draw.text((1300, 2300 + row * 110), "床前明月光疑是地上霜", font=font,
                  fill=(30, 40, 80))
    draw.rectangle([0, 0, 2399, 40], fill=(60, 60, 60))  # scanner lid
    x0, y0, x1, y1 = api._detail_box(page, 1024, 768)
    assert (x1 - x0, y1 - y0) == (1024, 768)
    assert x0 <= 1600 <= x1 and y0 <= 2400 <= y1


def test_hand_coverage_and_warning(tmp_path):
    from PIL import ImageDraw, ImageFont
    from handright.hand import HandProfile
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    font = ImageFont.truetype(FONT, 200)
    for ch in "你好":
        cell = PIL.Image.new("L", (256, 256), 255)
        ImageDraw.Draw(cell).text((28, 20), ch, font=font, fill=0)
        profile.add_cell(ch, cell, source="test")
    result = api.write("你好世界你好", hand=profile.path, seed=1, **FAST)
    sources = result.settings["hand_sources"]
    assert set(sources["chars"]["hand"]) == set("你好")
    assert "世" in sources["chars"]["font"] + sources["chars"]["synthesized"]
    data = result.to_dict()
    assert 0 < data["hand_coverage"]["own_share"] < 1
    if sources["chars"]["font"]:
        assert any("not in the handwriting profile" in w
                   for w in result.warnings)
    json.dumps(data)
    plain = api.write("你好", seed=1, **FAST).to_dict()
    assert "hand_coverage" not in plain


def test_paper_bug_is_not_blamed_on_the_caller(monkeypatch):
    from handright import paper as _paper

    def broken(*args, **kwargs):
        raise TypeError("make() got an unexpected keyword argument 'x'")
    monkeypatch.setattr(_paper, "make", broken)
    with pytest.raises(TypeError):
        api.write("你好", **FAST)
    with pytest.raises(api.OptionError):
        api.write("你好", paper_options={"texture": 0.5}, **FAST)


def test_options_defaults_and_font_use():
    from handright import fontfinder
    opts = api.options(refresh=True)
    assert opts["defaults"]["effect"] == "auto"
    assert opts["defaults"]["format"] == "auto"
    names = [e["name"] for e in opts["effects"]]
    if names:
        assert names[:2] == ["auto", "none"] and "print-scan" in names
    for f in opts["fonts"][:10]:
        found = fontfinder.find_font(f["use"]) if not os.path.isfile(
            f["use"].split("#")[0]) else None
        if found is not None:
            assert (os.path.realpath(found.path), found.index) == \
                (os.path.realpath(f["path"]), f["index"])
    assert opts["default_font"]["use"]


# -- JPEG like the capture, Python names, hand paths --------------------------
def test_estimate_jpeg_quality():
    import io
    import numpy as np
    rng = np.random.default_rng(0)
    base = np.clip(rng.normal(200, 25, (240, 320, 3)), 0, 255)
    base[60:180, 80:240] = (30, 40, 90)  # "ink"
    image = PIL.Image.fromarray(base.astype(np.uint8))
    for q in (62, 75, 86, 93):
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=q, subsampling=2)
        buf.seek(0)
        with PIL.Image.open(buf) as decoded:
            assert api._estimate_jpeg_quality(decoded.convert("RGB")) == q
    flat = PIL.Image.new("RGB", (64, 64), "white")
    assert api._estimate_jpeg_quality(flat) is None  # nothing to measure
    assert api._table_quality(api._IJG_LUMA) == 50


@pytest.mark.parametrize("effect", ["scan", "phone-wechat", "photocopy"])
def test_jpeg_is_saved_like_the_capture(tmp_path, monkeypatch, effect):
    """No second compression with other tables: the file has the capture's
    own quality and 4:2:0 chroma (FX7, 'capture last, and once')."""
    effects = pytest.importorskip("handright.effects")
    from PIL import JpegImagePlugin
    used = []
    jpeg = effects._jpeg

    def record(img, quality):
        used.append(quality)
        return jpeg(img, quality)
    monkeypatch.setattr(effects, "_jpeg", record)
    data = api.write_files(TEXT, out=str(tmp_path), effect=effect, seed=3,
                           dpi=100, size="105x148", pdf=True)
    assert data["format"] == "jpg" and used
    with PIL.Image.open(data["pages"][0]) as im:
        assert api._table_quality(im.quantization[0]) == used[-1]
        if im.mode == "RGB":
            assert JpegImagePlugin.get_sampling(im) == 2  # 4:2:0
    assert pdf_pages(data["pdf"]) == 1


def test_background_jpeg_keeps_its_encoding(tmp_path):
    import numpy as np
    from PIL import JpegImagePlugin
    rng = np.random.default_rng(1)
    paper = np.clip(rng.normal(232, 5, (500, 380, 3)), 0, 255)
    path = str(tmp_path / "IMG_2041.jpg")
    PIL.Image.fromarray(paper.astype(np.uint8)).save(path, "JPEG",
                                                     quality=83)
    data = api.write_files("你好世界", out=str(tmp_path / "out"),
                           background=path, seed=1, pdf=True)
    assert data["effect"] is None and data["format"] == "jpg"
    with PIL.Image.open(path) as src, PIL.Image.open(data["pages"][0]) as im:
        assert im.quantization == src.quantization
        assert JpegImagePlugin.get_sampling(im) == \
            JpegImagePlugin.get_sampling(src)
        assert round(im.info["dpi"][0]) == 72  # no density: a camera's
    png = PIL.Image.new("RGB", (380, 500), (240, 238, 230))
    png_path = str(tmp_path / "bg.png")
    png.save(png_path)
    data = api.write_files("你好", out=str(tmp_path / "png"),
                           background=png_path, seed=1)
    assert data["format"] == "png"


def test_auto_effect_on_a_background_explains_effect_options():
    bg = PIL.Image.new("RGB", (400, 300), (250, 248, 240))
    with pytest.raises(api.OptionError) as info:
        api.write("你好", background=bg, effect_options={"age": 0.3})
    assert "auto" in str(info.value) and "phone" in info.value.hint
    result = api.write("你好", background=bg, effect_strength=1.5, dpi=72)
    assert any("effect_strength is ignored" in w for w in result.warnings)
    result = api.write("你好", background=bg, effect="scan",
                       effect_options={"age": 0.3}, seed=1, dpi=72)
    assert result.settings["effect"] == "scan"


def test_cli_and_mcp_names_in_python(tmp_path):
    data = api.write_files("你好", output_dir=str(tmp_path / "o"),
                           format="png", seed=1, **FAST)
    assert data["format"] == "png"
    assert data["pages"][0].startswith(str(tmp_path / "o"))
    with pytest.raises(api.OptionError) as info:
        api.write("你好", format="jpg", **FAST)
    assert "saving option" in str(info.value)
    assert "write_files" in info.value.hint
    with pytest.raises(api.OptionError) as info:
        api.write("你好", paper_opt={"edge": "torn"}, **FAST)
    assert "paper_options" in str(info.value)
    with pytest.raises(api.OptionError):
        api.write_files("你好", out=str(tmp_path / "a"), fmt="png",
                        format="jpg", **FAST)


def test_hand_path_expands_home(tmp_path, monkeypatch):
    from handright.hand import HandProfile
    monkeypatch.setenv("HOME", str(tmp_path))
    HandProfile(str(tmp_path / "my-hand"), create=True)
    result = api.write("明月", hand="~/my-hand", seed=1, **FAST)
    assert result.settings["hand"] == str(tmp_path / "my-hand")
    from handright import cli
    assert any(cli._hand_prog() + " plan" in w for w in result.warnings)

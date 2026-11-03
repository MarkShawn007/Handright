# coding: utf-8
import json
import re

import numpy as np
import PIL.Image
import pytest

from handright.hand import HandProfile
from handright.hand import sheet as sheet_mod
from handright.hand.ingest import detect_markers, identify_sheet, \
    read_sheet_id
from handright.hand.sheet import (ALPHABET, ID_LENGTH, Sheet, cell_box,
                                  check_symbol, decode_sheet_id,
                                  encode_sheet_id, load_manifests,
                                  make_sheet, normalize_sheet_id,
                                  save_sheets)
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                         "Font-Simplified Chinese Fonts.ttf")
CHARS = "永和九年岁在癸丑暮春之初会于稽山阴兰亭修禊事也群贤毕至少长咸集"


def test_sheet_id_roundtrip():
    ids = encode_sheet_id("3f2a9k")
    assert len(ids) == ID_LENGTH + 1
    assert all(4 <= i < 4 + len(ALPHABET) for i in ids)
    assert decode_sheet_id(ids) == "3f2a9k"
    # A wrong check symbol, a missing marker or a corner id is rejected.
    bad = list(ids)
    bad[-1] = 4 + (ALPHABET.index(check_symbol("3f2a9k")) + 1) % 32
    assert decode_sheet_id(bad) is None
    assert decode_sheet_id(ids[:-1] + [None]) is None
    assert decode_sheet_id([0] + ids[1:]) is None
    assert decode_sheet_id(ids[:-1]) is None
    # Crockford look-alikes and case are normalised.
    assert normalize_sheet_id("3F2A9K") == "3f2a9k"
    assert normalize_sheet_id("o1lIab") == "0111ab"
    for bad_id in ("abc", "abcdefg", "abcdu!"):
        with pytest.raises(ValueError):
            normalize_sheet_id(bad_id)


def test_pages_manifest_and_profile(tmp_path):
    profile = HandProfile(tmp_path / "hand", create=True)
    chars = (CHARS * 4)[:100]
    sheets = make_sheet(profile, chars, page="A4", dpi=150, label_font=FONT,
                        title="测试")
    assert len(sheets) == 2
    first, second = sheets
    assert first.image.size == (1240, 1754)  # A4 at 150 dpi
    assert first.sheet_id != second.sheet_id
    grid = first.manifest["grid"]
    assert (grid["cols"], grid["rows"]) == (8, 8)
    assert len(first.manifest["cells"]) == 64
    assert len(second.manifest["cells"]) == 36
    assert first.chars + second.chars == list(chars)
    for s in sheets:
        assert normalize_sheet_id(s.sheet_id) == s.sheet_id
        m = json.loads(json.dumps(s.manifest))  # JSON-serialisable
        assert m == s.manifest
        assert m["page_count"] == 2
        w, h = m["page"]["width"], m["page"]["height"]
        for row, col, _ in m["cells"]:
            x0, y0, x1, y1 = cell_box(m, row, col)
            assert 0 < x0 < x1 < w and 0 < y0 - grid["label_height"]
            assert y1 < h
    # Registered in the profile, which survives a reload.
    again = HandProfile(profile.path)
    assert set(again.sheets) == {first.sheet_id, second.sheet_id}
    assert again.sheets[first.sheet_id]["cells"][0] == [0, 0, CHARS[0]]


def test_given_sheet_id_and_repeats():
    sheets = make_sheet(None, "永和", repeats=3, dpi=100, label_font=FONT,
                        sheet_id="ab12cd")
    assert len(sheets) == 1
    assert sheets[0].sheet_id == "ab12cd"
    assert sheets[0].chars == list("永永永和和和")
    assert [c[:2] for c in sheets[0].manifest["cells"][:3]] == \
        [[0, 0], [0, 1], [0, 2]]
    many = make_sheet(None, CHARS * 3, dpi=100, label_font=FONT,
                      sheet_id="ab12cd")
    ids = [s.sheet_id for s in many]
    assert ids[0] == "ab12cd" and len(set(ids)) == len(ids) > 1
    assert ids == [s.sheet_id for s in make_sheet(
        None, CHARS * 3, dpi=100, label_font=FONT, sheet_id="ab12cd")]


def test_writing_area_has_only_grid_colours():
    """Reference labels sit above the cells, never in the writing area."""
    sheet = make_sheet(None, CHARS, dpi=150, label_font=FONT)[0]
    rgb = np.asarray(sheet.image).astype(int)
    m = sheet.manifest
    for row, col, _ in m["cells"]:
        x0, y0, x1, y1 = cell_box(m, row, col)
        cell = rgb[y0:y1, x0:x1]
        assert cell[..., 0].min() >= 235  # white or light red, no grey ink
        strip = rgb[y0 - m["grid"]["label_height"]:y0 - 2, x0:x1]
        assert strip.min() < 160  # the grey label is printed above


def test_markers_and_id_read_from_clean_sheet():
    sheet = make_sheet(None, CHARS, dpi=200, label_font=FONT)[0]
    markers = detect_markers(sheet.image)
    ids = sorted(m.id for m in markers)
    assert ids[:4] == [0, 1, 2, 3]
    assert len(markers) == 4 + 2 * (ID_LENGTH + 1)
    assert read_sheet_id(markers) == sheet.sheet_id
    assert identify_sheet(sheet.image)["sheet_id"] == sheet.sheet_id
    # Either id strip alone is enough.
    for strip in ("top", "bottom"):
        image = sheet.image.copy()
        for mid, x0, y0, x1, y1, where, _ in sheet.manifest["markers"]["ids"]:
            if where == strip:
                image.paste((255, 255, 255), (x0 - 4, y0 - 4, x1 + 4, y1 + 4))
        assert identify_sheet(image)["sheet_id"] == sheet.sheet_id


def test_save_pdf_and_pngs(tmp_path):
    sheets = make_sheet(None, CHARS * 5, dpi=100, label_font=FONT)
    assert len(sheets) == 3
    pdf = save_sheets(sheets, tmp_path / "sheets.pdf")
    assert pdf == [str(tmp_path / "sheets.pdf")]
    data = open(pdf[0], "rb").read()
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", data)) == 3
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", data)
    assert abs(float(box.group(1)) - 595.3) < 2  # A4 in points
    assert abs(float(box.group(2)) - 841.9) < 2
    pngs = save_sheets(sheets, tmp_path / "out" / "sheet.png",
                       manifest_json=True)
    assert [p.rsplit("/", 1)[-1] for p in pngs] == [
        "sheet-1.png", "sheet-2.png", "sheet-3.png", "sheet.json"]
    with PIL.Image.open(pngs[0]) as im:
        assert im.size == sheets[0].image.size
    manifests = load_manifests(pngs[-1])
    assert [m["sheet_id"] for m in manifests] == \
        [s.sheet_id for s in sheets]
    one = sheets[0].save(tmp_path / "single.png")
    assert one.endswith("single.png")
    with pytest.raises(ValueError):
        save_sheets(sheets, tmp_path / "sheet.doc")


def test_without_cjk_font_labels_fall_back(monkeypatch):
    monkeypatch.setattr(sheet_mod, "find_label_font", lambda font=None: None)
    sheet = make_sheet(None, "永和", dpi=100, guides="cross")[0]
    m = sheet.manifest
    x0, y0, x1, _ = cell_box(m, 0, 0)
    strip = np.asarray(sheet.image)[y0 - m["grid"]["label_height"]:y0,
                                    x0:x1]
    assert strip.min() < 200  # "U+6C38" printed instead of the char


def test_layout_options():
    sheet = make_sheet(None, CHARS, cols=10, rows=4, dpi=100,
                       label_font=FONT, guides="none")[0]
    grid = sheet.manifest["grid"]
    assert grid["cols"] == 10 and grid["cell_mm"] < 20
    assert len(sheet.manifest["cells"]) == 31
    a5 = make_sheet(None, CHARS, page="A5", dpi=100, label_font=FONT)
    assert a5[0].image.size == (583, 827)
    assert sum(len(s.manifest["cells"]) for s in a5) == len(CHARS)
    big = make_sheet(None, "永", cell_mm=30, dpi=100, label_font=FONT)[0]
    assert big.manifest["grid"]["cols"] < 8
    with pytest.raises(ValueError):
        make_sheet(None, "永", guides="dots")
    with pytest.raises(ValueError):
        make_sheet(None, " \n")
    with pytest.raises(ValueError):
        make_sheet(None, ["永和"])
    with pytest.raises(ValueError):
        make_sheet(None, "永", page="A9")
    assert isinstance(big, Sheet) and "cells=1" in repr(big)


def test_only_writable_characters_get_cells():
    text = "永︀á豈 ‍字\U000E0100\n"
    assert sheet_mod.writable_chars(text) == ["永", "á", "豈", "字"]
    sheet = make_sheet(None, text, dpi=100, label_font=FONT)[0]
    assert sheet.chars == ["永", "á", "豈", "字"]
    assert not sheet_mod.writable("\ud800")
    assert not sheet_mod.writable("́")
    with pytest.raises(ValueError):
        make_sheet(None, "︀́")


def test_punctuation_cells_show_where_the_mark_goes():
    """A comma written in the middle of its cell would float in the
    middle of a line, so the cell shows a small dashed box low-left (and
    upper-right for an opening quote); hanzi cells get no box."""
    sheet = make_sheet(None, "，“永", dpi=150, label_font=FONT,
                       guides="none")[0]
    rgb = np.asarray(sheet.image).astype(int)
    m = sheet.manifest
    inset = m["grid"]["inset"]

    def tinted(col, fx0, fy0, fx1, fy1) -> int:
        x0, y0, x1, y1 = cell_box(m, 0, col)
        side = (x1 - x0) - 2 * inset
        a, b = x0 + inset, y0 + inset
        area = rgb[b + int(fy0 * side):b + int(fy1 * side),
                   a + int(fx0 * side):a + int(fx1 * side)]
        return int((area[..., 0] - area[..., 2] > 20).sum())

    assert tinted(0, 0, 0.55, 0.55, 1) > 0 and tinted(0, 0.5, 0, 1, 0.5) == 0
    assert tinted(1, 0.5, 0, 1, 0.5) > 0 and tinted(1, 0, 0.5, 0.5, 1) == 0
    assert tinted(2, 0, 0, 1, 1) == 0
    assert m["cells"][0][2] in sheet_mod.PUNCT_BOXES


def test_sheet_id_of_another_sheet_is_refused(tmp_path):
    """Reusing an id would make photos of the earlier page decode to the
    new manifest and file every glyph under the wrong character."""
    profile = HandProfile(tmp_path / "hand", create=True)
    make_sheet(profile, "永和九", dpi=100, label_font=FONT, sheet_id="abc123")
    with pytest.raises(ValueError) as e:
        make_sheet(profile, "癸丑暮", dpi=100, label_font=FONT,
                   sheet_id="abc123")
    assert "abc123" in str(e.value) and "永和九" in str(e.value)
    assert HandProfile(profile.path).sheets["abc123"]["cells"] == [
        [0, 0, "永"], [0, 1, "和"], [0, 2, "九"]]
    # printing the same page again is fine, and keeps every page's id
    again = make_sheet(profile, "永和九", dpi=100, label_font=FONT,
                       sheet_id="abc123")
    assert again[0].sheet_id == "abc123"
    first = make_sheet(profile, CHARS * 3, dpi=100, label_font=FONT,
                       sheet_id="xyz789")
    reprint = make_sheet(profile, CHARS * 3, dpi=100, label_font=FONT,
                         sheet_id="xyz789")
    assert [s.sheet_id for s in reprint] == [s.sheet_id for s in first]
    other = make_sheet(profile, CHARS[::-1] * 3, dpi=100, label_font=FONT,
                       sheet_id="xyz788")
    taken = {s.sheet_id for s in first}
    assert not taken & {s.sheet_id for s in other}

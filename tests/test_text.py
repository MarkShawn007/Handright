# coding: utf-8
import pytest

from handright import _text
from handright._text import (BOUNDARY, CHAR, NEWLINE, PAGEBREAK, SPACE, WORD,
                             Token, tokenize)


def C(text: str) -> Token:
    return Token(CHAR, text)


def W(text: str) -> Token:
    return Token(WORD, text)


def S(text: str = " ") -> Token:
    return Token(SPACE, text)


def test_empty():
    assert tokenize("") == []


def test_cjk_chars_are_single_tokens():
    assert tokenize("中文字") == [C("中"), C("文"), C("字")]


def test_kana_and_hangul_are_single_tokens():
    assert tokenize("かな한글") == [C("か"), C("な"), C("한"), C("글")]


def test_latin_words():
    assert tokenize("hello world") == [W("hello"), S(), W("world")]


@pytest.mark.parametrize("word", [
    "it's", "don’t", "well-known", "x‐ray", "e.g", "U.S.A", "3.14",
    "v1.2.3", "abc123", "café", "naïve", "é",
])
def test_joined_words(word):
    assert tokenize(word) == [W(word)]


@pytest.mark.parametrize("text, expected", [
    ("e.g.", [W("e.g"), C(".")]),
    ("end.", [W("end"), C(".")]),
    ("don't.", [W("don't"), C(".")]),
    ("'quoted'", [C("'"), W("quoted"), C("'")]),
    ("-dash", [C("-"), W("dash")]),
    ("dash-", [W("dash"), C("-")]),
    ("a--b", [W("a"), C("-"), C("-"), W("b")]),
    ("a- b", [W("a"), C("-"), S(), W("b")]),
    ("...abc", [C("."), C("."), C("."), W("abc")]),
    ("2024年", [W("2024"), C("年")]),
    ("中文abc中", [C("中"), C("文"), W("abc"), C("中")]),
    ("Hello，世界！", [W("Hello"), C("，"), C("世"), C("界"), C("！")]),
    ("(a)", [C("("), W("a"), C(")")]),
    ("“好”", [C("“"), C("好"), C("”")]),
])
def test_words_and_punctuation(text, expected):
    assert tokenize(text) == expected


# breakable blanks only: the no-break spaces (U+00A0, U+2007, U+202F) must
# never give the layout a place to break, see test_layout's
# test_no_break_space_never_breaks_a_line
@pytest.mark.parametrize("space", [
    " ", "\t", "\u3000", "\u2002", "\u2009", "\u205f",
])
def test_spaces(space):
    assert tokenize("a" + space + "b") == [W("a"), S(space), W("b")]


def test_every_space_is_its_own_token():
    assert tokenize("a  \t b") == [W("a"), S(), S(), S("\t"), S(), W("b")]


@pytest.mark.parametrize("separator", [
    "\n", "\r", "\r\n", "\u2028", "\u2029",
])
def test_line_separators(separator):
    assert tokenize("中" + separator + "文") == [C("中"), Token(NEWLINE, "\n"),
                                                C("文")]


def test_crlf_is_one_newline():
    assert [t.kind for t in tokenize("\r\n\r\n")] == [NEWLINE, NEWLINE]


def test_form_feed_is_page_break():
    assert tokenize("中\f文") == [C("中"), Token(PAGEBREAK, "\f"), C("文")]


def test_zero_width_space_marks_a_word_boundary():
    # U+200B draws nothing but tells the layout where a word ends
    tokens = tokenize("中\u200b文")
    assert [t.kind for t in tokens] == [CHAR, BOUNDARY, CHAR]
    assert "".join(t.text for t in tokens if t.kind == CHAR) == "中文"


@pytest.mark.parametrize("invisible", [
    "\u200c", "\u200d", "\u2060", "\ufeff", "\xad", "\x07", "\x00",
])
def test_invisible_chars_are_dropped(invisible):
    assert tokenize("中" + invisible + "文") == [C("中"), C("文")]
    # whether the word may break there (U+200B: yes, U+2060: never) is the
    # layout's business, see test_layout; a joiner may stay in its word
    tokens = tokenize("ab" + invisible + "cd")
    assert all(t.kind == WORD for t in tokens)
    assert "".join(t.text for t in tokens).replace(invisible, "") == "abcd"


def test_normalize():
    assert _text.normalize("a\r\nb\rc\nd\u2028e\u2029f") == "a\nb\nc\nd\ne\nf"
    assert _text.normalize("\f\t") == "\f\t"


@pytest.mark.parametrize("char", [
    "中", "，", "。", "「", "あ", "ア", "ｱ", "한", "\U00020000", "\u3000",
])
def test_is_cjk(char):
    assert _text.is_cjk(char)


@pytest.mark.parametrize("char", ["a", "Z", "1", ",", " ", "é", "-", "—"])
def test_is_not_cjk(char):
    assert not _text.is_cjk(char)


def test_is_word_char():
    for char in "aZ09éßЖ":
        assert _text.is_word_char(char), char
    for char in "中，, -'.\t":
        assert not _text.is_word_char(char), char


def test_iter_visible_chars():
    text = "中 文\n\tab\u200b，\f。"
    assert "".join(_text.iter_visible_chars(text)) == "中文ab，。"


def test_vertical_forms_are_presentation_forms():
    for char, form in _text.VERTICAL_FORMS.items():
        assert len(char) == 1 and len(form) == 1
        assert 0xFE10 <= ord(form) <= 0xFE4F, (char, form)


@pytest.mark.parametrize("run", ["感冒发", "今天上午去医院", "五", "一二三四五"])
def test_word_pairs_keep_every_char(run, monkeypatch):
    monkeypatch.setattr(_text, "_jieba", lambda: None)  # the heuristic
    words = _text._words(run)
    assert "".join(words) == run
    assert all(words)
    marked = _text.mark_words([C(c) for c in run])
    assert "".join(t.text for t in marked if t.kind == CHAR) == run

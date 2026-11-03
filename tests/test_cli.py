# coding: utf-8
"""The handright command line."""
import json
import os
import subprocess
import sys

import pytest

from handright import api, cli
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                "Font-Simplified Chinese Fonts.ttf")
ROOT = os.path.dirname(abs_path())
FAST = ["--dpi", "60", "--size", "A5"]


@pytest.fixture(scope="session")
def font_home(tmp_path_factory):
    return tmp_path_factory.mktemp("handright-home")


@pytest.fixture(autouse=True)
def test_font(monkeypatch, font_home):
    monkeypatch.setenv("HANDRIGHT_FONT", FONT)
    monkeypatch.setenv("HANDRIGHT_DATA_DIR", str(font_home / "data"))
    monkeypatch.setenv("HANDRIGHT_CACHE_DIR", str(font_home / "cache"))


def run_json(capsys, argv, code=0):
    assert cli.main(argv) == code
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 1, out  # exactly one JSON object
    return json.loads(lines[0])


def run_subprocess(args, stdin=None):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep
               + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "handright"] + args,
                          input=stdin, capture_output=True, cwd=ROOT,
                          env=env, timeout=300)


def test_positional_text_json(tmp_path, capsys):
    data = run_json(capsys, ["床前明月光", "-o", str(tmp_path), "--json",
                             "--seed", "5"] + FAST)
    assert data["ok"] is True
    assert data["seed"] == 5
    assert data["page_count"] == len(data["pages"]) == 1
    assert os.path.isfile(data["pages"][0])
    assert data["font"] == os.path.abspath(FONT)
    assert data["pdf"] is None


def test_several_words_are_joined(tmp_path, capsys):
    data = run_json(capsys, ["床前", "明月光", "-o", str(tmp_path),
                             "--json"] + FAST)
    assert data["settings"]["text_length"] == len("床前 明月光")


def test_explicit_render_subcommand(tmp_path, capsys):
    data = run_json(capsys, ["render", "你好", "-o", str(tmp_path),
                             "--json"] + FAST)
    assert data["ok"]


def test_file_input_and_pdf(tmp_path, capsys):
    essay = tmp_path / "essay.txt"
    essay.write_text("　　春眠不觉晓，处处闻啼鸟。\n夜来风雨声，花落知多少。",
                     encoding="utf-8")
    out = tmp_path / "out"
    data = run_json(capsys, ["-f", str(essay), "-o", str(out), "--pdf",
                             "--json"] + FAST)
    assert data["pdf"] == str(out / "handwriting.pdf")
    assert os.path.isfile(data["pdf"])


def test_gb18030_file(tmp_path, capsys):
    essay = tmp_path / "gbk.txt"
    essay.write_bytes("你好世界".encode("gb18030"))
    data = run_json(capsys, ["-f", str(essay), "-o", str(tmp_path / "o"),
                             "--json"] + FAST)
    assert data["settings"]["text_length"] == 4


def test_pdf_flag_keeps_following_text(tmp_path, capsys):
    data = run_json(capsys, ["--pdf", "你好", "-o", str(tmp_path),
                             "--json"] + FAST)
    assert data["settings"]["text_length"] == 2
    assert data["pdf"].endswith("handwriting.pdf")


def test_pdf_flag_with_path(tmp_path, capsys):
    target = tmp_path / "doc.pdf"
    data = run_json(capsys, ["你好", "--pdf", str(target), "-o",
                             str(tmp_path / "png"), "--json"] + FAST)
    assert data["pdf"] == str(target) and target.is_file()


def test_human_output_prints_paths(tmp_path, capsys):
    assert cli.main(["你好", "-o", str(tmp_path), "-q"] + FAST) == 0
    captured = capsys.readouterr()
    paths = captured.out.split()
    assert paths and all(os.path.isfile(p) for p in paths)
    assert captured.err == ""  # --quiet


def test_stdin_dash_subprocess(tmp_path):
    proc = run_subprocess(["-", "-o", str(tmp_path), "--json"] + FAST,
                          stdin="春眠不觉晓\n".encode("utf-8"))
    assert proc.returncode == 0, proc.stderr.decode()
    data = json.loads(proc.stdout.decode("utf-8"))
    assert data["ok"] and os.path.isfile(data["pages"][0])
    assert data["settings"]["text_length"] == len("春眠不觉晓\n")


def test_python_m_handright_version():
    proc = run_subprocess(["--version"])
    assert proc.returncode == 0
    assert proc.stdout.decode().startswith("handright ")


def test_set_coercion():
    args = cli.build_parser().parse_args([
        "render", "x", "--set", "slant=0.1", "--set", "grid_cell=[90,90]",
        "--set", "vertical=true", "--set", "persona=小明",
        "--set", "font_size=50", "--set", "procedural_punctuation=false",
        "--set", "fill=#112233", "--paper-opt", "edge=torn",
        "--effect-opt", "jpeg_quality=80"])
    kwargs = cli.render_kwargs(args)
    assert kwargs["slant"] == 0.1 and isinstance(kwargs["slant"], float)
    assert kwargs["grid_cell"] == [90, 90]
    assert kwargs["vertical"] is True
    assert kwargs["persona"] == "小明"
    assert kwargs["font_size"] == 50
    assert kwargs["procedural_punctuation"] is False
    assert kwargs["ink"] == "#112233"
    assert kwargs["paper_options"] == {"edge": "torn"}
    assert kwargs["effect_options"] == {"jpeg_quality": 80}


def test_set_values_reach_the_template(tmp_path, capsys):
    data = run_json(capsys, ["你好", "-o", str(tmp_path), "--json",
                             "--set", "line_spacing=40",
                             "--set", "slant=0.1"] + FAST)
    assert data["settings"]["template_overrides"] == {"line_spacing": 40,
                                                      "slant": 0.1}


def test_schema_json(capsys):
    data = run_json(capsys, ["schema", "--json"])
    flags = {o.get("flag") for o in data["render_options"]}
    assert {"--out", "--file", "--font", "--paper", "--effect", "--seed",
            "--set", "--pdf", "--json", "--jobs", "--hand"} <= flags
    assert "slant" in data["template_parameters"]
    assert "lined" in data["presets"]["papers"]
    assert data["exit_codes"]["2"].startswith("usage")
    assert set(data["commands"]) >= {"render", "fonts", "schema", "doctor",
                                     "mcp", "hand"}
    assert data["default_command"] == "render"


@pytest.mark.parametrize("argv, needle", [
    (["x", "--style", "mesy"], "did you mean 'messy'"),
    (["x", "--paper", "nope"], "unknown paper"),
    (["x", "--bogus"], "unrecognized arguments"),
    (["x", "--set", "novalue"], "KEY=VALUE"),
    (["x", "--set", "no_such_param=1"], "unknown option"),
    (["x", "--orientation", "diagonal"], "invalid choice"),
    (["--json"], "no text"),
    (["-f", "/no/such/file.txt"], "can not read"),
])
def test_usage_errors_exit_2_with_json(argv, needle, capsys):
    data = run_json(capsys, argv + ["--json"], code=2)
    assert data["ok"] is False
    assert needle in data["error"]
    assert data["hint"]
    assert data["exit_code"] == 2


def test_runtime_error_exit_1(monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(api, "write_files", boom)
    data = run_json(capsys, ["x", "--json"], code=1)
    assert data == {"ok": False, "error": "disk on fire",
                    "hint": data["hint"], "type": "RuntimeError",
                    "exit_code": 1}


def test_error_without_json_goes_to_stderr(capsys):
    assert cli.main(["x", "--style", "mesy"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err and "hint:" in captured.err


def test_no_arguments_prints_help(capsys):
    assert cli.main([]) == 2
    assert "usage:" in capsys.readouterr().err


def test_help_exits_0(capsys):
    assert cli.main(["--help"]) == 0
    assert "render" in capsys.readouterr().out


@pytest.mark.parametrize("command, key", [
    ("fonts", "fonts"), ("papers", "papers"), ("styles", "styles"),
    ("inks", "inks"), ("pens", "pens")])
def test_listing_commands_json(command, key, capsys):
    data = run_json(capsys, [command, "--json"])
    assert data["ok"] is True and data[key]


def test_listing_commands_text(capsys):
    assert cli.main(["papers"]) == 0
    assert "manuscript-400" in capsys.readouterr().out
    assert cli.main(["fonts"]) == 0
    assert os.path.abspath(FONT) in capsys.readouterr().out


def test_effects_command(capsys):
    pytest.importorskip("handright.effects")
    data = run_json(capsys, ["effects", "--json"])
    names = [e["name"] for e in data["effects"]]
    assert "scan" in names
    assert "parameters" in data


def test_fonts_fetch_unknown_name(capsys):
    data = run_json(capsys, ["fonts", "--fetch", "no-such-font", "--json"],
                    code=2)
    assert "lxgw-wenkai" in data["hint"]


def test_doctor_json(capsys):
    data = run_json(capsys, ["doctor", "--json"])
    assert data["ok"] is True
    assert data["default_font"]["path"] == os.path.abspath(FONT)


def test_hand_delegates_or_explains(capsys):
    code = cli.main(["hand", "--help"])
    captured = capsys.readouterr()
    try:
        import handright.hand.cli  # noqa: F401
    except ImportError:
        assert code == 1
        assert "unavailable" in captured.err
    else:
        assert code == 0


# -- agent defaults and the hand group ----------------------------------------
def test_default_is_a_scanned_jpeg(tmp_path, capsys):
    pytest.importorskip("handright.effects")
    data = run_json(capsys, ["你好", "-o", str(tmp_path / "a"), "--json",
                             "--seed", "1"] + FAST)
    assert data["effect"] == "print-scan"
    assert data["format"] == "jpg" and data["pages"][0].endswith(".jpg")
    data = run_json(capsys, ["你好", "-o", str(tmp_path / "b"), "--json",
                             "--effect", "none", "--seed", "1"] + FAST)
    assert data["effect"] is None
    assert data["format"] == "png" and data["pages"][0].endswith(".png")
    data = run_json(capsys, ["你好", "-o", str(tmp_path / "c"), "--json",
                             "--format", "png"] + FAST)
    assert data["pages"][0].endswith(".png")


def test_preview_flag(tmp_path, capsys):
    data = run_json(capsys, ["你好", "-o", str(tmp_path), "--json",
                             "--preview"] + FAST)
    assert os.path.isfile(data["preview"]["page"])
    assert os.path.isfile(data["preview"]["detail"])
    assert len(os.listdir(str(tmp_path))) == 1  # only the page itself


def test_library_prints_stay_off_stdout(tmp_path, monkeypatch, capsys):
    real = api.write_files

    def chatty(*args, **kwargs):
        print("some library chatter")
        return real(*args, **kwargs)
    monkeypatch.setattr(api, "write_files", chatty)
    data = run_json(capsys, ["你好", "-o", str(tmp_path), "--json"] + FAST)
    assert data["ok"]
    monkeypatch.setattr(api, "write_files", chatty)
    assert cli.main(["你好", "-o", str(tmp_path), "-q"] + FAST) == 0
    out = capsys.readouterr().out
    assert "chatter" not in out and out.split()  # only the paths


def test_effects_list_auto_and_none(capsys):
    pytest.importorskip("handright.effects")
    data = run_json(capsys, ["effects", "--json"])
    names = [e["name"] for e in data["effects"]]
    assert names[:2] == ["auto", "none"] and "print-scan" in names


def test_schema_tells_agents_the_defaults(capsys):
    data = run_json(capsys, ["schema", "--json"])
    assert data["defaults"]["effect"] == "auto"
    assert "print-scan" in data["default_choices"]["effect"]
    assert data["recipes"]
    hand = data["commands"]["hand"]["commands"]
    assert {"init", "sheet", "ingest", "segment", "label", "plan",
            "render"} <= set(hand)
    assert hand["init"]["usage"].startswith("handright hand init")
    assert data["fonts"] and all("use" in f for f in data["fonts"])
    flags = {o.get("flag"): o for o in data["render_options"]}
    assert flags["--effect"]["default"] == "auto"
    assert flags["--format"]["default"] == "auto"
    assert "--preview" in flags


def _hand_json(capsys, argv, code=0):
    assert cli.main(argv) == code
    return json.loads(capsys.readouterr().out)


def test_hand_suggestions_use_this_command(tmp_path, capsys):
    pytest.importorskip("handright.hand.cli")
    data = _hand_json(capsys, ["hand", "init", str(tmp_path / "h"),
                               "--json"])
    assert data["ok"] and data["command"] == "hand init"
    assert data["next"]
    for line in data["next"]:
        assert "handright.hand " not in line
        assert line.startswith(cli._hand_prog() + " ")
    assert cli._hand_prog().endswith("-m handright hand")  # under pytest


def test_hand_without_a_command(capsys):
    pytest.importorskip("handright.hand.cli")
    data = _hand_json(capsys, ["hand", "--json"], code=2)
    assert data["ok"] is False and data["error"] == "missing command"
    assert "init" in data["commands"] and data["hint"]
    assert cli.main(["hand"]) == 2
    assert "init" in capsys.readouterr().err


def test_hand_usage_error_is_json(tmp_path, capsys):
    pytest.importorskip("handright.hand.cli")
    data = _hand_json(capsys, ["hand", "init", "--json"], code=2)
    assert data["ok"] is False and data["exit_code"] == 2
    data = _hand_json(capsys, ["hand", "stats", str(tmp_path / "none"),
                               "--json"], code=1)
    assert data["ok"] is False and "init" in data["hint"]


def test_hand_subprocess_console_name(tmp_path):
    proc = run_subprocess(["hand", "init", str(tmp_path / "h"), "--json"])
    assert proc.returncode == 0, proc.stderr.decode()
    data = json.loads(proc.stdout.decode("utf-8"))
    assert data["next"][0].startswith(sys.executable)


def test_backslash_n_in_text_breaks_the_line(tmp_path, capsys):
    data = run_json(capsys, ["第一行\\n第二行", "-o", str(tmp_path),
                             "--json", "--effect", "none"] + FAST)
    assert data["settings"]["text_length"] == len("第一行\n第二行")
    assert cli._unescape("a\\\\nb") == "a\\nb"  # escaped: kept literally
    assert cli._unescape("C:\\path") == "C:\\path"


# -- review round 2 -----------------------------------------------------------
def test_global_flags_before_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(str(tmp_path))
    data = run_json(capsys, ["--json", "fonts"])
    assert "fonts" in data and "pages" not in data
    data = run_json(capsys, ["--json", "schema"])
    assert data["name"] == "handright"
    assert cli.main(["-q", "--json", "papers"]) == 0
    assert "papers" in json.loads(capsys.readouterr().out)
    profile = str(tmp_path / "hand")
    data = _hand_json(capsys, ["--json", "hand", "init", profile])
    assert data["ok"] is True
    assert os.path.isfile(os.path.join(profile, "profile.json"))
    assert not os.path.exists(str(tmp_path / "handwriting"))  # no render


@pytest.mark.parametrize("word, command", [
    ("font", "fonts"), ("effect", "effects"), ("Papers", "papers"),
    ("doctr", "doctor")])
def test_guessed_command_is_not_written(word, command, tmp_path,
                                        monkeypatch, capsys):
    monkeypatch.chdir(str(tmp_path))
    data = run_json(capsys, [word, "--json"] + FAST, code=2)
    assert "did you mean '{}'".format(command) in data["error"]
    assert "handright render " + word in data["hint"]
    assert not os.path.exists(str(tmp_path / "handwriting"))


def test_render_writes_any_word_when_asked(tmp_path, capsys):
    data = run_json(capsys, ["render", "font", "-o", str(tmp_path / "a"),
                             "--json"] + FAST)
    assert data["settings"]["text_length"] == 4
    data = run_json(capsys, ["hello", "-o", str(tmp_path / "b"),
                             "--json"] + FAST)
    assert data["ok"] is True  # not close to a command


def test_help_command(capsys):
    data = run_json(capsys, ["help", "--json"])
    assert "fonts" in data["commands"] and "schema" in data["hint"]
    assert cli.main(["help", "fonts"]) == 0
    assert "--fetch" in capsys.readouterr().out


def test_unknown_flag_suggests_the_right_one(capsys):
    data = run_json(capsys, ["你好", "--efect", "scan", "--json"], code=2)
    assert "did you mean --effect" in data["error"]
    assert "handright render --help" in data["hint"]
    data = run_json(capsys, ["fonts", "--alll", "--json"], code=2)
    assert "--all" in data["error"] and "handright fonts" in data["hint"]


def test_json_survives_output_on_descriptor_1(tmp_path, monkeypatch,
                                              capfd):
    """C code and --jobs workers write to fd 1, not to sys.stdout."""
    real = api.write_files

    def noisy(*args, **kwargs):
        os.write(1, b"fd-level chatter\n")
        print("python chatter")
        return real(*args, **kwargs)
    monkeypatch.setattr(api, "write_files", noisy)
    assert cli.main(["你好", "-o", str(tmp_path), "--json"] + FAST) == 0
    out, err = capfd.readouterr()
    assert json.loads(out)["ok"] is True
    assert "fd-level chatter" in err and "python chatter" in err


def test_fonts_all_use_values_are_unique(capsys):
    fonts = run_json(capsys, ["fonts", "--all", "--json"])["fonts"]
    uses = [f["use"] for f in fonts]
    assert len(uses) == len(set(uses))

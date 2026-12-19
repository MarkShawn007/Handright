# coding: utf-8
"""The MCP server: JSON-RPC over stdio."""
import base64
import io
import json
import os
import subprocess
import sys

import PIL.Image
import pytest

from handright import mcp_server
from tests.util import abs_path

FONT = abs_path("fonts", "LXGWWenKai-Regular.ttf")
ROOT = os.path.dirname(abs_path())


@pytest.fixture(scope="session")
def font_home(tmp_path_factory):
    return tmp_path_factory.mktemp("handright-home")


@pytest.fixture(autouse=True)
def test_font(monkeypatch, font_home, tmp_path):
    monkeypatch.setenv("HANDRIGHT_FONT", FONT)
    monkeypatch.setenv("HANDRIGHT_DATA_DIR", str(font_home / "data"))
    monkeypatch.setenv("HANDRIGHT_CACHE_DIR", str(font_home / "cache"))
    monkeypatch.setenv("HANDRIGHT_OUTPUT_DIR", str(tmp_path / "mcp-out"))


class Client(object):
    """A minimal MCP client driving ``python -m handright mcp``."""

    def __init__(self) -> None:
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep
                   + os.environ.get("PYTHONPATH", ""))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "handright", "mcp"], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        self.next_id = 0

    def send(self, obj) -> None:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        self.proc.stdin.write(line.encode("utf-8"))
        self.proc.stdin.flush()

    def recv(self):
        line = self.proc.stdout.readline()
        assert line, self.proc.stderr.read().decode()
        return json.loads(line)

    def request(self, method, params=None):
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        reply = self.recv()
        assert reply["id"] == self.next_id
        return reply

    def close(self) -> int:
        self.proc.stdin.close()
        code = self.proc.wait(timeout=30)
        self.proc.stdout.close()
        self.proc.stderr.close()
        return code


@pytest.fixture
def client():
    c = Client()
    yield c
    if c.proc.poll() is None:
        c.close()


def initialize(client, version="2025-06-18"):
    reply = client.request("initialize", {
        "protocolVersion": version, "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1"}})
    client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return reply["result"]


def test_protocol_round_trip(client, tmp_path):
    result = initialize(client)
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "handright"
    assert "tools" in result["capabilities"]
    assert "handwrite" in result["instructions"]

    # the notification got no reply: the next reply answers the ping
    assert client.request("ping")["result"] == {}

    tools = client.request("tools/list")["result"]["tools"]
    by_name = {t["name"]: t for t in tools}
    assert {"handwrite", "list_options", "fetch_font"} <= set(by_name)
    schema = by_name["handwrite"]["inputSchema"]
    assert schema["type"] == "object"
    assert schema["required"] == ["text"]
    assert {"text", "output_dir", "font", "paper", "style", "ink", "pen",
            "effect", "seed", "pdf", "hand", "persona", "vertical",
            "layout", "font_size", "size", "typo_rate",
            "preview"} <= set(schema["properties"])
    assert by_name["handwrite"]["description"]

    out = tmp_path / "pages"
    reply = client.request("tools/call", {
        "name": "handwrite",
        "arguments": {"text": "床前明月光，疑是地上霜。", "output_dir": str(out),
                      "dpi": 60, "size": "A5", "seed": 7, "pdf": True}})
    result = reply["result"]
    assert result["isError"] is False
    kinds = [c["type"] for c in result["content"]]
    assert kinds == ["text", "image"]
    data = json.loads(result["content"][0]["text"])
    assert data["ok"] and data["seed"] == 7
    assert all(os.path.isfile(p) for p in data["pages"])
    assert os.path.isfile(data["pdf"])
    assert result["structuredContent"]["pages"] == data["pages"]
    image = result["content"][1]
    assert image["mimeType"] == "image/jpeg"
    preview = PIL.Image.open(io.BytesIO(base64.b64decode(image["data"])))
    assert preview.format == "JPEG"
    assert max(preview.size) <= 1024
    assert client.close() == 0


def test_errors(client):
    initialize(client)
    reply = client.request("tools/call", {"name": "no_such_tool",
                                          "arguments": {}})
    assert reply["error"]["code"] == -32602
    assert "handwrite" in reply["error"]["message"]

    reply = client.request("no/such/method")
    assert reply["error"]["code"] == -32601

    reply = client.request("tools/call", {"name": "handwrite",
                                          "arguments": "text"})
    assert reply["error"]["code"] == -32602  # not even an object

    # bad arguments are tool errors the model reads and fixes (SEP-1303)
    for arguments, needle in (({}, "text"), ({"text": "x", "colour": "red"},
                                              "colour"),
                              ({"text": "x", "dpi": "high"}, "dpi")):
        reply = client.request("tools/call", {"name": "handwrite",
                                              "arguments": arguments})
        result = reply["result"]
        assert result["isError"] is True
        data = json.loads(result["content"][0]["text"])
        assert data["ok"] is False and needle in data["error"]
        assert data["hint"]

    client.send("valid JSON, but not a request object")
    reply = client.recv()
    assert reply["id"] is None and reply["error"]["code"] == -32600

    client.proc.stdin.write(b"{not json\n")
    client.proc.stdin.flush()
    reply = client.recv()
    assert reply["id"] is None and reply["error"]["code"] == -32700

    assert client.request("ping")["result"] == {}  # still serving


def test_tool_error_is_reported_in_result(client, tmp_path):
    initialize(client)
    reply = client.request("tools/call", {"name": "handwrite", "arguments": {
        "text": "x", "font": str(tmp_path / "missing.ttf"),
        "output_dir": str(tmp_path)}})
    result = reply["result"]
    assert result["isError"] is True
    data = json.loads(result["content"][0]["text"])
    assert data["ok"] is False and data["error"] and data["hint"]


@pytest.mark.parametrize("requested, expected", [
    ("2025-06-18", "2025-06-18"), ("2025-03-26", "2025-03-26"),
    ("2024-11-05", "2024-11-05"), ("2025-11-25", "2025-11-25"),
    ("1999-01-01", mcp_server.LATEST)])
def test_version_negotiation(requested, expected):
    server = mcp_server.Server()
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": requested}})
    assert reply["result"]["protocolVersion"] == expected


def test_old_protocol_has_no_structured_content(tmp_path):
    server = mcp_server.Server()
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2024-11-05"}})
    tools = server.handle({"jsonrpc": "2.0", "id": 2,
                           "method": "tools/list"})["result"]["tools"]
    assert all("annotations" not in t for t in tools)
    reply = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                           "params": {"name": "handwrite", "arguments": {
                               "text": "你好", "dpi": 60, "size": "A5",
                               "preview": False,
                               "output_dir": str(tmp_path)}}})
    result = reply["result"]
    assert "structuredContent" not in result
    assert [c["type"] for c in result["content"]] == ["text"]


def test_default_output_dir_is_fresh(tmp_path):
    server = mcp_server.Server()
    call = {"jsonrpc": "2.0", "method": "tools/call", "params": {
        "name": "handwrite", "arguments": {"text": "你好", "dpi": 60,
                                           "size": "A5", "seed": 1,
                                           "preview": False}}}
    first = server.handle(dict(call, id=1))["result"]["structuredContent"]
    second = server.handle(dict(call, id=2))["result"]["structuredContent"]
    base = str(tmp_path / "mcp-out")
    assert first["pages"][0].startswith(base)
    assert first["pages"][0] != second["pages"][0]


def test_notifications_and_batches():
    server = mcp_server.Server()
    assert server.handle({"jsonrpc": "2.0",
                          "method": "notifications/initialized"}) is None
    assert server.handle({"jsonrpc": "2.0",
                          "method": "notifications/cancelled",
                          "params": {"requestId": 3}}) is None
    replies = server.handle([
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "nope"}])
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[1]["error"]["code"] == -32601
    bad = server.handle({"id": 5, "method": "ping"})
    assert bad["error"]["code"] == -32600


def test_validate():
    schema = {"type": "object", "required": ["a"],
              "additionalProperties": False,
              "properties": {"a": {"type": "string"},
                             "n": {"type": "integer", "minimum": 1},
                             "s": {"type": ["integer", "string"]},
                             "e": {"type": "string", "enum": ["x", "y"]}}}
    assert mcp_server.validate({"a": "1", "n": 2.0, "s": "k"}, schema) == {
        "a": "1", "n": 2, "s": "k"}
    for bad in ({}, {"a": 1}, {"a": "1", "n": 0}, {"a": "1", "n": True},
                {"a": "1", "e": "z"}, {"a": "1", "zz": 1}):
        with pytest.raises(mcp_server.ArgumentError):
            mcp_server.validate(bad, schema)
    with pytest.raises(mcp_server.ArgumentError) as info:
        mcp_server.validate({"a": "1", "e": "xx"}, schema)
    assert "did you mean 'x'" in str(info.value)
    with pytest.raises(mcp_server.RpcError) as info:
        mcp_server.validate(["a"], schema)
    assert info.value.code == -32602


def test_list_options_tool():
    server = mcp_server.Server()
    reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "list_options", "arguments": {
                               "include": ["styles", "papers", "fonts"],
                               "max_fonts": 3}}})
    data = reply["result"]["structuredContent"]
    assert data["ok"] and len(data["fonts"]) <= 3
    assert "template_parameters" not in data
    assert "casual" in [s["name"] for s in data["styles"]]


def test_hand_tools(tmp_path):
    pytest.importorskip("handright.hand.profile")
    server = mcp_server.Server()
    names = set(server.tools())
    if "hand_init" not in names:
        pytest.skip("hand tools unavailable")
    profile = str(tmp_path / "my-hand")

    def call(tool, **arguments):
        return server.handle({"jsonrpc": "2.0", "id": 1,
                              "method": "tools/call",
                              "params": {"name": tool,
                                         "arguments": arguments}})["result"]

    result = call("hand_init", profile=profile, name="tester")
    assert result["isError"] is False
    assert os.path.isfile(os.path.join(profile, "profile.json"))
    data = result["structuredContent"]
    assert data["existed"] is False and data["samples"] == 0

    result = call("hand_review", profile=profile)
    assert result["isError"] is False
    assert "note" in result["structuredContent"]

    missing = call("hand_stats", profile=str(tmp_path / "nope"))
    assert missing["isError"] is True

    if "hand_stats" in names:
        result = call("hand_stats", profile=profile, target_text="你好")
        assert result["isError"] is False
        assert result["structuredContent"]["profile"] == profile
    if "hand_plan" in names:
        result = call("hand_plan", profile=profile, target_text="你好世界",
                      batch=10, max_rounds=1)
        assert result["isError"] is False
    if "hand_sheet" in names:
        result = call("hand_sheet", profile=profile, chars="永和九年",
                      output=str(tmp_path / "sheet.pdf"))
        assert result["isError"] is False, result["content"][0]["text"]
        assert os.path.isfile(str(tmp_path / "sheet.pdf"))
        assert [c["type"] for c in result["content"]] == ["text", "image"]


# -- agent-facing behaviour ---------------------------------------------------
def call(server, tool, **arguments):
    return server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": tool,
                                     "arguments": arguments}})["result"]


def test_handwrite_defaults_to_a_scan_and_detail(tmp_path):
    pytest.importorskip("handright.effects")
    server = mcp_server.Server()
    result = call(server, "handwrite", text="床前明月光，疑是地上霜。",
                  dpi=60, size="A5", seed=3, detail=True,
                  output_dir=str(tmp_path))
    assert result["isError"] is False
    data = result["structuredContent"]
    assert data["effect"] == "print-scan" and data["format"] == "jpg"
    assert [c["type"] for c in result["content"]] == ["text", "image",
                                                       "image"]
    result = call(server, "handwrite", text="你好", dpi=60, size="A5",
                  effect="none", preview=False, output_dir=str(tmp_path))
    data = result["structuredContent"]
    assert data["effect"] is None and data["format"] == "png"
    assert [c["type"] for c in result["content"]] == ["text"]
    enum = server.tools()["handwrite"].schema["properties"]["effect"]["enum"]
    assert enum[:2] == ["auto", "none"]


def test_progress_notifications(client, tmp_path):
    initialize(client)
    client.next_id += 1
    client.send({"jsonrpc": "2.0", "id": client.next_id,
                 "method": "tools/call",
                 "params": {"name": "handwrite", "_meta": {
                     "progressToken": "p1"}, "arguments": {
                     "text": "床前明月光，疑是地上霜。" * 40, "dpi": 60,
                     "size": "105x148", "paper": "grid", "preview": False,
                     "output_dir": str(tmp_path)}}})
    notes = []
    while True:
        msg = client.recv()
        if msg.get("method") == "notifications/progress":
            notes.append(msg["params"])
            continue
        break
    assert msg["id"] == client.next_id
    pages = msg["result"]["structuredContent"]["page_count"]
    assert pages >= 2
    assert [n["progress"] for n in notes] == list(range(1, pages + 1))
    assert all(n["progressToken"] == "p1" and n["total"] == pages
               for n in notes)
    # without a token: no notifications, the reply comes first
    reply = client.request("tools/call", {"name": "handwrite", "arguments": {
        "text": "你好", "dpi": 60, "size": "105x148", "preview": False,
        "output_dir": str(tmp_path / "b")}})
    assert reply["result"]["isError"] is False


def test_stray_prints_do_not_break_the_stream(tmp_path):
    """A library printing to stdout (here: the font argument's repr in a
    print call of a patched module) must not corrupt the JSON-RPC lines."""
    code = ("import builtins, runpy, sys\n"
            "import handright.api as api\n"
            "real = api.write\n"
            "def noisy(*a, **k):\n"
            "    print('chatter from a library')\n"
            "    import os; os.write(1, b'raw fd chatter\\n')\n"
            "    return real(*a, **k)\n"
            "api.write = noisy\n"
            "sys.argv = ['handright', 'mcp']\n"
            "runpy.run_module('handright', run_name='__main__')\n")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep
               + os.environ.get("PYTHONPATH", ""))
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "handwrite", "arguments": {
                "text": "你好", "dpi": 60, "size": "105x148", "preview": False,
                "output_dir": str(tmp_path)}}}]
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        input="".join(json.dumps(m) + "\n" for m in lines).encode(),
        capture_output=True, timeout=120)
    out = [json.loads(ln) for ln in proc.stdout.decode().splitlines()]
    assert [m["id"] for m in out] == [1, 2], proc.stdout
    assert out[1]["result"]["isError"] is False
    assert b"chatter" in proc.stderr


def test_list_options_fonts_say_what_to_pass():
    server = mcp_server.Server()
    data = call(server, "list_options", include=["fonts", "defaults"],
                handwriting_only=True, max_fonts=5)["structuredContent"]
    assert data["defaults"]["effect"] == "auto"
    assert data["fonts"] and all(f["use"] and f["handwriting"]
                                 for f in data["fonts"])
    font = data["fonts"][0]["use"]
    assert call(server, "handwrite", text="你好", font=font, dpi=60,
                size="105x148", effect="none",
                preview=False)["isError"] is False


def test_hand_workflow_over_mcp(tmp_path):
    """sheet -> the user writes it and takes a photo -> ingest (review
    image) -> review -> remove -> plan -> synth report -> handwrite."""
    for module in ("handright.hand.ingest", "handright.hand.cli", "cv2"):
        pytest.importorskip(module)
    import numpy as np
    from handright.hand import HandProfile
    from tests.test_hand_e2e import FONT as E2E_FONT, fill, photograph
    server = mcp_server.Server()
    server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                   "params": {"protocolVersion": "2025-11-25"}})
    profile = str(tmp_path / "hand")
    target = "春眠不觉晓，处处闻啼鸟。"
    assert call(server, "hand_init", profile=profile)["isError"] is False

    result = call(server, "hand_sheet", profile=profile, target_text=target,
                  count=24, dpi=150, output=str(tmp_path / "sheet.png"))
    assert result["isError"] is False, result["content"][0]["text"]
    sheet = result["structuredContent"]
    manifest = HandProfile(profile).sheets[sheet["sheet_ids"][0]]
    rng = np.random.default_rng(5)
    photo = tmp_path / "IMG_0001.jpg"
    photo.write_bytes(photograph(fill(sheet["paths"][0], manifest, rng),
                                 rng))

    result = call(server, "hand_ingest", profile=profile, image=str(photo))
    assert result["isError"] is False, result["content"][0]["text"]
    data = result["structuredContent"]
    assert list(data)[0] == "ok" and data["added"] >= 20
    assert "samples" not in data  # compact: the image shows them
    assert set("春眠不觉晓处闻啼鸟") <= set(data["added_chars"])
    assert [c["type"] for c in result["content"]] == ["text", "image"]
    assert result["content"][1]["mimeType"] == "image/png"

    result = call(server, "hand_review", profile=profile, chars="春眠")
    assert result["structuredContent"]["shown"] == 2
    assert [c["type"] for c in result["content"]] == ["text", "image"]

    bad = call(server, "hand_remove", profile=profile, samples=["春#7"])
    assert bad["isError"] is True and "春" in HandProfile(profile)
    result = call(server, "hand_remove", profile=profile, samples=["U+6625"])
    assert result["structuredContent"]["removed"] == ["春#0"]
    assert "春" not in HandProfile(profile)

    data = call(server, "hand_plan", profile=profile, target_text=target,
                max_rounds=1)["structuredContent"]
    assert data["ok"] and "春" in data["rounds"][0]["chars"]
    assert "items" not in data["rounds"][0] and "tips_zh" not in data

    data = call(server, "hand_synth_report", profile=profile,
                chars=target)["structuredContent"]
    assert "春" in data["fallback"] and "眠" in data["written"]
    assert "春" in data["write_to_unlock"]

    result = call(server, "handwrite", text=target, hand=profile,
                  font=E2E_FONT, dpi=60, size="105x148", preview=False,
                  output_dir=str(tmp_path / "out"))
    data = result["structuredContent"]
    assert result["isError"] is False
    assert data["hand_coverage"]["font_chars"] == "春"
    assert data["hand_coverage"]["own_share"] > 0.8
    assert any("春" in w for w in data["warnings"])


def test_hand_label_returns_review(tmp_path):
    pytest.importorskip("handright.hand.segment")
    pytest.importorskip("handright.hand.cli")
    from handright import Template, handwrite
    lines = ["今天天气很好", "春天来了"]
    template = Template(background=PIL.Image.new("RGB", (900, 330),
                                                 "white"),
                        font=FONT, font_size=56, line_spacing=110,
                        left_margin=50, top_margin=40, right_margin=40,
                        bottom_margin=20)
    photo = tmp_path / "notes.png"
    list(handwrite("\n".join(lines), template, seed=3))[0].save(photo)
    server = mcp_server.Server()
    profile = str(tmp_path / "hand")
    call(server, "hand_init", profile=profile)
    work = str(tmp_path / "seg")
    seg = call(server, "hand_segment", image=str(photo), work_dir=work)
    assert seg["isError"] is False
    result = call(server, "hand_label", profile=profile, work_dir=work,
                  labels={"lines": {"L1": lines[0], "L2": lines[1]},
                          "force": True})
    assert result["isError"] is False, result["content"][0]["text"]
    data = result["structuredContent"]
    assert list(data)[0] == "ok" and data["added"] > 0
    assert "samples" not in data and data["added_chars"]
    assert [c["type"] for c in result["content"]] == ["text", "image"]


# -- review round 2 -----------------------------------------------------------
def test_default_output_dir_when_cwd_is_read_only(tmp_path, monkeypatch):
    monkeypatch.delenv("HANDRIGHT_OUTPUT_DIR")
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(str(work))
    assert mcp_server._base_out_dir() == str(work / "handwriting")
    monkeypatch.chdir(os.path.abspath(os.sep))  # how Claude Desktop starts
    assert mcp_server._base_out_dir() == str(home / "Documents" /
                                             "Handright")


def test_unwritable_output_dir_fails_before_rendering(tmp_path):
    locked = tmp_path / "locked"
    if os.name == "nt" or os.geteuid() == 0:
        # Windows chmod and root cannot reliably deny directory writes.
        locked.touch()
    else:
        locked.mkdir()
        locked.chmod(0o500)
    try:
        result = call(mcp_server.Server(), "handwrite", text="你好",
                      output_dir=str(locked / "out"))
    finally:
        if locked.is_dir():
            locked.chmod(0o700)
    assert result["isError"] is True
    assert "output_dir" in result["structuredContent"]["hint"]


def test_handwrite_paths_background_and_options(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    server = mcp_server.Server()
    props = server.tools()["handwrite"].schema["properties"]
    assert {"background", "paper_options", "effect_options"} <= set(props)
    if "hand_init" in server.tools():
        assert call(server, "hand_init", profile="~/my-hand")[
            "isError"] is False
        result = call(server, "handwrite", text="明月", hand="~/my-hand",
                      dpi=60, size="A5", preview=False,
                      output_dir=str(tmp_path / "h"))
        assert result["isError"] is False, result["content"][0]["text"]
        assert result["structuredContent"]["settings"]["hand"] == \
            str(tmp_path / "my-hand")
    bg = str(tmp_path / "bg.jpg")
    PIL.Image.new("RGB", (300, 400), (236, 232, 222)).save(bg, quality=85)
    result = call(server, "handwrite", text="你好", background="~/bg.jpg",
                  seed=1, preview=False, output_dir=str(tmp_path / "b"))
    data = result["structuredContent"]
    assert data["paper"] == "background" and data["format"] == "jpg"
    result = call(server, "handwrite", text="你好", seed=1, dpi=60,
                  size="A5", preview=False, effect="scan",
                  paper_options={"edge": "torn"},
                  effect_options={"age": 0.3},
                  output_dir=str(tmp_path / "t"))
    settings = result["structuredContent"]["settings"]
    assert settings["paper_options"] == {"edge": "torn"}
    assert settings["effect_options"] == {"age": 0.3}


def test_template_can_not_carry_arguments(tmp_path):
    server = mcp_server.Server()
    for key, value in (("progress", 1), ("text", "x"), ("format", "png")):
        result = call(server, "handwrite", text="你好",
                      template={key: value}, output_dir=str(tmp_path))
        assert result["isError"] is True
        data = result["structuredContent"]
        assert data["type"] == "ToolError" and key in data["error"]


def test_validate_array_items():
    schema = mcp_server.list_options_tool().schema
    with pytest.raises(mcp_server.ArgumentError) as info:
        mcp_server.validate({"include": ["fonts", "fontz"]}, schema)
    assert "did you mean 'fonts'" in str(info.value)
    with pytest.raises(mcp_server.ArgumentError):
        mcp_server.validate({"include": [3]}, schema)
    data = call(mcp_server.Server(), "list_options",
                include=["effect_parameters"])["structuredContent"]
    if "effect_parameters" in data:
        assert "age" in data["effect_parameters"]


def test_hand_tool_defaults_and_errors(tmp_path, monkeypatch):
    pytest.importorskip("handright.hand.sheet")
    server = mcp_server.Server()
    if "hand_sheet" not in server.tools():
        pytest.skip("hand tools unavailable")
    profile = str(tmp_path / "p")
    call(server, "hand_init", profile=profile)
    result = call(server, "hand_sheet", profile=profile, preview=False,
                  dpi=150)
    data = result["structuredContent"]
    assert data["pages"] == 1  # the default batch fills one page
    assert data["cells"] == mcp_server._sheet_capacity({"dpi": 150})
    plan = call(server, "hand_plan", profile=profile, max_rounds=1,
                target_text="春眠不觉晓" * 20)["structuredContent"]
    assert len(plan["rounds"][0]["chars"]) <= mcp_server._sheet_capacity(
        {})
    result = call(server, "hand_ingest", profile=profile,
                  image=data["paths"][0])
    assert result["isError"] is True
    assert "photo" in result["structuredContent"]["hint"]

    from handright.hand import segment
    seen = {}

    def fake(image, **kwargs):
        seen.update(kwargs)
        return {"boxes": 0, "lines": [], "contact": []}
    monkeypatch.setattr(segment, "segment_image", fake)
    photo = str(tmp_path / "notes.jpg")
    PIL.Image.new("RGB", (64, 64), "white").save(photo)
    result = call(server, "hand_segment", image=photo, rotate=90,
                  work_dir=str(tmp_path / "seg"))
    assert result["isError"] is False and seen["rotate"] == 90
    assert call(server, "hand_segment", image=photo, rotate=45,
                work_dir=str(tmp_path / "seg"))["isError"] is True


def test_hand_review_synthesized_says_what_each_char_is(tmp_path):
    pytest.importorskip("handright.hand.synth")
    from PIL import ImageDraw, ImageFont
    from handright.hand import HandProfile
    profile = HandProfile(str(tmp_path / "p"), create=True)
    font = ImageFont.truetype(FONT, 200)
    for ch in "明月":
        cell = PIL.Image.new("L", (256, 256), 255)
        ImageDraw.Draw(cell).text((28, 20), ch, font=font, fill=0)
        profile.add_cell(ch, cell, source="test")
    server = mcp_server.Server()
    if "hand_review" not in server.tools():
        pytest.skip("hand tools unavailable")
    result = call(server, "hand_review", profile=profile.path,
                  chars="明月", synthesized=True)
    data = result["structuredContent"]
    assert data["written"] == "明月" and "note" in data
    assert [c["type"] for c in result["content"]] == ["text"]

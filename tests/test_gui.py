# coding: utf-8
"""The local web GUI (``handright gui``): its HTTP API on 127.0.0.1."""
import http.client
import io
import json
import re
import threading
import time
import zipfile

import PIL.Image
import pytest

from handright import cli, gui
from handright.gui import server as gui_server
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                "Font-Simplified Chinese Fonts.ttf")
TEXT = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
# small, fast pages
FAST = {"dpi": 80, "size": "A5", "paper": "lined", "effect": "none"}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    home = tmp_path_factory.mktemp("gui-home")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HANDRIGHT_FONT", FONT)
        mp.setenv("HANDRIGHT_DATA_DIR", str(home / "data"))
        mp.setenv("HANDRIGHT_CACHE_DIR", str(home / "cache"))
        srv = gui.make_server("127.0.0.1", 0)
        thread = threading.Thread(target=srv.serve_forever,
                                  kwargs={"poll_interval": 0.05},
                                  daemon=True)
        thread.start()
        try:
            yield srv
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(5)


def call(srv, method, path, body=None, headers=None):
    """(status, headers, body bytes); a dict body is sent as JSON."""
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120)
    try:
        hdrs = dict(headers or {})
        data = body
        if isinstance(body, dict):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=hdrs)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


def call_json(srv, method, path, body=None, headers=None):
    status, hdrs, raw = call(srv, method, path, body, headers)
    assert hdrs["Content-Type"].startswith("application/json"), raw[:200]
    return status, json.loads(raw.decode("utf-8"))


@pytest.fixture(scope="module")
def rendered(server):
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, seed=7))
    assert status == 200, data
    return data


def test_index_is_self_contained(server):
    status, hdrs, raw = call(server, "GET", "/")
    assert status == 200
    assert hdrs["Content-Type"] == "text/html; charset=utf-8"
    html = raw.decode("utf-8")
    assert "<title>" in html and "/api/render" in html
    # works offline: no CDN scripts, stylesheets, web fonts or images
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html)
    assert "@import" not in html and "url(http" not in html
    assert "default-src 'none'" in hdrs["Content-Security-Policy"]


def test_options(server):
    status, data = call_json(server, "GET", "/api/options")
    assert status == 200
    for key in ("fonts", "papers", "styles", "inks", "pens", "effects",
                "sizes"):
        assert key in data
    assert data["gui"]["max_text"] == gui_server.MAX_TEXT == 20000
    assert data["fonts"] and data["fonts"][0]["handwriting"]


def test_render_returns_previews(rendered):
    assert rendered["ok"] is True
    assert rendered["seed"] == 7
    assert re.match(r"^[0-9a-f]{12}$", rendered["render"])
    assert rendered["page_count"] == len(rendered["pages"]) >= 1
    page = rendered["pages"][0]
    assert page["id"] == rendered["render"] + "-1"
    assert page["preview"].startswith("data:image/jpeg;base64,")
    assert max(page["preview_width"], page["preview_height"]) <= 2400
    assert page["width"] > 0 and page["height"] > 0
    assert isinstance(rendered["warnings"], list)
    assert rendered["timing"]["request_s"] > 0
    assert rendered["settings"]["dpi"] == 80


def test_full_page_png(server, rendered):
    page = rendered["pages"][0]
    status, hdrs, raw = call(server, "GET", page["url"])
    assert status == 200
    assert hdrs["Content-Type"] == "image/png"
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    with PIL.Image.open(io.BytesIO(raw)) as im:
        assert im.size == (page["width"], page["height"])
    status, hdrs, raw = call(server, "GET", page["download"])
    assert status == 200
    assert hdrs["Content-Disposition"].startswith("attachment;")
    status, hdrs, raw = call(server, "GET",
                             page["url"].replace(".png", ".jpg"))
    assert status == 200 and hdrs["Content-Type"] == "image/jpeg"
    assert raw.startswith(b"\xff\xd8")


def test_pdf_and_zip(server, rendered):
    status, hdrs, raw = call(server, "POST", "/api/pdf",
                             {"render": rendered["render"]})
    assert status == 200
    assert hdrs["Content-Type"] == "application/pdf"
    assert raw.startswith(b"%PDF")
    assert "attachment" in hdrs["Content-Disposition"]

    status, hdrs, raw = call(server, "POST", "/api/zip",
                             {"render": rendered["render"],
                              "format": "png"})
    assert status == 200 and hdrs["Content-Type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        pngs = [n for n in names if n.endswith(".png")]
        assert len(pngs) == rendered["page_count"]
        assert z.read(pngs[0]).startswith(b"\x89PNG")
        meta = json.loads(z.read(
            [n for n in names if n.endswith("handright.json")][0]))
    assert meta["seed"] == 7

    page_ids = [p["id"] for p in rendered["pages"]]
    status, hdrs, raw = call(server, "POST", "/api/pdf",
                             {"pages": page_ids[:1]})
    assert status == 200 and raw.startswith(b"%PDF")


def test_same_seed_same_pages(server, rendered):
    status, again = call_json(server, "POST", "/api/render",
                              dict(FAST, text=TEXT, seed=7))
    assert status == 200
    assert again["render"] != rendered["render"]
    first = call(server, "GET", rendered["pages"][0]["url"])[2]
    second = call(server, "GET", again["pages"][0]["url"])[2]
    assert first == second


def test_render_with_scan_effect(server):
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text="你好", effect="scan",
                                  effect_strength=0.5, seed=3))
    assert status == 200, data
    assert data["effect"] == "scan"


def test_status_and_cancel_when_idle(server):
    status, data = call_json(server, "GET", "/api/status")
    assert status == 200
    assert data["ok"] and data["busy"] is False and data["stage"] == "idle"
    status, data = call_json(server, "POST", "/api/cancel", {})
    assert status == 200 and data == {"ok": True, "cancelled": False}


def test_binds_to_localhost_only(server):
    assert server.server_address[0] == "127.0.0.1"
    for host in ("0.0.0.0", "192.168.1.10", "example.com", "::"):
        with pytest.raises(ValueError):
            gui.make_server(host, 0)
    assert gui.serve("0.0.0.0", 0, open_browser=False) == 2
    srv = gui.make_server("localhost", 0)
    try:
        assert srv.server_address[0] == "127.0.0.1"
        assert srv.url == "http://127.0.0.1:{}/".format(srv.port)
    finally:
        srv.server_close()


def test_foreign_hosts_and_origins_are_refused(server):
    for host in ("evil.example", "evil.example:80", "[::1"):
        status, data = call_json(server, "GET", "/", headers={"Host": host})
        assert status == 403 and data["ok"] is False, host
    status, data = call_json(
        server, "POST", "/api/render", dict(FAST, text=TEXT),
        headers={"Origin": "http://evil.example"})
    assert status == 403
    status, data = call_json(
        server, "POST", "/api/render", dict(FAST, text=TEXT),
        headers={"Origin": "http://127.0.0.1:1"})
    assert status == 403
    status, data = call_json(
        server, "POST", "/api/render",
        json.dumps({"text": TEXT}).encode("utf-8"),
        headers={"Content-Type": "text/plain"})
    assert status == 415


def test_text_length_limit(server):
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text="字" * 20001))
    assert status == 413
    assert data["ok"] is False and data["limit"] == 20000
    assert "too long" in data["error"] and data["hint"]


def test_bad_page_ids(server, rendered):
    rid = rendered["render"]
    for path in ("/api/page/../../etc/passwd.png",
                 "/api/page/%2e%2e%2f%2e%2e%2fsecret.png",
                 "/api/page/..%2F..%2Fpyproject.toml",
                 "/api/page/zzzz.png",
                 "/api/page/0123456789ab-1.png",
                 "/api/page/{}-0.png".format(rid),
                 "/api/page/{}-99.png".format(rid),
                 "/api/page/{}-1.gif".format(rid),
                 "/api/page/{}-1.png/x".format(rid)):
        status, data = call_json(server, "GET", path)
        assert status == 404, path
        assert data["ok"] is False
    for body in ({"render": "../" + rid}, {"render": "0123456789ab"},
                 {"pages": ["../x"]}):
        status, data = call_json(server, "POST", "/api/pdf", body)
        assert status == 404, body
    status, data = call_json(server, "POST", "/api/zip", {})
    assert status == 400


def test_one_render_at_a_time(server):
    assert server.render_lock.acquire(blocking=False)
    try:
        status, hdrs, raw = call(server, "POST", "/api/render",
                                 dict(FAST, text=TEXT))
    finally:
        server.render_lock.release()
    data = json.loads(raw)
    assert status == 409 and data["busy"] is True
    assert hdrs["Retry-After"] == "1"


def test_bad_requests(server):
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, style="fancy"))
    assert status == 400 and "style" in data["error"] and data["hint"]
    status, data = call_json(server, "POST", "/api/render", b"{not json",
                             headers={"Content-Type": "application/json"})
    assert status == 400
    status, data = call_json(server, "POST", "/api/render", {"text": 5})
    assert status == 400
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, dpi=1000))
    assert status == 413
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, size="2000x2000",
                                  dpi=300))
    assert status == 413
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, progress=1))
    assert status == 400
    status, data = call_json(server, "GET", "/api/nothing")
    assert status == 404
    status, data = call_json(server, "GET", "/api/render")
    assert status == 405
    status, data = call_json(server, "POST", "/api/render",
                             b"x" * (gui_server.MAX_BODY + 1),
                             headers={"Content-Type": "application/json"})
    assert status == 413


def test_page_limit_aborts_the_render(server, monkeypatch):
    monkeypatch.setattr(server, "max_pages", 1)
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT * 40))
    assert status == 413, data
    assert data["pages"] > 1 and data["limit"] == 1
    status, state = call_json(server, "GET", "/api/status")
    assert state["busy"] is False


def test_page_store_evicts_old_renders():
    store = gui_server.PageStore(max_pixels=10 ** 9, max_renders=2)
    page = PIL.Image.new("RGB", (10, 10), "white")
    first = store.add([page], {})
    second = store.add([page], {})
    third = store.add([page, page], {})
    assert store.render(first) is None
    assert store.render(second) is not None
    assert store.page(third + "-2") is not None
    assert store.page(third + "-3") is None
    small = gui_server.PageStore(max_pixels=150, max_renders=5)
    a = small.add([page], {})
    b = small.add([page, page], {})
    assert small.render(a) is None and small.render(b) is not None


def test_serve_prints_url_and_opens_browser(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(gui_server.webbrowser, "open", opened.append)

    def ready(srv):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    assert gui.serve("127.0.0.1", 0, open_browser=True, ready=ready) == 0
    out = capsys.readouterr().out
    url = re.search(r"http://127\.0\.0\.1:\d+/", out).group(0)
    deadline = time.time() + 5
    while not opened and time.time() < deadline:
        time.sleep(0.02)
    assert opened == [url]


def test_serve_json_line_for_agents(capsys):
    def ready(srv):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    assert gui.serve(port=0, open_browser=False, json_output=True,
                     ready=ready) == 0
    info = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert info["ok"] is True and info["port"] > 0
    assert info["url"] == "http://127.0.0.1:{}/".format(info["port"])
    assert gui.serve("0.0.0.0", 0, open_browser=False,
                     json_output=True) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_main_and_cli_delegate(monkeypatch):
    calls = []

    def fake_serve(host, port, open_browser=True, **kwargs):
        calls.append((host, port, open_browser))
        return 0

    monkeypatch.setattr(gui_server, "serve", fake_serve)
    assert gui.main(["--no-browser", "--port", "0"]) == 0
    assert cli.main(["gui", "--no-browser", "--port", "8123"]) == 0
    assert calls == [("127.0.0.1", 0, False), ("127.0.0.1", 8123, False)]


def test_size_spellings_can_not_bypass_the_pixel_cap(server, monkeypatch):
    monkeypatch.setattr(server, "max_page_pixels", 200_000)
    for size in ([148, 210], ["148", "210"], "148x210", "a5"):
        status, data = call_json(server, "POST", "/api/render",
                                 dict(FAST, text="你好", size=size))
        assert status == 413, (size, data)
        assert "too large" in data["error"]
    for size in (["a", "b"], ["inf", "210"], [0, 210], [148], {"w": 1},
                 "A55"):
        status, data = call_json(server, "POST", "/api/render",
                                 dict(FAST, text="你好", size=size))
        assert status == 400, (size, data)
        assert data["ok"] is False and "size" in data["error"]


def test_effect_options_count_toward_the_pixel_cap(server, monkeypatch):
    monkeypatch.setattr(server, "max_page_pixels", 200_000)
    small = dict(FAST, text="你好", size=[60, 60])  # 189x189 px
    status, data = call_json(server, "POST", "/api/render",
                             dict(small, effect="scan",
                                  effect_options={"dpi": 400}))
    assert status == 413 and "capture" in data["error"], data
    status, data = call_json(server, "POST", "/api/render",
                             dict(small, effect="phone",
                                  effect_options={"frame": [4000, 3000]}))
    assert status == 413, data
    status, data = call_json(server, "POST", "/api/render",
                             dict(small, effect="scan",
                                  effect_options={"dpi": 6000}))
    assert status == 413 and "dpi" in data["error"]
    for options in ({"page_dpi": 10}, {"bogus": 1}, {"dpi": "x"}, [1]):
        status, data = call_json(server, "POST", "/api/render",
                                 dict(small, effect="scan",
                                      effect_options=options))
        assert status == 400, (options, data)
    # within the cap
    monkeypatch.setattr(server, "max_page_pixels", 1_000_000)
    status, data = call_json(server, "POST", "/api/render",
                             dict(small, effect="phone", seed=1))
    assert status == 200, data
    assert data["effect"] == "phone" and data["pages"][0]["width"] > 0


def test_non_finite_numbers_are_bad_requests(server):
    for raw in (b'"dpi": NaN', b'"dpi": Infinity', b'"dpi": -Infinity',
                b'"dpi": 1e400', b'"dpi": 80, "preview_side": NaN',
                b'"dpi": 80, "effect_strength": 1e999'):
        body = (b'{"text": "\\u4f60", "size": "A5", "effect": "none", '
                + raw + b'}')
        status, data = call_json(server, "POST", "/api/render", body,
                                 headers={"Content-Type": "application/json"})
        assert status == 400, (raw, data)
        assert "invalid JSON" in data["error"]


def test_hand_path_expands_the_home_tilde(server, tmp_path, monkeypatch):
    from handright.hand.profile import HandProfile
    monkeypatch.setenv("HOME", str(tmp_path))
    HandProfile(str(tmp_path / "my-hand"), create=True)
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text="你好", hand="~/my-hand"))
    assert status == 200, data
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text="你好", hand="~/no-such-hand"))
    assert status == 400
    assert str(tmp_path / "no-such-hand") in data["error"]


def test_jobs_stay_serial_so_limits_stop_early(server, monkeypatch):
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT, jobs=0))
    assert status == 200, data
    assert data["settings"]["jobs"] == 1
    assert any("jobs" in w for w in data["warnings"])
    monkeypatch.setattr(server, "max_pages", 1)
    rendered_pages = []
    from handright import api
    real = api._mapper

    def counting(jobs, progress):
        def wrapped(done, total):
            rendered_pages.append(done)
            if progress is not None:
                progress(done, total)
        return real(jobs, wrapped)

    monkeypatch.setattr(api, "_mapper", counting)
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT * 40, jobs=4))
    assert status == 413 and data["limit"] == 1, data
    assert rendered_pages == [1]  # stopped after the first page


def test_render_pixel_budget(server, monkeypatch):
    status, data = call_json(server, "GET", "/api/options")
    assert data["gui"]["max_render_pixels"] == gui_server.MAX_RENDER_PIXELS
    monkeypatch.setattr(server, "max_render_pixels", 700_000)  # 2 pages
    status, data = call_json(server, "POST", "/api/render",
                             dict(FAST, text=TEXT * 100))
    assert status == 413, data
    assert "in all" in data["error"] and data["limit"] == 2
    assert data["pages"] > 2


def test_page_store_bounds_encoded_bytes():
    store = gui_server.PageStore(encoded_cache=10, encoded_bytes=250)
    for i in range(5):
        store.encoded("k{}".format(i), lambda: b"x" * 100)
    assert list(store._encoded) == ["k3", "k4"]
    store.encoded("big", lambda: b"x" * 1000)  # the newest always stays
    assert list(store._encoded) == ["big"]

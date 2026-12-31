"""Демо с подставной моделью: поведение сервера без загрузки весов."""

import http.client
import json
import threading

import pytest

from cadforge.demo.server import DemoServer
from cadforge.demo.service import DemoService
from cadforge.executor import CadExecutor
from cadforge.executor.types import Status

GOOD = "```python\nimport cadquery as cq\nresult = cq.Workplane('XY').box(10, 20, 30)\n```"
BAD = "```python\nimport cadquery as cq\nresult = cq.Workplane('XY').box(10)\n```"


class FakeWriter:
    name = "fake"

    def write(self, prompt, n, temperature):
        if prompt == "never":
            return [BAD] * n
        if prompt == "second try":
            return [BAD] if temperature == 0 else [BAD] * (n - 1) + [GOOD]
        return [GOOD] * n


@pytest.fixture(scope="module")
def port():
    with CadExecutor(workers=1) as executor:
        service = DemoService(FakeWriter, executor, retries=2, keep_parts=2)
        service._writer.result()
        server = DemoServer(0, service, max_prompt_chars=50)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server.server_address[1]
        server.shutdown()
        server.server_close()
        service.close()


def call(port, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    data = None if body is None else json.dumps(body)
    if data is not None:
        headers = {"Content-Type": "application/json"} | headers
    connection.request(method, path, data, headers)
    response = connection.getresponse()
    return response.status, response.read()


def post(port, path, body, **headers):
    status, data = call(port, "POST", path, body, **headers)
    return status, json.loads(data)


def test_page_and_state(port):
    status, page = call(port, "GET", "/")
    assert status == 200 and b"<canvas" in page and b"https://" not in page
    assert json.loads(call(port, "GET", "/api/state")[1]) == {"state": "ready", "model": "fake"}


def test_page_explains_every_failure_in_english(port):
    page = call(port, "GET", "/")[1].decode()
    english = page.split("en:{", 1)[1].split("ru:{", 1)[0]
    assert all(f"{s.value}:'" in english for s in Status if s is not Status.OK)


def test_generate_and_download(port):
    status, part = post(port, "/api/generate", {"prompt": "box"})
    assert status == 200 and part["status"] == "ok" and part["attempt"] == 1
    assert part["bbox_mm"] == pytest.approx([10, 20, 30])
    assert part["volume_mm3"] == pytest.approx(6000)
    assert b"ISO-10303" in call(port, "GET", f"/parts/{part['id']}.step")[1][:100]
    assert len(call(port, "GET", f"/parts/{part['id']}.stl")[1]) > 100


def test_retries_until_part_builds(port):
    part = post(port, "/api/generate", {"prompt": "second try"})[1]
    assert part["status"] == "ok" and part["attempt"] == 3


def test_failure_is_reported(port):
    status, part = post(port, "/api/generate", {"prompt": "never"})
    assert status == 200 and part["id"] is None and part["error"] and part["attempt"] == 1


def test_edited_code_runs_in_sandbox(port):
    code = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)"
    assert post(port, "/api/build", {"code": code})[1]["volume_mm3"] == pytest.approx(6)
    assert post(port, "/api/build", {"code": "import os"})[1]["status"] == "forbidden"


def test_old_parts_are_removed(port):
    first = post(port, "/api/generate", {"prompt": "box"})[1]["id"]
    for _ in range(2):
        post(port, "/api/generate", {"prompt": "box"})
    assert call(port, "GET", f"/parts/{first}.stl")[0] == 404


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/generate", {}),
        ("/api/generate", {"prompt": "  "}),
        ("/api/generate", {"prompt": 5}),
        ("/api/generate", {"prompt": "x" * 51}),
        ("/api/build", ["code"]),
        ("/api/build", {"code": "x" * 100_001}),
    ],
)
def test_bad_requests(port, path, body):
    assert post(port, path, body)[0] == 400


def test_other_sites_are_refused(port):
    body = {"prompt": "box"}
    assert post(port, "/api/generate", body, Origin="http://evil.example")[0] == 403
    assert post(port, "/api/generate", body, Host="evil.example")[0] == 403
    assert post(port, "/api/generate", body, **{"Content-Type": "text/plain"})[0] == 400


def test_paths_do_not_escape(port):
    for path in ("/../pyproject.toml", "/parts/../../etc/passwd", f"/parts/{'0' * 32}.stl"):
        assert call(port, "GET", path)[0] == 404

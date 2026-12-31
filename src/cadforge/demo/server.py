"""Локальное демо: `python -m cadforge.demo.server`, затем http://127.0.0.1:8765.

Слушает только этот компьютер. Код деталей исполняется в той же песочнице, что при обучении.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from cadforge.demo.service import DemoService, MLXWriter
from cadforge.executor import CadExecutor
from cadforge.executor.types import Limits

ROOT = Path(__file__).resolve().parents[3]
PAGE = Path(__file__).with_name("static") / "index.html"
_FILE = re.compile(r"/parts/([0-9a-f]{32})\.(stl|step)")
_MAX_BODY = 100_000
_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src data:; frame-ancestors 'none'"
)


class BadRequest(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    server: DemoServer

    def do_GET(self) -> None:
        if not self._local():
            return
        service = self.server.service
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._json(200, {"state": service.state, "model": service.model_name})
        elif match := _FILE.fullmatch(self.path):
            path = service.file(*match.groups())
            if path is None:
                self._json(404, {"error": "this part is gone, build it again"})
            else:
                name = f"part.{match[2]}"
                self._send(200, path.read_bytes(), "application/octet-stream", name)
        else:
            self._json(404, {"error": "no such page"})

    def do_POST(self) -> None:
        if not self._local():
            return
        service = self.server.service
        try:
            body = self._body()
            if self.path == "/api/generate":
                prompt = self._text(body, "prompt", self.server.max_prompt_chars)
                if service.state != "ready":
                    self._json(503, {"error": "the model is still loading"})
                    return
                part = service.generate(prompt)
            elif self.path == "/api/build":
                part = service.build(self._text(body, "code", _MAX_BODY))
            else:
                self._json(404, {"error": "no such page"})
                return
        except BadRequest as error:
            self._json(400, {"error": str(error)})
            return
        self._json(200, part.to_json())

    def _local(self) -> bool:
        """Чужой сайт в том же браузере не должен управлять демо."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host in allowed and (origin is None or origin.removeprefix("http://") in allowed):
            return True
        self._json(403, {"error": "the request is not from this page"})
        return False

    def _body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise BadRequest("JSON expected")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > _MAX_BODY:
            raise BadRequest("the request is too long")
        try:
            body = json.loads(self.rfile.read(int(length)))
        except ValueError as error:
            raise BadRequest("could not read the request") from error
        if not isinstance(body, dict):
            raise BadRequest("a JSON object is expected")
        return body

    @staticmethod
    def _text(body: dict, key: str, limit: int) -> str:
        value = body.get(key)
        if not isinstance(value, str) or not value.strip():
            raise BadRequest("the request is empty")
        if len(value) > limit:
            raise BadRequest(f"the text is longer than {limit} characters")
        return value.strip()

    def _json(self, status: int, data: dict) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode()
        self._send(status, payload, "application/json; charset=utf-8")

    def _send(self, status: int, data: bytes, kind: str, download: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _POLICY)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, service: DemoService, max_prompt_chars: int = 1500) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.service, self.max_prompt_chars = service, max_prompt_chars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "demo.yaml")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    limits = Limits.from_yaml(ROOT / "configs" / "executor.yaml")
    with CadExecutor(workers=2, limits=limits) as executor:
        service = DemoService(
            lambda: MLXWriter(ROOT / config["model_config"]),
            executor,
            retries=config["retries"],
            retry_temperature=config["retry_temperature"],
            keep_parts=config["keep_parts"],
        )
        server = DemoServer(args.port, service, config["max_prompt_chars"])
        print(f"demo: http://127.0.0.1:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            service.close()


if __name__ == "__main__":
    main()

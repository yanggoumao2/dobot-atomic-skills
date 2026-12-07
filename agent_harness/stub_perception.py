"""Run the stub perception service over HTTP (same contract as PERCEPTION_API.md), for tests:

    python -m agent_harness.stub_perception --port 18800
"""
from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .perception_client import StubPerception

STUB = StubPerception()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass

    def do_POST(self):  # noqa: N802
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            png = base64.b64decode(body["image_png_b64"])
            if self.path == "/sam3/text":
                out = STUB.text(png, body["prompt"], body.get("threshold"))
            elif self.path == "/sam3/points":
                out = STUB.points(png, body["points"], body["labels"])
            elif self.path == "/molmo/point":
                out = STUB.molmo(png, body["prompt"])
            else:
                self.send_error(404)
                return
            data, code = json.dumps(out).encode(), 200
        except Exception as error:  # noqa: BLE001
            data, code = json.dumps({"error": str(error)}).encode(), 400
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        data = b'{"ok": true, "stub": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18800)
    args = p.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""Local HTTP server for the SONAPSE-SYMBIOSIS interactive observatory dashboard."""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DASH_DIR = ROOT / "dashboard"


class ObservatoryHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASH_DIR), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/summary":
            p = ROOT / "results" / "primary" / "campaign_summary.json"
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"error": "not_generated"}
            self._send_json(data)
            return
        if parsed.path == "/api/interventions":
            p = ROOT / "results" / "pilot" / "ai_review_summary.json"
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"records": []}
            self._send_json(data)
            return
        super().do_GET()

    def _send_json(self, obj: object) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve SONAPSE-SYMBIOSIS dashboard locally.")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), ObservatoryHandler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), ObservatoryHandler)
    actual_port = server.server_address[1]
    print(f"SONAPSE-SYMBIOSIS Observatory serving at http://127.0.0.1:{actual_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()

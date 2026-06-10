#!/usr/bin/env python3
"""Local mock for the AIP status API (POST /api/status).

Run in a separate terminal while LP-AI-SERVICES batch jobs report progress:

    python scripts/status_mock_server.py

Optional:
    python scripts/status_mock_server.py --port 3000 --host localhost

Set in .env:
    AIP_STATUS_URL=http://localhost:3000
    STATUS_REPORTING_ENABLED=true
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

# LP-AI closes the socket after its read timeout; ignore write errors on dead connections.
_CLIENT_GONE = (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 3000

_received: List[Dict[str, Any]] = []
_counter = 0
_lock = threading.Lock()


class StatusMockHandler(BaseHTTPRequestHandler):
    """Accept POST /api/status and return JSON success."""

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/api/status":
            self._send_json(404, {"error": "Not found", "path": self.path})
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        global _counter
        with _lock:
            _counter += 1
            seq = _counter
            entry = {
                "seq": seq,
                "receivedAt": datetime.now().isoformat(timespec="seconds"),
                "payload": payload,
            }
            _received.append(entry)

        job_id = payload.get("jobId", "?")
        service = payload.get("serviceName", "?")
        status = payload.get("status", "?")
        domain = payload.get("domain", "")
        domain_part = f" domain={domain}" if domain else ""

        print(f"\n[{seq}] POST /api/status  jobId={job_id!r}{domain_part}")
        print(f"     serviceName={service}  status={status}")
        if payload.get("message"):
            print(f"     message={payload['message']}")
        if payload.get("metadata"):
            print(f"     metadata={json.dumps(payload['metadata'], ensure_ascii=False)}")
        print(f"     full body:\n{json.dumps(payload, indent=2, ensure_ascii=False)}")

        self._send_json(200, {"ok": True, "seq": seq})

    def do_GET(self) -> None:
        """GET / or /api/status — list received events (handy for quick checks)."""
        if self.path in ("/", ""):
            with _lock:
                count = len(_received)
            self._send_json(
                200,
                {
                    "service": "AIP status mock",
                    "endpoints": {
                        "POST": "/api/status",
                        "GET": "/api/status (list received)",
                    },
                    "count": count,
                },
            )
            return
        if self.path.rstrip("/") == "/api/status":
            with _lock:
                snapshot = {"count": len(_received), "events": list(_received)}
            self._send_json(200, snapshot)
            return
        self._send_json(404, {"error": "Not found", "path": self.path})

    def _send_json(self, code: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except _CLIENT_GONE:
            # Client (LP-AI) hit read timeout and closed; event is already stored.
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass  # we print our own lines above


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock AIP status API on POST /api/status")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    args = parser.parse_args()

    address: Tuple[str, int] = (args.host, args.port)
    server = ThreadingHTTPServer(address, StatusMockHandler)

    print("=" * 60)
    print("AIP Status Mock Server")
    print("=" * 60)
    print(f"Listening: http://{args.host}:{args.port}")
    print(f"Expect POST: http://{args.host}:{args.port}/api/status")
    print(f"List events: http://{args.host}:{args.port}/api/status  (GET)")
    print()
    print("In .env set:")
    print(f"  AIP_STATUS_URL=http://{args.host}:{args.port}")
    print("  STATUS_REPORTING_ENABLED=true")
    print()
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\nStopped. Received {_counter} status event(s).")
        server.server_close()


if __name__ == "__main__":
    main()

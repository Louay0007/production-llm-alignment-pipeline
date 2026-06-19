"""Standard-library development server for local serving and metrics."""

from __future__ import annotations

import argparse
import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from monitoring.metrics import record_request, render_prometheus
from serving.core import ContractReviewError, health, metadata, review_contract


class Handler(BaseHTTPRequestHandler):
    server_version = "LegalContractReviewGateway/0.6"

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, health())
            return
        if self.path == "/v1/metadata":
            self._send_json(HTTPStatus.OK, metadata())
            return
        if self.path == "/metrics":
            self._send_text(HTTPStatus.OK, render_prometheus(), content_type="text/plain; version=0.0.4; charset=utf-8")
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        start = time.perf_counter()
        status = HTTPStatus.OK
        refused = False
        if self.path != "/v1/contract-review":
            status = HTTPStatus.NOT_FOUND
            record_request(latency_ms=_elapsed_ms(start), status_code=status.value)
            self._send_json(status, {"error": "not_found"})
            return

        try:
            payload = self._read_json()
            response = review_contract(payload)
            refused = response.get("risk_level") == "refusal"
        except ContractReviewError as exc:
            status = HTTPStatus.BAD_REQUEST
            record_request(latency_ms=_elapsed_ms(start), status_code=status.value)
            self._send_json(status, {"error": str(exc)})
            return
        except json.JSONDecodeError:
            status = HTTPStatus.BAD_REQUEST
            record_request(latency_ms=_elapsed_ms(start), status_code=status.value)
            self._send_json(status, {"error": "request body must be valid JSON"})
            return

        record_request(latency_ms=_elapsed_ms(start), status_code=status.value, refused=refused)
        self._send_json(status, response)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length).decode("utf-8")
        payload = json.loads(raw or "{}")
        if not isinstance(payload, dict):
            raise ContractReviewError("payload must be a JSON object")
        return payload

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: HTTPStatus, payload: str, *, content_type: str) -> None:
        body = payload.encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local gateway API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving local gateway at http://{args.host}:{args.port}")
    print("GET /health")
    print("GET /metrics")
    print("POST /v1/contract-review")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
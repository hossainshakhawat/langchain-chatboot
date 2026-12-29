"""A loopback HTTP server standing in for a local model server (Ollama and OpenAI-compatible shapes)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

from tests.fakes import word_vector

Responder = Callable[[str, bytes], tuple[int, dict[str, str], bytes]]


def embeddings_responder(path: str, body: bytes) -> tuple[int, dict[str, str], bytes]:
    """Ollama ``/api/embed`` and OpenAI ``/v1/embeddings``: deterministic bag-of-words vectors per input text."""
    headers = {"Content-Type": "application/json"}
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        payload = {}
    raw = payload.get("input", "")
    texts = [raw] if isinstance(raw, str) else [str(t) for t in raw]
    vectors = [word_vector(t) for t in texts]
    if path.endswith("/api/embed"):
        return 200, headers, json.dumps({"model": "m", "embeddings": vectors}).encode()
    if path.endswith("/embeddings"):
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
        reply = {"object": "list", "model": "m", "data": data, "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        return 200, headers, json.dumps(reply).encode()
    return 404, headers, b"{}"


class FakeServer:
    """Records every request path; ``responder`` decides the answer. Use as a context manager."""

    def __init__(self, responder: Responder = embeddings_responder) -> None:
        self.requests: list[str] = []
        self.bodies: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.requests.append(self.path)
                try:
                    outer.bodies.append(json.loads(body) if body else {})
                except ValueError:
                    outer.bodies.append({})
                status, headers, payload = responder(self.path, body)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _serve  # noqa: N815

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> FakeServer:
        self._thread.start()
        return self

    def __exit__(
        self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def redirecting_to(target_url: str) -> Responder:
    def respond(path: str, body: bytes) -> tuple[int, dict[str, str], bytes]:
        return 307, {"Location": f"{target_url}{path}"}, b""

    return respond


def chat_responder(answer: Callable[[dict[str, Any]], str], *, fail_chat: int | None = None) -> Responder:
    """Embeddings as above plus Ollama ``/api/chat`` (NDJSON stream). ``fail_chat`` answers chat with that status."""

    def respond(path: str, body: bytes) -> tuple[int, dict[str, str], bytes]:
        if not path.endswith("/api/chat"):
            return embeddings_responder(path, body)
        if fail_chat is not None:
            return fail_chat, {"Content-Type": "application/json"}, b'{"error": "model server busy"}'
        payload = json.loads(body or b"{}")
        text = answer(payload)
        stamp = "2026-12-29T00:00:00Z"
        lines = [
            {"model": "m", "created_at": stamp, "message": {"role": "assistant", "content": text}, "done": False},
            {
                "model": "m", "created_at": stamp, "message": {"role": "assistant", "content": ""}, "done": True,
                "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 7,
            },
        ]  # fmt: skip
        return 200, {"Content-Type": "application/x-ndjson"}, ("\n".join(json.dumps(x) for x in lines) + "\n").encode()

    return respond

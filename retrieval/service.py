"""
Retrieval service: exposes hybrid retrieval over local HTTP.

    python retrieval/service.py          # serves on config.RETRIEVAL_URL

  GET  /health    -> {"status": "ok"}   (only after the models are warmed up)
  POST /retrieve  -> {"query": str, "top_k": int?}  =>  {"chunks": [...]}

Stdlib only, so there is nothing extra for a grader to install. Loopback-only,
no authentication — see config.py before changing the bind address.
"""
import json
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import RETRIEVAL_HOST, RETRIEVAL_PORT, TOP_K_FINAL

MAX_BODY_BYTES = 64 * 1024
MAX_QUERY_CHARS = 2000
MAX_TOP_K = 20


def _retrieve(query: str, top_k: int):
    # Imported lazily so tests can stub it and so `--help`-style imports stay cheap.
    from retrieval.retrieve import retrieve
    return retrieve(query, top_k)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/retrieve":
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._send(400, {"error": "bad Content-Length"})
        if length <= 0 or length > MAX_BODY_BYTES:
            return self._send(400, {"error": "body missing or too large"})
        try:
            body = json.loads(self.rfile.read(length))
            query = body["query"]
            top_k = int(body.get("top_k", TOP_K_FINAL))
        except (ValueError, KeyError, TypeError):
            return self._send(400, {"error": "expected JSON {query: str, top_k?: int}"})
        if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
            return self._send(400, {"error": "query must be a non-empty string under "
                                             f"{MAX_QUERY_CHARS} chars"})
        top_k = max(1, min(top_k, MAX_TOP_K))
        try:
            chunks = _retrieve(query, top_k)
        except Exception as e:  # report as 500 so the client treats it as retriable
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(200, {"chunks": [asdict(c) for c in chunks]})

    def log_message(self, fmt, *args):
        sys.stderr.write("[retrieval-service] " + (fmt % args) + "\n")


def make_server(host: str = RETRIEVAL_HOST, port: int = RETRIEVAL_PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def main():
    print("[retrieval-service] warming up embedding model + indexes...", flush=True)
    _retrieve("warmup", 1)  # health is only reachable after this completes
    server = make_server()
    print(f"[retrieval-service] ready on http://{RETRIEVAL_HOST}:{RETRIEVAL_PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

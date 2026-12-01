"""零依赖 HTTP 服务：POST /ask {"question": "..."} → JSON。"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .config import Config
from .pipeline import RagPipeline

_PIPE = None


def _pipe():
    global _PIPE
    if _PIPE is None:
        from .cli import load_corpus
        _PIPE = RagPipeline(Config(), load_corpus())
    return _PIPE


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/ask":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        ans = _pipe().ask(body.get("question", ""))
        payload = json.dumps(ans.__dict__, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass


def serve(port: int = 7860):
    print(f"http://127.0.0.1:{port}/ask  （POST {{'question': '...'}}）")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()

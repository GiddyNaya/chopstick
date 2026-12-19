"""Serve the in-browser demo on http://127.0.0.1:8020.

    python3 webgpu/serve.py [port]

A plain static server, plus the two headers that make the page "cross-origin isolated". That
is what lets a browser run WebAssembly on several threads, which the processor versions of the
language model and the voice need to be quick. Any static host that sends these headers works.
"""

import functools
import http.server
import sys
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        # "credentialless": other sites' files may still be loaded, without cookies.
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args) -> None:  # quiet
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8020
    handler = functools.partial(Handler, directory=str(Path(__file__).resolve().parent))
    print(f"http://127.0.0.1:{port}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()

"""Static server with the cross-origin isolation headers ORT-web needs (SharedArrayBuffer, threads).
Usage: python3 serve.py [port]   then open http://localhost:8765/workbench/"""
import functools, http.server, os, sys

class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm"}
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()
    def log_message(self, *a):
        pass

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
root = os.path.dirname(os.path.abspath(__file__))
print(f"serving {root} on http://localhost:{port}/workbench/")
http.server.ThreadingHTTPServer(("", port), functools.partial(Handler, directory=root)).serve_forever()

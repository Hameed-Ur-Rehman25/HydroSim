#!/usr/bin/env python3
"""
serve.py - serves the HydroSim web viewer and passes commands to the solver.

Run from the project folder while the C solver runs in live mode:
    python3 serve.py            # then open http://127.0.0.1:8765/web/

GET  any project file (state.bin, ground.bin, solver.log, web/...)
POST /cmd   body = one or more command lines; appended to commands.txt,
            which the solver reads every step.

Listens on 127.0.0.1 only.
"""
import http.server
import os
import socketserver
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        # the state file changes every few steps: never cache it
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if self.path != "/cmd":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8", "replace")
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        with open(os.path.join(ROOT, "commands.txt"), "a") as f:
            for ln in lines:
                f.write(ln + "\n")
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    with Server(("127.0.0.1", PORT), Handler) as httpd:
        print(f"HydroSim web viewer: http://127.0.0.1:{PORT}/web/  (Ctrl-C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass

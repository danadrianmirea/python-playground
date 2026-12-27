"""Preview the Beat Runner web release on localhost."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "dist" / "beat-runner" / "Web"


class PreviewHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local port (default 8000)")
    parser.add_argument("--build", action="store_true", help="Rebuild Web before serving")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    if args.build:
        subprocess.run([sys.executable, ROOT / "release_beat_runner.py", "Web"], check=True)
    if not (WEB / "index.html").is_file():
        parser.error("Web build missing. Run again with --build.")

    handler = partial(PreviewHandler, directory=str(WEB))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        parser.error(f"Cannot start preview on port {args.port}. {exc}")
    with server:
        print(f"Open http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

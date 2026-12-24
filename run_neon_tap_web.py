"""Preview Neon Tap locally. The hosted pygbag runtime requires internet access."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

import release_neon_tap as release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild the web version before serving")
    parser.add_argument("--port", type=int, default=0, help="Local port (default: choose a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535")

    target, files = release.CHANNELS["html5"]
    directory = release.DIST / target
    if args.build or not all((directory / name).is_file() for name in files):
        release.main([target])

    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Neon Tap at {url}  (Ctrl+C to stop)", flush=True)
        try:
            if not args.no_browser:
                webbrowser.open_new_tab(url)
            server.serve_forever()
        except KeyboardInterrupt:
            print("Preview stopped.")


if __name__ == "__main__":
    main()

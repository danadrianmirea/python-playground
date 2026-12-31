"""Preview Emberhold locally. The hosted pygbag runtime requires internet access."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import platform
import shutil
import subprocess
import webbrowser

import release_emberhold as release


def launch_safe(url):
    """Use a fresh browser process so glibc reads the setting at startup."""
    browser = shutil.which("waterfox") or shutil.which("firefox")
    if not browser or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("--safe requires Waterfox or Firefox on x86-64 Linux")
    profile = Path.home() / ".local/share/emberhold/web-preview"
    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = os.environ.copy()
    tuning = "glibc.cpu.x86_non_temporal_threshold=1073741824"
    env["GLIBC_TUNABLES"] = ":".join(filter(None, (env.get("GLIBC_TUNABLES"), tuning)))
    print("Using a separate browser profile with its own local saves.", flush=True)
    return subprocess.Popen([browser, "-no-remote", "-profile", str(profile), url], env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild the web version before serving")
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000, use 0 for a free port)")
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--safe", action="store_true",
                         help="Use a separate Waterfox/Firefox profile and cached memory copies on x86-64 Linux")
    browser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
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
        print(f"Emberhold at {url}  (Ctrl+C to stop)", flush=True)
        if args.safe:
            launch_safe(url)
        elif not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Preview stopped.")


if __name__ == "__main__":
    main()

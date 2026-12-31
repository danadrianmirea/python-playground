"""Bundle the CPython 3.12 runtime used by Pygbag 0.9.3."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from game_release_tools import TOOLS

CDN = "https://pygame-web.github.io/cdn/"
CACHE = TOOLS / "emberhold-cdn"
WHEEL = "cp312/pygame_ce-2.5.7-cp312-cp312-wasm32_bi_emscripten.whl"
INDEX = "index-0.9.3-cp312.json"
HASHES = {
    "0.9.3/cpython312/main.data": "b068df4d59b06b113cfc3c4d6419bdf699d2c2eeb547c9119e2044c98cdc4a59",
    "0.9.3/cpython312/main.js": "01c4e4dc7145a482ad259d8272ce73d97b58ec2a141bfb57e620347730d159c7",
    "0.9.3/cpython312/main.wasm": "3cfb882de90feeb367325f0c58731932880c8f424fb5a670b98d035ae862b280",
    "0.9.3/cpythonrc.py": "b8a0b8168b58ef7c38c17d4705c9cbe1751fa667a0a6d26ed26f0537134735de",
    "0.9.3/empty.html": "b0693dc92f76e08bf1485b3dd9b514a2e31dfd6f39422a6b60edb722671dc98f",
    "0.9.3/pythons.js": "6da43e3e62c3db933421b99681e8ef99ed9b0ce1589ed8a0c69b88443278e019",
    WHEEL: "4f2caa3020592950565f3649c41e2eeacd001be93da892d60e5a4a43d893a323",
}
LICENSES = Path(__file__).parent / "licenses/emberhold"
NOTICES = ("pygbag.txt", "python.txt", "pygame-ce.txt")
FILES = {"runtime/" + name for name in (*HASHES, INDEX, *NOTICES)}


def fetch(name, digest):
    path = CACHE / name
    if path.is_file():
        data = path.read_bytes()
        if sha256(data).hexdigest() == digest:
            return data
    with urlopen(CDN + name, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected Pygbag runtime checksum for {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def bundle(output, html):
    root = output / "runtime"
    for name, digest in HASHES.items():
        data = fetch(name, digest)
        if name.endswith("/cpythonrc.py"):
            # Set the package source before Pygbag scans the game's imports.
            data = data.replace(b"platform.shell = shell",
                                b'platform.shell = shell\nos.environ["PYGPI"] = platform.window.emberholdRepo')
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for name in NOTICES:
        shutil.copyfile(LICENSES / name, root / name)
    (root / INDEX).write_text(json.dumps({"-CDN-": "runtime/", "pygame": WHEEL}), encoding="utf-8")
    # Resolve relative to the uploaded page, including itch's per-build path.
    html = html.replace(CDN, "runtime/")
    return html.replace('cdn : "runtime/0.9.3/",',
                        'cdn : new URL("runtime/0.9.3/", document.baseURI).href,').replace(
        "config = {", 'window.emberholdRepo = new URL("runtime/", document.baseURI).href;\nconfig = {', 1)

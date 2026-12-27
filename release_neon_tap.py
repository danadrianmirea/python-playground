"""Build Neon Tap for itch.io with Python 3.12.

python release_neon_tap.py                     # all supported targets
python release_neon_tap.py Web Linux Windows   # or select individual targets

Linux uses .venv/game-release when available.
Install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3 with pip.
For Windows builds on Linux, install Wine and Windows Python 3.12 with
pygame-ce and PyInstaller in .venv/game-release/windows/ or set WINE_PYTHON
to the interpreter path. Native Windows builds omit Linux.
Web builds require FFmpeg with libvorbis on PATH to encode song previews.
Web uses pygbag's hosted Emscripten runtime and requires internet access.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from game_release_tools import TOOLS, build_env, desktop_runner, web_startup

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "neon-tap"
CATALOG = json.loads((ROOT / "assets/neon_charts.json").read_text(encoding="utf-8"))
WEB_TRACKS = {entry["filename"] for entry in CATALOG[1:]}
CHANNELS = {
    "windows": ("Windows", {"NeonTap.exe"}),
    "linux": ("Linux", {"NeonTap"}),
    "html5": ("Web", {"index.html", "favicon.png", "neon-tap.data"} | WEB_TRACKS),
}


def stage_game(stage):
    shutil.copyfile(ROOT / "neon_tap.py", stage / "neon_tap.py")
    assets = ROOT / "assets"
    (stage / "assets").mkdir()
    for name in ["neon_charts.json", "neon_tap_title.png", "neon_tap_hit.ogg",
                 *(s["filename"] for s in CATALOG)]:
        shutil.copyfile(assets / name, stage / "assets" / name)


def desktop(stage, target):
    windows = target == "Windows"
    run = desktop_runner(stage, windows)
    run("-m", "PyInstaller", "--onefile", "--windowed",
        "--name", "NeonTap", "--workpath", f"build/{target}",
        "--add-data", "assets:assets", "neon_tap.py")
    exe = stage / "dist" / ("NeonTap.exe" if windows else "NeonTap")
    with exe.open("rb") as stream:
        if not stream.read(4).startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"Invalid {target} executable")
    if not windows:
        exe.chmod(0o755)
    return [exe]


def web(stage):
    app = stage / "neon-tap"
    # Keep title music locally available. Other tracks load on selection.
    assets = app / "assets"
    assets.mkdir(parents=True)
    for file in (stage / "assets").iterdir():
        if file.name not in WEB_TRACKS:
            shutil.copyfile(file, assets / file.name)
    # Every preview must work before the full track has arrived. The title
    # track is already bundled. Keep the offset in sync with LevelMenu.
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install FFmpeg with libvorbis to build Neon Tap web previews.")
    previews = assets / "previews"
    previews.mkdir()
    for name in sorted(WEB_TRACKS):
        subprocess.run([
            ffmpeg, "-nostdin", "-v", "error", "-ss", "15",
            "-i", stage / "assets" / name, "-t", "10",
            "-ac", "1", "-ar", "32000", "-c:a", "libvorbis", "-q:a", "1",
            previews / name,
        ], check=True)
    shutil.copyfile(stage / "neon_tap.py", app / "neon_tap.py")
    (app / "main.py").write_text("""import asyncio
import platform
import pygame
import neon_tap

async def main():
    platform.window.gameLoading("Preparing the title screen...")
    try:
        game = neon_tap.Game()
        game.draw()
    except Exception:
        platform.window.gameFailed()
        raise
    platform.window.gameReady()
    await game.run()

asyncio.run(main())
""", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pygbag", "--build", "--no_opt",
                    "--title", "Neon Tap", app.name], cwd=stage, env=build_env(web=True), check=True)
    output = app / "build/web"
    for name in WEB_TRACKS:
        shutil.copyfile(stage / "assets" / name, output / name)
    page = output / "index.html"
    html = page.read_text(encoding="utf-8")
    # Use one payload locally and on itch. A .data suffix prevents HTTP
    # servers from transparently decoding the gzip layer before tarfile.
    (output / "neon-tap.tar.gz").rename(output / "neon-tap.data")
    start = html.index("    if platform.window.location.host.find('.itch.zone')")
    end = html.index("    # preloader will change", start)
    html = html[:start] + '''    import tarfile
    platform.window.gameLoading("Loading game files...")
    try:
        async with platform.fopen("neon-tap.data", "rb") as archive:
            with tarfile.open(fileobj=archive, mode="r:*") as payload:
                payload.extractall(path=appdir.as_posix(), filter="tar")
    except Exception:
        platform.window.gameFailed()
        raise
    platform.window.gameLoading("Starting Pygame...")

''' + html[end:]
    # Start drawing immediately, even when the browser suspends audio.
    gate = html.index("    if not platform.window.MM.UME:")
    resume = html.index("    # start async top level machinery", gate)
    html = html[:gate] + html[resume:]
    for old, new in (
        ('<meta charset="UTF-8">', ''),
        ('<html lang="en-us">', '<html lang="en-us"><meta charset="UTF-8">'),
        ("<body>", "<body>\n" + web_startup("Neon Tap")),
        ('data-os="vtx,snd,gui"', 'data-os="stdout,snd,gui"'),
        ("ume_block : 1", "ume_block : 0"),
        ("Loading Neon Tap from neon-tap.apk", "Loading Neon Tap from neon-tap.data"),
        ("user_canvas_managed : 0", "user_canvas_managed : 1"),
        ("gui_divider : 2", "gui_divider : 1"),
        ("</head>", """<style>
body, html { margin:0; overflow:hidden; background:#0a061c !important; }
#canvas { position:fixed !important; inset:0 !important; margin:auto !important;
          width:100vw !important; height:100vh !important; outline:none; }
</style></head>"""),
    ):
        if old not in html:
            raise ValueError(f"Unexpected pygbag template, missing {old}")
        html = html.replace(old, new, 1)
    page.write_text(html, encoding="utf-8")
    return [output / name for name in sorted(CHANNELS["html5"][1])]


def main(targets=None):
    if not targets:
        targets = ["Windows", "Web"]
        if sys.platform == "linux":
            targets.append("Linux")
    DIST.mkdir(parents=True, exist_ok=True)
    for target in targets:
        if target == "Linux" and sys.platform != "linux":
            raise SystemExit("Build Linux on a Linux host.")
        with TemporaryDirectory(dir=DIST) as folder:
            stage = Path(folder)
            stage_game(stage)
            files = web(stage) if target == "Web" else desktop(stage, target)
            archive = stage / f"NeonTap-{target}.zip"
            # The web payload is already gzip, Vorbis and PNG. Avoid a
            # second decompression pass when extracting the release.
            compression = ZIP_STORED if target == "Web" else ZIP_DEFLATED
            with ZipFile(archive, "w", compression) as package:
                for file in files:
                    package.write(file, file.name)
            with ZipFile(archive) as package:
                if package.testzip():
                    raise ValueError(f"Corrupt archive: {archive.name}")
            release = DIST / target
            release.mkdir(exist_ok=True)
            for file in files:
                file.replace(release / file.name)
            archive.replace(DIST / archive.name)
            print("Created", DIST / archive.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", metavar="TARGET")
    args = parser.parse_args()
    if set(args.targets) - {name for name, _ in CHANNELS.values()}:
        parser.error("Choose Windows, Linux or Web.")
    main(args.targets)

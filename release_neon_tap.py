"""Build Neon Tap for itch.io with Python 3.12.

python release_neon_tap.py                     # all supported targets
python release_neon_tap.py Web Linux Windows   # or select individual targets

Install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3 with pip.
On Linux, install Wine and set WINE_PYTHON to a Windows Python 3.12
with pygame-ce and PyInstaller installed. Native Windows builds omit Linux.
Web uses pygbag's hosted Emscripten runtime and requires internet access.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "neon-tap"
TOOLS = ROOT / ".venv" / "neon-release"
CHANNELS = {
    "windows": ("Windows", {"NeonTap.exe"}),
    "linux": ("Linux", {"NeonTap"}),
    "html5": ("Web", {"index.html", "favicon.png", "neon-tap.data", "songs.data"}),
}


def stage_game(stage):
    shutil.copyfile(ROOT / "neon_tap.py", stage / "neon_tap.py")
    assets = ROOT / "assets"
    songs = json.loads((assets / "neon_charts.json").read_text(encoding="utf-8"))
    (stage / "assets").mkdir()
    for name in ["neon_charts.json", "neon_tap_title.png", "neon_tap_hit.ogg",
                 *(s["filename"] for s in songs)]:
        shutil.copyfile(assets / name, stage / "assets" / name)


def build_env():
    env = os.environ.copy()
    local = TOOLS / "linux"
    if sys.platform == "linux" and local.is_dir():
        env.update(PYTHONPATH=str(local), PYTHONNOUSERSITE="1")
    return env


def desktop(stage, target):
    env = build_env()
    python = [sys.executable]
    windows = target == "Windows"
    if windows and os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if not wine:
            raise SystemExit("Install Wine or build Windows on a Windows host.")
        local = TOOLS / "windows" / "python.exe"
        python = [wine, env.get("WINE_PYTHON", str(local) if local.exists() else "python.exe")]
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.setdefault("WINEDEBUG", "-all")
    subprocess.run([*python, "-m", "PyInstaller", "--onefile", "--windowed",
                    "--name", "NeonTap", "--workpath", f"build/{target}",
                    "--add-data", "assets:assets", "neon_tap.py"],
                   cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL)
    exe = stage / "dist" / ("NeonTap.exe" if windows else "NeonTap")
    with exe.open("rb") as stream:
        if not stream.read(4).startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"Invalid {target} executable")
    if not windows:
        exe.chmod(0o755)
    return [exe]


def web(stage):
    app = stage / "neon-tap"
    # Load the large soundtrack after pygame's WASM extensions have initialized.
    assets = app / "assets"
    assets.mkdir(parents=True)
    with tarfile.open(stage / "songs.data", "w") as music:
        for file in (stage / "assets").iterdir():
            if file.suffix == ".ogg" and file.name != "neon_tap_hit.ogg":
                music.add(file, arcname=file.name)
            else:
                shutil.copyfile(file, assets / file.name)
    shutil.copyfile(stage / "neon_tap.py", app / "neon_tap.py")
    (app / "main.py").write_text("""import asyncio
import platform
import tarfile
import pygame
import neon_tap

async def main():
    platform.window.infobox.style.display = "block"
    platform.window.infobox.innerText = "Loading Neon Tap soundtrack..."
    async with platform.fopen("songs.data", "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r:") as music:
            music.extractall(path=neon_tap.ASSETS, filter="data")
    platform.window.infobox.style.display = "none"
    await neon_tap.main()

asyncio.run(main())
""", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pygbag", "--build", "--no_opt",
                    "--title", "Neon Tap", app.name], cwd=stage, env=build_env(), check=True)
    output = app / "build/web"
    shutil.move(stage / "songs.data", output / "songs.data")
    page = output / "index.html"
    html = page.read_text(encoding="utf-8")
    # Use one payload locally and on itch. A .data suffix prevents HTTP
    # servers from transparently decoding the gzip layer before tarfile.
    (output / "neon-tap.tar.gz").rename(output / "neon-tap.data")
    start = html.index("    if platform.window.location.host.find('.itch.zone')")
    end = html.index("    # preloader will change", start)
    html = html[:start] + '''    import tarfile
    # itch.io can serve the archive uncompressed, so let tarfile detect gzip.
    async with platform.fopen("neon-tap.data", "rb") as archive:
        with tarfile.open(fileobj=archive, mode="r:*") as payload:
            payload.extractall(path=appdir.as_posix(), filter="tar")

''' + html[end:]
    # Start drawing immediately, even when the browser suspends audio.
    gate = html.index("    if not platform.window.MM.UME:")
    resume = html.index("    # start async top level machinery", gate)
    html = html[:gate] + html[resume:]
    for old, new in (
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
            with ZipFile(archive, "w", ZIP_DEFLATED) as package:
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

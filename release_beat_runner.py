"""Build Beat Runner for itch.io with Python 3.12.

python release_beat_runner.py                     # all supported targets
python release_beat_runner.py Web Linux Windows   # or select individual targets

Install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3 with pip.
On Linux, install Wine and set WINE_PYTHON to a Windows Python 3.12
with pygame-ce and PyInstaller installed. Native Windows builds omit Linux.
Web uses pygbag's hosted Emscripten runtime and requires internet access.
"""

import argparse
from beat_runner_game.levels import TRACK_IDS
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "beat-runner"
TOOLS = ROOT / ".venv" / "game-release"
WEB_TRACKS = {f"{track + 1:02}.ogg" for track in TRACK_IDS[1:]}
CHANNELS = {
    "windows": ("Windows", {"BeatRunner.exe"}),
    "linux": ("Linux", {"BeatRunner"}),
    "html5": ("Web", {"index.html", "favicon.png", "beat-runner.data", "startup.data"} | WEB_TRACKS),
}


def stage_game(stage):
    shutil.copyfile(ROOT / "beat_runner.py", stage / "beat_runner.py")
    # The offline soundtrack generator is not needed at runtime.
    shutil.copytree(
        ROOT / "beat_runner_game",
        stage / "beat_runner_game",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "produce.py"),
    )
    assets = Path("assets/beat_runner")
    (stage / assets).mkdir(parents=True)
    shutil.copytree(ROOT / assets / "fonts", stage / assets / "fonts")
    for track in TRACK_IDS:
        file = assets / f"{track+1:02}.ogg"
        with (ROOT / file).open("rb") as stream:
            if stream.read(4) != b"OggS":
                raise ValueError(f"Invalid track: {file}")
        shutil.copyfile(ROOT / file, stage / file)


def build_env(web=False):
    env = os.environ.copy()
    local = TOOLS / "linux"
    if web and (TOOLS / "python/pygbag").is_dir():
        local = TOOLS / "python"
    if sys.platform == "linux" and local.is_dir() and sys.prefix == sys.base_prefix:
        env.update(PYTHONPATH=str(local), PYTHONNOUSERSITE="1")
    return env


def desktop(stage, target):
    env = build_env()
    python = [sys.executable]
    windows = target == "Windows"
    if windows and os.name != "nt":
        local = TOOLS / "usr/lib/wine"
        if (local / "wine64").is_file() and "WINE_PYTHON" not in env:
            python = [local / "wine64", TOOLS / "tools/python.exe"]
            env.update(
                WINEPREFIX=str(TOOLS / "prefix"),
                WINESERVER=str(local / "wineserver64"),
                WINELOADER=str(python[0]),
            )
        else:
            wine = shutil.which("wine") or shutil.which("wine64")
            if not wine:
                raise SystemExit("Install Wine or build Windows on a Windows host.")
            bundled = TOOLS / "windows" / "python.exe"
            default = str(bundled) if bundled.is_file() else "python.exe"
            python = [wine, env.get("WINE_PYTHON", default)]
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.setdefault("WINEDEBUG", "-all")

    def run(*args):
        # Wine needs usable standard handles even from a detached terminal.
        command = [*python, *args]
        result = subprocess.run(
            command,
            cwd=stage,
            env=env,
            input=b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout.decode(errors="replace"), flush=True)
        result.check_returncode()

    run(
        "-c",
        "import sys; sys.path.insert(0,'.'); import pygame.base, pygame.font, pygame.mixer, beat_runner_game.game",
    )
    run(
        "-m",
        "PyInstaller",
        "--onefile",
        "--windowed",
        "--name",
        "BeatRunner",
        "--workpath",
        f"build/{target}",
        "--add-data",
        "assets:assets",
        "beat_runner.py",
    )
    exe = stage / "dist" / ("BeatRunner.exe" if windows else "BeatRunner")
    with exe.open("rb") as stream:
        if not stream.read(4).startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"Invalid {target} executable")
    if not windows:
        exe.chmod(0o755)
    return [exe]


def web(stage):
    app = stage / "beat-runner"
    # Only the main menu song and fonts are needed before the first frame.
    app.mkdir()
    shutil.copytree(stage / "beat_runner_game", app / "beat_runner_game")
    with tarfile.open(stage / "startup.data", "w") as music:
        music.add(stage / "assets/beat_runner/fonts", arcname="fonts")
        first = stage / "assets/beat_runner" / f"{TRACK_IDS[0]+1:02}.ogg"
        music.add(first, arcname=first.name)
    (app / "main.py").write_text(
        """import asyncio
import platform
import tarfile
import pygame
from pathlib import Path
from beat_runner_game.game import Game

async def main():
    platform.window.infobox.style.display = "block"
    platform.window.infobox.innerText = "Loading Beat Runner..."
    assets = Path(__file__).resolve().parent / "assets" / "beat_runner"
    assets.mkdir(parents=True,exist_ok=True)
    async with platform.fopen("startup.data", "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r:") as music:
            music.extractall(path=assets, filter="data")
    platform.window.infobox.style.display = "none"
    await Game().loop()

asyncio.run(main())
""",
        encoding="utf-8",
    )
    # Reuse pygbag's versioned template cache on offline development hosts.
    cache = ROOT / "build/beat-runner/web-cache"
    extra = []
    template = cache / "27613e24ba16d44f2a5c88150c6d64e5.tmpl"
    icon = cache / "29a2a48092f8c1a6595a20019f830691.png"
    if template.is_file() and icon.is_file():
        extra = ["--template", str(template), "--icon", str(icon)]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pygbag",
            "--build",
            "--no_opt",
            "--width",
            "1920",
            "--height",
            "1080",
            "--title",
            "Beat Runner",
            *extra,
            app.name,
        ],
        cwd=stage,
        env=build_env(web=True),
        check=True,
    )
    if not extra:
        for asset in (template, icon):
            downloaded = app / "build/web-cache" / asset.name
            if downloaded.is_file():
                cache.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(downloaded, asset)
    output = app / "build/web"
    shutil.move(stage / "startup.data", output / "startup.data")
    for name in WEB_TRACKS:
        shutil.copyfile(stage / "assets/beat_runner" / name, output / name)
    page = output / "index.html"
    html = page.read_text(encoding="utf-8")
    # Use one payload locally and on itch. A .data suffix prevents HTTP
    # servers from transparently decoding the gzip layer before tarfile.
    (output / "beat-runner.tar.gz").rename(output / "beat-runner.data")
    start = html.index("    if platform.window.location.host.find('.itch.zone')")
    end = html.index("    # preloader will change", start)
    html = html[:start] + """    import tarfile
    # itch.io can serve the archive uncompressed, so let tarfile detect gzip.
    async with platform.fopen("beat-runner.data", "rb") as archive:
        with tarfile.open(fileobj=archive, mode="r:*") as payload:
            payload.extractall(path=appdir.as_posix(), filter="tar")

""" + html[end:]
    # Start drawing immediately, even when the browser suspends audio.
    gate = html.index("    if not platform.window.MM.UME:")
    resume = html.index("    # start async top level machinery", gate)
    html = html[:gate] + html[resume:]
    for old, new in (
        ("ume_block : 1", "ume_block : 0"),
        (
            "Loading Beat Runner from beat-runner.apk",
            "Loading Beat Runner from beat-runner.data",
        ),
        ("user_canvas_managed : 0", "user_canvas_managed : 1"),
        ("gui_divider : 2", "gui_divider : 1"),
        (
            "</head>",
            """<style>
body, html { margin:0; overflow:hidden; background:#0a061c !important; }
#canvas { position:fixed !important; inset:0 !important; margin:auto !important;
          width:min(100vw,177.7777778vh) !important; height:min(100vh,56.25vw) !important;
          image-rendering:auto !important; outline:none; }
</style></head>""",
        ),
    ):
        if old not in html:
            raise ValueError(f"Unexpected pygbag template, missing {old}")
        html = html.replace(old, new, 1)
    page.write_text(html, encoding="utf-8")
    return [output / name for name in sorted(CHANNELS["html5"][1])]


def main(targets=None):
    if not targets:
        targets = ["Web"]
        if sys.platform in ("linux", "win32"):
            targets.append("Windows")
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
            archive = stage / f"BeatRunner-{target}.zip"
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("targets", nargs="*", metavar="TARGET")
    args = parser.parse_args()
    if set(args.targets) - {name for name, _ in CHANNELS.values()}:
        parser.error("Choose Windows, Linux or Web.")
    main(args.targets)

"""Build LastBurn for itch.io with Python 3.12.

python release_last_burn.py                     # all supported targets
python release_last_burn.py Web Linux Windows   # or select individual targets

Linux uses .venv/game-release when available.
Install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3 with pip.
For Windows builds on Linux, install Wine and Windows Python 3.12 with
pygame-ce and PyInstaller in .venv/game-release/windows/ or set WINE_PYTHON
to the interpreter path. Native Windows builds omit Linux.
Web builds need internet access. The resulting ZIP includes the runtime.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import emberhold_runtime
from game_release_tools import TOOLS, build_env, desktop_runner, web_startup

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "last-burn"
CHANNELS = {
    "windows": ("Windows", {"LastBurn.exe"}),
    "linux": ("Linux", {"LastBurn"}),
    "html5": ("Web", {"index.html", "favicon.png", "last_burn.data", "media.data", *emberhold_runtime.FILES}),
}


def stage_game(stage):
    assets = Path("assets/last_burn")
    shutil.copytree(ROOT / assets, stage / assets)
    for name in ("last_burn.py", "last_burn_systems.py"):
        shutil.copyfile(ROOT / name, stage / name)


def desktop(stage, target):
    windows = target == "Windows"
    run = desktop_runner(stage, windows)
    run("-m", "PyInstaller", "--onefile", "--windowed",
        "--name", "LastBurn", "--workpath", f"build/{target}",
        "--add-data", "assets:assets", "last_burn.py")
    exe = stage / "dist" / ("LastBurn.exe" if windows else "LastBurn")
    with exe.open("rb") as stream:
        if not stream.read(4).startswith(b"MZ" if windows else b"\x7fELF"):
            raise ValueError(f"Invalid {target} executable")
    if not windows:
        exe.chmod(0o755)
    return [exe]


def web(stage):
    app = stage / "last_burn"
    app.mkdir()
    stage_game(app)
    # Load media only after the browser has finished instantiating Pygame.
    with ZipFile(stage / "media.data", "w") as media:
        for asset in (app / "assets/last_burn").iterdir():
            media.write(asset, asset.name)
            asset.unlink()
    (app / "main.py").write_text("""import asyncio
import platform
import pygame
from zipfile import ZipFile
import last_burn

async def main():
    platform.window.gameLoading("Preparing the title screen...")
    try:
        async with platform.fopen("media.data", "rb") as archive:
            with ZipFile(archive) as media:
                media.extractall(last_burn.ASSETS)
        await last_burn.main()
    except Exception:
        platform.window.gameFailed()
        raise

asyncio.run(main())
""", encoding="utf-8")
    template = stage / "default.tmpl"
    name = "0.9.3/default.tmpl"
    template.write_bytes(emberhold_runtime.fetch(name, "42404ac4680640d3898e8a28cdd4bc79624b5b4a34ebdd2c2aac4088ebd956af"))
    subprocess.run([sys.executable, "-c", """
import pygame as pg
from last_burn import ship, V
icon = pg.Surface((64,64))
icon.fill('#060e20')
ship(icon,V(30,34),V(1,-1).normalize(),1.7)
pg.image.save(icon,'../favicon.png')
"""], cwd=app, env=build_env(web=True), check=True)
    subprocess.run([sys.executable, "-m", "pygbag", "--template", template.name, "--build", "--no_opt",
                    "--title", "LastBurn", app.name], cwd=stage, env=build_env(web=True), check=True)
    output = app / "build/web"
    (stage / "media.data").replace(output / "media.data")
    page = output / "index.html"
    html = page.read_text(encoding="utf-8")
    # Use one payload locally and on itch. A .data suffix prevents HTTP
    # servers from transparently decoding the gzip layer before tarfile.
    (output / "last_burn.tar.gz").rename(output / "last_burn.data")
    start = html.index("    if platform.window.location.host.find('.itch.zone')")
    end = html.index("    # preloader will change", start)
    html = html[:start] + '''    import tarfile
    platform.window.gameLoading("Loading game files...")
    try:
        async with platform.fopen("last_burn.data", "rb") as archive:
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
    # Our tarfile loader never mounts an APK. Skip the blocking BrowserFS
    # script, which the hosted runtime no longer reliably serves.
    html = "".join(line for line in html.splitlines(keepends=True)
                   if not ('<script src="' in line and '/browserfs.min.js"' in line))
    for old, new in (
        ('<meta charset="UTF-8">', ''),
        ('<html lang="en-us">', '<html lang="en-us"><meta charset="UTF-8">'),
        ("<body>", "<body>\n" + web_startup("Last Burn")),
        ('data-os="vtx,snd,gui"', 'data-os="stdout,snd,gui"'),
        ("ume_block : 1", "ume_block : 0"),
        ("Loading LastBurn from last_burn.apk", "Loading LastBurn from last_burn.data"),
        ("user_canvas_managed : 0", "user_canvas_managed : 1"),
        ("gui_divider : 2", "gui_divider : 1"),
        ("</head>", """<style>
body, html { margin:0; overflow:hidden; background:#0a061c !important; }
#canvas { position:fixed !important; inset:0 !important; margin:auto !important;
          width:min(100vw, 157.894737vh) !important; height:min(100vh, 63.333333vw) !important; outline:none; }
</style></head>"""),
    ):
        if old not in html:
            raise ValueError(f"Unexpected pygbag template, missing {old}")
        html = html.replace(old, new, 1)
    html = emberhold_runtime.bundle(output, html)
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
            if target != "Web":
                stage_game(stage)
            files = web(stage) if target == "Web" else desktop(stage, target)
            archive = stage / f"LastBurn-{target}.zip"
            base = stage / "last_burn/build/web" if target == "Web" else stage / "dist"

            with ZipFile(archive, "w", ZIP_DEFLATED) as package:
                for file in files:
                    package.write(file, file.relative_to(base))
            with ZipFile(archive) as package:
                if package.testzip():
                    raise ValueError(f"Corrupt archive: {archive.name}")
            release = DIST / target
            release.mkdir(exist_ok=True)
            for file in files:
                destination = release / file.relative_to(base)
                destination.parent.mkdir(parents=True, exist_ok=True)
                file.replace(destination)
            archive.replace(DIST / archive.name)
            print("Created", DIST / archive.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", metavar="TARGET")
    args = parser.parse_args()
    if set(args.targets) - {name for name, _ in CHANNELS.values()}:
        parser.error("Choose Windows, Linux or Web.")
    main(args.targets)

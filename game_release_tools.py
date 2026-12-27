"""Shared Python and Wine selection for desktop and web releases."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent / ".venv" / "game-release"


def build_env(web=False):
    env = os.environ.copy()
    local = TOOLS / "linux"
    if web and (TOOLS / "python/pygbag").is_dir():
        local = TOOLS / "python"
    if sys.platform == "linux" and local.is_dir() and sys.prefix == sys.base_prefix:
        env.update(PYTHONPATH=str(local), PYTHONNOUSERSITE="1")
    return env


def desktop_runner(stage, windows):
    env = build_env()
    python = [sys.executable]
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

    return run


def web_startup(title, hardware_hints=""):
    """Build the inline loader with a separate retry key for each game."""
    template = Path(__file__).with_name("game_web_startup.html").read_text(encoding="utf-8")
    return (template.replace("@TITLE@", title.upper())
            .replace("@GAME@", title)
            .replace("@SLUG@", title.lower().replace(" ", "-"))
            .replace("@HARDWARE_HINTS@", hardware_hints))

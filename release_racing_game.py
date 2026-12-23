"""Build itch.io releases (Linux, Windows and Web on Linux hosts) with Python 3.12 from the repository root.

Windows hosts build Windows and Web only.
Windows: python -m pip install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3
         python release_racing_game.py

Linux: python3 release_racing_game.py uses the per-user Apex Rush tools if installed.
       Otherwise install Wine and Windows Python 3.12 x64 in its prefix.
       python3 -m pip install pygbag==0.9.3 pygame-ce==2.5.8 pyinstaller==6.16.0
       wine python.exe -m pip install pygame-ce==2.5.8 pyinstaller==6.16.0
       python3 release_racing_game.py
Set WINE_PYTHON to the Windows python.exe path if it isn't on Wine's PATH.
The web build downloads pygbag's template and uses its hosted WASM runtime.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ART = Path("assets/apex.png")
TOOLS = Path.home() / ".local/share/apex-rush"


def windows(stage):
    python = [sys.executable]
    env = os.environ.copy()
    if os.name != "nt":
        local = TOOLS / "usr/lib/wine"
        if (local / "wine64").is_file() and "WINE_PYTHON" not in env:
            python = [local / "wine64", TOOLS / "tools/python.exe"]
            env.update(WINEPREFIX=str(TOOLS / "prefix"), WINEDEBUG="-all",
                       WINESERVER=str(local / "wineserver64"), WINELOADER=str(python[0]))
        else:
            wine = shutil.which("wine") or shutil.which("wine64")
            if not wine:
                raise SystemExit("Install Wine and Windows Python first. See the script header.")
            python = [wine, env.get("WINE_PYTHON", "python.exe")]
        # Host Python packages can shadow the Windows pygame DLLs under Wine.
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    return desktop(stage, python, env, "Windows", "ApexRush.exe", b"MZ")


def linux(stage):
    env = os.environ.copy()
    local = TOOLS / "linux"
    if (local / "PyInstaller").is_dir():
        env["PYTHONPATH"] = str(local)
        env["PYTHONNOUSERSITE"] = "1"
    return desktop(stage, [sys.executable], env, "Linux", "ApexRush", b"\x7fELF")


def desktop(stage, python, env, target, filename, magic):
    subprocess.run([*python, "-c", "import pygame.base, pygame.font, pygame.mixer"],
                   cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL)
    subprocess.run([
        *python, "-m", "PyInstaller", "--onefile", "--windowed", "--name", "ApexRush",
        "--workpath", f"build/{target}", "--add-data", "assets/apex.png:assets", "racing_game.py",
    ], cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL)
    exe = stage / "dist" / filename
    with exe.open("rb") as stream:
        if stream.read(len(magic)) != magic:
            raise ValueError(f"Invalid {target} executable")
    if target == "Linux":
        exe.chmod(0o755)
    return [exe]


def configure_web(page):
    """Override pygbag 0.9.3's click gate and JavaScript canvas sizing."""
    html = page.read_text(encoding="utf-8")
    for old, new in (
        ("ume_block : 1", "ume_block : 0"),
        ("user_canvas_managed : 0", "user_canvas_managed : 1"),
        ("gui_divider : 2", "gui_divider : 1"),
        ("</head>", """<style>
html, body {
    overflow: hidden;
    background: #141b23 !important;
    margin: 0;
}
#canvas {
    position: fixed !important;
    inset: 0 !important;
    margin: auto !important;
    width: 100vw !important;
    height: 100vh !important;
    outline: none;
}
#infobox {
    background: #141b23;
    color: #ffdb45;
}
#cupSeedDialog {
    background: #141b23; color: #ffdb45; border: 0; border-radius: 12px;
    padding: 24px; width: min(460px, 80vw);
}
#cupSeedDialog::backdrop { background: #000a; }
#cupSeedDialog input { width: 100%; margin: 16px 0; padding: 10px; box-sizing: border-box; }
#cupSeedDialog button { background: #ffdb45; padding: 8px 18px; border: 0; border-radius: 5px; }
</style></head>"""),
        ("</body>", """<dialog id="cupSeedDialog">
<form method="dialog">
    <label for="cupSeedInput"></label>
    <input id="cupSeedInput" autocomplete="off" spellcheck="false" maxlength="160">
    <button value="ok"></button>
    <button value="cancel">Cancel</button>
</form></dialog>
<script>
// Embedded games may lack clipboard permission. Let the player use native text selection.
// Register before SDL so it cannot consume the dialog's native editing shortcuts.
const seedDialog = document.getElementById("cupSeedDialog");
for (const type of ["keydown", "keypress", "keyup", "copy", "cut", "paste"]) {
    window.addEventListener(type, event => {
        if (seedDialog.open) event.stopImmediatePropagation();
    }, true);
}
window.apexClipboard = async (action, code, kind) => {
    window.apexClipboardResult = "";
    const paste = action === "paste";
    const policy = document.permissionsPolicy || document.featurePolicy;
    const allowed = !policy || policy.allowsFeature(paste ? "clipboard-read" : "clipboard-write");
    if (allowed && navigator.clipboard) {
        try {
            if (paste) {
                const text = await navigator.clipboard.readText();
                window.apexClipboardResult = "paste:" + text.slice(0, 160);
            } else {
                await navigator.clipboard.writeText(code);
                window.apexClipboardResult = "copied";
            }
            return;
        } catch {
            // A browser can still require a fresh user gesture or deny permission.
        }
    }
    const dialog = seedDialog;
    const input = dialog.querySelector("input");
    const mod = navigator.platform.includes("Mac") ? "⌘" : "Ctrl+";
    dialog.querySelector("label").textContent = paste
        ? "Paste a " + kind + " seed (" + mod + "V)"
        : "Copy the selected " + kind + " seed (" + mod + "C)";
    dialog.querySelector("button").textContent = paste ? "Load " + kind : "Done";
    dialog.returnValue = "";
    input.readOnly = !paste;
    input.value = paste ? "" : code;
    dialog.onclose = () => {
        window.apexClipboardResult = paste && dialog.returnValue === "ok"
            ? "paste:" + input.value : "cancel";
        document.getElementById("canvas").focus();
    };
    dialog.showModal();
    input.focus();
    input.select();
};
</script></body>"""),
    ):
        if old not in html:
            raise ValueError(f"Unexpected pygbag template, missing {old}")
        html = html.replace(old, new, 1)
    page.write_text(html, encoding="utf-8")


def web(stage):
    app = stage / "apex-rush"
    (app / "assets").mkdir(parents=True)
    shutil.copyfile(stage / "racing_game.py", app / "main.py")
    shutil.copyfile(stage / ART, app / ART)
    env = os.environ.copy()
    if (TOOLS / "python/pygbag").is_dir():
        env["PYTHONPATH"] = str(TOOLS / "python")
    subprocess.run([
        sys.executable, "-m", "pygbag", "--build", "--no_opt", "--title",
        "Apex Rush", app.name,
    ], cwd=stage, env=env, check=True)
    output = app / "build/web"
    configure_web(output / "index.html")
    # The pygbag launcher uses the APK on itch.io and the tarball elsewhere.
    return [output / name for name in (
        "index.html", "favicon.png", "apex-rush.apk", "apex-rush.tar.gz"
    )]


def write_linux_launcher(release):
    """Keep the local Wine launcher outside the Windows download."""
    launcher = release / "play.sh"
    launcher.write_text('''#!/bin/sh
set -eu
cd "$(dirname "$0")"
base="$HOME/.local/share/apex-rush"
export WINEPREFIX="$base/prefix"
export WINELOADER="$base/usr/lib/wine/wine64"
export WINESERVER="$base/usr/lib/wine/wineserver64"
export WINEDEBUG="-all"
exec "$WINELOADER" "$PWD/ApexRush.exe" "$@"
''', encoding="utf-8")
    launcher.chmod(0o755)


def write_web_launcher(release):
    """Preview the packaged files locally without adding the launcher to itch.io."""
    launcher = release / "play.sh"
    launcher.write_text('''#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python3 - <<'PY'
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

with ThreadingHTTPServer(("127.0.0.1", 0), SimpleHTTPRequestHandler) as server:
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Apex Rush at {url}  (Ctrl+C to stop)", flush=True)
    try:
        webbrowser.open_new_tab(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("Preview stopped.")
PY
''', encoding="utf-8")
    launcher.chmod(0o755)


def main():
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DIST) as folder:
        stage = Path(folder)
        (stage / "assets").mkdir()
        for source in (Path("racing_game.py"), ART):
            shutil.copyfile(ROOT / source, stage / source)
        builds = {"Windows": windows, "Web": web}
        if sys.platform == "linux":
            builds["Linux"] = linux
        for target, build in builds.items():
            files = build(stage)
            archive = stage / f"ApexRush-{target}.zip"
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
            if target == "Windows" and sys.platform == "linux" and (TOOLS / "usr/lib/wine/wine64").is_file():
                write_linux_launcher(release)
            elif target == "Web":
                write_web_launcher(release)
            print("Created", DIST / archive.name, flush=True)


if __name__ == "__main__":
    main()

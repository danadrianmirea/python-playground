"""Publish Beat Runner to itch.io with Butler.

Run python3 publish_beat_runner.py to publish the existing Windows, web and Linux
builds from dist/beat-runner. Pass --rebuild to build them first.
On first use, enter the project URL and authorize Butler in your browser.
After the first push, set the project type to HTML and enable browser play
on the html5 upload. Review any older manual uploads separately.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

import release_beat_runner as release

PROJECT_FILE = Path.home() / ".config" / "beat_runner" / "itch-project"
CHANNELS = release.CHANNELS


def project_name(value):
    match = re.fullmatch(
        r"(?:https://([\w-]+)\.itch\.io|([\w-]+))/([\w-]+)/?",
        value.strip().lower(),
        re.ASCII,
    )
    if not match:
        raise SystemExit("Expected https://username.itch.io/game or username/game")
    return f"{match[1] or match[2]}/{match[3]}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project", help="Override the saved itch.io URL for this run")
    parser.add_argument("--version", help="Optional release label for all channels")
    build = parser.add_mutually_exclusive_group()
    build.add_argument(
        "--rebuild", action="store_true", help="Rebuild the ZIPs before publishing"
    )
    build.add_argument(
        "--existing",
        action="store_true",
        help="Publish the current ZIPs without rebuilding (default)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect existing ZIPs without login, build or upload",
    )
    parser.add_argument(
        "--login", action="store_true", help="Authorize Butler and exit"
    )
    args = parser.parse_args()
    local = release.TOOLS / "butler" / ("butler.exe" if os.name == "nt" else "butler")
    butler = str(local) if local.is_file() else shutil.which("butler")
    if not butler and (args.login or not args.dry_run):
        parser.error("Install Butler from https://itch.io/docs/butler/installing.html")
    if args.dry_run and (args.login or args.rebuild):
        parser.error("--dry-run cannot be combined with --login or --rebuild")
    if args.login:
        subprocess.run([butler, "login"], check=True)
        return

    target = args.project or os.getenv("BEAT_RUNNER_ITCH_PROJECT")
    if not target:
        target = PROJECT_FILE.read_text().strip() if PROJECT_FILE.exists() else ""
    if not target and not args.dry_run:
        target = project_name(
            input("Beat Runner itch.io project URL (saved for future runs): ")
        )
        PROJECT_FILE.parent.mkdir(parents=True, exist_ok=True)
        PROJECT_FILE.write_text(target + "\n")
    project = project_name(target) if target else "preview/beat-runner"
    if args.rebuild:
        release.main()

    # Check every archive before changing any channel.
    commands = []
    for channel, (platform, required) in CHANNELS.items():
        archive = release.DIST / f"BeatRunner-{platform}.zip"
        if (
            channel == "linux"
            and sys.platform != "linux"
            and (args.rebuild or not archive.exists())
        ):
            print(
                "Skipping Linux on this host. Use --existing with a Linux-built archive."
            )
            continue
        if not archive.is_file():
            raise SystemExit(
                f"Missing release archive: {archive}. Run with --rebuild first."
            )
        with ZipFile(archive) as package:
            if sorted(required) != sorted(package.namelist()) or package.testzip():
                raise SystemExit(f"Incomplete or corrupt release: {archive}")
            if (
                channel == "linux"
                and not (package.getinfo("BeatRunner").external_attr >> 16) & 0o111
            ):
                raise SystemExit(
                    f"Linux executable is missing execute permissions: {archive}"
                )
        command = [butler or "butler", "push", str(archive), f"{project}:{channel}"]
        if args.version:
            command.append(f"--userversion={args.version}")

        commands.append(command)

    if args.dry_run:
        for command in commands:
            print("Dry run:", subprocess.list2cmdline(command))
        return
    print(f"Publishing to {project}", flush=True)
    if (
        not os.getenv("BUTLER_API_KEY")
        and not (Path.home() / ".config/itch/butler_creds").is_file()
    ):
        subprocess.run([butler, "login"], check=True)
    for command in commands:
        print(command[3], flush=True)
        subprocess.run(command, check=True)
    print(
        "All uploads submitted. On first publish, enable browser play on the html5 upload."
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None

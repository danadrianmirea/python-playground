#!/usr/bin/env python3
"""Browse live Twitch follows or discover channels. Python 3.9+, Linux.

Examples
  python3 twitchpick.py --demo
  python3 twitchpick.py
  python3 twitchpick.py --hide "League of Legends" --hide "Just Chatting"
  python3 twitchpick.py --hide-streamer somechannel
  python3 twitchpick.py --browse --lang en --min 5 --max 50
  python3 twitchpick.py --game "Celeste" --max 30
  python3 twitchpick.py --unhide "Just Chatting"

Setup
  Install Streamlink and mpv (or VLC with --player vlc) for playback. Browsing uses only Python.
  Register your own Public client at https://dev.twitch.tv/console/apps
  (Twitch requires 2FA). Use a unique name, a suitable category and
  http://localhost:3000 for the redirect URL. Copy the Client ID from Manage.
  Enter it at the prompt, then authorize on Twitch using the displayed code.
  This program never needs your password, browser cookies or a client secret.
  Only user:read:follows is requested. Playback is independent of this login.

Storage
  The session file contains unencrypted OAuth tokens in a private directory
  under XDG_CONFIG_HOME (default ~/.config/twitchpick, file permissions 0600).
  Saved category and streamer exclusions live in exclusions.json beside this script.
  Exclusions apply only in browse mode; followers mode shows all live follows.
  --forget removes the local session. To revoke access, disconnect the app at
  https://www.twitch.tv/settings/connections. Sync exclusions through Git.

How results work
  Twitch returns popular channels first. The picker scans pages, filters
  locally and sorts results by descending viewer count. Use Up/Down
  to highlight a channel and Left/Right to lower or raise playback quality.
  Press Enter to launch the channel in the background.
  Press o to open the highlighted channel in your default browser (xdg-open).
  Press Ctrl+C to copy its command without launching it.
  Press n for next results, p for previous results, r to refresh the
  displayed streams and cached next results, or q to quit. Press s
  to hide the selected streamer or c to hide their category. Saved
  exclusions are reloaded on every run. For faster discovery, narrow the
  search by language or game.
  The live directory changes during a scan, so some streams may be missed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    import curses
except ImportError:
    curses = None

HOME = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "twitchpick"
SESSION = HOME / "session.json"
EXCLUDES = Path(__file__).resolve().with_name("exclusions.json")
AUTH = "https://id.twitch.tv/oauth2/"
HELIX = "https://api.twitch.tv/helix/"
SCOPE = "user:read:follows"
DEFAULT_PLAYER = "mpv"  # Streamlink player: "mpv" or "vlc"
QUALITY = "720p60"
QUALITY_STEPS = ("160p", "360p", "480p", "720p", "720p60", "1080p", "1080p60", "1440p60", "2160p60")


def step_quality(current, direction):
    # Locate custom numeric preferences between the standard presets.
    steps = list(QUALITY_STEPS)
    if current not in steps:
        if not re.fullmatch(r"[0-9]+p[0-9]*", current):
            return steps[-1] if current == "best" else steps[0]
        steps.append(current)
        steps.sort(key=lambda q: tuple(int(n or 0) for n in q.split("p")))
    index = steps.index(current) + direction
    return steps[max(0, min(index, len(steps) - 1))]


def clean(value):
    return " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())


def load(path, fallback):
    if not path.exists():
        return fallback
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise RuntimeError(f"Check file owner and set private permissions (0600) on {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if HOME.is_symlink() or HOME.stat().st_uid != os.getuid() or HOME.stat().st_mode & 0o077:
        raise RuntimeError(f"Check directory owner and set private permissions (0700) on {HOME}")
    write_json(path, data)


def write_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(data, f, indent=2)
    if path == EXCLUDES and path.exists():
        os.chmod(f.name, path.stat().st_mode & 0o666)
    os.replace(f.name, path)


def load_exclusions():
    try:
        data = json.loads(EXCLUDES.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected a JSON object in {EXCLUDES}")

    def names(values):
        if not isinstance(values, list):
            raise RuntimeError(f"Expected a list of names in {EXCLUDES}")
        result = {}
        for value in values:
            name = clean(value)
            if name:
                result[name.casefold()] = name
        return result

    return names(data.get("categories", [])), names(data.get("streamers", []))


def save_exclusions(categories, streamers):
    write_json(EXCLUDES, {
        "categories": sorted(categories.values()),
        "streamers": sorted(streamers.values()),
    })


class TwitchError(RuntimeError):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(f"Twitch HTTP {status} — {message}")


def request(url, form=None, headers=None):
    body = urlencode(form).encode() if form is not None else None
    try:
        with urlopen(Request(url, data=body, headers=headers or {}), timeout=20) as response:
            return json.load(response)
    except HTTPError as err:
        try:
            reason = clean(json.load(err).get("message", err.reason))
        except (ValueError, AttributeError):
            reason = clean(err.reason)
        if err.code == 429:
            reason = "Rate limited. Wait a minute before trying again."
        raise TwitchError(err.code, reason) from None


def authorize(client):
    params = dict(client_id=client, scopes=SCOPE)
    start = request(AUTH + "device", params)
    code = clean(start["user_code"])
    link = start.get("verification_uri", "")
    if link.startswith("https://www.twitch.tv/activate?"):
        print("Open", clean(link), "and confirm the code", code)
    else:
        print("Open https://www.twitch.tv/activate and enter", code)
    print("Approve read access to follows only. Waiting for Twitch…", flush=True)
    delay = max(1, int(start.get("interval", 5)))
    deadline = time.monotonic() + start["expires_in"]
    params.update(device_code=start["device_code"], grant_type="urn:ietf:params:oauth:grant-type:device_code")
    while time.monotonic() + delay < deadline:
        time.sleep(delay)
        try:
            return request(AUTH + "token", params)
        except TwitchError as err:
            if err.message == "slow_down":
                delay += 5
            elif err.message != "authorization_pending":
                raise
    raise RuntimeError("The code expired. Run again for a new code.")


class Twitch:
    def __init__(self):
        session = load(SESSION, {})
        self.client = session.get("client_id")
        if not self.client:
            print("One-time setup • https://dev.twitch.tv/console/apps")
            print("Enable 2FA and register a Public app with a unique name.")
            print("Use http://localhost:3000 for the redirect URL. Choose Manage for the Client ID.")
            self.client = input("Public Client ID (never enter a secret or password) > ").strip()
            if not re.fullmatch(r"[a-zA-Z0-9]{10,64}", self.client):
                raise RuntimeError("Expected a Twitch Client ID.")
        self.tokens = session
        self.check()

    def renew(self):
        token = self.tokens.get("refresh_token")
        result = None
        if token:
            try:
                result = request(AUTH + "token", dict(client_id=self.client,
                    grant_type="refresh_token", refresh_token=token))
            except TwitchError as err:
                if err.status not in (400, 401):
                    raise
        if not result:
            result = authorize(self.client)
        self.tokens = dict(client_id=self.client, access_token=result["access_token"],
                           refresh_token=result["refresh_token"])
        save(SESSION, self.tokens)

    def check(self, force=False):
        if force or not self.tokens.get("access_token"):
            self.renew()
        for attempt in range(2):
            try:
                me = request(AUTH + "validate", headers={"Authorization": "OAuth " + self.tokens["access_token"]})
                break
            except TwitchError as err:
                if err.status != 401 or attempt:
                    raise
                self.renew()
        if me["client_id"] != self.client or SCOPE not in (me.get("scopes") or []) or not me.get("user_id"):
            raise RuntimeError("Unexpected account permissions. Run with --forget and sign in again.")
        self.user_id = me["user_id"]
        self.checked = time.monotonic()

    def get(self, endpoint, query):
        if time.monotonic() - self.checked >= 3500:
            self.check()
        for attempt in range(2):
            try:
                return request(HELIX + endpoint + "?" + urlencode(query), headers={
                    "Client-Id": self.client, "Authorization": "Bearer " + self.tokens["access_token"]})
            except TwitchError as err:
                if err.status != 401 or attempt:
                    raise
                self.check(force=True)


def make_query(api, args):
    query = {"first": 100}
    if args.game:
        games = api.get("games", {"name": args.game})["data"]
        if not games:
            raise RuntimeError("Game not found. Use its exact Twitch category name.")
        query["game_id"] = games[0]["id"]
    if args.browse:
        endpoint = "streams"
        if args.lang:
            query["language"] = args.lang
    else:
        endpoint = "streams/followed"
        query["user_id"] = api.user_id
    return endpoint, query


def pages(api, args, endpoint=None, query=None, after=None):
    if endpoint is None or query is None:
        endpoint, query = make_query(api, args)
    query = dict(query)
    if after:
        query["after"] = after
    seen = set()
    while True:
        response = api.get(endpoint, query)
        rows = response["data"]
        cursor = response.get("pagination", {}).get("cursor")
        more = bool(cursor and cursor not in seen and rows and rows[-1]["viewer_count"] >= args.low)
        yield rows, more, cursor if more else None
        if not more:
            return
        seen.add(cursor)
        query["after"] = cursor


def demo():
    data = [("firgrove", 946, "League of Legends", "Ranked climb"),
            ("nightatlas", 48, "Just Chatting", "Talking about art"),
            ("cloudcast", 29, "Celeste", "First playthrough"),
            ("fernfields", 12, "Stardew Valley", "Year two on the farm"),
            ("teakeys", 5, "Music", "Piano requests"),
            ("duskroads", 2, "Celeste", "Speedrun practice")]
    yield [dict(user_login=u, game_name=g, viewer_count=v, language="en", title=t)
           for u, v, g, t in data], False, None


def matches(row, args, hidden, streamers):
    game = clean(row["game_name"]).casefold()
    login = row["user_login"]
    return (args.low <= row["viewer_count"] <= args.high
            and game not in hidden
            and login.casefold() not in streamers
            and (not args.lang or row["language"].lower() == args.lang)
            and (not args.demo or not args.game or game == args.game.casefold())
            and re.fullmatch(r"[A-Za-z0-9_]+", login))


def batches(source, args, hidden, streamers, quiet=None, start_after=None):
    seen = set()
    found = []
    scanned = 0
    start = start_after

    def progress():
        return sys.stderr.isatty() and not args.demo and not (quiet and quiet.is_set())

    for rows, more, cursor in source:
        scanned += 1
        for row in rows:
            user = row["user_login"]
            if user not in seen and matches(row, args, hidden, streamers):
                seen.add(user)
                found.append(row)
        if progress() and rows:
            print(f"\rPage {scanned}  •  reached {rows[-1]['viewer_count']} viewers  •  {len(found)} matches   ",
                  end="", file=sys.stderr, flush=True)
        if not more or len(found) >= 100 or scanned % args.pages == 0:
            if progress():
                print(file=sys.stderr)
            yield (sorted(found, key=lambda x: (-x["viewer_count"], x["user_login"])), more,
                   start, cursor if more else None)
            found = []
            start = cursor


class Prefetcher:
    def __init__(self, stream):
        self.stream = iter(stream)
        self.items = []
        self.error = None
        self.finished = False
        self.cancelled = False
        self.wanted = 0
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def cancel(self):
        with self.cond:
            self.cancelled = True
            self.cond.notify_all()

    def _run(self):
        while True:
            with self.cond:
                while not self.finished and not self.cancelled and len(self.items) > self.wanted:
                    self.cond.wait()
                if self.finished or self.cancelled:
                    return
            try:
                item = next(self.stream)
            except StopIteration:
                with self.cond:
                    self.finished = True
                    self.cond.notify_all()
                return
            except BaseException as err:
                with self.cond:
                    self.error = err
                    self.cond.notify_all()
                return
            with self.cond:
                if self.cancelled:
                    return
                self.items.append(item)
                self.cond.notify_all()

    def want(self, index):
        with self.cond:
            if index > self.wanted:
                self.wanted = index
                self.cond.notify_all()

    def ready(self, index):
        with self.cond:
            return index < len(self.items) or self.finished or self.error is not None

    def get(self, index):
        with self.cond:
            if index > self.wanted:
                self.wanted = index
                self.cond.notify_all()
            while len(self.items) <= index and self.error is None and not self.finished:
                self.cond.wait()
            if index < len(self.items):
                return self.items[index]
            if self.error is not None:
                raise self.error
            return None


def picker_title(args):
    mode = "Browse Twitch" if args.browse else "Live follows"
    player = "VLC" if args.player == "vlc" else args.player
    return f"{mode}  •  Player: {player}"


def stream_command(row, args):
    url = "https://www.twitch.tv/" + row["user_login"]
    command = ["streamlink", "--player", args.player]
    if re.fullmatch(r"[0-9]+p[0-9]*", args.quality):
        # With lower variants excluded, "worst" is the closest upgrade.
        command.extend(["--stream-sorting-excludes", f"<{args.quality}"])
        return command + [url, f"{args.quality},worst,best-unfiltered"]
    return command + [url, args.quality]


def copy_command(row, args):
    command = shlex.join(stream_command(row, args))
    helpers = []
    if os.environ.get("WAYLAND_DISPLAY"):
        helpers.append(["wl-copy"])
    helpers.extend([["xsel", "--clipboard", "--input"], ["xclip", "-selection", "clipboard"]])
    for helper in helpers:
        if shutil.which(helper[0]):
            try:
                subprocess.run(helper, input=command, text=True, check=True,
                               stderr=subprocess.DEVNULL, timeout=3)
                return "Copied • " + command, True
            except (OSError, subprocess.SubprocessError):
                continue
    return "Clipboard unavailable (wl-copy, xsel or xclip) • " + command, False


def launch(row, args):
    command = stream_command(row, args)
    url = command[-2]
    if args.demo:
        return "Demo only • " + shlex.join(command), True
    env = os.environ.copy()
    env["PATH"] = env.get("PATH", os.defpath) + os.pathsep + str(Path.home() / ".local/bin")
    for exe in ("streamlink", args.player):
        if not shutil.which(exe, path=env["PATH"]):
            return f"Cannot find {exe} on PATH. Install {exe} to play {url}", False
    try:
        proc = subprocess.Popen(command, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as err:
        return "Could not launch streamlink: " + clean(err), False
    return f"Launched in background (pid {proc.pid}) • {url}", True


def open_browser(row, args):
    url = "https://www.twitch.tv/" + row["user_login"]
    if args.demo:
        return "Demo only • " + url, True
    exe = shutil.which("xdg-open")
    if not exe:
        return "Cannot find xdg-open on PATH to open " + url, False
    try:
        subprocess.Popen([exe, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as err:
        return "Could not open browser: " + clean(err), False
    return "Opened in browser • " + url, True


def _put(win, y, x, text, attr=0, width=None):
    try:
        height, cols = win.getmaxyx()
        if y < 0 or y >= height or x < 0 or x >= cols:
            return
        limit = cols - 1 - x if width is None else min(width, cols - 1 - x)
        if limit > 0:
            win.addnstr(y, x, text, limit, attr)
    except curses.error:
        pass


def _colors():
    try:
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                background = -1
            except curses.error:
                background = curses.COLOR_BLACK
            curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_CYAN)
            curses.init_pair(2, curses.COLOR_CYAN, background)
            curses.init_pair(3, curses.COLOR_GREEN, background)
            curses.init_pair(4, curses.COLOR_RED, background)
            return (curses.color_pair(1) | curses.A_BOLD,
                    curses.color_pair(2) | curses.A_BOLD,
                    curses.color_pair(3), curses.color_pair(4))
    except curses.error:
        pass
    return curses.A_REVERSE | curses.A_BOLD, curses.A_BOLD, curses.A_NORMAL, curses.A_BOLD


def _show_curses(rows, has_next, args, offset, can_prev, categories, streamers,
                 notice="", on_refresh=None, on_navigate=None, can_navigate=None):
    def run(stdscr):
        nonlocal rows, has_next, offset, can_prev
        stdscr.keypad(True)
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        sel_attr, head_attr, ok_attr, err_attr = _colors()
        sel, top = 0, 0
        message, message_attr = notice, err_attr if notice else ok_attr
        pending_thread = None
        pending_outcome = None
        pending_status = ""
        pending_done = ""
        pending_error = ""

        def start_job(status, done, error_prefix, callback):
            nonlocal pending_thread, pending_outcome, pending_status, pending_done, pending_error
            pending_outcome = {}
            pending_status = status
            pending_done = done
            pending_error = error_prefix

            def work(outcome=pending_outcome, func=callback):
                try:
                    outcome["value"] = func()
                except Exception as err:
                    outcome["error"] = clean(err)

            pending_thread = threading.Thread(target=work, daemon=True)
            pending_thread.start()

        def apply_state(state):
            nonlocal rows, has_next, offset, can_prev, sel
            rows, has_next, offset, can_prev = state
            sel = min(sel, max(0, len(rows) - 1))

        while True:
            height, cols = stdscr.getmaxyx()
            view_h = max(1, height - 4)
            stdscr.erase()
            title = picker_title(args)
            title += f"  •  ← Quality: {args.quality} →  •  most viewers first"
            _put(stdscr, 0, 1, title, head_attr)
            _put(stdscr, 1, 0, "    # VIEWERS   CHANNEL              GAME                    TITLE", curses.A_BOLD)
            if rows:
                sel = max(0, min(sel, len(rows) - 1))
                if sel < top:
                    top = sel
                elif sel >= top + view_h:
                    top = sel - view_h + 1
                top = max(0, min(top, max(0, len(rows) - view_h)))
                for i in range(view_h):
                    idx = top + i
                    if idx >= len(rows):
                        break
                    row = rows[idx]
                    line = (f"{idx + 1 + offset:3} {row['viewer_count']:7}   {row['user_login']:<20.20} "
                            f"{clean(row['game_name']):<23.23} {clean(row['title'])}")
                    line = line[:max(20, cols - 4)]
                    marker = "› " if idx == sel else "  "
                    if idx == sel:
                        _put(stdscr, 2 + i, 0, " " * (cols - 1), sel_attr)
                    _put(stdscr, 2 + i, 0, marker + line, sel_attr if idx == sel else 0)
            else:
                if has_next:
                    text = "No matches here — press n for next."
                elif can_prev:
                    text = "No matches here — press p for prev."
                else:
                    text = "No matching live channels."
                _put(stdscr, 2 + max(0, view_h // 2 - 1), max(1, (cols - len(text)) // 2), text)
            if height >= 3:
                if pending_thread is not None:
                    status, status_attr = pending_status, ok_attr
                else:
                    status_attr = message_attr if message else curses.A_DIM
                    status = message or ("s exclude streamer  •  c exclude category" if args.browse else "")
                _put(stdscr, height - 2, 0, " " * (cols - 1))
                _put(stdscr, height - 2, 1, status, status_attr)
            hint = "↑/↓ select  •  Enter play  •  o open in browser  •  Ctrl+C copy"
            if can_prev:
                hint += "  •  p prev"
            if has_next:
                hint += "  •  n next"
            hint += "  •  r refresh"
            hint += "  •  q quit"
            _put(stdscr, height - 1, 0, " " * (cols - 1), head_attr)
            _put(stdscr, height - 1, 1, hint, head_attr)
            stdscr.refresh()

            stdscr.timeout(100 if pending_thread is not None else -1)
            try:
                key = stdscr.getch()
            except KeyboardInterrupt:
                key = 3  # Ctrl+C normally raises SIGINT in cbreak mode.
            if pending_thread is not None:
                if pending_thread.is_alive():
                    continue
                pending_thread.join()
                pending_thread = None
                if "error" in pending_outcome:
                    message, message_attr = pending_error + pending_outcome["error"], err_attr
                else:
                    apply_state(pending_outcome["value"])
                    message, message_attr = pending_done, ok_attr
                continue
            if key == -1:
                continue
            message, message_attr = "", ok_attr
            if key in (curses.KEY_LEFT, curses.KEY_RIGHT):
                args.quality = step_quality(args.quality, 1 if key == curses.KEY_RIGHT else -1)
            elif key in (curses.KEY_UP, ord("k")):
                if rows:
                    sel = max(0, sel - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                if rows:
                    sel = min(len(rows) - 1, sel + 1)
            elif key == curses.KEY_PPAGE:
                if rows:
                    sel = max(0, sel - view_h)
            elif key == curses.KEY_NPAGE:
                if rows:
                    sel = min(len(rows) - 1, sel + view_h)
            elif key in (curses.KEY_ENTER, 10, 13):
                if rows:
                    message, ok = launch(rows[sel], args)
                    message_attr = ok_attr if ok else err_attr
            elif key == 3 and rows:
                message, ok = copy_command(rows[sel], args)
                message_attr = ok_attr if ok else err_attr
            elif key == ord("o") and rows:
                message, ok = open_browser(rows[sel], args)
                message_attr = ok_attr if ok else err_attr
            elif key == ord("n"):
                if has_next:
                    if on_navigate is None:
                        return "next"
                    if can_navigate is not None and can_navigate("next"):
                        try:
                            apply_state(on_navigate("next"))
                        except Exception as err:
                            message, message_attr = "Could not load next page • " + clean(err), err_attr
                    else:
                        start_job("Loading…", "", "Could not load next page • ",
                                  lambda: on_navigate("next"))
            elif key == ord("p"):
                if can_prev:
                    if on_navigate is None:
                        return "prev"
                    if can_navigate is not None and can_navigate("prev"):
                        try:
                            apply_state(on_navigate("prev"))
                        except Exception as err:
                            message, message_attr = "Could not load prev page • " + clean(err), err_attr
                    else:
                        start_job("Loading…", "", "Could not load prev page • ",
                                  lambda: on_navigate("prev"))
            elif key == ord("r"):
                if on_refresh is None:
                    return "refresh"
                start_job("Refreshing…", "Refreshed", "Refresh failed • ", on_refresh)
            elif key == ord("s") and rows and args.browse:
                login = clean(rows[sel]["user_login"])
                name = login.casefold()
                streamers[name] = login
                try:
                    save_exclusions(categories, streamers)
                except (OSError, RuntimeError) as err:
                    streamers.pop(name, None)
                    message, message_attr = "Could not save exclusions: " + clean(err), err_attr
                else:
                    rows[:] = [row for row in rows if row["user_login"].casefold() != name]
                    sel = min(sel, max(0, len(rows) - 1))
                    message, message_attr = "Excluded streamer • " + login, ok_attr
            elif key == ord("c") and rows and args.browse:
                category = clean(rows[sel]["game_name"])
                name = category.casefold()
                categories[name] = category
                try:
                    save_exclusions(categories, streamers)
                except (OSError, RuntimeError) as err:
                    categories.pop(name, None)
                    message, message_attr = "Could not save exclusions: " + clean(err), err_attr
                else:
                    rows[:] = [row for row in rows if clean(row["game_name"]).casefold() != name]
                    sel = min(sel, max(0, len(rows) - 1))
                    message, message_attr = "Excluded category • " + category, ok_attr
            elif key in (ord("q"), 27):
                return "quit"

    return curses.wrapper(run)


def _show_plain(rows, has_next, args, offset=0, can_prev=False, notice=""):
    cols = shutil.get_terminal_size((100, 25)).columns
    height = max(4, min(shutil.get_terminal_size().lines - 7, 25))
    start = 0
    while True:
        subset = rows[start:start + height]
        print("\n  # VIEWERS   CHANNEL              GAME                    TITLE")
        for local, row in enumerate(subset):
            idx = offset + start + local + 1
            line = (f"{idx:3} {row['viewer_count']:7}   {row['user_login']:<20.20} "
                    f"{clean(row['game_name']):<23.23} {clean(row['title'])}")
            print(line[:max(20, cols - 1)])
        if not rows:
            print("No matches here." if has_next or can_prev else "No matching live channels.")
            if not has_next and not can_prev:
                return "quit"
        if notice:
            print("  " + notice)
            notice = ""
        options = ["number to play"] if rows else []
        if start or can_prev:
            options.append("p prev")
        if start + height < len(rows) or has_next:
            options.append("n next")
        options.append(f"-/+ quality {args.quality}")
        options.append("r refresh")
        options.append("q quit")
        choice = input("  •  ".join(options) + " > ").strip().lower()
        if choice in ("q", "quit", ""):
            return "quit"
        if choice in ("-", "+", "\x1b[d", "\x1b[c"):
            args.quality = step_quality(args.quality, 1 if choice in ("+", "\x1b[c") else -1)
            continue
        if choice == "r":
            return "refresh"
        if choice == "n":
            if start + height < len(rows):
                start += height
            elif has_next:
                return "next"
        elif choice == "p":
            if start:
                start = max(start - height, 0)
            elif can_prev:
                return "prev"
        elif choice.isdecimal() and len(choice) <= 4:
            target = int(choice) - offset - start - 1
            if 0 <= target < len(subset):
                message, _ = launch(subset[target], args)
                print(message)


def show(rows, has_next, args, offset, can_prev, categories, streamers,
         notice="", on_refresh=None, on_navigate=None, can_navigate=None):
    if curses is not None and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            return _show_curses(rows, has_next, args, offset, can_prev, categories, streamers,
                                notice, on_refresh, on_navigate, can_navigate)
        except curses.error:
            pass
    return _show_plain(rows, has_next, args, offset, can_prev, notice)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-b", "--browse", action="store_true", help="browse beyond your live follows")
    parser.add_argument("-g", "--game", help="browse a single game (implies --browse)")
    parser.add_argument("-l", "--lang", type=str.lower, help="language code such as en or ro")
    parser.add_argument("-mi", "--min", dest="low", type=int, default=0, help="minimum live viewers, inclusive")
    parser.add_argument("-ma", "--max", dest="high", type=int, default=sys.maxsize, help="maximum live viewers, inclusive")
    parser.add_argument("-e", "--exclude", action="append", default=[], metavar="GAME", help="exclude for this run, repeatable")
    parser.add_argument("-hi", "--hide", action="append", default=[], metavar="GAME", help="remember a hidden category and exit")
    parser.add_argument("-hs", "--hide-streamer", action="append", default=[], metavar="STREAMER", help="remember a hidden streamer and exit")
    parser.add_argument("-u", "--unhide", action="append", default=[], metavar="GAME", help="remove a hidden category and exit")
    parser.add_argument("-us", "--unhide-streamer", action="append", default=[], metavar="STREAMER", help="remove a hidden streamer and exit")
    parser.add_argument("-hd", "--hidden", action="store_true", help="show saved exclusions and exit")
    parser.add_argument("-p", "--pages", type=int, default=125, help="pause after this many API pages to ask before continuing")
    parser.add_argument(
        "--player", choices=("mpv", "vlc"), type=str.lower, default=DEFAULT_PLAYER,
        help="Player for Streamlink (default: %(default)s)",
    )
    parser.add_argument(
        "-q", "--quality", default=QUALITY,
        help=f"Prefer this quality (default: {QUALITY}), then the next higher "
             "quality, then the best available if all are lower.",
    )
    parser.add_argument("-ls", "--list", action="store_true", help="print the first results and exit")
    parser.add_argument("-f", "--forget", action="store_true", help="delete the local session and exit")
    parser.add_argument("-d", "--demo", action="store_true", help="try sample data offline without playback")
    args = parser.parse_args()
    args.browse = bool(args.browse or args.game)
    if args.low < 0 or args.high < args.low or args.pages < 1:
        parser.error("Use a nonnegative viewer range and a positive page limit.")
    if args.forget:
        SESSION.unlink(missing_ok=True)
        print("Local session cleared. To revoke access, visit https://www.twitch.tv/settings/connections")
        return
    hidden, streamers = load_exclusions()
    if args.hide or args.unhide or args.hidden or args.hide_streamer or args.unhide_streamer:
        for game in args.hide:
            hidden[clean(game).casefold()] = clean(game)
        for game in args.unhide:
            hidden.pop(clean(game).casefold(), None)
        for login in args.hide_streamer:
            login = clean(login).lstrip("@")
            if login:
                streamers[login.casefold()] = login
        for login in args.unhide_streamer:
            streamers.pop(clean(login).lstrip("@").casefold(), None)
        if args.hide or args.unhide or args.hide_streamer or args.unhide_streamer:
            save_exclusions(hidden, streamers)
        print("Excluded categories •", ", ".join(sorted(hidden.values())) or "none")
        print("Excluded streamers •", ", ".join(sorted(streamers.values())) or "none")
        return
    for game in args.exclude:
        hidden[clean(game).casefold()] = clean(game)
    if args.game and clean(args.game).casefold() in hidden:
        parser.error("This category is excluded. Remove --exclude or run --unhide first.")
    if not args.browse:
        hidden, streamers = {}, {}
    if args.demo:
        print("Offline preview • fictional channels", file=sys.stderr)
    if not args.list:
        print(picker_title(args), " •  most viewers first")
        if hidden:
            print("Excluded categories •", ", ".join(sorted(hidden.values())))
        if streamers:
            print("Excluded streamers •", ", ".join(sorted(streamers.values())))
    quiet = threading.Event()
    if args.demo:
        def new_stream(after=None):
            return batches(demo(), args, hidden, streamers, quiet)
    else:
        api = Twitch()
        endpoint, query = make_query(api, args)

        def new_stream(after=None):
            return batches(pages(api, args, endpoint, query, after), args, hidden, streamers,
                           quiet, after)

    stream = new_stream()
    if args.list:
        for rows, more, _, _ in stream:
            for row in rows:
                print(row["user_login"], row["viewer_count"], clean(row["game_name"]), clean(row["title"]), sep="\t")
            if more:
                print("First results only. Run interactively to continue.", file=sys.stderr)
            return
    prefetch = Prefetcher(stream)
    prefetch_base = 0
    history = []
    index = 0
    notice = ""

    def clean_history():
        for pos, (batch_rows, batch_more, batch_start, batch_after) in enumerate(history):
            kept = [row for row in batch_rows if matches(row, args, hidden, streamers)]
            if len(kept) != len(batch_rows):
                history[pos] = (kept, batch_more, batch_start, batch_after)

    def view_state():
        if index >= len(history):
            item = prefetch.get(index - prefetch_base)
            if item is None:
                return None
            history.append(item)
        prefetch.want(index + 1 - prefetch_base)
        clean_history()
        rows, more, start, after = history[index]
        can_prev = index > 0
        has_next = more or index + 1 < len(history)
        offset = sum(len(batch[0]) for batch in history[:index])
        return rows, has_next, offset, can_prev

    def refresh_batch(batch_index):
        nonlocal prefetch, prefetch_base
        rows, more, start, after = history[batch_index]
        fresh = Prefetcher(new_stream(start))
        try:
            item = fresh.get(0)
        except BaseException:
            fresh.cancel()
            raise
        if item is None:
            fresh.cancel()
            raise RuntimeError("no results")
        fresh.cancel()
        history[batch_index:] = [item]
        rows, more, start, after = item
        prefetch.cancel()
        prefetch_base = batch_index + 1
        prefetch = Prefetcher(new_stream(after)) if more and after else Prefetcher(iter(()))
        offset = sum(len(batch[0]) for batch in history[:batch_index])
        return rows, more, offset, batch_index > 0

    def navigate(direction):
        nonlocal index
        old = index
        index = old + (1 if direction == "next" else -1)
        try:
            state = view_state()
        except BaseException:
            index = old
            raise
        if state is None:
            index = old
            return view_state()
        return state

    def can_navigate(direction):
        target = index + (1 if direction == "next" else -1)
        if target < 0:
            return False
        return target < len(history) or prefetch.ready(target - prefetch_base)

    while True:
        state = view_state()
        if state is None:
            return
        rows, has_next, offset, can_prev = state
        quiet.set()
        try:
            action = show(rows, has_next, args, offset, can_prev, hidden, streamers,
                          notice, lambda: refresh_batch(index),
                          navigate, can_navigate)
        finally:
            quiet.clear()
        notice = ""
        if action == "quit":
            return
        if action == "next":
            index += 1
        elif action == "prev":
            index = max(0, index - 1)
        elif action == "refresh":
            quiet.set()
            try:
                refresh_batch(index)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as err:
                notice = "Refresh failed • " + clean(err)
            finally:
                quiet.clear()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as err:
        sys.exit("twitchpick • " + clean(err))

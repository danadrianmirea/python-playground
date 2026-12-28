import asyncio
from time import perf_counter, sleep
import os
import sys
import json, random
from pathlib import Path
from .rendering import (
    CANVAS,
    set_resolution,
    pixel_rect,
    W,
    H,
    X,
    Y,
    INK,
    WHITE,
    GOLD,
    RED,
    CYAN,
    VIOLET,
    MUTED,
    D,
    p,
    avatar,
    text,
    font,
    world,
    clear_banner,
    victory_screen,
    scenery,
)
from .score import SONGS
from .levels import TRACKS, TRACK_IDS, campaign, music_path
from .gameplay import Run, STEP, PracticePoint
from .audio import CHECKPOINT_COUNTDOWN, COUNTDOWN_BEATS, PAUSE_COUNTDOWN, Sound

WEB = sys.platform == "emscripten"
ROOT = Path(__file__).resolve().parent.parent
if getattr(sys, "frozen", False):
    ROOT = Path.home() / ".beat-runner"
if WEB:
    import platform

    SAVE_KEY = "beat-runner.profile.v1"
OPTIONS = {
    "Music": 7,
    "Effects": 6,
    "Motion": 1,
    "Metronome": 1,
    "Auto retry": 0,
    "Fullscreen": 0,
    "Sync ms": 0,
}
COLORS = [CYAN, GOLD, VIOLET, RED, WHITE]
MAIN = ["Campaign", "Practice", "Settings", "Quit"]
PAUSE = ["Resume", "Restart level", "Settings", "Main menu"]
JUMP = (p.K_SPACE, p.K_UP, p.K_w)


PRELOAD_PAGES = {"Main menu", "Tracks", "Settings"}
PAGE_SIZE = 10
PAGE_CONTROL = (596, 15, 470, 34)


def record_key(i, mode="Campaign"):
    return str(TRACK_IDS[i]) if mode == "Campaign" else f"Practice-{TRACK_IDS[i]}"


if WEB:
    MAIN.remove("Quit")
    OPTIONS.pop("Fullscreen")


class Game:
    def __init__(self, root=ROOT):
        if sys.platform == "win32":
            os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
        p.mixer.pre_init(44100, -16, 2, 512)
        p.init()
        font.cache_clear()
        p.display.set_caption("Beat Runner")
        self.savepath = root / "beat_runner_save.json"
        self.profile = dict(records={}, settings={})
        if WEB:
            try:
                raw = platform.window.localStorage.getItem(SAVE_KEY)
                if raw:
                    self.profile.update(json.loads(str(raw)))
            except Exception:
                # Third-party frames can have browser storage disabled.
                pass
        elif self.savepath.exists():
            try:
                self.profile.update(json.loads(self.savepath.read_text()))
            except ValueError:
                self.savepath.rename(self.savepath.with_suffix(".bad"))
        self.settings = self.profile["settings"] = {
            key: self.profile["settings"].get(key, default)
            for key, default in OPTIONS.items()
        }
        self.display()
        self.audio = Sound()
        self.time = self.timer = 0
        self.running = True
        self.show_fps = False
        self.downloads = {}
        self.loading = None
        self.load_error = False
        self.mode = "Campaign"
        self.menu("Main menu")
        self.pos = (-1, -1)
        self.buttons = []
        self.page_start = 0
        self.run = None
        self.dust = []

    @staticmethod
    def window_size(desktop):
        width, height = desktop
        # Leave room for window decorations in the restored window. The
        # window manager supplies the actual usable area when maximized.
        units = max(1, min(CANVAS[0] // 16, (width - 32) // 16, (height - 120) // 9))
        return 16 * units, 9 * units

    def display(self):
        if WEB:
            self.resize_web()
            return
        if hasattr(self, "desktop_window"):
            self.toggle_display()
            return
        set_resolution(CANVAS)
        self.vsync = False
        headless = p.display.get_driver() == "dummy"
        size = self.window_size(p.display.get_desktop_sizes()[0])
        accelerated = hasattr(getattr(p, "Window", None), "minimum_size")
        if accelerated and not headless:
            os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "linear")
            try:
                self.window = p.display.set_mode(CANVAS, p.RESIZABLE | p.SCALED, vsync=1)
                self.vsync = getattr(p.display, "is_vsync", lambda: True)()
                self.s = self.window
            except p.error:
                accelerated = False
        if not accelerated or headless:
            self.window = p.display.set_mode(size, p.RESIZABLE)
            self.s = p.Surface(CANVAS)
        if not headless:
            if hasattr(p, "Window"):
                Window = p.Window
            else:
                from pygame._sdl2.video import Window

            # SDL events can reference this wrapper after display() returns.
            # Keep it alive and never replace the window during a mode switch.
            self.desktop_window = Window.from_display_module()
            if accelerated:
                self.desktop_window.minimum_size = (320, 180)
                self.desktop_window.size = size
            if self.settings["Fullscreen"]:
                self.toggle_display()
            elif size != CANVAS:
                self.desktop_window.maximize()
        self.cover = p.Surface(CANVAS)
        self.cover.fill(INK)

    def toggle_display(self):
        if self.settings["Fullscreen"]:
            self.desktop_window.set_fullscreen(desktop=True)
        else:
            self.desktop_window.set_windowed()
            if self.window_size(p.display.get_desktop_sizes()[0]) != CANVAS:
                self.desktop_window.maximize()

    def resize_web(self):
        win = platform.window
        units = min(int(win.innerWidth) // 16, int(win.innerHeight) // 9)
        units = max(60, min(120, units))
        size = (16 * units, 9 * units)
        if hasattr(self, "window") and self.window.get_size() == size:
            return
        set_resolution(size)
        self.window = self.s = p.display.set_mode(size)
        self.cover = p.Surface(size)
        self.cover.fill(INK)

    def save(self):
        if WEB:
            try:
                platform.window.localStorage.setItem(SAVE_KEY, json.dumps(self.profile))
            except Exception:
                pass
            return
        self.savepath.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.savepath.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.profile, indent=2))
        tmp.replace(self.savepath)

    @property
    def percent(self):
        return min(100, int(100 * self.run.b / self.run.lv.length))

    @property
    def cleared(self):
        return sum(
            bool(self.record(record_key(i)).get("clear")) for i in range(len(TRACKS))
        )

    @property
    def campaign_stars(self):
        return sum(
            self.record(record_key(i)).get("stars", 0) for i in range(len(TRACKS))
        )

    @property
    def unlocked(self):
        # Old saves may contain clears beyond newly inserted levels.
        return min(
            len(TRACKS) - 1,
            max(
                (
                    i + 1
                    for i in range(len(TRACKS))
                    if self.record(record_key(i)).get("clear")
                ),
                default=0,
            ),
        )

    def record(self, key):
        return self.profile["records"].get(key, {})

    def menu(self, page, choice=0, *, countdown=PAUSE_COUNTDOWN):
        self.audio.stop_countdown()
        self.countdown = countdown
        if page == "Countdown":
            cue = "resume" if countdown == PAUSE_COUNTDOWN else "countdown"
            self.audio.effect(cue, self.settings)
        self.ready_input = False
        self.audio.end_preview()
        self.preview = None
        self.page = page
        self.choice = choice
        self.buttons = []
        self.page_start = 0
        self.timer = 0
        if page == "Main menu" and (not self.audio.channels or self.audio.data):
            self.audio.play(campaign(0), 0, self.settings, menu=True)
        if WEB and page in PRELOAD_PAGES:
            # Campaign and Practice both use the Tracks page. Cached songs
            # are skipped, and each menu visit can retry missing downloads.
            self.menu_tracks = iter(range(1, len(TRACKS)))
            self.preload_menu_track()

    def choices(self):
        if self.page == "Victory":
            return ["Main menu"]
        if self.page == "Tracks":
            return [t[0] for t in TRACKS]
        if self.page == "Settings":
            return list(OPTIONS) + ["Back"]
        if self.page in ("Results", "Paused"):
            items = (
                list(PAUSE) if self.page == "Paused" else ["Restart level", "Main menu"]
            )
            if self.checkpoint:
                items.insert(0 if self.page == "Results" else 1, "Retry checkpoint")
            if (
                self.page == "Results"
                and self.won
                and self.level.index < len(TRACKS) - 1
            ):
                items.insert(0, "Next track")
            return items
        return MAIN if self.page == "Main menu" else []

    def preload_menu_track(self):
        # Let active transfers finish before starting another background song.
        if self.page not in PRELOAD_PAGES or self.downloads:
            return
        for index in self.menu_tracks:
            if self.cache_track(music_path(index)) is not None:
                break

    def prefetch_next(self, index):
        if index + 1 < len(TRACKS):
            self.cache_track(music_path(index + 1))

    def cache_track(self, path):
        # Keep compressed files in the browser filesystem for this session.
        # A foreground selection can adopt an in-flight background transfer.
        if path.is_file():
            return None
        if path not in self.downloads:
            self.downloads[path] = asyncio.create_task(self.fetch_track(path))
        return self.downloads[path]

    def request_track(self, index, preview=False):
        level = campaign(index)
        self.load_error = False
        if WEB:
            self.loading = self.cache_track(Path(level.music))
            if self.loading is not None:
                self.pending_track = (index, preview)
                return
        if preview:
            if self.audio.preview(level, self.settings):
                self.preview = index
        else:
            self.launch(self.mode, level)
            if WEB:
                self.prefetch_next(index)

    async def fetch_track(self, path):
        try:
            async with platform.fopen(path.name, "rb") as stream:
                data = stream.read()
            if not data.startswith(b"OggS"):
                raise ValueError("Invalid track")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(path)
        except Exception as exc:
            print(f"Cannot load {path.name}: {exc}")
        finally:
            task = self.downloads.pop(path)
        # Background failures are silent. Selecting the track retries it.
        if self.loading is task:
            self.loading = None
            self.load_error = not path.is_file()
            if not self.load_error:
                self.request_track(*self.pending_track)
        self.preload_menu_track()

    def launch(self, mode, lv):
        self.mode = mode
        self.level = lv
        self.key = record_key(lv.index, mode)
        self.accent = tuple(p.Color("#" + lv.color))[:3]
        self.checkpoint = None
        self.restart()

    def restart(self, checkpoint=False):
        self.audio.stop()
        if checkpoint and self.checkpoint:
            self.run = self.checkpoint.resume(self.level)
        else:
            self.checkpoint = None
            self.run = Run(self.level)
        self.next_section = (self.checkpoint.beat if self.checkpoint else 0) + 16
        self.pending_section = None
        self.saved_at = -10
        self.landed = -10
        self.zoom = 1
        self.pan = self.shake = 0
        self.trail = []
        self.dust = []
        rec = self.profile["records"].setdefault(self.key, {})
        self.attempt = rec["attempts"] = rec.get("attempts", 0) + 1
        self.previous = rec.get("progress", 0)
        if checkpoint and self.checkpoint:
            self.menu("Countdown", countdown=CHECKPOINT_COUNTDOWN)
        else:
            self.menu("Playing")
            self.music()
        self.save()

    def music(self):
        self.audio.play(self.level, self.run.b, self.settings)
        self.anchor = perf_counter()
        self.accum = 0

    def pause(self):
        self.audio.stop()
        self.run.held = False
        self.menu("Paused")

    def finish(self):
        r = self.run
        self.won = not r.dead
        if r.dead:
            self.audio.stop()
            self.audio.effect("death", self.settings)
            self.burst(42)
        rec = self.profile["records"][self.key]
        self.rank = next(
            rank
            for threshold, rank in [
                (100, "S+"),
                (95, "S"),
                (90, "A"),
                (80, "B"),
                (65, "C"),
                (0, "D"),
            ]
            if r.accuracy >= threshold
        )
        for k, v in dict(progress=self.percent, score=r.score, combo=r.best).items():
            rec[k] = max(rec.get(k, 0), v)
        victory = self.won and self.mode == "Campaign" and self.level.index == len(TRACKS) - 1
        if self.won:
            if victory:
                self.audio.stop()
                self.audio.effect("victory", self.settings)
            else:
                self.audio.continue_track(self.settings)
                self.audio.effect("clear", self.settings)
                self.burst(64)
            rec["clear"] = True
            rec["accuracy"] = max(rec.get("accuracy", 0), r.accuracy)
            rec["gems"] = max(rec.get("gems", 0), r.gems)
            rec["stars"] = 1 + int(rec["gems"] >= 3) + int(rec["accuracy"] >= 95)
        self.menu("Victory" if victory else "Results")
        self.save()

    def adjust(self, item, d):
        a = self.settings
        if item == "Sync ms":
            a[item] = max(-300, min(300, a[item] + d * 5))
        elif item in ("Music", "Effects"):
            a[item] = (a[item] + d) % 11
        else:
            a[item] = 1 - a[item]
        if item == "Fullscreen":
            self.display()
        if item == "Music" and self.audio.channels:
            self.audio.channels[0].set_volume(a[item] / 10)
        if item == "Effects":
            self.audio.effect("gem", a)
        self.save()

    def activate(self):
        item = self.choices()[self.choice]
        if self.page == "Tracks":
            if self.mode != "Campaign" or self.choice <= self.unlocked:
                self.request_track(self.choice)
        elif item in OPTIONS:
            self.adjust(item, 1)
        elif item in ("Campaign", "Practice"):
            self.mode = item
            self.menu(
                "Tracks",
                next(
                    (
                        i
                        for i in range(len(TRACKS))
                        if not self.record(record_key(i)).get("clear")
                    ),
                    len(TRACKS) - 1,
                ),
            )
        elif item == "Settings":
            self.return_page = self.page
            self.menu(item)
        elif item == "Resume":
            self.menu("Countdown")
        elif item == "Next track":
            self.request_track(self.level.index + 1)
        elif item in ("Restart level", "Retry checkpoint"):
            self.restart(item == "Retry checkpoint")
        elif item == "Quit":
            self.running = False
        elif item == "Back":
            self.back()
        else:
            self.menu(item)

    def back(self):
        if self.page in ("Playing", "Countdown"):
            self.pause()
        elif self.page == "Paused":
            self.menu("Countdown")
        elif self.page == "Settings":
            self.menu(self.return_page)
        elif self.page != "Main menu":
            self.menu("Main menu")

    def event(self, e):
        if e.type == p.QUIT:
            self.running = False
        if self.loading is not None:
            if e.type == p.KEYDOWN and e.key == p.K_ESCAPE:
                # Cancel navigation but let the shared cache fill.
                self.loading = None
            return
        if e.type in (p.KEYDOWN, p.MOUSEBUTTONDOWN):
            self.load_error = False
        if e.type == p.WINDOWFOCUSLOST and self.page in ("Playing", "Countdown"):
            self.pause()
        key = e.key if e.type == p.KEYDOWN else None
        if key == p.K_ESCAPE:
            return self.back()
        if key == p.K_F3:
            self.show_fps = not self.show_fps
            return
        if key == p.K_F11 and not WEB:
            return self.adjust("Fullscreen", 1)
        if hasattr(e, "pos"):
            rect = self.viewport()
            self.pos = (
                (e.pos[0] - rect.x) * self.s.get_width() / max(1, rect.w),
                (e.pos[1] - rect.y) * self.s.get_height() / max(1, rect.h),
            )
        click = e.type == p.MOUSEBUTTONDOWN and e.button == 1
        if key == p.K_r and self.page in ("Results", "Paused", "Countdown", "Playing"):
            return self.restart()
        if self.page == "Countdown":
            # Only a fresh press during the preview can arm the first move.
            if key in JUMP or click:
                self.ready_input = True
            elif (e.type == p.KEYUP and e.key in JUMP) or (
                e.type == p.MOUSEBUTTONUP and e.button == 1
            ):
                self.ready_input = False
            return
        if self.page == "Playing":
            if key == p.K_p:
                self.pause()
            elif key in JUMP or click:
                self.run.action(True)
            elif (e.type == p.KEYUP and e.key in JUMP) or e.type == p.MOUSEBUTTONUP:
                self.run.action(False)
            return
        if self.page == "Tracks":
            if (
                key in (p.K_LEFT, p.K_RIGHT, p.K_PAGEUP, p.K_PAGEDOWN)
                or e.type == p.MOUSEWHEEL
                or (click and pixel_rect(PAGE_CONTROL).collidepoint(self.pos))
            ):
                direction = (
                    1
                    if key in (p.K_RIGHT, p.K_PAGEDOWN)
                    or (click and self.pos[0] > pixel_rect(PAGE_CONTROL).centerx)
                    or getattr(e, "y", 0) < 0
                    else -1
                )
                self.choice = (self.choice + direction * PAGE_SIZE) % len(TRACKS)
                return
        if self.page == "Tracks" and key == p.K_p:
            if self.preview == self.choice:
                self.audio.end_preview()
                self.preview = None
            else:
                self.request_track(self.choice, preview=True)
            return
        choices = self.choices()
        if key in (p.K_UP, p.K_w, p.K_DOWN, p.K_s):
            self.choice = (self.choice + (1 if key in (p.K_DOWN, p.K_s) else -1)) % len(
                choices
            )
        if (
            key in (p.K_LEFT, p.K_RIGHT)
            and self.page == "Settings"
            and choices[self.choice] in OPTIONS
        ):
            self.adjust(choices[self.choice], 1 if key == p.K_RIGHT else -1)
        if key in (p.K_RETURN, p.K_SPACE):
            return self.activate()
        if click or e.type == p.MOUSEMOTION:
            for i, rect in enumerate(self.buttons):
                if rect.collidepoint(self.pos):
                    self.choice = i + (self.page_start if self.page == "Tracks" else 0)
                    if click:
                        self.activate()
                    break

    def burst(self, n):
        for _ in range(n):
            self.dust.append(
                [
                    X,
                    Y - self.run.y,
                    random.uniform(-250, 250),
                    random.uniform(-280, 20),
                    random.uniform(0.2, 0.6),
                ]
            )

    def advance_section(self):
        # Lock in the score before an early jump can count toward the next
        # phrase, but only unlock the checkpoint after reaching its start.
        r = self.run
        beat = self.next_section
        if beat >= r.lv.length or r.b < beat - 0.4:
            return
        if self.pending_section is None:
            self.pending_section = PracticePoint.capture(r, beat)
        if r.b + 1e-8 >= beat:
            self.checkpoint = self.pending_section
            self.pending_section = None
            self.next_section += 16
            self.saved_at = r.b

    def ready_count(self, elapsed):
        return COUNTDOWN_BEATS - int(COUNTDOWN_BEATS * elapsed / self.countdown)

    def update(self, dt):
        if self.preview is not None and (
            self.preview != self.choice
            or self.audio.preview_channel is None
            or not self.audio.preview_channel.get_busy()
        ):
            self.audio.end_preview()
            self.preview = None
        self.time += dt
        self.timer += dt
        if self.page == "Results" and self.won:
            self.audio.continue_track(self.settings)
        if self.page == "Results" and self.settings["Motion"] and self.timer < 0.35:
            dt *= 0.4
        for a in self.dust:
            a[0] += a[2] * dt
            a[1] += a[3] * dt
            a[3] += 600 * dt
            a[4] -= dt
        if self.run:
            self.dust = [a for a in self.dust if a[4] > 0]
        if self.page == "Countdown" and self.timer >= self.countdown:
            if self.ready_input:
                self.run.action(True)
            self.menu("Playing")
            self.music()
        if (
            self.page == "Results"
            and not self.won
            and self.timer > 0.85
            and self.settings["Auto retry"]
        ):
            self.restart(checkpoint=True)
        if self.page != "Playing":
            return
        r = self.run
        now = perf_counter()
        delta = now - self.anchor
        self.anchor = now
        if delta > 0.5:
            return self.pause()
        self.accum += delta
        self.shake = 0
        while self.accum >= STEP * 60 / r.lv.bpm:
            self.accum -= STEP * 60 / r.lv.bpm
            ground = r.grounded
            r.step()
            if not r.dead:
                self.advance_section()
            if r.grounded and not ground:
                self.burst(8)
                self.shake = 2
                self.landed = r.b
            if r.dead or r.b >= r.lv.length:
                break
        for k in r.cues:
            self.audio.effect(k, self.settings)
            if k == "smash":
                self.burst(28)
            if k == "jump":
                self.burst(10)
        r.cues.clear()
        if len(self.audio.channels) > 1:
            self.audio.channels[1].set_volume(
                self.settings["Music"] / 10 if r.combo >= 30 else 0
            )
        blend = 1 - 0.9 ** (delta * 60)
        target = 1.04 if r.combo >= 30 or int(r.b // 32) % 5 == 2 else 1
        self.zoom += (target - self.zoom) * blend
        self.pan += ((r.y - 120) * 0.16 - self.pan) * blend
        self.trail = [
            (x - 350 * dt, y, t - 3 * dt, c) for x, y, t, c in self.trail if t > 3 * dt
        ]
        self.trail.append((X, Y - r.y, 1, GOLD if r.combo >= 5 else CYAN))
        if r.dead or r.b >= r.lv.length:
            self.finish()

    def draw(self):
        s = self.s
        page = self.page
        if page == "Victory":
            self.buttons = [victory_screen(
                s, self.timer, self.settings["Motion"], self.cleared, self.campaign_stars, len(TRACKS)
            )]
            return
        if page in ("Playing", "Countdown", "Paused", "Results"):
            world(self, s)
            if page == "Results" and self.won and self.settings["Motion"]:
                for i in range(70):
                    D.rect(
                        s,
                        COLORS[i % 5],
                        (
                            (i * 73 + 40 * self.timer) % W,
                            (i * 139 + 140 * self.timer) % H,
                            4,
                            9,
                        ),
                    )
            if page == "Playing":
                return
            if page == "Countdown":
                remaining = 1 - self.timer / self.countdown
                count = self.ready_count(self.timer)
                color = GOLD if count == 1 else CYAN
                center = (W // 2, H // 2)
                D.circle(s, INK, center, 76)
                D.circle(s, color, center, 74, 4)
                text(s, count, *center, 120, WHITE, "centerx")
                hint = (
                    "Action ready   •   Release to cancel"
                    if self.ready_input
                    else "Hold SPACE or left click to act immediately"
                )
                if self.run.b < self.run.lead_in_end and not self.ready_input:
                    hint = "Two clear beats   •   Watch the gold markers"
                D.rect(s, INK, (0, 0, W, 56))
                text(s, hint, W // 2, 26, 20, WHITE, "centerx")
                D.rect(s, color, (0, 52, W * remaining, 4))
                return
            cover = self.cover
            cover.set_alpha(177 if page != "Results" or self.timer > 0.35 else 105)
            s.blit(cover, (0, 0))
        else:
            b = self.time * 1.6
            scenery(s, b, CYAN, 0, self.settings["Motion"], True)
            for i in range(2):
                x = (i * 700 + 473 - b * 175) % 1400 - 200
                D.polygon(s, RED, [(x, 511), (x + 18, 469), (x + 36, 511)])
            t = b % 4
            avatar(
                s,
                160,
                Y - max(0, 300 * t - 200 * t * t),
                CYAN,
                -min(1.5, t) * 240,
            )
        c = CYAN
        if page == "Main menu":
            D.rect(s, INK, (79, 332, 411, 44), border_radius=10)
            text(s, "01    /    R H Y T H M    A R C A D E", 90, 96, 16, c)
            text(s, "BEAT", 80, 173, 110, WHITE, hero=True)
            text(s, "RUNNER", 78, 266, 108, c, hero=True)
            text(
                s,
                f"{self.cleared} / {len(TRACKS)}   TRACKS CLEARED      •      {self.campaign_stars} / {3*len(TRACKS)}   STARS",
                91,
                354,
                16,
            )
        else:
            title = self.mode if page == "Tracks" else page
            if page == "Results":
                title = "Wrecked"
            if page == "Results" and self.won:
                clear_banner(s, self.record(self.key)["stars"], self.timer, self.settings["Motion"])
            else:
                text(s, title.upper(), 76, 146, 48 if len(title) > 10 else 58, c, hero=True)
            lines = []
            if page == "Tracks":
                name, bpm, theme, color, _ = TRACKS[self.choice]
                rec = self.record(record_key(self.choice, self.mode))
                lines = [
                    name,
                    f"{theme}    /    {bpm} BPM",
                    SONGS[self.choice].title,
                    f"Personal best    {rec.get('progress',0)}%   /   {rec.get('score',0):,} pts",
                    "Finish   •   3 crystals   •   95% accuracy",
                ]
                if self.mode == "Practice":
                    lines[-1] = "Automatic checkpoints every 16 beats"
                lines.append(
                    "P    Stop playback"
                    if self.preview == self.choice
                    else "P    Listen to song"
                )
            if page in ("Results", "Paused"):
                r = self.run
                lines = [
                    f"{self.level.name}    /    {self.percent}%",
                    f"{r.score:,} points    •    {r.best}x combo",
                    f"{r.gems} crystals    •    {r.accuracy}% accuracy",
                ]
                if page == "Results":
                    rec = self.record(self.key)
                    lines += [
                        (
                            f"Rank {self.rank}    /    Best stars   {rec['stars']} of 3"
                            if self.won
                            else (
                                "New best!"
                                if self.percent > self.previous
                                else f"Best    {self.previous}%"
                            )
                        ),
                        "Space to select    /    R to restart",
                        f"High score   {rec['score']:,}    •    Best combo   {rec['combo']}x",
                        *(
                            [f"Unlocked   {TRACKS[r.lv.index+1][0]}"]
                            if self.won
                            and self.mode == "Campaign"
                            and r.lv.index < len(TRACKS) - 1
                            and self.previous < 100
                            else []
                        ),
                    ]
            if page == "Settings":
                lines = [
                    "Left / right to adjust",
                    "Positive sync plays audio earlier.",
                    (
                        "Use the browser fullscreen control."
                        if WEB
                        else "F11 toggles fullscreen."
                    ),
                ]
            D.rect(s, INK, (63, 195, 505, len(lines) * 38 + 20), border_radius=14)
            for i, line in enumerate(lines):
                text(s, line, 81, 225 + i * 38, 21, WHITE if i % 2 == 0 else c)
        choices = self.choices()
        if page == "Tracks":
            self.page_start = self.choice // PAGE_SIZE * PAGE_SIZE
            choices = choices[self.page_start : self.page_start + PAGE_SIZE]
            text(
                s,
                f"<     TRACKS   {self.page_start+1:02} – {self.page_start+len(choices):02}     >",
                831,
                32,
                19,
                c,
                "centerx",
            )
        h = min(57, 460 // len(choices))
        top = 312 - h * len(choices) // 2
        D.rect(
            s,
            (14, 16, 40),
            (599, top - 28, 474, len(choices) * h + 50),
            border_radius=22,
        )
        self.buttons = []
        for row, label in enumerate(choices):
            i = self.page_start + row
            rect = p.Rect(621, top + row * h, 430, h - 6)
            self.buttons.append(pixel_rect(rect))
            active = i == self.choice
            fg = INK if active else WHITE
            secondary = INK if active else MUTED
            D.rect(s, c if active else (26, 29, 59), rect, border_radius=10)
            right = ">" if active else ""
            if page == "Tracks":
                right = (
                    "Locked"
                    if self.mode == "Campaign" and i > self.unlocked
                    else (
                        f"{self.record(record_key(i)).get('stars',0)} / 3"
                        if self.mode == "Campaign"
                        else str(TRACKS[i][1]) + " BPM"
                    )
                )
            if page == "Settings" and label in OPTIONS:
                v = self.settings[label]
                right = (
                    str(v)
                    if label in ("Music", "Effects", "Sync ms")
                    else ("On" if v else "Off")
                )
            text(s, f"{i+1:02}", 638, rect.centery, 16, secondary)
            text(s, label, 683, rect.centery, 20, fg)
            text(s, right, 1030, rect.centery, 16, secondary, "right")
        if WEB and page == "Main menu":
            message = "For the best experience, download Beat Runner for Windows or Linux."
            D.rect(s, INK, (W // 2 - 320, 545, 640, 40), border_radius=12)
            text(s, message, W // 2, 565, 19, GOLD, "centerx")
        text(
            s,
            (
                "UP / DOWN    Browse       LEFT / RIGHT    Page       ENTER    Select       ESC    Back"
                if page == "Tracks"
                else "UP / DOWN    Browse       ENTER    Select       ESC    Back"
            ),
            W // 2,
            609,
            16,
            WHITE,
            "centerx",
        )

    def viewport(self):
        bounds = self.window.get_rect()
        rect = p.Rect((0, 0), CANVAS).fit(bounds)
        rect.center = bounds.center
        return rect

    def present(self):
        if self.s is self.window:
            p.display.flip()
            return
        rect = self.viewport()
        if rect.size != self.window.get_size():
            self.window.fill(INK)
        if rect.size == CANVAS:
            self.window.blit(self.s, rect)
        elif rect.width and rect.height:
            p.transform.smoothscale(self.s, rect.size, self.window.subsurface(rect))
        p.display.flip()

    async def loop(self):
        last = deadline = perf_counter()
        check = 0
        frames = fps = 0
        sample = last
        while self.running:
            now = perf_counter()
            dt, last = now - last, now
            if now >= check:
                check = now + 0.5
                if WEB:
                    self.resize_web()
                elif not self.vsync:
                    hz = getattr(p.display, "get_current_refresh_rate", lambda: 0)() or 60
            self.update(dt)
            for e in p.event.get():
                self.event(e)
            self.draw()
            if self.loading is not None or self.load_error:
                message = (
                    "Track download failed. Select again to retry."
                    if self.load_error else "Loading track…    /    ESC to cancel"
                )
                D.rect(self.s, INK, (W // 2 - 285, 579, 570, 60), border_radius=12)
                text(self.s, message, W // 2, 609, 21, GOLD, "centerx")
            frames += 1
            if now - sample >= 1:
                fps = round(frames / (now - sample))
                sample, frames = now, 0
            if self.show_fps:
                mode = "Browser" if WEB else ("VSync" if self.vsync else "Paced")
                D.rect(self.s, INK, (0, H - 30, 200, 30))
                text(self.s, f"{fps} FPS  /  {mode}", 10, H - 15, 17, CYAN)
            self.present()
            if WEB:
                await asyncio.sleep(0)
            elif not self.vsync:
                deadline += 1 / hz
                delay = deadline - perf_counter()
                if delay > 0:
                    sleep(delay)
                else:
                    deadline = perf_counter()
        self.save()
        p.quit()

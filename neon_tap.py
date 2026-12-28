"""
Neon Tap - a four-lane falling-note rhythm game built with Pygame.

Notes fall down four lanes and you hit them as they cross the judgment
line: 1 2 3 4. Hit windows are +/-65 ms for PERFECT and +/-180 ms for GOOD;
missing a note breaks your combo, and your accuracy decides your rank at
the end of the song. The soundtrack and splash art live in assets/.

Controls:
    1 2 3 4        Hit lanes 1-4, holding long notes through the tail
    Space / Enter  Select in menus
    R              Replay from results
    A / D, Enter   Choose and confirm a results action
    Space          Next level from results
    Arrows / WASD  Navigate menu
    Esc            Pause / resume during play, back in menus and results, quit on title
"""

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pygame

# ---------------------------------------------------------------------------
# Layout / timing
# ---------------------------------------------------------------------------
WEB = sys.platform == "emscripten"
if WEB:
    import platform

WINDOW_W = 1280
WINDOW_H = 720
LANE_COUNT = 4
LANE_W = 144
LANES_X = (WINDOW_W - LANE_W * LANE_COUNT) // 2
JUDGE_Y = WINDOW_H - 110
FPS = 60

FALL_SPEED = 320.0 * (JUDGE_Y - 64) / (590 - 64)  # preserve travel time below HUD

PERFECT_WINDOW = 0.065      # seconds
GOOD_WINDOW = 0.180
RELEASE_GRACE = 0.100
GOOD_CREDIT = 0.75

# Game states
TITLE = 0
PLAYING = 1
RESULTS = 2
PAUSED = 3
LEVEL_SELECT = 4

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
WHITE = (245, 245, 255)
GRAY = (145, 145, 170)
CYAN = (90, 235, 255)
LANE_COLORS = [
    (70, 220, 255),
    (255, 95, 185),
    (255, 210, 90),
    (125, 255, 150),
]
LANE_LABELS = ("1", "2", "3", "4")
LANE_KEYS = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3}
BG_TOP = (8, 8, 22)
BG_BOTTOM = (26, 12, 44)

# ---------------------------------------------------------------------------
# Charts use milliseconds from the decoded audio, including any lead-in.
# Each difficulty stores (attack, lane, release), with release == attack for taps.
ASSETS = Path(__file__).with_name("assets")
DEFAULT_PLAYS = 1
PLAY_COUNTS = (1, 2, 3)
PLAYS_FILE = Path.home() / ".config" / "neon_tap" / "plays.txt"
DIFFICULTIES = ("EASY", "MEDIUM", "HARD")


@dataclass(frozen=True)
class Song:
    title: str
    filename: str
    genre: str
    duration: float
    charts: list


def load_plays():
    try:
        plays = int(PLAYS_FILE.read_text())
    except (OSError, ValueError):
        return DEFAULT_PLAYS
    return plays if plays in PLAY_COUNTS else DEFAULT_PLAYS


def load_songs():
    catalog = json.loads((ASSETS / "neon_charts.json").read_text(encoding="utf-8"))
    return tuple(Song(**entry) for entry in catalog)


SONGS = load_songs()


class Note:
    __slots__ = ("time", "lane", "state", "end_time", "start_delta")

    def __init__(self, attack_ms, lane, release_ms):
        self.time = attack_ms / 1000
        self.end_time = release_ms / 1000
        self.start_delta = 0.0
        self.lane = lane
        self.state = "pending"


def format_time(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}:{seconds:02d}"


def lane_center(lane):
    return LANES_X + lane * LANE_W + LANE_W // 2


def build_chart(song=SONGS[0], difficulty=0, plays=DEFAULT_PLAYS):
    # Each pass needs independent note states, including hold releases.
    notes = []
    for play in range(plays):
        offset = round(play * song.duration * 1000)
        for attack, lane, release in song.charts[difficulty]:
            notes.append(Note(attack + offset, lane, release + offset))
    return notes


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class ButtonMenu:
    def __init__(self, options, escape_action, x, y, width):
        self.options = options
        self.escape_action = escape_action
        self.selected = 0
        self.buttons = [pygame.Rect(x, y + i * 70, width, 56) for i in range(len(options))]
        self.font = pygame.font.Font(None, 36)

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return self.escape_action
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return self.options[self.selected]
            if event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT,
                             pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d):
                step = -1 if event.key in (pygame.K_UP, pygame.K_LEFT, pygame.K_w, pygame.K_a) else 1
                self.selected = (self.selected + step) % len(self.options)
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            for i, button in enumerate(self.buttons):
                if button.collidepoint(event.pos):
                    self.selected = i
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        return self.options[i]

    def draw(self, screen):
        ink = (13, 4, 48)
        cyan = (65, 245, 255)
        for i, button in enumerate(self.buttons):
            active = i == self.selected
            pygame.draw.rect(screen, cyan if active else ink, button, border_radius=5)
            pygame.draw.rect(screen, cyan if active else WHITE, button, 2, border_radius=5)
            label = self.font.render(self.options[i], True, ink if active else WHITE)
            screen.blit(label, label.get_rect(center=button.center))


class ResultsMenu(ButtonMenu):
    def __init__(self):
        super().__init__(("REPLAY", "NEXT LEVEL", "SELECT LEVEL"), "SELECT LEVEL", 0, 0, 320)
        self.buttons = [pygame.Rect(142 + i * 338, 507, 320, 86) for i in range(3)]
        self.title = pygame.font.Font(None, 76)
        self.title.set_italic(True)
        self.caption = pygame.font.Font(None, 28)

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r:
                return "REPLAY"
            if event.key == pygame.K_SPACE:
                return "NEXT LEVEL"
        return super().handle_event(event)

    def draw(self, screen):
        for i, (rect, action, shortcut) in enumerate(zip(
                self.buttons, self.options, ("R", "SPACE", "ESC"))):
            active = i == self.selected
            color = BG_TOP if active else WHITE
            pygame.draw.rect(screen, CYAN if active else (35, 29, 62), rect, border_radius=9)
            key = self.caption.render(shortcut, True, color)
            text = self.font.render(action, True, color)
            width = key.get_width() + 26
            left = rect.centerx - (width + 16 + text.get_width()) // 2
            cap = pygame.Rect(left, rect.centery - 18, width, 36)
            pygame.draw.rect(screen, color, cap, 2, border_radius=6)
            screen.blit(key, key.get_rect(center=cap.center))
            screen.blit(text, text.get_rect(midleft=(cap.right + 16, rect.centery)))


class TitleMenu(ButtonMenu):
    def __init__(self):
        super().__init__(("NEW GAME",) if WEB else ("NEW GAME", "EXIT"), "EXIT", 130, 362, 340)
        image = pygame.image.load(Path(__file__).with_name("assets") / "neon_tap_title.png")
        # Extend only the empty sky at left, keeping the character proportional.
        width = round(image.get_width() * WINDOW_H / image.get_height())
        art = pygame.transform.smoothscale(image.convert(), (width, WINDOW_H))
        sky = art.subsurface((0, 0, width // 8, WINDOW_H))
        self.poster = pygame.Surface((WINDOW_W, WINDOW_H)).convert()
        self.poster.blit(art, (WINDOW_W - width, 0))
        self.poster.blit(pygame.transform.smoothscale(
            sky, (WINDOW_W - width + sky.get_width(), WINDOW_H)), (0, 0))
        cx = self.buttons[0].centerx
        title = pygame.font.Font(None, 138)
        title.set_italic(True)
        for word, color, y in (("NEON", WHITE, 156), ("TAP", (65, 245, 255), 246)):
            shadow = title.render(word, True, (245, 19, 151))
            self.poster.blit(shadow, shadow.get_rect(center=(cx - 3, y + 5)))
            label = title.render(word, True, color)
            self.poster.blit(label, label.get_rect(center=(cx, y)))
        hint = pygame.font.Font(None, 27).render("Tap  1  2  3  4  on the line", True, WHITE)
        self.poster.blit(hint, hint.get_rect(center=(cx, 544)))
        help_text = pygame.font.Font(None, 24).render("Hold long notes while tapping", True, CYAN)
        self.poster.blit(help_text, help_text.get_rect(center=(cx, 572)))

    def draw(self, screen):
        screen.blit(self.poster, (0, 0))
        super().draw(screen)


class LevelMenu:
    preview_start = 15.0

    def __init__(self):
        self.song_index = self.difficulty = self.focus = 0
        self.plays = load_plays()
        self.field = pygame.Rect(100, 159, 536, 400)
        self.rows = [pygame.Rect(716, y, 464, 74) for y in (159, 245, 331)]
        self.play = pygame.Rect(716, 477, 464, 56)
        self.back = pygame.Rect(716, 545, 464, 40)
        self.heading = pygame.font.Font(None, 76)
        self.heading.set_italic(True)
        self.value = pygame.font.Font(None, 40)
        self.small = pygame.font.Font(None, 27)
        self.pending_play = False
        self.downloads = {}
        self.clip = False
        self.preview_offset = self.preview_start
        self.failed_track = None
        self.preview_at = 0
        self.streaming = False

    @property
    def song(self):
        return SONGS[self.song_index]

    def refresh(self, restart=True):
        self.notes = build_chart(self.song, self.difficulty, self.plays)
        self.holds = sum(n.end_time > n.time for n in self.notes)
        if restart:
            self.pending_play = False
            self.failed_track = None
            self.stop()
            # Web previews are local. Debounce only the full song download.
            self.preview_at = pygame.time.get_ticks() + (0 if WEB else 220)

    def stop(self):
        if self.streaming:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
            self.streaming = False

    async def fetch_track(self, path):
        # pygbag 0.9.3's fopen can open descriptor 0 after a failed HTTP
        # request. Only open a named file after the browser finishes writing.
        partial = path.with_suffix(".part")
        try:
            transfer = platform.window.cross_file(path.name, str(partial))
            await asyncio.wait_for(platform.jsiter(transfer), timeout=45)
            with partial.open("rb") as stream:
                if stream.read(4) != b"OggS":
                    raise ValueError("Invalid audio file")
            partial.replace(path)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            print(f"Cannot load {path.name}: {exc}")
            if self.song.filename == path.name:
                self.failed_track = path.name
                self.pending_play = False
        finally:
            self.downloads.pop(path, None)

    def cache_track(self, song):
        path = ASSETS / song.filename
        if path.is_file():
            return True
        # A newly selected song can load alongside a previous transfer.
        # Avoid queuing intermediate tracks when scrolling rapidly.
        if (path not in self.downloads and len(self.downloads) < 2
                and self.failed_track != song.filename):
            self.downloads[path] = asyncio.create_task(self.fetch_track(path))
        return False

    def preview_time(self):
        elapsed = (pygame.time.get_ticks() - self.preview_at) / 1000
        if self.pending_play:
            return self.preview_start
        if WEB and elapsed >= 0.22 and not self.failed_track:
            self.cache_track(self.song)
        if elapsed >= 0 and pygame.mixer.get_init():
            music = pygame.mixer.music
            if not self.streaming or not music.get_busy():
                path = ASSETS / self.song.filename
                continuing = self.streaming and self.clip
                self.clip = WEB and not path.is_file()
                if self.clip:
                    path = ASSETS / "previews" / self.song.filename
                # Finish the local excerpt before handing off to the full
                # recording. If still offline, loop the excerpt instead.
                self.preview_offset = self.preview_start
                if continuing and not self.clip:
                    self.preview_offset += 10
                music.load(str(path))
                music.set_volume(0.38)
                music.play(start=0 if self.clip else self.preview_offset,
                           fade_ms=0 if continuing else 150 if WEB else 300)
                self.streaming = True
            return self.preview_offset + max(0, music.get_pos()) / 1000
        return self.preview_start + max(0, elapsed) % (self.song.duration - self.preview_start)

    def adjust(self, step):
        if self.focus == 0:
            self.song_index = (self.song_index + step) % len(SONGS)
            self.refresh()
        elif self.focus == 1:
            self.difficulty = (self.difficulty + step) % len(DIFFICULTIES)
            self.refresh(restart=False)
        elif self.focus == 2:
            index = (PLAY_COUNTS.index(self.plays) + step) % len(PLAY_COUNTS)
            self.plays = PLAY_COUNTS[index]
            self.refresh(restart=False)
            try:
                PLAYS_FILE.parent.mkdir(parents=True, exist_ok=True)
                PLAYS_FILE.write_text(str(self.plays))
            except OSError:
                pass  # Keep the session setting on read-only systems.

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_ESCAPE:
                return "BACK"
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return "BACK" if self.focus == len(self.rows) + 1 else "PLAY"
            if key in (pygame.K_UP, pygame.K_w, pygame.K_DOWN, pygame.K_s):
                self.focus = (self.focus + (-1 if key in (pygame.K_UP, pygame.K_w) else 1)) % (len(self.rows) + 2)
            elif key in (pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d):
                self.adjust(-1 if key in (pygame.K_LEFT, pygame.K_a) else 1)
            elif len(SONGS) > 10 and key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                self.focus = 0
                self.adjust(-10 if key == pygame.K_PAGEUP else 10)
        elif event.type == pygame.MOUSEWHEEL:
            self.adjust(-event.y)
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            for i, rect in enumerate([*self.rows, self.play, self.back]):
                if not rect.collidepoint(event.pos):
                    continue
                self.focus = i
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if i >= len(self.rows):
                        return "PLAY" if rect is self.play else "BACK"
                    self.adjust(-1 if event.pos[0] < rect.centerx else 1)

    def draw_preview(self, screen):
        now = self.preview_time()
        field = self.field
        lane_width = field.width // LANE_COUNT
        line = field.bottom - 45
        screen.fill((10, 6, 28), field)
        screen.set_clip(field)
        for lane, color in enumerate(LANE_COLORS):
            x = field.left + lane_width * lane
            pygame.draw.rect(screen, (19, 17, 40), (x, field.y, lane_width - 1, field.height))
            pygame.draw.rect(screen, color, (x + 10, line - 8, lane_width - 20, 16), 2, border_radius=5)
            key = self.small.render(str(lane + 1), True, GRAY)
            screen.blit(key, key.get_rect(center=(x + lane_width // 2, line + 26)))
        pygame.draw.line(screen, CYAN, (field.left, line), (field.right - 1, line), 2)
        for note in self.notes:
            if note.time > now + 2:
                break
            if note.end_time < now - 0.08:
                continue
            x = field.left + note.lane * lane_width + lane_width // 2
            y = min(line, round(line - (note.time - now) * 195))
            color = LANE_COLORS[note.lane]
            if note.end_time > note.time:
                tail = round(line - (note.end_time - now) * 195)
                pygame.draw.rect(screen, tuple(v // 2 for v in color),
                                 (x - 16, tail, 32, max(0, y - tail)), border_radius=5)
            pygame.draw.rect(screen, WHITE if now >= note.time else color,
                             (x - 50, y - 8, 100, 16), border_radius=5)
        screen.set_clip(None)

    def draw(self, screen):
        def label(text, font, color, x, y):
            img = font.render(text, True, color)
            screen.blit(img, img.get_rect(center=(x, y)))

        screen.fill((10, 6, 28))
        label("SELECT LEVEL", self.heading, WHITE, WINDOW_W // 2, 72)
        label(f"LIVE PREVIEW   /   {self.song.genre.upper()}", self.small, CYAN, self.field.centerx, 135)
        self.draw_preview(screen)
        if WEB and (self.pending_play or self.failed_track):
            message = ("Loading track... Esc to cancel" if self.pending_play
                       else "Download failed. Press Play to retry.")
            banner = pygame.Rect(0, 0, self.field.width - 24, 46)
            banner.center = self.field.center
            pygame.draw.rect(screen, BG_TOP, banner, border_radius=8)
            label(message, self.small, WHITE, *banner.center)
        values = (self.song.title, DIFFICULTIES[self.difficulty], {1: "ONCE", 2: "TWICE", 3: "3 TIMES"}[self.plays])
        captions = (f"SONG   {self.song_index + 1} / {len(SONGS)}", "DIFFICULTY", "PLAY TRACK")
        for i, rect in enumerate([*self.rows, self.play, self.back]):
            pygame.draw.rect(screen, CYAN if rect is self.play else (33, 26, 62), rect, border_radius=8)
            if self.focus == i:
                pygame.draw.rect(screen, WHITE if rect is self.play else CYAN, rect, 3, border_radius=8)
            x, y = rect.center
            if i < len(self.rows):
                label(captions[i], self.small, CYAN, x, y - 17)
                label(values[i], self.value, WHITE, x, y + 13)
                for side in (-1, 1):
                    edge = x + side * (rect.width // 2 - 36)
                    pygame.draw.lines(screen, CYAN, False,
                                      [(edge, y - 9), (edge + side * 9, y), (edge, y + 9)], 3)
            else:
                label("PLAY" if rect is self.play else "BACK", self.value, BG_TOP if rect is self.play else WHITE, x, y)
        label(f"{len(self.notes)} NOTES   /   {self.holds} HOLDS", self.small, WHITE, self.play.centerx, 428)
        duration = format_time(round(self.song.duration * self.plays))
        label(f"TOTAL TIME   {duration}", self.small, CYAN, self.play.centerx, 453)
        label("W / S   Select      A / D   Change      Enter   Play      Esc   Back",
              self.small, GRAY, WINDOW_W // 2, 632)
        if len(SONGS) > 10:
            label("Page Up / Down   Jump 10 songs", self.small, GRAY, WINDOW_W // 2, 665)


class Game:
    def __init__(self):
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        self.window = pygame.display.set_mode((WINDOW_W, WINDOW_H), pygame.RESIZABLE)
        self.screen = pygame.Surface((WINDOW_W, WINDOW_H)).convert()
        pygame.display.set_caption("Neon Tap")
        self.clock = pygame.time.Clock()
        pygame.key.set_repeat(0)
        if pygame.mixer.get_init():
            pygame.mixer.set_num_channels(16)

        self.font_small = pygame.font.SysFont("consolas", 18)
        self.font = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_hud = pygame.font.SysFont("consolas", 28, bold=True)
        self.font_track = pygame.font.Font(None, 56)
        self.font_track.set_italic(True)
        self.font_mid = pygame.font.SysFont("consolas", 28)
        self.font_big = pygame.font.SysFont("consolas", 56, bold=True)
        self.results_menu = ResultsMenu()

        self.music = None
        self.hit_sfx = None
        if pygame.mixer.get_init():
            self.hit_sfx = pygame.mixer.Sound(str(ASSETS / "neon_tap_hit.ogg"))

        self.background = self.make_background()

        self.menu = TitleMenu()
        self.song = SONGS[0]
        self.difficulty = 0
        self.level_menu = LevelMenu()
        self.menus = {TITLE: self.menu, LEVEL_SELECT: self.level_menu}
        self.pause_menu = ButtonMenu(
            ("RESUME", "RESTART LEVEL", "NEXT LEVEL", "EXIT TO LEVEL SELECT") + (() if WEB else ("EXIT GAME",)),
            "RESUME", WINDOW_W // 2 - 190, 290, 380)
        self.exit_menu = ButtonMenu(("YES", "NO"), "NO",
                                    WINDOW_W // 2 - 190, 340, 380)
        self.confirming_exit = False
        self.notes = []
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.pause_started = 0
        self.song_time = 0.0
        self.next_pulse = 0
        self.pulse = 0.0
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfects = 0
        self.goods = 0
        self.misses = 0
        self.lane_flash = [0.0] * LANE_COUNT
        self.lane_pressed = [False] * LANE_COUNT
        self.rings = []
        self.popups = []
        self.miss_flash = 0.0
        self.music_channel = None
        self.show_title()

    def show_title(self):
        self.state = TITLE
        self.menu_tracks = iter(SONGS[1:])
        self.menu.selected = 0
        if pygame.mixer.get_init():
            pygame.mixer.music.load(str(ASSETS / SONGS[0].filename))
            pygame.mixer.music.set_volume(0.38)
            pygame.mixer.music.play(loops=-1, fade_ms=300)

    # -- setup --------------------------------------------------------------
    def make_background(self):
        surface = pygame.Surface((WINDOW_W, WINDOW_H))
        for y in range(WINDOW_H):
            t = y / WINDOW_H
            color = (
                int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * t),
                int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * t),
                int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * t),
            )
            pygame.draw.line(surface, color, (0, y), (WINDOW_W, y))
        return surface

    # -- lifecycle ----------------------------------------------------------
    def start_next_level(self):
        self.level_menu.song_index = (SONGS.index(self.song) + 1) % len(SONGS)
        self.song = self.level_menu.song
        self.start_game()

    def start_game(self):
        if WEB and not (ASSETS / self.song.filename).is_file():
            if self.state != LEVEL_SELECT:
                self.select_level()
            self.level_menu.failed_track = None
            self.level_menu.pending_play = True
            return
        self.plays = self.level_menu.plays
        self.level_duration = self.song.duration * self.plays
        self.notes = build_chart(self.song, self.difficulty, self.plays)
        if pygame.mixer.get_init():
            path = Path(__file__).with_name("assets") / self.song.filename
            self.music = pygame.mixer.Sound(path)
        self.regrip_until = 0.0
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.song_time = 0.0
        self.next_pulse = 0
        self.pulse = 0.0
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfects = 0
        self.goods = 0
        self.misses = 0
        self.lane_flash = [0.0] * LANE_COUNT
        self.lane_pressed = [False] * LANE_COUNT
        self.rings = []
        self.popups = []
        self.miss_flash = 0.0
        self.state = PLAYING

        self.music_channel = None
        if self.music is not None:
            try:
                pygame.mixer.stop()
                self.music.set_volume(0.55)
                self.music_channel = self.music.play(loops=self.plays - 1)
            except pygame.error:
                self.music_channel = None

    def current_time(self):
        return (pygame.time.get_ticks() - self.song_start - self.paused_ms) / 1000.0

    def pause(self, *, automatic=False):
        self.auto_paused = automatic
        self.pause_menu.selected = 0
        self.state = PAUSED
        self.pause_started = pygame.time.get_ticks()
        self.lane_pressed = [False] * LANE_COUNT
        if self.music_channel is not None:
            self.music_channel.pause()

    def unpause(self):
        self.paused_ms += pygame.time.get_ticks() - self.pause_started
        keys = pygame.key.get_pressed()
        for key, lane in LANE_KEYS.items():
            self.lane_pressed[lane] = keys[key]
        # Allow a moment to re-grip a hold after switching windows.
        self.regrip_until = self.current_time() + 0.3
        self.state = PLAYING
        if self.music_channel is not None:
            self.music_channel.unpause()

    def finish_song(self):
        self.results_menu.selected = 1
        self.state = RESULTS
        if self.music_channel is not None:
            self.music_channel.stop()

    # -- scoring ------------------------------------------------------------
    def accuracy(self):
        judged = self.perfects + self.goods + self.misses
        if judged == 0:
            return 100.0
        return (self.perfects + self.goods * GOOD_CREDIT) * 100.0 / judged

    def rank(self):
        acc = self.accuracy()
        if acc >= 98.0:
            return "S"
        if acc >= 93.0:
            return "A"
        if acc >= 85.0:
            return "B"
        if acc >= 70.0:
            return "C"
        return "D"

    # -- input --------------------------------------------------------------
    def press_lane(self, lane):
        self.lane_flash[lane] = 1.0
        self.lane_pressed[lane] = True
        if self.state != PLAYING:
            return

        now = self.current_time()
        best = None
        best_delta = GOOD_WINDOW + 1.0
        for note in self.notes:
            if note.time > now + GOOD_WINDOW:
                break
            if note.lane != lane or note.state != "pending":
                continue
            delta = abs(note.time - now)
            if delta <= GOOD_WINDOW and delta < best_delta:
                best_delta = delta
                best = note

        if best is None:
            return

        best.start_delta = best_delta
        if best.end_time > best.time:
            best.state = "holding"
        else:
            self.hit_note(best)
        if self.hit_sfx is not None:
            self.hit_sfx.play()

    def release_lane(self, lane):
        self.lane_pressed[lane] = False
        for note in self.notes:
            if note.lane == lane and note.state == "holding":
                if self.current_time() + RELEASE_GRACE >= note.end_time:
                    self.hit_note(note)
                else:
                    self.miss_note(note)
                break

    def hit_note(self, note):
        lane = note.lane
        if note.start_delta <= PERFECT_WINDOW:
            self.perfects += 1
            points = 1000
            text = "PERFECT"
            color = (165, 245, 255)
        else:
            self.goods += 1
            points = int(1000 * GOOD_CREDIT)
            text = "GOOD"
            color = (255, 215, 120)

        note.state = "hit"
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.score += points + self.combo * 5
        self.popups.append({"text": text, "x": lane_center(lane),
                            "y": JUDGE_Y - 46, "life": 0.40, "color": color})
        self.rings.append({"x": lane_center(lane), "y": JUDGE_Y,
                           "life": 0.30, "max_life": 0.30,
                           "color": LANE_COLORS[lane]})

    def miss_note(self, note):
        note.state = "missed"
        self.misses += 1
        self.combo = 0
        self.miss_flash = 1.0
        self.popups.append({"text": "MISS", "x": lane_center(note.lane),
                            "y": JUDGE_Y - 46, "life": 0.45,
                            "color": (255, 95, 105)})

    # -- update -------------------------------------------------------------
    def update(self, dt):
        self.pulse = max(0.0, self.pulse - dt * 4.0)
        self.miss_flash = max(0.0, self.miss_flash - dt * 3.0)
        for lane in range(LANE_COUNT):
            self.lane_flash[lane] = max(0.0, self.lane_flash[lane] - dt * 5.0)
        for ring in self.rings:
            ring["life"] -= dt
        self.rings = [r for r in self.rings if r["life"] > 0]
        for popup in self.popups:
            popup["life"] -= dt
        self.popups = [p for p in self.popups if p["life"] > 0]

        if self.state != PLAYING:
            return

        self.song_time = self.current_time()
        while self.next_pulse < len(self.notes) and self.notes[self.next_pulse].time <= self.song_time:
            self.next_pulse += 1
            self.pulse = 1.0

        cutoff = self.song_time - GOOD_WINDOW
        for note in self.notes:
            if note.time > cutoff:
                break
            if note.state == "pending":
                self.miss_note(note)
            elif note.state == "holding":
                if not self.lane_pressed[note.lane] and self.song_time >= self.regrip_until:
                    self.miss_note(note)
                elif self.song_time >= note.end_time:
                    self.hit_note(note)

        if self.song_time >= self.level_duration:
            self.finish_song()

    # -- drawing ------------------------------------------------------------
    def select_level(self):
        if self.state == TITLE and pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
        self.state = LEVEL_SELECT
        self.menu_tracks = iter(SONGS[1:])
        self.level_menu.focus = 0
        self.level_menu.refresh()

    def viewport(self):
        return self.screen.get_rect().fit(self.window.get_rect())

    def present(self):
        view = self.viewport()
        if not view.width or not view.height:
            return
        if view.size != self.window.get_size():
            self.window.fill((0, 0, 0))
        if view.size == self.screen.get_size():
            self.window.blit(self.screen, view)
        else:
            self.window.blit(pygame.transform.smoothscale(self.screen, view.size), view)
        pygame.display.flip()

    def draw(self):
        if self.state in self.menus:
            self.menus[self.state].draw(self.screen)
            self.present()
            return
        if self.state == RESULTS:
            self.draw_results()
            self.present()
            return
        self.screen.blit(self.background, (0, 0))
        self.draw_lanes()
        self.draw_receptors()
        self.draw_notes()
        self.draw_rings()
        self.draw_popups()
        if self.state in (PLAYING, PAUSED):
            self.draw_combo()
        self.draw_hud()
        if self.state == PAUSED:
            self.draw_paused()
        if self.miss_flash > 0:
            overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
            overlay.fill((255, 40, 70, int(70 * self.miss_flash)))
            self.screen.blit(overlay, (0, 0))
        self.present()

    def draw_lanes(self):
        for lane in range(LANE_COUNT):
            x = LANES_X + lane * LANE_W
            base = (17, 16, 28) if lane % 2 == 0 else (21, 19, 34)
            pygame.draw.rect(self.screen, base, (x, 0, LANE_W, JUDGE_Y + 30))
            flash = max(self.lane_flash[lane], 1.0 if self.lane_pressed[lane] else 0.0)
            if flash > 0.01:
                c = LANE_COLORS[lane]
                tint = (
                    min(255, base[0] + int(c[0] * 0.22 * flash)),
                    min(255, base[1] + int(c[1] * 0.22 * flash)),
                    min(255, base[2] + int(c[2] * 0.22 * flash)),
                )
                pygame.draw.rect(self.screen, tint, (x, 0, LANE_W, JUDGE_Y + 30))
            pygame.draw.line(self.screen, (42, 42, 62), (x, 0), (x, JUDGE_Y + 30), 1)

        right = LANES_X + LANE_W * LANE_COUNT
        pygame.draw.line(self.screen, (42, 42, 62), (right, 0), (right, JUDGE_Y + 30), 1)
        pygame.draw.rect(self.screen, (12, 11, 19),
                         (LANES_X, JUDGE_Y + 30, LANE_W * LANE_COUNT,
                          WINDOW_H - JUDGE_Y - 30))

        glow = 2 + int(3 * self.pulse)
        pygame.draw.line(self.screen, (50, 105, 130), (LANES_X, JUDGE_Y), (right, JUDGE_Y), glow + 3)
        pygame.draw.line(self.screen, (120, 220, 255), (LANES_X, JUDGE_Y), (right, JUDGE_Y), glow)

    def draw_receptors(self):
        for lane in range(LANE_COUNT):
            c = LANE_COLORS[lane]
            rect = pygame.Rect(LANES_X + lane * LANE_W + 9, JUDGE_Y - 12, LANE_W - 18, 24)
            flash = self.lane_flash[lane]
            fill = (
                min(255, 22 + int(c[0] * 0.35 * flash)),
                min(255, 22 + int(c[1] * 0.35 * flash)),
                min(255, 22 + int(c[2] * 0.35 * flash)),
            )
            pygame.draw.rect(self.screen, fill, rect, border_radius=7)
            pygame.draw.rect(self.screen, c, rect, 2, border_radius=7)
            label = self.font_small.render(LANE_LABELS[lane], True, GRAY)
            self.screen.blit(label, (rect.centerx - label.get_width() // 2, JUDGE_Y + 17))

    def draw_notes(self):
        for note in self.notes:
            if note.state not in ("pending", "holding"):
                continue
            y = JUDGE_Y - (note.time - self.song_time) * FALL_SPEED
            holding = note.state == "holding"
            if holding:
                y = JUDGE_Y
            if y < -20 or y > JUDGE_Y + 30:
                continue
            c = LANE_COLORS[note.lane]
            rect = pygame.Rect(LANES_X + note.lane * LANE_W + 13, int(y) - 12, LANE_W - 26, 24)
            glow = tuple(v // 3 for v in c)
            long_note = note.end_time > note.time
            if long_note:
                tail = JUDGE_Y - round((note.end_time - self.song_time) * FALL_SPEED)
                body = pygame.Rect(rect.centerx - 30, tail, 60, max(1, rect.centery - tail))
                pygame.draw.rect(self.screen, c if holding else glow, body, border_radius=6)
                pygame.draw.rect(self.screen, WHITE if holding else c, body, 3, border_radius=6)
                pygame.draw.rect(self.screen, WHITE, (body.x, tail, body.width, 5), border_radius=2)
            pygame.draw.rect(self.screen, glow, rect.inflate(6, 6), border_radius=9)
            pygame.draw.rect(self.screen, c, rect, border_radius=7)
            pygame.draw.rect(self.screen, WHITE, rect, 1, border_radius=7)

            if long_note:
                self.center_text("HOLD", self.font_small, BG_TOP, *rect.center)

    def draw_rings(self):
        for ring in self.rings:
            progress = 1.0 - ring["life"] / ring["max_life"]
            radius = int(10 + 34 * progress)
            width = max(1, int(4 * (1.0 - progress)))
            pygame.draw.circle(self.screen, ring["color"],
                               (int(ring["x"]), int(ring["y"])), radius, width)

    def draw_popups(self):
        for popup in self.popups:
            fade = max(0.0, popup["life"] / 0.45)
            color = tuple(int(c * fade) for c in popup["color"])
            rise = int((0.45 - popup["life"]) * 70)
            img = self.font_mid.render(popup["text"], True, color)
            self.screen.blit(img, (popup["x"] - img.get_width() // 2, popup["y"] - rise))

    def draw_combo(self):
        if self.combo < 2:
            return
        img = self.font_big.render(str(self.combo), True, (215, 220, 245))
        self.screen.blit(img, (WINDOW_W // 2 - img.get_width() // 2, 296))
        label = self.font_small.render("COMBO", True, GRAY)
        self.screen.blit(label, (WINDOW_W // 2 - label.get_width() // 2, 358))

    def draw_hud(self):
        pygame.draw.rect(self.screen, (10, 10, 17), (0, 0, WINDOW_W, 62))
        self.center_text(self.song.title, self.font_track, CYAN, WINDOW_W // 2, 31)
        self.blit_text(f"SCORE {self.score}", self.font_hud, WHITE, 20, 5)
        self.blit_text(f"PERFECT {self.perfects}  GOOD {self.goods}  MISS {self.misses}",
                       self.font_small, WHITE, 20, 36)

        acc = self.font_hud.render(f"{self.accuracy():.2f}%", True, WHITE)
        self.screen.blit(acc, acc.get_rect(topright=(WINDOW_W - 20, 5)))
        total = round(self.level_duration)
        elapsed = total if self.song_time >= self.level_duration else int(self.song_time)
        play = min(self.plays, int(self.song_time / self.song.duration) + 1)
        details = (f"{DIFFICULTIES[self.difficulty]}  /  {play} of {self.plays}  /  "
                   f"{format_time(elapsed)} / {format_time(total)}")
        info = self.font_small.render(details, True, WHITE)
        self.screen.blit(info, info.get_rect(midright=(WINDOW_W - 20, 46)))

        progress = min(1.0, self.song_time / self.level_duration)
        pygame.draw.rect(self.screen, (24, 52, 70), (0, 60, WINDOW_W, 4))
        pygame.draw.rect(self.screen, (90, 220, 255), (0, 60, int(WINDOW_W * progress), 4))

    def draw_results(self):
        menu = self.results_menu
        self.screen.blit(self.background, (0, 0))
        cx = WINDOW_W // 2
        muted = (183, 180, 207)
        heading = f"RESULTS    /    {DIFFICULTIES[self.difficulty]}"
        if self.misses == 0 and self.perfects + self.goods:
            heading += "    /    FULL COMBO"
        self.center_text(heading, menu.caption, CYAN, cx, 70)
        self.center_text(self.song.title, menu.title, WHITE, cx, 136)

        panel = pygame.Rect(142, 212, 996, 228)
        pygame.draw.rect(self.screen, (26, 22, 49), panel, border_radius=14)
        stats = (("RANK", self.rank()), ("ACCURACY", f"{self.accuracy():.2f}%"),
                 ("SCORE", f"{self.score:,}"), ("MAX COMBO", f"{self.max_combo:,}"))
        for i, (label, value) in enumerate(stats):
            x = panel.left + (2 * i + 1) * panel.width // 8
            self.center_text(label, menu.caption, muted, x, 256)
            self.center_text(value, menu.title if i == 0 else menu.font,
                             CYAN if i == 0 else WHITE, x, 312)
        pygame.draw.line(self.screen, (60, 53, 86), (182, 361), (1098, 361))
        for x, label, count in ((308, "PERFECT", self.perfects), (640, "GOOD", self.goods),
                                (972, "MISS", self.misses)):
            self.center_text(f"{label}    {count}", menu.caption, WHITE, x, 401)

        menu.draw(self.screen)
        self.center_text("A / D    Choose        ENTER    Confirm", menu.caption, muted, cx, 646)

    def draw_paused(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((5, 4, 14, 165))
        self.screen.blit(overlay, (0, 0))
        if self.confirming_exit:
            self.center_text("EXIT GAME?", self.font_big, CYAN, WINDOW_W // 2, 220)
            self.center_text("Your current run will be lost.", self.font, WHITE, WINDOW_W // 2, 280)
            self.exit_menu.draw(self.screen)
            return
        self.center_text("PAUSED", self.font_big, CYAN, WINDOW_W // 2, 215)
        if self.auto_paused:
            self.center_text("Return to the window to resume", self.font, WHITE, WINDOW_W // 2, 350)
        else:
            self.pause_menu.draw(self.screen)

    def blit_text(self, text, font, color, x, y):
        self.screen.blit(font.render(text, True, color), (x, y))

    def center_text(self, text, font, color, cx, cy):
        img = font.render(text, True, color)
        self.screen.blit(img, (cx - img.get_width() // 2, cy - img.get_height() // 2))

    def preload_menu_track(self):
        menu = self.level_menu
        if self.state not in self.menus or menu.pending_play or menu.downloads:
            return
        # The title track is bundled. Scan once per menu visit, skipping
        # cached tracks and leaving a second download slot for selections.
        for song in self.menu_tracks:
            if not menu.cache_track(song) and menu.downloads:
                break

    # -- main loop ----------------------------------------------------------
    async def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(0 if WEB else FPS) / 1000.0, 0.05)
            for event in pygame.event.get():
                if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
                    view = self.viewport()
                    if not view.collidepoint(event.pos):
                        continue
                    x, y = event.pos
                    event.pos = ((x - view.x) * WINDOW_W // view.width,
                                 (y - view.y) * WINDOW_H // view.height)
                if event.type == pygame.QUIT:
                    running = False
                elif self.state == LEVEL_SELECT and self.level_menu.pending_play:
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        self.level_menu.pending_play = False
                elif self.state in self.menus:
                    menu = self.menus[self.state]
                    action = menu.handle_event(event)
                    if action == "EXIT" and not WEB:
                        running = False
                    elif action == "NEW GAME":
                        self.select_level()
                    elif action == "BACK":
                        self.level_menu.stop()
                        self.show_title()
                    elif action == "PLAY":
                        self.level_menu.stop()
                        self.song = self.level_menu.song
                        self.difficulty = self.level_menu.difficulty
                        self.start_game()
                elif self.state == PAUSED:
                    if self.auto_paused:
                        if event.type == pygame.WINDOWFOCUSGAINED:
                            self.unpause()
                        continue
                    if self.confirming_exit:
                        action = self.exit_menu.handle_event(event)
                        if action == "NO":
                            self.confirming_exit = False
                        elif action == "YES":
                            running = False
                        continue
                    action = self.pause_menu.handle_event(event)
                    if action == "EXIT GAME":
                        self.confirming_exit = True
                        self.exit_menu.selected = 0
                    elif action == "RESUME":
                        self.unpause()
                    elif action == "RESTART LEVEL":
                        self.start_game()
                    elif action == "NEXT LEVEL":
                        self.start_next_level()
                    elif action == "EXIT TO LEVEL SELECT":
                        if self.music_channel is not None:
                            self.music_channel.stop()
                            self.music_channel = None
                        self.select_level()
                elif self.state == RESULTS:
                    action = self.results_menu.handle_event(event)
                    if action == "SELECT LEVEL":
                        self.select_level()
                    elif action == "NEXT LEVEL":
                        self.start_next_level()
                    elif action == "REPLAY":
                        self.start_game()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.pause()
                    elif event.key in LANE_KEYS:
                        self.press_lane(LANE_KEYS[event.key])
                elif event.type == pygame.KEYUP and event.key in LANE_KEYS:
                    self.release_lane(LANE_KEYS[event.key])
                elif event.type == pygame.WINDOWFOCUSLOST and self.state == PLAYING:
                    self.pause(automatic=True)
            if self.state == LEVEL_SELECT and self.level_menu.pending_play and self.level_menu.cache_track(self.level_menu.song):
                self.level_menu.pending_play = False
                self.start_game()
            self.update(dt)
            self.draw()
            if WEB:
                self.preload_menu_track()
            await asyncio.sleep(0)
        pygame.quit()


async def main():
    await Game().run()


if __name__ == "__main__":
    asyncio.run(main())

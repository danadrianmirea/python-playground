"""
Neon Tap - a four-lane falling-note rhythm game built with Pygame.

Notes fall down four lanes and you hit them as they cross the judgment
line: 1 2 3 4. Hit windows are +/-65 ms for PERFECT and +/-180 ms for GOOD;
missing a note breaks your combo, and your accuracy decides your rank at
the end of the song. The soundtrack and splash art live in assets/.

Controls:
    1 2 3 4        Hit lanes 1-4, holding long notes through the tail
    Space / Enter  Select / retry
    Arrows / WASD  Navigate menu
    Esc            Pause / resume during play, back in menus and results, quit on title
"""

from dataclasses import dataclass
from pathlib import Path

import pygame

# ---------------------------------------------------------------------------
# Layout / timing
# ---------------------------------------------------------------------------
WINDOW_W = 900
WINDOW_H = 700
LANE_COUNT = 4
LANE_W = 110
LANES_X = (WINDOW_W - LANE_W * LANE_COUNT) // 2
JUDGE_Y = 590
FPS = 60

BPM = 128
BEAT = 60.0 / BPM
BEAT_OFFSET = 0.080  # first attack in neon_tap.ogg
SONG_END = 75.0
FALL_SPEED = 320.0          # pixels per second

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
# Four bars per row, eight half-beat slots per bar. Digits are lane keys.
# Start with steady taps, then introduce pickups and taps under holds.
CHART = (
    "........ ........ 2.2.3.2. 3.....4.",
    "2.3.2.1. 1.....2. 1.2.3.4. 4.3.2..1",
    "2.3.4.3. 4.....3. 4.3.2.1. 2..34.2.",
    "1.2.34.. 2.3.4.3. 4.32..1. 2.3.2.1.",
    "2..32.1. 1...3.2. 1.2.3.4. 3.2..12.",
    "4.3.2.3. 2.12..3. 1.2.34.. 3.1...2.",
    "3.2.1.2. 1.3...4. 2.34..3. 4.2...1.",
    "3.2.1.2. 2.4...3. 1.23..4. 3.1...2.",
    "4.32..3. 1.3...4. 1.2.34.3 2.3..21.",
    "2.34..3. 2.1.23.2 3.1..... ........",
)
# Start beats of two-beat holds. Other lanes can still be played underneath.
HOLD_BEATS = {12, 20, 36, 68, 92, 100, 108, 116, 124, 132, 152}


@dataclass(frozen=True)
class Song:
    title: str
    filename: str
    offset: float
    chart: tuple
    holds: frozenset


SONGS = (
    Song("NEON TAP", "neon_tap.ogg", BEAT_OFFSET, CHART, frozenset(HOLD_BEATS)),
    Song("MIDNIGHT CIRCUIT", "midnight_circuit.ogg", -0.045, (
        "........ ........ 1.2.3.4. 3.2..1..",
        "2.3..43. 2.....1. 4.3..23. 4.2.1.2.",
        "1.3.2.4. 3.2..12. 3.1...2. 4.3.2.1.",
        "2.4.3.1. 2..34.2. 1.3...4. 3.21..2.",
        "4.2.3.1. 2.43..2. 4.2...3. 1.23..4.",
        "3.1.2.4. 3.2..12. 1.4...3. 2.34..2.",
        "1.2..34. 2.4.3.1. 4.2...1. 3.21..3.",
        "4.3..21. 3.1.2.4. 2.4...3. 1.23..4.",
        "3.1...2. 4.2.1.3. 2.4...1. 3.2..43.",
        "1.3...4. 2.1.3.4. 3.1...2. 4.2.1...",
    ), frozenset({20, 40, 56, 72, 88, 104, 120, 128, 136, 144, 152})),
    Song("SOLAR OVERDRIVE", "solar_overdrive.ogg", 0.035, (
        "........ ........ 4.3.2.1. 2.....3.",
        "1.4.2.3. 4.3.2.1. 2.4...3. 1..23.4.",
        "4.1.3.2. 1.3...4. 2.3.1.4. 3.21..2.",
        "1.4..32. 4.1...2. 3.2.4.1. 2.34..3.",
        "2.3.1.4. 3.1...2. 4.1..23. 2.43..1.",
        "4.1.3.2. 1.4...3. 2..14.3. 4.32..1.",
        "3.2.4.1. 2.4...3. 1.4.2.3. 4..32.1.",
        "1.4.3.2. 4.1...2. 3.12..4. 1.43..2.",
        "2.31..4. 3.1...2. 4..12.3. 1.42..3.",
        "3.2.4.1. 4.2...1. 2.34..1. 3.1.4...",
    ), frozenset({12, 24, 36, 52, 68, 84, 100, 116, 132, 148})),
)
DIFFICULTIES = ("EASY", "MEDIUM", "HARD")


class Note:
    __slots__ = ("beat", "time", "lane", "state", "end_time", "start_delta")

    def __init__(self, beat, lane, offset=BEAT_OFFSET):
        self.beat = beat
        self.time = offset + beat * BEAT
        self.end_time = self.time
        self.start_delta = 0.0
        self.lane = lane
        self.state = "pending"


def lane_center(lane):
    return LANES_X + lane * LANE_W + LANE_W // 2


def build_chart(song=SONGS[0], difficulty=0):
    slots = "".join(song.chart).replace(" ", "")
    notes = []
    for index, key in enumerate(slots):
        if key == ".":
            continue
        note = Note(index / 2, int(key) - 1, song.offset)
        if note.beat in song.holds:
            note.end_time = note.time + 2 * BEAT
        notes.append(note)

    # Keep the original rhythm underneath both harder arrangements.
    # Reserve adjacent slots on each key, including the full length of holds.
    reserved = [set() for _ in slots]
    occupied = set()

    def reserve(note):
        start = int(note.beat * 2)
        occupied.add(start)
        end = start + (4 if note.end_time > note.time else 0)
        for i in range(max(0, start - 1), min(len(slots), end + 2)):
            reserved[i].add(note.lane)

    for note in notes:
        reserve(note)
    last = max(occupied)
    for tier in range(difficulty):
        for bar in range(2, last // 8 + 1):
            # Rotate offbeat accents. Hard also pairs downbeats across hands.
            accents = (3, 5, 1, 7)
            first = (bar + 2 * tier) % 4
            targets = [accents[first]]
            if bar % 2 or tier:
                targets.append(accents[(first + 1) % 4])
            if tier and bar % 2 == 0:
                targets.append(0)
            for slot in targets:
                i = bar * 8 + slot
                if i > last or (slot and i in occupied):
                    continue
                lane = (bar + slot + tier) % 4
                if slot == 0:
                    lane = (int(slots[i]) - 1 + 2) % 4
                for step in range(4):
                    candidate = (lane + step) % 4
                    if candidate not in reserved[i]:
                        extra = Note(i / 2, candidate, song.offset)
                        notes.append(extra)
                        reserve(extra)
                        break
    return sorted(notes, key=lambda n: n.time)


def load_hit_sound():
    import numpy as np

    sr = 44100
    def make_sound(wave, volume):
        peak = float(np.max(np.abs(wave))) or 1.0
        data = (wave / peak * 32767.0 * volume).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((data, data)))

    # Short hit tick
    n = int(0.045 * sr)
    t = np.arange(n) / sr
    tick = np.sin(2 * np.pi * 1250 * t) * np.exp(-t * 90)
    return make_sound(tick, 0.5)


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


class TitleMenu(ButtonMenu):
    def __init__(self):
        super().__init__(("NEW GAME", "EXIT"), "EXIT", 54, 350, 260)
        image = pygame.image.load(Path(__file__).with_name("assets") / "neon_tap_title.png")
        self.art = pygame.transform.smoothscale(image.convert(), (WINDOW_W, WINDOW_H))
        self.poster = self.art.copy()
        title = pygame.font.Font(None, 116)
        title.set_italic(True)
        for word, color, y in (("NEON", WHITE, 156), ("TAP", (65, 245, 255), 232)):
            shadow = title.render(word, True, (245, 19, 151))
            self.poster.blit(shadow, shadow.get_rect(center=(181, y + 5)))
            label = title.render(word, True, color)
            self.poster.blit(label, label.get_rect(center=(184, y)))
        hint = pygame.font.Font(None, 23).render("Tap  1  2  3  4  on the line", True, WHITE)
        self.poster.blit(hint, hint.get_rect(center=(184, 526)))
        help_text = pygame.font.Font(None, 21).render("Hold long notes while tapping", True, CYAN)
        self.poster.blit(help_text, help_text.get_rect(center=(184, 550)))

    def draw(self, screen):
        screen.blit(self.poster, (0, 0))
        super().draw(screen)


class LevelMenu:
    preview_start = 15.0

    def __init__(self):
        self.song_index = self.difficulty = self.focus = 0
        self.rows = [pygame.Rect(496, y, 354, 88) for y in (159, 265)]
        self.play = pygame.Rect(496, 425, 354, 66)
        self.back = pygame.Rect(496, 507, 354, 52)
        self.heading = pygame.font.Font(None, 76)
        self.heading.set_italic(True)
        self.value = pygame.font.Font(None, 34)
        self.small = pygame.font.Font(None, 23)
        self.preview_at = 0
        self.streaming = False

    @property
    def song(self):
        return SONGS[self.song_index]

    def refresh(self, restart=True):
        self.notes = build_chart(self.song, self.difficulty)
        self.holds = sum(n.end_time > n.time for n in self.notes)
        if restart:
            self.stop()
            # Skip loading intermediate tracks while browsing quickly.
            self.preview_at = pygame.time.get_ticks() + 220

    def stop(self):
        if self.streaming:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
            self.streaming = False

    def preview_time(self):
        elapsed = (pygame.time.get_ticks() - self.preview_at) / 1000
        if elapsed >= 0 and pygame.mixer.get_init():
            if not self.streaming:
                pygame.mixer.music.load(str(Path(__file__).with_name("assets") / self.song.filename))
                pygame.mixer.music.set_volume(0.38)
                self.streaming = True
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.play(start=self.preview_start, fade_ms=300)
            elapsed = pygame.mixer.music.get_pos() / 1000
        return self.preview_start + max(0, elapsed) % (SONG_END - self.preview_start)

    def adjust(self, step):
        if self.focus == 0:
            self.song_index = (self.song_index + step) % len(SONGS)
            self.refresh()
        elif self.focus == 1:
            self.difficulty = (self.difficulty + step) % len(DIFFICULTIES)
            self.refresh(restart=False)

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_ESCAPE:
                return "BACK"
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return "BACK" if self.focus == 3 else "PLAY"
            if key in (pygame.K_UP, pygame.K_w, pygame.K_DOWN, pygame.K_s):
                self.focus = (self.focus + (-1 if key in (pygame.K_UP, pygame.K_w) else 1)) % 4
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
                    if i >= 2:
                        return "PLAY" if i == 2 else "BACK"
                    self.adjust(-1 if event.pos[0] < rect.centerx else 1)

    def draw_preview(self, screen):
        now = self.preview_time()
        field = pygame.Rect(50, 159, 396, 400)
        screen.fill((10, 6, 28), field)
        screen.set_clip(field)
        for lane, color in enumerate(LANE_COLORS):
            x = field.left + 99 * lane
            pygame.draw.rect(screen, (19, 17, 40), (x, field.y, 98, field.height))
            pygame.draw.rect(screen, color, (x + 10, 506, 79, 16), 2, border_radius=5)
            key = self.small.render(str(lane + 1), True, GRAY)
            screen.blit(key, key.get_rect(center=(x + 49, 540)))
        pygame.draw.line(screen, CYAN, (50, 514), (445, 514), 2)
        for note in self.notes:
            if note.end_time < now - 0.08 or note.time > now + 2:
                continue
            x = 99 + note.lane * 99
            y = min(514, round(514 - (note.time - now) * 195))
            color = LANE_COLORS[note.lane]
            if note.end_time > note.time:
                tail = round(514 - (note.end_time - now) * 195)
                pygame.draw.rect(screen, tuple(v // 2 for v in color),
                                 (x - 16, tail, 32, max(0, y - tail)), border_radius=5)
            pygame.draw.rect(screen, WHITE if now >= note.time else color,
                             (x - 35, y - 8, 70, 16), border_radius=5)
        screen.set_clip(None)

    def draw(self, screen):
        def label(text, font, color, x, y):
            img = font.render(text, True, color)
            screen.blit(img, img.get_rect(center=(x, y)))

        screen.fill((10, 6, 28))
        label("SELECT LEVEL", self.heading, WHITE, 450, 72)
        label("LIVE PREVIEW", self.small, CYAN, 248, 135)
        self.draw_preview(screen)
        values = (self.song.title, DIFFICULTIES[self.difficulty])
        captions = (f"SONG   {self.song_index + 1} / {len(SONGS)}", "DIFFICULTY")
        for i, rect in enumerate([*self.rows, self.play, self.back]):
            pygame.draw.rect(screen, CYAN if i == 2 else (33, 26, 62), rect, border_radius=8)
            if self.focus == i:
                pygame.draw.rect(screen, WHITE if i == 2 else CYAN, rect, 3, border_radius=8)
            x, y = rect.center
            if i < 2:
                label(captions[i], self.small, CYAN, x, y - 17)
                label(values[i], self.value, WHITE, x, y + 13)
                for side in (-1, 1):
                    edge = x + side * 145
                    pygame.draw.lines(screen, CYAN, False,
                                      [(edge, y - 9), (edge + side * 9, y), (edge, y + 9)], 3)
            else:
                label("PLAY" if i == 2 else "BACK", self.value, BG_TOP if i == 2 else WHITE, x, y)
        label(f"{len(self.notes)} NOTES   /   {self.holds} HOLDS", self.small, WHITE, 673, 389)
        label("W / S   Select      A / D   Change      Enter   Play      Esc   Back",
              self.small, GRAY, 450, 623)
        if len(SONGS) > 10:
            label("Page Up / Down   Jump 10 songs", self.small, GRAY, 450, 654)


class Game:
    def __init__(self):
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Neon Tap")
        self.clock = pygame.time.Clock()
        pygame.key.set_repeat(0)
        if pygame.mixer.get_init():
            pygame.mixer.set_num_channels(16)

        self.font_small = pygame.font.SysFont("consolas", 15)
        self.font = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_hud = pygame.font.SysFont("consolas", 24, bold=True)
        self.font_mid = pygame.font.SysFont("consolas", 28)
        self.font_big = pygame.font.SysFont("consolas", 56, bold=True)
        self.font_rank = pygame.font.SysFont("consolas", 92, bold=True)

        self.music = None
        self.hit_sfx = None
        if pygame.mixer.get_init():
            try:
                self.hit_sfx = load_hit_sound()
            except ImportError:
                pass

        self.background = self.make_background()

        self.menu = TitleMenu()
        self.song = SONGS[0]
        self.difficulty = 0
        self.level_menu = LevelMenu()
        self.menus = {TITLE: self.menu, LEVEL_SELECT: self.level_menu}
        self.pause_menu = ButtonMenu(("RESUME", "EXIT TO MAIN MENU"), "RESUME",
                                     WINDOW_W // 2 - 170, 320, 340)
        self.state = TITLE
        self.notes = []
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.pause_started = 0
        self.song_time = 0.0
        self.beat = 0.0
        self.last_beat = -1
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
    def start_game(self):
        self.notes = build_chart(self.song, self.difficulty)
        if pygame.mixer.get_init():
            path = Path(__file__).with_name("assets") / self.song.filename
            self.music = pygame.mixer.Sound(path)
        self.regrip_until = 0.0
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.song_time = 0.0
        self.beat = 0.0
        self.last_beat = -1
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
                self.music_channel = self.music.play()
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

    @staticmethod
    def rank_color(rank):
        return {"S": (255, 220, 90), "A": (125, 255, 150),
                "B": (90, 220, 255), "C": (180, 180, 200),
                "D": (255, 100, 110)}[rank]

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

        if self.state == TITLE:
            self.beat = (pygame.time.get_ticks() / 1000.0) / BEAT
            return
        if self.state != PLAYING:
            return

        self.song_time = self.current_time()
        self.beat = max(0, self.song_time - self.song.offset) / BEAT
        beat_now = int(self.beat)
        if beat_now != self.last_beat:
            self.last_beat = beat_now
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

        if self.song_time >= SONG_END:
            self.finish_song()

    # -- drawing ------------------------------------------------------------
    def select_level(self):
        self.state = LEVEL_SELECT
        self.level_menu.focus = 0
        self.level_menu.refresh()

    def draw(self):
        if self.state in self.menus:
            self.menus[self.state].draw(self.screen)
            pygame.display.flip()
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
        if self.state == RESULTS:
            self.draw_results()
        elif self.state == PAUSED:
            self.draw_paused()
        if self.miss_flash > 0:
            overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
            overlay.fill((255, 40, 70, int(70 * self.miss_flash)))
            self.screen.blit(overlay, (0, 0))
        pygame.display.flip()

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
                body = pygame.Rect(rect.centerx - 23, tail, 46, max(1, rect.centery - tail))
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
        self.blit_text(f"SCORE {self.score}", self.font_hud, WHITE, 20, 14)

        counts = self.font_small.render(
            f"PERFECT {self.perfects}    GOOD {self.goods}    MISS {self.misses}",
            True, GRAY)
        self.screen.blit(counts, (WINDOW_W // 2 - counts.get_width() // 2, 20))

        acc = self.font_hud.render(f"{self.accuracy():.2f}%", True, WHITE)
        self.screen.blit(acc, (WINDOW_W - acc.get_width() - 20, 14))

        self.center_text(f"{self.song.title}   /   {DIFFICULTIES[self.difficulty]}",
                         self.font_small, CYAN, WINDOW_W // 2, 46)
        progress = min(1.0, self.song_time / SONG_END)
        pygame.draw.rect(self.screen, (24, 52, 70), (0, 60, WINDOW_W, 4))
        pygame.draw.rect(self.screen, (90, 220, 255), (0, 60, int(WINDOW_W * progress), 4))

    def draw_results(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((5, 4, 14, 185))
        self.screen.blit(overlay, (0, 0))

        rank = self.rank()
        self.center_text("RESULTS", self.font_big, WHITE, WINDOW_W // 2, 120)
        self.center_text(rank, self.font_rank, self.rank_color(rank), WINDOW_W // 2, 225)
        self.center_text(f"ACCURACY {self.accuracy():.2f}%", self.font_mid, WHITE,
                         WINDOW_W // 2, 320)
        self.center_text(f"SCORE {self.score}", self.font_mid, WHITE, WINDOW_W // 2, 360)
        self.center_text(f"MAX COMBO {self.max_combo}", self.font_mid, (255, 215, 120),
                         WINDOW_W // 2, 400)
        self.center_text(
            f"PERFECT {self.perfects}    GOOD {self.goods}    MISS {self.misses}",
            self.font, GRAY, WINDOW_W // 2, 445)

        if self.misses == 0 and self.perfects + self.goods > 0:
            self.center_text("FULL COMBO!", self.font_mid, (125, 255, 150),
                             WINDOW_W // 2, 485)

        self.center_text("SPACE   Retry      ESC   Select level", self.font, WHITE,
                         WINDOW_W // 2, 555)

    def draw_paused(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((5, 4, 14, 165))
        self.screen.blit(overlay, (0, 0))
        self.center_text("PAUSED", self.font_big, CYAN, WINDOW_W // 2, 255)
        if self.auto_paused:
            self.center_text("Return to the window to resume", self.font, WHITE, WINDOW_W // 2, 350)
        else:
            self.pause_menu.draw(self.screen)

    def blit_text(self, text, font, color, x, y):
        self.screen.blit(font.render(text, True, color), (x, y))

    def center_text(self, text, font, color, cx, cy):
        img = font.render(text, True, color)
        self.screen.blit(img, (cx - img.get_width() // 2, cy - img.get_height() // 2))

    # -- main loop ----------------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif self.state in self.menus:
                    menu = self.menus[self.state]
                    action = menu.handle_event(event)
                    if action == "EXIT":
                        running = False
                    elif action == "NEW GAME":
                        self.select_level()
                    elif action == "BACK":
                        self.level_menu.stop()
                        self.state = TITLE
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
                    action = self.pause_menu.handle_event(event)
                    if action == "RESUME":
                        self.unpause()
                    elif action == "EXIT TO MAIN MENU":
                        if self.music_channel is not None:
                            self.music_channel.stop()
                            self.music_channel = None
                        self.menu.selected = 0
                        self.state = TITLE
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if self.state == PLAYING:
                            self.pause()
                        else:
                            self.select_level()
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                        if self.state == RESULTS:
                            self.start_game()
                    elif event.key in LANE_KEYS and self.state == PLAYING:
                        self.press_lane(LANE_KEYS[event.key])
                elif event.type == pygame.KEYUP and event.key in LANE_KEYS:
                    self.release_lane(LANE_KEYS[event.key])
                elif event.type == pygame.WINDOWFOCUSLOST and self.state == PLAYING:
                    self.pause(automatic=True)
            self.update(dt)
            self.draw()
        pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()

"""
Neon Tap - a four-lane falling-note rhythm game built with Pygame.

Notes fall down four lanes and you hit them as they cross the judgment
line: 1 2 3 4. Hit windows are +/-100 ms for PERFECT and +/-180 ms for GOOD;
missing a note breaks your combo, and your accuracy decides your rank at
the end of the song. The music is synthesized with numpy, and the chart is
generated procedurally, with splash art in assets/neon_tap_title.png.

Controls:
    1 2 3 4        Hit lanes 1-4
    Space / Enter  Select / retry
    Arrows / WASD  Navigate menu
    Esc            Pause / resume during play, quit on title or results
"""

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

BPM = 132
BEAT = 60.0 / BPM
BARS = 40
SONG_BEATS = BARS * 4
SONG_END = SONG_BEATS * BEAT + 1.0
FALL_SPEED = 320.0          # pixels per second

PERFECT_WINDOW = 0.100      # seconds
GOOD_WINDOW = 0.180
GOOD_CREDIT = 0.75

# Game states
TITLE = 0
PLAYING = 1
RESULTS = 2
PAUSED = 3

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
# Four-bar phrases, one tap on beats 1 and 3. Start on the middle
# keys, then introduce the outer keys in pairs before moving across.
# ---------------------------------------------------------------------------
INTRO_PHRASE = (1, 1, 2, 2, 1, 2, 1, 2)
PHRASES = (
    (0, 0, 1, 1, 2, 2, 3, 3),
    (3, 2, 1, 0, 0, 1, 2, 3),
    (3, 2, 3, 2, 1, 0, 1, 0),
    (0, 1, 2, 3, 3, 2, 1, 0),
)


class Note:
    __slots__ = ("beat", "time", "lane", "state")

    def __init__(self, beat, lane):
        self.beat = beat
        self.time = beat * BEAT
        self.lane = lane
        self.state = "pending"


def lane_center(lane):
    return LANES_X + lane * LANE_W + LANE_W // 2


def build_chart():
    """Leave two bars for the count-in and repeat the same route on retries."""
    notes = []
    for i, beat in enumerate(range(8, SONG_BEATS, 2)):
        phrase, step = divmod(i, len(INTRO_PHRASE))
        lanes = INTRO_PHRASE if phrase == 0 else PHRASES[(phrase - 1) % len(PHRASES)]
        notes.append(Note(beat, lanes[step]))
    return notes


# ---------------------------------------------------------------------------
# Audio synthesis
# ---------------------------------------------------------------------------
def build_audio():
    """Synthesize the 8-bar music loop and the hit tick."""
    import numpy as np

    sr = 44100
    bars = 8
    bar_s = BEAT * 4
    total = int(round(sr * bar_s * bars))
    mix = np.zeros(total)

    def add(signal, when, vol=1.0):
        start = int(round(when * sr))
        if start >= total:
            return
        end = min(total, start + len(signal))
        mix[start:end] += signal[:end - start] * vol

    def tone(freq, dur, decay, square=False):
        n = max(1, int(round(dur * sr)))
        t = np.arange(n) / sr
        wave = np.sign(np.sin(2 * np.pi * freq * t)) if square else np.sin(2 * np.pi * freq * t)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t / decay)
        return wave * env

    def make_sound(wave, volume):
        peak = float(np.max(np.abs(wave))) or 1.0
        data = (wave / peak * 32767.0 * volume).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((data, data)))

    # Drums
    n = int(0.18 * sr)
    tk = np.arange(n) / sr
    kick = np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-tk * 25)) / sr) * np.exp(-tk * 13)

    n = int(0.16 * sr)
    ts = np.arange(n) / sr
    snare = (np.random.uniform(-1, 1, n) * 0.7 + np.sin(2 * np.pi * 190 * ts) * 0.3) * np.exp(-ts * 28)

    n = int(0.05 * sr)
    th = np.arange(n) / sr
    hat = np.random.uniform(-1, 1, n) * np.exp(-th * 90)

    roots = (110.00, 87.31, 130.81, 98.00, 110.00, 87.31, 98.00, 130.81)
    pent = (440.00, 523.25, 587.33, 659.25, 783.99)
    lead = (0, 2, 4, 2, 1, 3, 2, 4)

    for bar in range(bars):
        t0 = bar * bar_s
        for b in range(4):
            add(kick, t0 + b * BEAT, 0.75)
        add(snare, t0 + BEAT, 0.35)
        add(snare, t0 + 3 * BEAT, 0.35)
        for i in range(8):
            add(hat, t0 + i * BEAT / 2, 0.13 if i % 2 else 0.07)

        root = roots[bar % len(roots)]
        for i in range(8):
            semis = 0 if i % 2 == 0 else 12
            add(tone(root * 2 ** (semis / 12.0), BEAT * 0.4, 0.09, square=True),
                t0 + i * BEAT / 2, 0.15)

        for i in range(8):
            if i in (3, 7):
                continue
            add(tone(pent[lead[i]], BEAT * 0.30, 0.08), t0 + i * BEAT / 2, 0.10)

    music = make_sound(mix, 0.6)

    # Short hit tick
    n = int(0.045 * sr)
    t = np.arange(n) / sr
    tick = np.sin(2 * np.pi * 1250 * t) * np.exp(-t * 90)
    hit_sound = make_sound(tick, 0.5)

    return music, hit_sound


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
                self.selected = (self.selected + 1) % len(self.options)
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
        self.poster = pygame.transform.smoothscale(image.convert(), (WINDOW_W, WINDOW_H))
        title = pygame.font.Font(None, 116)
        title.set_italic(True)
        for word, color, y in (("NEON", WHITE, 156), ("TAP", (65, 245, 255), 232)):
            shadow = title.render(word, True, (245, 19, 151))
            self.poster.blit(shadow, shadow.get_rect(center=(181, y + 5)))
            label = title.render(word, True, color)
            self.poster.blit(label, label.get_rect(center=(184, y)))
        hint = pygame.font.Font(None, 23).render("Tap  1  2  3  4  on the line", True, WHITE)
        self.poster.blit(hint, hint.get_rect(center=(184, 526)))

    def draw(self, screen):
        screen.blit(self.poster, (0, 0))
        super().draw(screen)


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
        try:
            self.music, self.hit_sfx = build_audio()
        except Exception:
            pass

        self.background = self.make_background()

        self.menu = TitleMenu()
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
        self.notes = build_chart()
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
                self.music_channel = self.music.play(loops=-1)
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

        if best_delta <= PERFECT_WINDOW:
            self.perfects += 1
            points = 1000
            text = "PERFECT"
            color = (165, 245, 255)
        else:
            self.goods += 1
            points = int(1000 * GOOD_CREDIT)
            text = "GOOD"
            color = (255, 215, 120)

        best.state = "hit"
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)
        self.score += points + self.combo * 5
        self.popups.append({"text": text, "x": lane_center(lane),
                            "y": JUDGE_Y - 46, "life": 0.40, "color": color})
        self.rings.append({"x": lane_center(lane), "y": JUDGE_Y,
                           "life": 0.30, "max_life": 0.30,
                           "color": LANE_COLORS[lane]})
        if self.hit_sfx is not None:
            self.hit_sfx.play()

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
        self.beat = self.song_time / BEAT
        beat_now = int(self.beat)
        if beat_now != self.last_beat:
            self.last_beat = beat_now
            self.pulse = 1.0

        cutoff = self.song_time - GOOD_WINDOW
        for note in self.notes:
            if note.time > cutoff:
                break
            if note.state == "pending":
                note.state = "missed"
                self.misses += 1
                self.combo = 0
                self.miss_flash = 1.0
                self.popups.append({"text": "MISS", "x": lane_center(note.lane),
                                    "y": JUDGE_Y - 46, "life": 0.45,
                                    "color": (255, 95, 105)})

        if self.song_time >= SONG_END:
            self.finish_song()

    # -- drawing ------------------------------------------------------------
    def draw(self):
        if self.state == TITLE:
            self.menu.draw(self.screen)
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
            if note.state != "pending":
                continue
            y = JUDGE_Y - (note.time - self.song_time) * FALL_SPEED
            if y < -20 or y > JUDGE_Y + 30:
                continue
            c = LANE_COLORS[note.lane]
            rect = pygame.Rect(LANES_X + note.lane * LANE_W + 13, int(y) - 12, LANE_W - 26, 24)
            glow = tuple(v // 3 for v in c)
            pygame.draw.rect(self.screen, glow, rect.inflate(6, 6), border_radius=9)
            pygame.draw.rect(self.screen, c, rect, border_radius=7)
            pygame.draw.rect(self.screen, WHITE, rect, 1, border_radius=7)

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

        if pygame.time.get_ticks() // 500 % 2 == 0:
            self.center_text("PRESS SPACE TO PLAY AGAIN", self.font_mid, WHITE,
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
                elif self.state == TITLE:
                    action = self.menu.handle_event(event)
                    if action == "NEW GAME":
                        self.start_game()
                    elif action == "EXIT":
                        running = False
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
                            running = False
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER):
                        if self.state == RESULTS:
                            self.start_game()
                    elif event.key in LANE_KEYS and self.state == PLAYING:
                        self.press_lane(LANE_KEYS[event.key])
                elif event.type == pygame.KEYUP and event.key in LANE_KEYS:
                    self.lane_pressed[LANE_KEYS[event.key]] = False
                elif event.type == pygame.WINDOWFOCUSLOST and self.state == PLAYING:
                    self.pause(automatic=True)
            self.update(dt)
            self.draw()
        pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()

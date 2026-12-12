"""
Beat Runner - a one-button rhythm jumper built with Pygame.

Hazards arrive exactly on the beat. Press SPACE to jump over them.
Jump within 90 ms of a beat to build a streak; jump off the beat and it
resets. The soundtrack and sound effects are synthesized at runtime with
numpy, so there are no audio files to download.

Controls:
    Space / Up / W   Jump (also starts and retries)
    Esc              Quit
"""

import math
import random

import pygame

# ---------------------------------------------------------------------------
# Layout / timing
# ---------------------------------------------------------------------------
WINDOW_W = 1000
WINDOW_H = 600
GROUND_Y = 470
PLAYER_X = 250
FPS = 60

BPM = 128
BEAT = 60.0 / BPM          # seconds per beat
PPB = 180.0                # pixels travelled per beat
SPEED = PPB / BEAT         # pixels per second

GRAVITY = 2300.0
JUMP_SPEED = -720.0
PLAYER_SIZE = 30
ROT_SPEED = 560.0          # degrees per second while airborne
ON_BEAT_WINDOW_MS = 90.0

# Game states
TITLE = 0
PLAYING = 1
DEAD = 2
PAUSED = 3

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
WHITE = (245, 245, 255)
GRAY = (150, 150, 172)
NEON = (90, 240, 255)
NEON_DIM = (42, 128, 150)
PINK = (255, 82, 142)
PINK_DIM = (105, 24, 58)
GOLD = (255, 218, 90)
BG_TOP = (10, 8, 26)
BG_BOTTOM = (32, 16, 58)

# ---------------------------------------------------------------------------
# Obstacle patterns. Offsets are in beats from the pattern's start beat;
# hazards sit half a beat after the start, so jumping ON the start beat
# clears them -- that's what keeps the on-beat streak achievable.
# A second hazard 2.5 beats out is cleared by a second, on-beat jump.
# ---------------------------------------------------------------------------
PATTERNS = [
    {"min_beat": 8, "obs": [(0.5, "spike")]},
    {"min_beat": 8, "obs": [(0.5, "spike")]},
    {"min_beat": 16, "obs": [(0.5, "spike"), (1.0, "spike")]},
    {"min_beat": 16, "obs": [(0.5, "tall")]},
    {"min_beat": 24, "obs": [(0.5, "saw")]},
    {"min_beat": 24, "obs": [(0.5, "spike"), (2.5, "spike")]},
    {"min_beat": 32, "obs": [(0.5, "spike"), (1.0, "saw")]},
    {"min_beat": 40, "obs": [(0.5, "tall"), (2.5, "spike")]},
    {"min_beat": 48, "obs": [(0.5, "saw"), (2.5, "spike")]},
]


def build_chart(max_beats=4096):
    """Lay out obstacles on the beat grid, ramping up as the run goes on."""
    chart = []
    cursor = 8.0
    while cursor < max_beats:
        # Start every pattern on a whole beat so jumps can land on the beat.
        start = float(round(cursor))
        eligible = [p for p in PATTERNS if p["min_beat"] <= start]
        pattern = random.choice(eligible)
        for offset, kind in pattern["obs"]:
            chart.append((start + offset, kind))
        last = max(offset for offset, _ in pattern["obs"])
        cursor = start + last + 1.0 + random.choice((2.0, 2.0, 2.5, 3.0))
    return chart


# ---------------------------------------------------------------------------
# Audio synthesis
# ---------------------------------------------------------------------------
def build_audio():
    """Synthesize the 8-bar music loop and the jump / death sounds."""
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
        if square:
            wave = np.sign(np.sin(2 * np.pi * freq * t))
        else:
            wave = np.sin(2 * np.pi * freq * t)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t / decay)
        return wave * env

    def make_sound(wave, volume):
        peak = float(np.max(np.abs(wave))) or 1.0
        data = (wave / peak * 32767.0 * volume).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack((data, data)))

    # Drums
    n = int(0.18 * sr)
    tk = np.arange(n) / sr
    kick_freq = 50 + 90 * np.exp(-tk * 25)
    kick = np.sin(2 * np.pi * np.cumsum(kick_freq) / sr) * np.exp(-tk * 13)

    n = int(0.16 * sr)
    ts = np.arange(n) / sr
    snare = (np.random.uniform(-1, 1, n) * 0.7 + np.sin(2 * np.pi * 190 * ts) * 0.3) * np.exp(-ts * 28)

    n = int(0.05 * sr)
    th = np.arange(n) / sr
    hat = np.random.uniform(-1, 1, n) * np.exp(-th * 90)

    roots = (110.00, 87.31, 130.81, 98.00, 110.00, 87.31, 98.00, 130.81)
    pent = (440.00, 523.25, 587.33, 659.25, 783.99, 880.00)
    bass_steps = (0, 0, 12, 0, 7, 0, 12, 7)

    for bar in range(bars):
        t0 = bar * bar_s
        add(kick, t0, 0.9)
        add(kick, t0 + 2 * BEAT, 0.9)
        add(snare, t0 + BEAT, 0.45)
        add(snare, t0 + 3 * BEAT, 0.45)
        for i in range(8):
            add(hat, t0 + i * BEAT / 2, 0.16 if i % 2 else 0.09)

        root = roots[bar % len(roots)]
        for i in range(8):
            freq = root * 2 ** (bass_steps[i] / 12.0)
            add(tone(freq, BEAT * 0.45, 0.10, square=True), t0 + i * BEAT / 2, 0.18)

        for i in range(8):
            if i % 4 == 3:
                continue
            note = pent[(bar * 2 + i) % len(pent)]
            add(tone(note, BEAT * 0.28, 0.07), t0 + i * BEAT / 2, 0.09)

    music = make_sound(mix, 0.6)

    # Jump chirp
    n = int(0.12 * sr)
    t = np.arange(n) / sr
    sweep = 320 + 700 * (t / 0.12)
    jump_wave = np.sin(2 * np.pi * np.cumsum(sweep) / sr) * np.exp(-t * 28)
    jump_sound = make_sound(jump_wave, 0.45)

    # Death boom
    n = int(0.6 * sr)
    t = np.arange(n) / sr
    boom_freq = 140 * np.exp(-t * 3.0) + 35
    boom = np.sin(2 * np.pi * np.cumsum(boom_freq) / sr) * np.exp(-t * 4)
    noise = np.random.uniform(-1, 1, n) * np.exp(-t * 7)
    death_sound = make_sound(boom * 0.7 + noise * 0.5, 0.6)

    return music, jump_sound, death_sound


# ---------------------------------------------------------------------------
# Particles
# ---------------------------------------------------------------------------
class Particle:
    def __init__(self, x, y, vx, vy, life, color, size, gravity=900.0):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.color = color
        self.size = size
        self.gravity = gravity

    def update(self, dt):
        self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Beat Runner")
        self.clock = pygame.time.Clock()
        if pygame.mixer.get_init():
            pygame.mixer.set_num_channels(16)

        self.font_small = pygame.font.SysFont("consolas", 16)
        self.font = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_mid = pygame.font.SysFont("consolas", 26)
        self.font_big = pygame.font.SysFont("consolas", 54, bold=True)

        self.music = None
        self.jump_sfx = None
        self.death_sfx = None
        try:
            self.music, self.jump_sfx, self.death_sfx = build_audio()
        except Exception:
            pass

        self.background = self.make_background()
        self.player_base = self.make_player_surface()

        rng = random.Random(5)
        self.far_buildings = [
            (rng.randint(0, WINDOW_W + 200), rng.randint(30, 80), rng.randint(40, 120))
            for _ in range(26)
        ]
        self.near_buildings = [
            (rng.randint(0, WINDOW_W + 200), rng.randint(36, 90), rng.randint(30, 90))
            for _ in range(20)
        ]
        self.stars = [
            (rng.randrange(WINDOW_W), rng.randrange(40, GROUND_Y - 160), rng.choice((1, 1, 2)))
            for _ in range(70)
        ]

        self.state = TITLE
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.pause_started = 0
        self.song_time = 0.0
        self.beat = 0.0
        self.last_beat = -1
        self.pulse = 0.0
        self.chart = []
        self.py = GROUND_Y - PLAYER_SIZE // 2
        self.vy = 0.0
        self.on_ground = True
        self.rot = 0.0
        self.streak = 0
        self.best_streak = 0
        self.best_dist = 0
        self.particles = []
        self.dust_timer = 0.0
        self.popup_timer = 0.0
        self.flash = 0.0
        self.death_at = 0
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

    def make_player_surface(self):
        surf = pygame.Surface((PLAYER_SIZE, PLAYER_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(surf, (70, 210, 240), (0, 0, PLAYER_SIZE, PLAYER_SIZE), border_radius=6)
        pygame.draw.rect(surf, (235, 255, 255), (0, 0, PLAYER_SIZE, PLAYER_SIZE), 2, border_radius=6)
        pygame.draw.rect(surf, (18, 60, 88), (8, 8, 14, 14), border_radius=3)
        pygame.draw.circle(surf, (255, 255, 255), (11, 11), 2)
        return surf

    # -- lifecycle ----------------------------------------------------------
    def start_game(self):
        self.chart = build_chart()
        self.py = GROUND_Y - PLAYER_SIZE // 2
        self.vy = 0.0
        self.on_ground = True
        self.rot = 0.0
        self.streak = 0
        self.particles = []
        self.popup_timer = 0.0
        self.flash = 0.0
        self.pulse = 0.0
        self.last_beat = -1
        self.song_start = pygame.time.get_ticks()
        self.paused_ms = 0
        self.song_time = 0.0
        self.beat = 0.0
        self.state = PLAYING
        if self.music is not None:
            try:
                pygame.mixer.stop()
                self.music.set_volume(0.7)
                self.music_channel = self.music.play(loops=-1)
            except pygame.error:
                self.music_channel = None

    def get_song_time(self):
        return (pygame.time.get_ticks() - self.song_start - self.paused_ms) / 1000.0

    def pause(self):
        self.state = PAUSED
        self.pause_started = pygame.time.get_ticks()
        if self.music_channel is not None:
            self.music_channel.pause()

    def unpause(self):
        self.paused_ms += pygame.time.get_ticks() - self.pause_started
        self.state = PLAYING
        if self.music_channel is not None:
            self.music_channel.unpause()

    # -- actions ------------------------------------------------------------
    def jump(self):
        if not self.on_ground:
            return
        self.on_ground = False
        self.vy = JUMP_SPEED

        phase = (self.get_song_time() / BEAT) % 1.0
        off_ms = min(phase, 1.0 - phase) * BEAT * 1000.0
        if off_ms <= ON_BEAT_WINDOW_MS:
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
            self.popup_timer = 0.55
            self.burst(PLAYER_X, self.py, NEON, 12, 260)
        else:
            self.streak = 0

        self.burst(PLAYER_X, self.py + 8, (170, 200, 255), 8, 160)
        if self.jump_sfx is not None:
            self.jump_sfx.play()

    def burst(self, x, y, color, count, speed):
        for _ in range(count):
            angle = random.uniform(0, math.tau)
            spd = random.uniform(0.3, 1.0) * speed
            self.particles.append(
                Particle(
                    x, y,
                    math.cos(angle) * spd,
                    math.sin(angle) * spd - 60,
                    random.uniform(0.25, 0.6),
                    color,
                    random.randint(2, 4),
                )
            )

    def die(self):
        if self.state != PLAYING:
            return
        self.state = DEAD
        self.death_at = pygame.time.get_ticks()
        self.flash = 1.0
        self.burst(PLAYER_X, self.py, PINK, 26, 420)
        self.burst(PLAYER_X, self.py, WHITE, 12, 300)
        if self.music_channel is not None:
            self.music_channel.stop()
        if self.death_sfx is not None:
            self.death_sfx.play()
        dist = int(self.song_time * SPEED / 12)
        self.best_dist = max(self.best_dist, dist)

    # -- collision ----------------------------------------------------------
    @staticmethod
    def obstacle_rect(ox, kind):
        if kind == "tall":
            return pygame.Rect(int(ox) - 7, GROUND_Y - 56, 14, 56)
        if kind == "saw":
            return pygame.Rect(int(ox) - 15, GROUND_Y - 37, 30, 30)
        return pygame.Rect(int(ox) - 9, GROUND_Y - 26, 18, 26)

    # -- update -------------------------------------------------------------
    def update(self, dt):
        self.pulse = max(0.0, self.pulse - dt * 4.0)
        self.popup_timer = max(0.0, self.popup_timer - dt)
        self.flash = max(0.0, self.flash - dt * 2.0)

        for particle in self.particles:
            particle.update(dt)
        self.particles = [p for p in self.particles if p.life > 0]

        if self.state == TITLE:
            self.beat = (pygame.time.get_ticks() / 1000.0) / BEAT
            return
        if self.state != PLAYING:
            return

        self.song_time = self.get_song_time()
        self.beat = self.song_time / BEAT
        beat_now = int(self.beat)
        if beat_now != self.last_beat:
            self.last_beat = beat_now
            self.pulse = 1.0

        # Physics
        self.vy += GRAVITY * dt
        self.py += self.vy * dt
        if self.py >= GROUND_Y - PLAYER_SIZE // 2:
            if not self.on_ground:
                self.burst(PLAYER_X, GROUND_Y - 4, (160, 200, 255), 8, 140)
            self.py = GROUND_Y - PLAYER_SIZE // 2
            self.vy = 0.0
            self.on_ground = True
            self.rot = 0.0
        else:
            self.on_ground = False
            self.rot = (self.rot - ROT_SPEED * dt) % 360

        # Running dust
        self.dust_timer -= dt
        if self.on_ground and self.dust_timer <= 0:
            self.dust_timer = 0.06
            self.particles.append(
                Particle(
                    PLAYER_X - 14, GROUND_Y - 3,
                    random.uniform(-120, -40), random.uniform(-30, -10),
                    0.35, (120, 160, 220), 2, gravity=0.0,
                )
            )

        # Collisions (the chart is sorted by beat, so we can break early)
        player_rect = pygame.Rect(PLAYER_X - 11, int(self.py) - 11, 22, 22)
        for ob_beat, kind in self.chart:
            ox = PLAYER_X + (ob_beat - self.beat) * PPB
            if ox < PLAYER_X - 90:
                continue
            if ox > PLAYER_X + 90:
                break
            if self.obstacle_rect(ox, kind).colliderect(player_rect):
                self.die()
                break

    # -- drawing ------------------------------------------------------------
    def draw(self):
        self.screen.blit(self.background, (0, 0))
        self.draw_background()
        self.draw_ground()
        self.draw_obstacles()
        self.draw_particles()
        if self.state != DEAD:
            self.draw_player()
        if self.state != TITLE:
            self.draw_hud()
        if self.state == TITLE:
            self.draw_title()
        elif self.state == DEAD:
            self.draw_dead()
        elif self.state == PAUSED:
            self.draw_paused()
        if self.flash > 0:
            overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
            overlay.fill((255, 40, 80, int(90 * self.flash)))
            self.screen.blit(overlay, (0, 0))
        pygame.display.flip()

    def draw_background(self):
        beat = self.beat
        for x, y, r in self.stars:
            sx = (x - beat * PPB * 0.02) % WINDOW_W
            pygame.draw.circle(self.screen, (95, 95, 140), (int(sx), int(y)), r)
        for x, w, h in self.far_buildings:
            sx = (x - beat * PPB * 0.05) % (WINDOW_W + 200) - 100
            if sx + w < 0 or sx > WINDOW_W:
                continue
            pygame.draw.rect(self.screen, (20, 15, 40), (int(sx), GROUND_Y - h, w, h))
        for x, w, h in self.near_buildings:
            sx = (x - beat * PPB * 0.12) % (WINDOW_W + 200) - 100
            if sx + w < 0 or sx > WINDOW_W:
                continue
            pygame.draw.rect(self.screen, (28, 19, 54), (int(sx), GROUND_Y - h, w, h))

    def draw_ground(self):
        pygame.draw.rect(self.screen, (11, 9, 20), (0, GROUND_Y, WINDOW_W, WINDOW_H - GROUND_Y))

        first = int((self.beat - PLAYER_X / PPB) * 2) - 1
        last = int((self.beat + (WINDOW_W - PLAYER_X) / PPB) * 2) + 2
        for k in range(first, last):
            x = PLAYER_X + (k / 2.0 - self.beat) * PPB
            if x < -4 or x > WINDOW_W + 4:
                continue
            length = 14 if k % 2 == 0 else 7
            color = (52, 44, 84) if k % 2 == 0 else (30, 26, 48)
            pygame.draw.line(self.screen, color, (int(x), GROUND_Y + 2), (int(x), GROUND_Y + length), 2)

        glow = int(2 + 3 * self.pulse)
        pygame.draw.line(self.screen, NEON_DIM, (0, GROUND_Y), (WINDOW_W, GROUND_Y), glow + 3)
        pygame.draw.line(self.screen, NEON, (0, GROUND_Y), (WINDOW_W, GROUND_Y), glow)

    def draw_hazard_spike(self, ox, width, height):
        ox = int(ox)
        base = [(ox - width // 2, GROUND_Y), (ox + width // 2, GROUND_Y), (ox, GROUND_Y - height)]
        glow = [
            (ox - width // 2 - 3, GROUND_Y),
            (ox + width // 2 + 3, GROUND_Y),
            (ox, GROUND_Y - height - 4),
        ]
        pygame.draw.polygon(self.screen, PINK_DIM, glow)
        pygame.draw.polygon(self.screen, PINK, base)
        pygame.draw.polygon(self.screen, (255, 205, 225), base, 2)

    def draw_saw(self, ox):
        cy = GROUND_Y - 22
        spin = self.beat * 6.0
        points = []
        for i in range(12):
            angle = spin + i * math.pi / 6
            radius = 22 if i % 2 == 0 else 15
            points.append((int(ox + math.cos(angle) * radius), int(cy + math.sin(angle) * radius)))
        pygame.draw.polygon(self.screen, PINK_DIM, [(x, y + 2) for x, y in points])
        pygame.draw.polygon(self.screen, PINK, points)
        pygame.draw.polygon(self.screen, (255, 205, 225), points, 2)
        pygame.draw.circle(self.screen, (45, 10, 25), (int(ox), int(cy)), 6)

    def draw_obstacles(self):
        for ob_beat, kind in self.chart:
            ox = PLAYER_X + (ob_beat - self.beat) * PPB
            if ox < -60:
                continue
            if ox > WINDOW_W + 60:
                break
            if kind == "spike":
                self.draw_hazard_spike(ox, 30, 34)
            elif kind == "tall":
                self.draw_hazard_spike(ox, 22, 64)
            else:
                self.draw_saw(ox)

    def draw_particles(self):
        for p in self.particles:
            fade = max(0.0, p.life / p.max_life)
            color = (int(p.color[0] * fade), int(p.color[1] * fade), int(p.color[2] * fade))
            pygame.draw.circle(
                self.screen, color, (int(p.x), int(p.y)), max(1, int(p.size * fade + 1))
            )

    def draw_player(self):
        img = pygame.transform.rotate(self.player_base, self.rot)
        rect = img.get_rect(center=(PLAYER_X, int(self.py)))
        self.screen.blit(img, rect)

    def draw_hud(self):
        dist = int(self.song_time * SPEED / 12)
        self.blit_text(f"DIST {dist} m", self.font, WHITE, 18, 12)
        self.blit_text(f"BEST {self.best_dist} m", self.font_small, GRAY, 18, 40)

        streak_color = GOLD if self.streak > 0 else GRAY
        streak_text = self.font.render(f"STREAK {self.streak}", True, streak_color)
        self.screen.blit(streak_text, (WINDOW_W - streak_text.get_width() - 18, 12))
        if self.streak > 0:
            self.blit_text(f"BEST {self.best_streak}", self.font_small, GRAY,
                           WINDOW_W - 18 - 70, 40)

        bar_beat = self.last_beat % 4
        for i in range(4):
            cx = WINDOW_W // 2 - 60 + i * 40
            cy = 28
            if i == bar_beat:
                pygame.draw.circle(self.screen, NEON, (cx, cy), 11 + int(5 * self.pulse))
            else:
                pygame.draw.circle(self.screen, NEON_DIM, (cx, cy), 8, 2)
        bpm_text = self.font_small.render(f"{BPM} BPM", True, GRAY)
        self.screen.blit(bpm_text, (WINDOW_W // 2 - bpm_text.get_width() // 2, 48))

        if self.popup_timer > 0:
            popup = self.font_mid.render("ON BEAT", True, NEON)
            rise = int((0.55 - self.popup_timer) * 60)
            self.screen.blit(popup, (PLAYER_X - popup.get_width() // 2, int(self.py) - 62 - rise))

        hint = self.font_small.render("SPACE: jump", True, GRAY)
        self.screen.blit(hint, (WINDOW_W - hint.get_width() - 18, WINDOW_H - 28))

    def draw_title(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((6, 4, 16, 165))
        self.screen.blit(overlay, (0, 0))
        self.center_text("BEAT RUNNER", self.font_big, NEON, WINDOW_W // 2, 165)
        self.center_text("a one-button rhythm jumper", self.font_mid, GRAY, WINDOW_W // 2, 215)
        self.center_text("SPACE or UP to jump", self.font, WHITE, WINDOW_W // 2, 302)
        self.center_text("Jump on the beat to build a streak", self.font, GOLD,
                         WINDOW_W // 2, 334)
        if pygame.time.get_ticks() // 500 % 2 == 0:
            self.center_text("PRESS SPACE TO START", self.font_mid, WHITE,
                             WINDOW_W // 2, 420)

    def draw_dead(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((6, 4, 16, 170))
        self.screen.blit(overlay, (0, 0))
        self.center_text("WRECKED", self.font_big, PINK, WINDOW_W // 2, 165)
        dist = int(self.song_time * SPEED / 12)
        self.center_text(f"DISTANCE {dist} m", self.font_mid, WHITE, WINDOW_W // 2, 245)
        self.center_text(f"BEST STREAK {self.best_streak}", self.font_mid, GOLD,
                         WINDOW_W // 2, 288)
        if pygame.time.get_ticks() - self.death_at > 500:
            if pygame.time.get_ticks() // 500 % 2 == 0:
                self.center_text("PRESS SPACE TO RETRY", self.font_mid, WHITE,
                                 WINDOW_W // 2, 390)

    def draw_paused(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((6, 4, 16, 160))
        self.screen.blit(overlay, (0, 0))
        self.center_text("PAUSED", self.font_big, NEON, WINDOW_W // 2, WINDOW_H // 2 - 20)
        self.center_text("return to the window to resume", self.font_small, GRAY,
                         WINDOW_W // 2, WINDOW_H // 2 + 30)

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
            now = pygame.time.get_ticks()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_SPACE, pygame.K_UP, pygame.K_w):
                        if self.state == TITLE:
                            self.start_game()
                        elif self.state == PLAYING:
                            self.jump()
                        elif self.state == DEAD and now - self.death_at > 500:
                            self.start_game()
                elif event.type == pygame.WINDOWFOCUSLOST:
                    if self.state == PLAYING:
                        self.pause()
                elif event.type == pygame.WINDOWFOCUSGAINED:
                    if self.state == PAUSED:
                        self.unpause()
            self.update(dt)
            self.draw()
        pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()

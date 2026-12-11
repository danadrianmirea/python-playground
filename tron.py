"""tron.py - Tron light cycles, a self-contained pygame game.

Two light cycles race across a neon grid leaving solid trails behind them.
Ride into a wall or into any part of a trail and you lose the round. The
first rider to three round wins takes the match.

Controls
    1 / 2 / 3    menu: vs CPU (easy), vs CPU (hard), local two players
    W A S D      turn player one
    arrow keys   turn player one (solo) or player two (local 2P)
    P            pause / resume
    R            rematch after the match
    M            back to the menu after the match
    ESC          back to the menu (quits from the menu)
"""

import math
import random
import sys

import pygame

# ------------------------------------------------------------------ config --
CELL = 10
COLS, ROWS = 84, 72
ARENA_W, ARENA_H = COLS * CELL, ROWS * CELL
PANEL_W = 280
WIDTH, HEIGHT = ARENA_W + PANEL_W, ARENA_H
FPS = 60

BASE_SPEED = 18.0          # grid cells per second at the start of a round
MAX_SPEED = 24.0
SPEED_STEP = 1.0
SPEED_INTERVAL = 4.0       # seconds between speed-ups
WINS_NEEDED = 3

COUNTDOWN_STEP = 0.8
GO_TIME = 0.4
ROUND_OVER_TIME = 2.0
FLASH_TIME = 0.35
MAX_QUEUED_TURNS = 2
AI_FLOOD_CAP = 1500        # cap the hard AI's flood fill so ticks stay cheap

# Padded grid used by collision checks and the AI. The one-cell border is
# permanently blocked, so stepping off the edge is just another collision.
PAD_W, PAD_H = COLS + 2, ROWS + 2

UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
TURN_LEFT = {UP: LEFT, LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}
TURN_RIGHT = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}

# ------------------------------------------------------------------ colors --
BG = (5, 9, 14)
GRID = (13, 23, 33)
GRID_MAJOR = (20, 35, 49)
SCANLINE = (2, 4, 7)
PANEL_BG = (9, 15, 22)
PANEL_LINE = (16, 38, 52)
TEXT = (222, 238, 247)
TEXT_DIM = (112, 136, 152)
TEXT_FAINT = (58, 78, 92)
ACCENT = (0, 200, 255)
WHITE = (240, 255, 255)

P1_COLOR = (0, 220, 255)
P1_CORE = (0, 185, 232)
P1_GLOW = (0, 58, 112)

P2_COLOR = (255, 172, 60)
P2_CORE = (240, 132, 28)
P2_GLOW = (116, 50, 8)

# ------------------------------------------------------------------ states --
MENU = "menu"
COUNTDOWN = "countdown"
PLAYING = "playing"
PAUSED = "paused"
ROUND_OVER = "round_over"
MATCH_OVER = "match_over"


# ------------------------------------------------------------------ helpers --
def load_font(size, bold=False):
    return pygame.font.SysFont(
        "dejavusansmono,consolas,couriernew,monospace", size, bold=bold
    )


def make_grid_surface(width, height):
    """Backdrop: dark fill, neon grid lines, and a faint CRT scanline pass."""
    surf = pygame.Surface((width, height))
    surf.fill(BG)
    for x in range(0, width, CELL):
        color = GRID_MAJOR if (x // CELL) % 10 == 0 else GRID
        pygame.draw.line(surf, color, (x, 0), (x, height))
    for y in range(0, height, CELL):
        color = GRID_MAJOR if (y // CELL) % 10 == 0 else GRID
        pygame.draw.line(surf, color, (0, y), (width, y))
    for y in range(0, height, 3):
        pygame.draw.line(surf, SCANLINE, (0, y), (width, y))
    return surf


def make_panel_surface():
    surf = pygame.Surface((PANEL_W, HEIGHT))
    surf.fill(PANEL_BG)
    for y in range(0, HEIGHT, 3):
        pygame.draw.line(surf, (6, 10, 15), (0, y), (PANEL_W, y))
    return surf


def make_glow_tile(color, size, power=2.2):
    """A radial glow sprite, blitted with additive blending."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size / 2.0
    for x in range(size):
        for y in range(size):
            d = math.hypot(x + 0.5 - c, y + 0.5 - c)
            if d < c:
                alpha = int(255 * (1.0 - d / c) ** power)
                if alpha:
                    surf.set_at((x, y), (color[0], color[1], color[2], alpha))
    return surf


def cell_center(cell):
    return ((cell[0] + 0.5) * CELL, (cell[1] + 0.5) * CELL)


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "color", "radius")

    def __init__(self, x, y, vx, vy, life, color, radius):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.color = color
        self.radius = radius


class Bike:
    __slots__ = ("index", "pos", "prev_pos", "direction", "turns", "alive")

    def __init__(self, index):
        self.index = index
        self.pos = (0, 0)
        self.prev_pos = (0, 0)
        self.direction = RIGHT
        self.turns = []
        self.alive = True

    def reset(self, pos, direction):
        self.pos = pos
        self.prev_pos = pos
        self.direction = direction
        self.turns = []
        self.alive = True


# -------------------------------------------------------------------- game --
class Game:
    def __init__(self, screen):
        self.screen = screen
        pygame.display.set_caption("Tron Light Cycles")

        # Fonts ----------------------------------------------------------
        self.f_title = load_font(40, bold=True)
        self.f_subtitle = load_font(13, bold=True)
        self.f_label = load_font(14, bold=True)
        self.f_name = load_font(26, bold=True)
        self.f_round = load_font(36, bold=True)
        self.f_small = load_font(16)
        self.f_key = load_font(22, bold=True)
        self.f_medium = load_font(42, bold=True)
        self.f_match = load_font(58, bold=True)
        self.f_big = load_font(92, bold=True)
        self.f_huge = load_font(118, bold=True)
        self.f_menu_title = load_font(110, bold=True)
        self.f_menu_option = load_font(28, bold=True)
        self.f_menu_sub = load_font(15)

        # Static surfaces ------------------------------------------------
        self.bg = make_grid_surface(ARENA_W, ARENA_H)
        self.menu_bg = make_grid_surface(WIDTH, HEIGHT)
        self.panel_bg = make_panel_surface()

        self.dim_light = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        self.dim_light.fill((0, 0, 0, 105))
        self.dim = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        self.dim.fill((0, 0, 0, 150))
        self.dim_heavy = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        self.dim_heavy.fill((0, 0, 0, 195))
        self.flash_surf = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)

        self.trail_core = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        self.trail_glow = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)

        self.colors = [P1_COLOR, P2_COLOR]
        self.core_colors = [P1_CORE, P2_CORE]
        self.trail_glow_tiles = [
            make_glow_tile(P1_GLOW, 3 * CELL),
            make_glow_tile(P2_GLOW, 3 * CELL),
        ]
        self.bike_glow_tiles = [
            make_glow_tile(P1_COLOR, 4 * CELL, power=2.6),
            make_glow_tile(P2_COLOR, 4 * CELL, power=2.6),
        ]

        # Match state ----------------------------------------------------
        self.bikes = [Bike(0), Bike(1)]
        self.trails = [set(), set()]
        self.blocked = bytearray(PAD_W * PAD_H)
        self.ai_seen = [0] * (PAD_W * PAD_H)
        self.ai_stamp = 0

        self.state = MENU
        self.mode = None             # "easy", "hard" or "2p"
        self.ai_skill = None
        self.scores = [0, 0]
        self.round_no = 0
        self.match_winner = None
        self.round_result = None     # 0, 1 or "draw"
        self.speed = BASE_SPEED
        self.elapsed = 0.0
        self.tick_accum = 0.0
        self.state_timer = 0.0
        self.time = 0.0
        self.flash_timer = 0.0
        self.flash_color = WHITE
        self.particles = []

    # ------------------------------------------------------------- state --
    def player_names(self):
        if self.mode == "2p":
            return ["P1", "P2"]
        return ["YOU", "CPU"]

    def start_match(self, mode):
        self.mode = mode
        self.ai_skill = mode if mode in ("easy", "hard") else None
        self.scores = [0, 0]
        self.round_no = 0
        self.match_winner = None
        self.particles.clear()
        self.start_next_round()

    def start_next_round(self):
        self.round_no += 1
        self.trails = [set(), set()]
        self.trail_core.fill((0, 0, 0, 0))
        self.trail_glow.fill((0, 0, 0, 0))

        # Reset the padded collision grid with its permanent blocked border.
        self.blocked = bytearray(PAD_W * PAD_H)
        for x in range(PAD_W):
            self.blocked[x] = 1
            self.blocked[(PAD_H - 1) * PAD_W + x] = 1
        for y in range(PAD_H):
            self.blocked[y * PAD_W] = 1
            self.blocked[y * PAD_W + PAD_W - 1] = 1

        # Alternate the starting axis each round so the opening stays fresh.
        if self.round_no % 2 == 1:
            p0, d0 = (COLS // 4, ROWS // 2), RIGHT
            p1, d1 = (COLS - 1 - COLS // 4, ROWS // 2), LEFT
        else:
            p0, d0 = (COLS // 2, ROWS // 4), DOWN
            p1, d1 = (COLS // 2, ROWS - 1 - ROWS // 4), UP

        self.bikes[0].reset(p0, d0)
        self.bikes[1].reset(p1, d1)
        self.add_trail_cell(0, p0)
        self.add_trail_cell(1, p1)

        self.speed = BASE_SPEED
        self.elapsed = 0.0
        self.tick_accum = 0.0
        self.state_timer = 0.0
        self.flash_timer = 0.0
        self.round_result = None
        self.particles.clear()
        self.state = COUNTDOWN

    def to_menu(self):
        self.state = MENU
        self.mode = None
        self.ai_skill = None
        self.particles.clear()
        self.flash_timer = 0.0

    # ------------------------------------------------------------- input --
    def queue_turn(self, bike, direction):
        """Queue a turn; turns are validated against the last queued one."""
        if len(bike.turns) >= MAX_QUEUED_TURNS:
            return
        reference = bike.turns[-1] if bike.turns else bike.direction
        if direction == reference or direction == OPPOSITE[reference]:
            return
        bike.turns.append(direction)

    def handle_event(self, event):
        if event.type != pygame.KEYDOWN:
            return
        key = event.key

        if self.state == MENU:
            if key in (pygame.K_1, pygame.K_KP1):
                self.start_match("easy")
            elif key in (pygame.K_2, pygame.K_KP2):
                self.start_match("hard")
            elif key in (pygame.K_3, pygame.K_KP3):
                self.start_match("2p")
            elif key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()
            return

        if self.state == MATCH_OVER:
            if key == pygame.K_r:
                self.start_match(self.mode)
            elif key in (pygame.K_m, pygame.K_ESCAPE):
                self.to_menu()
            return

        if key == pygame.K_ESCAPE:
            self.to_menu()
            return
        if key == pygame.K_p:
            if self.state == PLAYING:
                self.state = PAUSED
            elif self.state == PAUSED:
                self.state = PLAYING
            return

        if self.state not in (COUNTDOWN, PLAYING):
            return

        wasd = {
            pygame.K_w: UP,
            pygame.K_a: LEFT,
            pygame.K_s: DOWN,
            pygame.K_d: RIGHT,
        }
        arrows = {
            pygame.K_UP: UP,
            pygame.K_LEFT: LEFT,
            pygame.K_DOWN: DOWN,
            pygame.K_RIGHT: RIGHT,
        }

        if self.mode == "2p":
            if key in wasd:
                self.queue_turn(self.bikes[0], wasd[key])
            elif key in arrows:
                self.queue_turn(self.bikes[1], arrows[key])
        else:
            if key in wasd:
                self.queue_turn(self.bikes[0], wasd[key])
            elif key in arrows:
                self.queue_turn(self.bikes[0], arrows[key])

    # ------------------------------------------------------------ update --
    def update(self, dt):
        self.time += dt
        self.update_particles(dt)
        if self.flash_timer > 0:
            self.flash_timer = max(0.0, self.flash_timer - dt)

        if self.state == MENU:
            return

        if self.state == COUNTDOWN:
            self.state_timer += dt
            if self.state_timer >= 3 * COUNTDOWN_STEP + GO_TIME:
                self.state = PLAYING
                self.state_timer = 0.0
                self.tick_accum = 0.0

        elif self.state == PLAYING:
            self.elapsed += dt
            step = int(self.elapsed // SPEED_INTERVAL)
            self.speed = min(MAX_SPEED, BASE_SPEED + SPEED_STEP * step)
            interval = 1.0 / self.speed
            self.tick_accum += dt
            while self.tick_accum >= interval:
                self.tick_accum -= interval
                self.tick()
                if self.state != PLAYING:
                    self.tick_accum = 0.0
                    break

        elif self.state == ROUND_OVER:
            self.state_timer += dt
            if self.state_timer >= ROUND_OVER_TIME:
                self.state_timer = 0.0
                if max(self.scores) >= WINS_NEEDED:
                    self.match_winner = 0 if self.scores[0] >= WINS_NEEDED else 1
                    self.state = MATCH_OVER
                else:
                    self.start_next_round()

    def tick(self):
        # The AI picks a turn from the board as it looks right now.
        if self.ai_skill and self.bikes[1].alive:
            self.bikes[1].direction = self.choose_ai_direction(self.bikes[1])

        for bike in self.bikes:
            if bike.alive and bike.turns:
                bike.direction = bike.turns.pop(0)

        next_pos = [None, None]
        for i, bike in enumerate(self.bikes):
            if bike.alive:
                next_pos[i] = (
                    bike.pos[0] + bike.direction[0],
                    bike.pos[1] + bike.direction[1],
                )

        dead = [False, False]
        for i, bike in enumerate(self.bikes):
            if not bike.alive:
                continue
            x, y = next_pos[i]
            if self.blocked[(y + 1) * PAD_W + (x + 1)]:
                dead[i] = True

        if not dead[0] and not dead[1] and next_pos[0] == next_pos[1]:
            dead = [True, True]

        if dead[0] or dead[1]:
            self.resolve_round(dead, next_pos)
            return

        for i, bike in enumerate(self.bikes):
            bike.prev_pos = bike.pos
            bike.pos = next_pos[i]
            self.add_trail_cell(i, bike.pos)

    def resolve_round(self, dead, next_pos):
        self.state = ROUND_OVER
        self.state_timer = 0.0
        self.tick_accum = 0.0

        for i, bike in enumerate(self.bikes):
            if not dead[i]:
                continue
            bike.alive = False
            x, y = next_pos[i]
            # Clamp out-of-bounds crashes to the nearest edge cell for the fx.
            x = min(max(x, 0), COLS - 1)
            y = min(max(y, 0), ROWS - 1)
            self.spawn_explosion(cell_center((x, y)), self.colors[i])

        if dead[0] and dead[1]:
            self.round_result = "draw"
            self.flash_color = WHITE
        else:
            winner = 1 if dead[0] else 0
            self.scores[winner] += 1
            self.round_result = winner
            self.flash_color = self.colors[winner]
        self.flash_timer = FLASH_TIME

    # --------------------------------------------------------------- AI --
    def add_trail_cell(self, player, cell):
        if cell in self.trails[player]:
            return
        x, y = cell
        self.trails[player].add(cell)
        self.blocked[(y + 1) * PAD_W + (x + 1)] = 1

        pygame.draw.rect(
            self.trail_core,
            (*self.core_colors[player], 255),
            pygame.Rect(x * CELL, y * CELL, CELL, CELL),
        )
        tile = self.trail_glow_tiles[player]
        size = tile.get_width()
        self.trail_glow.blit(
            tile,
            (x * CELL + CELL // 2 - size // 2, y * CELL + CELL // 2 - size // 2),
            special_flags=pygame.BLEND_RGBA_ADD,
        )

    def free_cell(self, bike, direction):
        x = bike.pos[0] + direction[0]
        y = bike.pos[1] + direction[1]
        return not self.blocked[(y + 1) * PAD_W + (x + 1)]

    def flood_area(self, sx, sy):
        """Count reachable free cells from (sx, sy), capped for speed."""
        start = (sy + 1) * PAD_W + (sx + 1)
        if self.blocked[start]:
            return 0
        self.ai_stamp += 1
        stamp = self.ai_stamp
        seen = self.ai_seen
        blocked = self.blocked
        seen[start] = stamp
        stack = [start]
        count = 0
        while stack and count < AI_FLOOD_CAP:
            i = stack.pop()
            count += 1
            j = i - 1
            if not blocked[j] and seen[j] != stamp:
                seen[j] = stamp
                stack.append(j)
            j = i + 1
            if not blocked[j] and seen[j] != stamp:
                seen[j] = stamp
                stack.append(j)
            j = i - PAD_W
            if not blocked[j] and seen[j] != stamp:
                seen[j] = stamp
                stack.append(j)
            j = i + PAD_W
            if not blocked[j] and seen[j] != stamp:
                seen[j] = stamp
                stack.append(j)
        return count

    def choose_ai_direction(self, bike):
        if self.ai_skill == "easy":
            return self.choose_ai_easy(bike)
        return self.choose_ai_hard(bike)

    def choose_ai_easy(self, bike):
        straight = bike.direction
        turns = [TURN_LEFT[straight], TURN_RIGHT[straight]]
        safe_turns = [d for d in turns if self.free_cell(bike, d)]
        if self.free_cell(bike, straight):
            if not safe_turns or random.random() < 0.62:
                return straight
            return random.choice(safe_turns)
        if safe_turns:
            return random.choice(safe_turns)
        return straight

    def choose_ai_hard(self, bike):
        best_direction = bike.direction
        best_score = -1.0
        for direction in (
            bike.direction,
            TURN_LEFT[bike.direction],
            TURN_RIGHT[bike.direction],
        ):
            if not self.free_cell(bike, direction):
                continue
            area = self.flood_area(
                bike.pos[0] + direction[0], bike.pos[1] + direction[1]
            )
            # Nudge ties toward going straight to avoid nervous jitter.
            score = area + (2.0 if direction == bike.direction else 0.0)
            if score > best_score:
                best_score = score
                best_direction = direction
        return best_direction

    # --------------------------------------------------------- particles --
    def spawn_explosion(self, center, color):
        for _ in range(44):
            angle = random.uniform(0.0, math.tau)
            speed = random.uniform(40.0, 310.0)
            self.particles.append(
                Particle(
                    center[0],
                    center[1],
                    math.cos(angle) * speed,
                    math.sin(angle) * speed,
                    random.uniform(0.35, 1.0),
                    color,
                    random.uniform(1.0, 2.6),
                )
            )
        for _ in range(12):
            angle = random.uniform(0.0, math.tau)
            speed = random.uniform(20.0, 160.0)
            self.particles.append(
                Particle(
                    center[0],
                    center[1],
                    math.cos(angle) * speed,
                    math.sin(angle) * speed,
                    random.uniform(0.25, 0.7),
                    WHITE,
                    random.uniform(0.8, 1.8),
                )
            )

    def update_particles(self, dt):
        if not self.particles:
            return
        for p in self.particles:
            p.life -= dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            drag = max(0.0, 1.0 - 3.0 * dt)
            p.vx *= drag
            p.vy *= drag
        self.particles = [p for p in self.particles if p.life > 0.0]

    # ------------------------------------------------------------ render --
    def draw(self):
        if self.state == MENU:
            self.draw_menu()
            return

        self.screen.fill(BG)
        self.screen.blit(self.bg, (0, 0))
        self.screen.blit(self.trail_core, (0, 0))
        self.screen.blit(self.trail_glow, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        pygame.draw.rect(self.screen, (0, 60, 88), (0, 0, ARENA_W, ARENA_H), 4)
        pygame.draw.rect(self.screen, (0, 150, 200), (2, 2, ARENA_W - 4, ARENA_H - 4), 1)

        self.screen.set_clip(pygame.Rect(0, 0, ARENA_W, ARENA_H))
        self.draw_particles()
        self.draw_bikes()
        if self.flash_timer > 0:
            alpha = int(110 * (self.flash_timer / FLASH_TIME))
            self.flash_surf.fill((*self.flash_color, alpha))
            self.screen.blit(self.flash_surf, (0, 0))
        self.draw_state_overlay()
        self.screen.set_clip(None)

        self.draw_panel()

    def bike_visual_center(self, bike):
        if self.state in (PLAYING, PAUSED):
            interval = 1.0 / self.speed if self.speed else 1.0
            t = max(0.0, min(1.0, self.tick_accum / interval))
        elif self.state == COUNTDOWN:
            t = 0.0
        else:
            t = 1.0
        x = bike.prev_pos[0] + (bike.pos[0] - bike.prev_pos[0]) * t
        y = bike.prev_pos[1] + (bike.pos[1] - bike.prev_pos[1]) * t
        return ((x + 0.5) * CELL, (y + 0.5) * CELL)

    def draw_bikes(self):
        for i, bike in enumerate(self.bikes):
            if not bike.alive:
                cx, cy = cell_center(bike.pos)
                dark = tuple(int(c * 0.35) for c in self.colors[i])
                pygame.draw.circle(
                    self.screen, dark, (int(cx), int(cy)), max(2, CELL // 2)
                )
                continue

            cx, cy = self.bike_visual_center(bike)
            tile = self.bike_glow_tiles[i]
            size = tile.get_width()
            self.screen.blit(
                tile,
                (int(cx - size / 2), int(cy - size / 2)),
                special_flags=pygame.BLEND_RGBA_ADD,
            )

            dx, dy = bike.direction
            tail = (int(cx - dx * CELL * 0.5), int(cy - dy * CELL * 0.5))
            nose = (int(cx + dx * CELL * 0.6), int(cy + dy * CELL * 0.6))
            width = max(3, int(CELL * 0.8))
            pygame.draw.line(self.screen, self.colors[i], tail, nose, width)
            pygame.draw.circle(
                self.screen, self.colors[i], nose, width // 2 + 1
            )
            pygame.draw.circle(
                self.screen, WHITE, nose, max(1, width // 4)
            )

    def draw_particles(self):
        for p in self.particles:
            t = max(0.0, p.life / p.max_life)
            color = tuple(min(255, int(c * (0.35 + 0.65 * t))) for c in p.color)
            radius = max(1, int(p.radius * (0.4 + 0.6 * t)))
            pygame.draw.circle(self.screen, color, (int(p.x), int(p.y)), radius)

    def glow_text(
        self, text, font, color, pos, anchor="topleft", glow=None, alpha=70, spread=2
    ):
        main = font.render(text, True, color)
        halo = font.render(text, True, glow or color)
        halo.set_alpha(alpha)
        rect = main.get_rect(**{anchor: pos})
        for dx, dy in ((-spread, 0), (spread, 0), (0, -spread), (0, spread)):
            self.screen.blit(halo, (rect.x + dx, rect.y + dy))
        self.screen.blit(main, rect)
        return rect

    def draw_state_overlay(self):
        cx, cy = ARENA_W // 2, ARENA_H // 2

        if self.state == COUNTDOWN:
            self.screen.blit(self.dim_light, (0, 0))
            if self.state_timer < 3 * COUNTDOWN_STEP:
                number = 3 - int(self.state_timer / COUNTDOWN_STEP)
                phase = (self.state_timer % COUNTDOWN_STEP) / COUNTDOWN_STEP
                self.glow_text(
                    "GET READY",
                    self.f_label,
                    TEXT_DIM,
                    (cx, cy - 120),
                    anchor="center",
                )
                self.glow_text(
                    str(number),
                    self.f_huge,
                    WHITE,
                    (cx, cy),
                    anchor="center",
                    glow=ACCENT,
                    alpha=int(35 + 90 * (1.0 - phase)),
                    spread=4,
                )
            else:
                self.glow_text(
                    "GO!",
                    self.f_big,
                    ACCENT,
                    (cx, cy),
                    anchor="center",
                    glow=ACCENT,
                    alpha=110,
                    spread=4,
                )

        elif self.state == PAUSED:
            self.screen.blit(self.dim, (0, 0))
            self.glow_text(
                "PAUSED",
                self.f_big,
                WHITE,
                (cx, cy - 20),
                anchor="center",
                glow=ACCENT,
                alpha=90,
                spread=4,
            )
            self.glow_text(
                "P TO RESUME",
                self.f_small,
                TEXT_DIM,
                (cx, cy + 64),
                anchor="center",
            )

        elif self.state == ROUND_OVER:
            self.screen.blit(self.dim_light, (0, 0))
            if self.round_result == "draw":
                self.glow_text(
                    "DOUBLE CRASH",
                    self.f_medium,
                    WHITE,
                    (cx, cy - 30),
                    anchor="center",
                    glow=P2_COLOR,
                    alpha=100,
                    spread=3,
                )
                self.glow_text(
                    "NO POINT SCORED",
                    self.f_small,
                    TEXT_DIM,
                    (cx, cy + 32),
                    anchor="center",
                )
            else:
                names = self.player_names()
                winner = self.round_result
                if winner == 0 and self.mode != "2p":
                    text = "YOU TAKE THE ROUND"
                else:
                    text = f"{names[winner]} TAKES THE ROUND"
                self.glow_text(
                    text,
                    self.f_medium,
                    self.colors[winner],
                    (cx, cy - 30),
                    anchor="center",
                    glow=self.colors[winner],
                    alpha=90,
                    spread=3,
                )
                self.glow_text(
                    f"ROUND {self.round_no}",
                    self.f_small,
                    TEXT_DIM,
                    (cx, cy + 32),
                    anchor="center",
                )

        elif self.state == MATCH_OVER:
            self.screen.blit(self.dim_heavy, (0, 0))
            names = self.player_names()
            winner = self.match_winner
            if self.mode == "2p":
                text = f"{names[winner]} WINS THE MATCH"
            else:
                text = "YOU WIN THE MATCH" if winner == 0 else "CPU WINS THE MATCH"
            self.glow_text(
                text,
                self.f_match,
                self.colors[winner],
                (cx, cy - 70),
                anchor="center",
                glow=self.colors[winner],
                alpha=100,
                spread=4,
            )
            self.glow_text(
                f"FINAL SCORE   {self.scores[0]}  -  {self.scores[1]}",
                self.f_medium,
                TEXT,
                (cx, cy + 35),
                anchor="center",
                glow=ACCENT,
                alpha=45,
                spread=3,
            )
            self.glow_text(
                "R  REMATCH      M / ESC  MENU",
                self.f_small,
                TEXT_DIM,
                (cx, cy + 130),
                anchor="center",
            )

    def draw_panel(self):
        self.screen.blit(self.panel_bg, (ARENA_W, 0))
        pygame.draw.line(
            self.screen, (0, 140, 190), (ARENA_W, 0), (ARENA_W, HEIGHT), 2
        )

        px = ARENA_W + 24
        right = WIDTH - 24

        self.glow_text(
            "TRON", self.f_title, ACCENT, (px, 24), glow=ACCENT, alpha=45, spread=2
        )
        self.screen.blit(self.f_subtitle.render("LIGHT CYCLES", True, TEXT_DIM), (px + 2, 74))
        pygame.draw.line(self.screen, PANEL_LINE, (px, 104), (right, 104))
        self.screen.blit(
            self.f_label.render(f"FIRST TO {WINS_NEEDED} ROUNDS", True, TEXT_FAINT),
            (px, 118),
        )

        names = self.player_names()
        for i in range(2):
            y = 150 + i * 70
            pygame.draw.rect(
                self.screen, self.colors[i], (px, y + 7, 12, 12), border_radius=3
            )
            self.glow_text(
                names[i],
                self.f_name,
                self.colors[i],
                (px + 24, y),
                glow=self.colors[i],
                alpha=30,
                spread=1,
            )
            for p in range(WINS_NEEDED):
                rect = pygame.Rect(px + 26 + p * 36, y + 34, 28, 9)
                if p < self.scores[i]:
                    pygame.draw.rect(
                        self.screen, self.colors[i], rect, border_radius=4
                    )
                else:
                    pygame.draw.rect(
                        self.screen, (36, 52, 66), rect, width=1, border_radius=4
                    )

        pygame.draw.line(self.screen, PANEL_LINE, (px, 282), (right, 282))
        self.screen.blit(self.f_label.render("ROUND", True, TEXT_DIM), (px, 298))
        self.glow_text(
            str(self.round_no), self.f_round, TEXT, (px, 316), glow=ACCENT, alpha=30, spread=1
        )

        self.screen.blit(self.f_label.render("CYCLE SPEED", True, TEXT_DIM), (px, 382))
        speed_text = self.f_label.render(f"{self.speed:.0f}", True, ACCENT)
        self.screen.blit(speed_text, speed_text.get_rect(topright=(right, 382)))
        span = MAX_SPEED - BASE_SPEED
        ratio = (self.speed - BASE_SPEED) / span if span else 0.0
        ratio = max(0.0, min(1.0, ratio))
        track = pygame.Rect(px, 402, right - px, 10)
        pygame.draw.rect(self.screen, (24, 38, 50), track, border_radius=5)
        if ratio > 0.0:
            fill = pygame.Rect(
                track.x, track.y, max(4, int(track.width * ratio)), track.height
            )
            pygame.draw.rect(self.screen, ACCENT, fill, border_radius=5)
        pygame.draw.rect(self.screen, (40, 60, 76), track, width=1, border_radius=5)

        pygame.draw.line(self.screen, PANEL_LINE, (px, 442), (right, 442))
        self.screen.blit(self.f_label.render("CONTROLS", True, TEXT_DIM), (px, 458))
        if self.mode == "2p":
            lines = ["P1   W A S D", "P2   ARROW KEYS", "P    PAUSE", "ESC  MENU"]
        else:
            lines = ["WASD / ARROWS", "P    PAUSE", "ESC  MENU"]
        for i, line in enumerate(lines):
            self.screen.blit(self.f_small.render(line, True, TEXT), (px, 482 + i * 26))

        if self.mode == "easy":
            mode_text = "DIFFICULTY  EASY"
        elif self.mode == "hard":
            mode_text = "DIFFICULTY  HARD"
        else:
            mode_text = "LOCAL 2 PLAYERS"
        self.screen.blit(self.f_label.render("MODE", True, TEXT_DIM), (px, 624))
        self.screen.blit(self.f_small.render(mode_text, True, TEXT), (px, 642))

    def draw_keycap(self, rect, label, color):
        pygame.draw.rect(self.screen, (13, 21, 29), rect, border_radius=8)
        pygame.draw.rect(self.screen, color, rect, width=2, border_radius=8)
        text = self.f_key.render(label, True, color)
        self.screen.blit(text, text.get_rect(center=rect.center))

    def draw_menu(self):
        self.screen.blit(self.menu_bg, (0, 0))
        cx = WIDTH // 2
        pulse = 0.5 + 0.5 * math.sin(self.time * 2.4)

        self.glow_text(
            "TRON",
            self.f_menu_title,
            WHITE,
            (cx, 160),
            anchor="center",
            glow=ACCENT,
            alpha=int(45 + 55 * pulse),
            spread=5,
        )
        self.glow_text(
            "L I G H T   C Y C L E S",
            self.f_menu_sub,
            ACCENT,
            (cx, 242),
            anchor="center",
        )

        pygame.draw.line(self.screen, (0, 90, 120), (cx - 300, 292), (cx - 40, 292), 1)
        pygame.draw.line(self.screen, (0, 90, 120), (cx + 40, 292), (cx + 300, 292), 1)
        pygame.draw.circle(self.screen, ACCENT, (cx, 292), 3)

        options = [
            ("1", "VS CPU - EASY", "A relaxed opponent. Learn the grid.", ACCENT),
            ("2", "VS CPU - HARD", "Flood-fill AI. It will box you in.", P2_COLOR),
            ("3", "LOCAL 2 PLAYERS", "WASD vs arrow keys on one keyboard.", WHITE),
        ]
        y = 340
        for key, label, subtitle, color in options:
            cap = pygame.Rect(cx - 230, y, 46, 46)
            self.draw_keycap(cap, key, color)
            self.screen.blit(
                self.f_menu_option.render(label, True, TEXT), (cx - 162, y - 2)
            )
            self.screen.blit(
                self.f_menu_sub.render(subtitle, True, TEXT_DIM), (cx - 162, y + 32)
            )
            y += 82

        self.glow_text(
            f"FIRST TO {WINS_NEEDED} ROUNDS",
            self.f_label,
            TEXT_DIM,
            (cx, HEIGHT - 88),
            anchor="center",
        )
        self.glow_text(
            "P PAUSE   -   ESC QUIT",
            self.f_label,
            TEXT_FAINT,
            (cx, HEIGHT - 54),
            anchor="center",
        )


# -------------------------------------------------------------------- main --
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    game = Game(screen)
    clock = pygame.time.Clock()

    while True:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            game.handle_event(event)
        game.update(dt)
        game.draw()
        pygame.display.flip()


if __name__ == "__main__":
    main()

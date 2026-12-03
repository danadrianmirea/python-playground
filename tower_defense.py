"""Tower Defense - a self-contained pygame game.

Build towers on the grass beside a winding path and hold out for 20 waves.

Controls
    1 / 2 / 3          select a tower type
    left click         place a tower, or select an existing one
    right click / ESC  cancel placement / deselect
    U                  upgrade the selected tower (max level 3)
    X                  sell the selected tower
    SPACE              start the next wave (early start earns a bonus)
    R                  restart
"""

import math
import random
import sys

import pygame
from pygame.math import Vector2

# ------------------------------------------------------------------ config --
TILE = 48
COLS, ROWS = 20, 15
GRID_W, GRID_H = COLS * TILE, ROWS * TILE
PANEL_W = 320
WIDTH, HEIGHT = GRID_W + PANEL_W, GRID_H
FPS = 60

TOTAL_WAVES = 20
START_MONEY = 220
START_LIVES = 20
INTERMISSION = 15.0
SLOW_FACTOR = 0.45

GRASS_A = (40, 88, 52)
GRASS_B = (36, 82, 48)
GRID_LINE = (32, 72, 42)
PATH = (126, 100, 68)
PATH_INNER = (140, 112, 78)
PANEL_BG = (22, 24, 32)
PANEL_CARD = (34, 38, 50)
TEXT = (235, 238, 245)
MUTED = (150, 156, 175)
GOOD = (95, 210, 130)
BAD = (225, 90, 90)
GOLD = (240, 200, 80)
BLUE = (120, 190, 255)

# Path waypoints in tile coordinates.  Starts off-screen left, exits right.
WAYPOINT_TILES = [
    (-1, 2), (3, 2), (3, 6), (8, 6), (8, 2), (13, 2),
    (13, 10), (6, 10), (6, 13), (16, 13), (16, 6), (20, 6),
]
WAYPOINTS = [Vector2(c * TILE + TILE / 2, r * TILE + TILE / 2)
             for c, r in WAYPOINT_TILES]


def tile_center(tile):
    return Vector2(tile[0] * TILE + TILE / 2, tile[1] * TILE + TILE / 2)


def build_path_tiles():
    tiles = set()
    for (c1, r1), (c2, r2) in zip(WAYPOINT_TILES, WAYPOINT_TILES[1:]):
        if c1 == c2:
            step = 1 if r2 >= r1 else -1
            for r in range(r1, r2 + step, step):
                tiles.add((c1, r))
        else:
            step = 1 if c2 >= c1 else -1
            for c in range(c1, c2 + step, step):
                tiles.add((c, r1))
    return tiles


PATH_TILES = build_path_tiles()

ENEMY_TYPES = {
    "grunt": dict(hp=55, speed=62, reward=4, radius=11,
                  color=(110, 205, 120), escape=1),
    "runner": dict(hp=40, speed=108, reward=6, radius=9,
                   color=(240, 220, 90), escape=1),
    "tank": dict(hp=230, speed=40, reward=14, radius=14,
                 color=(200, 95, 95), escape=2),
    "boss": dict(hp=1500, speed=32, reward=130, radius=22,
                 color=(195, 120, 255), escape=5),
}

TOWER_TYPES = {
    "turret": dict(name="Turret", cost=50, damage=8, range=118, cooldown=0.35,
                   proj_speed=540, splash=0, slow=0,
                   color=(105, 195, 255), desc="Rapid single target"),
    "cannon": dict(name="Cannon", cost=100, damage=34, range=138, cooldown=1.15,
                   proj_speed=340, splash=46, slow=0,
                   color=(255, 150, 80), desc="Splash damage"),
    "frost": dict(name="Frost", cost=75, damage=5, range=112, cooldown=0.55,
                  proj_speed=430, splash=0, slow=1.6,
                  color=(150, 235, 255), desc="Slows enemies"),
}


# ------------------------------------------------------------------ entities
class Enemy(pygame.sprite.Sprite):
    def __init__(self, kind, wave):
        super().__init__()
        stats = ENEMY_TYPES[kind]
        self.kind = kind
        hp_mult = 1 + 0.18 * (wave - 1)
        speed_mult = min(1.45, 1 + 0.015 * (wave - 1))
        self.max_hp = stats["hp"] * hp_mult
        self.hp = self.max_hp
        self.base_speed = stats["speed"] * speed_mult
        self.reward = int(stats["reward"] * (1 + 0.03 * (wave - 1)))
        self.radius = stats["radius"]
        self.color = stats["color"]
        self.escape_cost = stats["escape"]

        self.pos = Vector2(WAYPOINTS[0])
        self.wp_index = 1
        self.distance_traveled = 0.0
        self.slow_timer = 0.0
        self.slow_factor = 1.0
        self.escaped = False

        self.image = pygame.Surface((2, 2))
        self.rect = self.image.get_rect(
            center=(int(self.pos.x), int(self.pos.y)))

    def apply_slow(self, duration, factor):
        if duration > self.slow_timer or factor < self.slow_factor:
            self.slow_timer = max(self.slow_timer, duration)
            self.slow_factor = min(self.slow_factor, factor)

    def update(self, dt):
        if self.slow_timer > 0:
            self.slow_timer = max(0.0, self.slow_timer - dt)
        factor = self.slow_factor if self.slow_timer > 0 else 1.0

        remaining = self.base_speed * factor * dt
        while remaining > 0 and self.wp_index < len(WAYPOINTS):
            target = WAYPOINTS[self.wp_index]
            delta = target - self.pos
            dist = delta.length()
            if dist <= remaining:
                self.pos = Vector2(target)
                remaining -= dist
                self.distance_traveled += dist
                self.wp_index += 1
            else:
                self.pos += delta / dist * remaining
                self.distance_traveled += remaining
                remaining = 0
        if self.wp_index >= len(WAYPOINTS):
            self.escaped = True
        self.rect.center = (int(self.pos.x), int(self.pos.y))


class Projectile(pygame.sprite.Sprite):
    def __init__(self, pos, target, speed, damage, color, splash=0, slow=0):
        super().__init__()
        self.pos = Vector2(pos)
        self.target = target
        self.speed = speed
        self.damage = damage
        self.color = color
        self.splash = splash
        self.slow = slow
        self.image = pygame.Surface((2, 2))
        self.rect = self.image.get_rect(
            center=(int(self.pos.x), int(self.pos.y)))

    def update(self, dt, game):
        if self.target is None or self.target.hp <= 0 or self.target.escaped:
            if self.splash:
                game.apply_hit(self.pos, None, self)
            self.kill()
            return

        aim = self.target.pos - self.pos
        dist = aim.length()
        step = self.speed * dt
        if dist <= step + 10:
            game.apply_hit(self.target.pos, self.target, self)
            self.kill()
            return
        self.pos += aim / dist * step
        self.rect.center = (int(self.pos.x), int(self.pos.y))


class Effect:
    """Short-lived expanding ring, used for impacts and kills."""

    def __init__(self, pos, radius, color, duration=0.35):
        self.pos = Vector2(pos)
        self.radius = radius
        self.color = color
        self.duration = duration
        self.time = duration

    def update(self, dt):
        self.time -= dt

    def draw(self, screen):
        t = max(0.0, self.time / self.duration)
        grow = 1.0 - t
        r = max(2, int(self.radius * (0.35 + 0.9 * grow)))
        col = tuple(int(c * (0.35 + 0.65 * t)) for c in self.color)
        pygame.draw.circle(screen, col,
                           (int(self.pos.x), int(self.pos.y)), r, 2)


class Tower:
    def __init__(self, kind, tile):
        self.kind = kind
        self.tile = tile
        self.level = 1
        self.invested = TOWER_TYPES[kind]["cost"]
        self.cool = 0.0
        self.angle = -math.pi / 2
        self.pos = tile_center(tile)

    @property
    def damage(self):
        return TOWER_TYPES[self.kind]["damage"] * (1.5 ** (self.level - 1))

    @property
    def range(self):
        return TOWER_TYPES[self.kind]["range"] + (self.level - 1) * 14

    @property
    def cooldown(self):
        return TOWER_TYPES[self.kind]["cooldown"] * (0.92 ** (self.level - 1))

    @property
    def splash(self):
        return TOWER_TYPES[self.kind]["splash"] + (self.level - 1) * 6

    @property
    def slow(self):
        return TOWER_TYPES[self.kind]["slow"] + (self.level - 1) * 0.2

    @property
    def color(self):
        return TOWER_TYPES[self.kind]["color"]

    @property
    def upgrade_cost(self):
        if self.level >= 3:
            return None
        return int(TOWER_TYPES[self.kind]["cost"] * 0.8 * self.level)

    @property
    def sell_value(self):
        return int(self.invested * 0.6)

    def find_target(self, enemies):
        """Pick the enemy furthest along the path within range."""
        best = None
        best_progress = -1.0
        for enemy in enemies:
            if enemy.hp <= 0 or enemy.escaped:
                continue
            if self.pos.distance_to(enemy.pos) <= self.range + enemy.radius:
                if enemy.distance_traveled > best_progress:
                    best_progress = enemy.distance_traveled
                    best = enemy
        return best

    def update(self, dt, game):
        self.cool = max(-0.5, self.cool - dt)
        if self.cool > 0:
            return
        target = self.find_target(game.enemies.sprites())
        if target is None:
            return
        self.cool = self.cooldown
        aim = target.pos - self.pos
        if aim.length_squared() > 0:
            self.angle = math.atan2(aim.y, aim.x)
        game.projectiles.add(Projectile(
            self.pos, target, TOWER_TYPES[self.kind]["proj_speed"],
            self.damage, self.color, self.splash, self.slow))


# ---------------------------------------------------------------------- game
class Game:
    def __init__(self, screen):
        self.screen = screen
        self.fonts = {
            "title": pygame.font.SysFont("arial", 30, bold=True),
            "h2": pygame.font.SysFont("arial", 19, bold=True),
            "body": pygame.font.SysFont("arial", 16),
            "small": pygame.font.SysFont("arial", 13),
            "big": pygame.font.SysFont("arial", 52, bold=True),
        }
        self.background = self.build_background()
        self.overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        self.overlay.fill((8, 10, 16, 205))
        self.build_buttons = [
            (pygame.Rect(980, 232 + i * 76, 280, 66), kind)
            for i, kind in enumerate(TOWER_TYPES)
        ]
        self.next_wave_rect = pygame.Rect(980, 470, 280, 50)
        self.reset()

    # ------------------------------------------------------------- lifecycle
    def reset(self):
        self.state = "menu"
        self.money = START_MONEY
        self.lives = START_LIVES
        self.kills = 0
        self.wave = 0
        self.wave_active = False
        self.spawn_queue = []
        self.spawn_timer = 0.0
        self.spawn_gap = 0.6
        self.intermission = 0.0
        self.enemies = pygame.sprite.Group()
        self.projectiles = pygame.sprite.Group()
        self.effects = []
        self.towers = []
        self.tower_at = {}
        self.placing = None
        self.selected = None
        self.message = ""
        self.message_timer = 0.0

    def start_game(self):
        self.reset()
        self.state = "playing"
        self.set_message("Build your defenses, then press SPACE to start wave 1")

    def set_message(self, text, seconds=3.5):
        self.message = text
        self.message_timer = seconds

    # ----------------------------------------------------------------- waves
    def wave_composition(self, wave):
        comp = ["grunt"] * (4 + wave)
        if wave >= 3:
            comp += ["runner"] * (wave - 2)
        if wave >= 6:
            comp += ["tank"] * (wave - 5)
        if wave >= 10:
            comp.append("boss")
        if wave >= 20:
            comp += ["boss", "tank", "tank"]
        random.Random(wave).shuffle(comp)
        return comp

    def start_wave(self):
        if self.state != "playing" or self.wave_active or self.wave >= TOTAL_WAVES:
            return
        self.wave += 1
        self.spawn_queue = self.wave_composition(self.wave)
        self.spawn_timer = 0.0
        self.spawn_gap = max(0.35, 0.65 - self.wave * 0.01)
        self.wave_active = True
        self.set_message(f"Wave {self.wave} incoming!", 2.0)

    # ----------------------------------------------------------- tower logic
    def can_build(self, tile):
        c, r = tile
        if not (0 <= c < COLS and 0 <= r < ROWS):
            return False
        if tile in PATH_TILES or tile in self.tower_at:
            return False
        return True

    def place_tower(self, kind, tile):
        cost = TOWER_TYPES[kind]["cost"]
        if not self.can_build(tile):
            self.set_message("You can't build there", 1.5)
            return
        if self.money < cost:
            self.set_message("Not enough money", 1.5)
            return
        self.money -= cost
        tower = Tower(kind, tile)
        self.towers.append(tower)
        self.tower_at[tile] = tower
        self.placing = None
        self.selected = tower

    def upgrade_selected(self):
        tower = self.selected
        if tower is None:
            return
        cost = tower.upgrade_cost
        if cost is None:
            self.set_message("Already at max level", 1.5)
            return
        if self.money < cost:
            self.set_message("Not enough money", 1.5)
            return
        self.money -= cost
        tower.level += 1
        tower.invested += cost
        self.set_message(
            f"{TOWER_TYPES[tower.kind]['name']} upgraded to level {tower.level}", 2)

    def sell_selected(self):
        tower = self.selected
        if tower is None:
            return
        self.money += tower.sell_value
        self.towers.remove(tower)
        del self.tower_at[tower.tile]
        self.set_message(f"Sold for ${tower.sell_value}", 2)
        self.selected = None

    # ------------------------------------------------------------ game loop
    def update(self, dt):
        if self.message_timer > 0:
            self.message_timer = max(0.0, self.message_timer - dt)
        for effect in self.effects:
            effect.update(dt)
        self.effects = [e for e in self.effects if e.time > 0]

        if self.state != "playing":
            return

        # between-wave countdown
        if not self.wave_active and 0 < self.wave < TOTAL_WAVES:
            self.intermission -= dt
            if self.intermission <= 0:
                self.start_wave()

        # spawning
        if self.wave_active and self.spawn_queue:
            self.spawn_timer -= dt
            if self.spawn_timer <= 0:
                kind = self.spawn_queue.pop(0)
                self.enemies.add(Enemy(kind, self.wave))
                self.spawn_timer = self.spawn_gap

        for enemy in list(self.enemies):
            enemy.update(dt)
        for tower in self.towers:
            tower.update(dt, self)
        for projectile in list(self.projectiles):
            projectile.update(dt, self)

        # deaths and escapes
        for enemy in list(self.enemies):
            if enemy.hp <= 0:
                self.money += enemy.reward
                self.kills += 1
                self.effects.append(
                    Effect(enemy.pos, enemy.radius + 14, enemy.color, 0.3))
                enemy.kill()
            elif enemy.escaped:
                self.lives -= enemy.escape_cost
                self.effects.append(Effect(enemy.pos, 30, BAD, 0.45))
                enemy.kill()

        if self.lives <= 0:
            self.lives = 0
            self.state = "lose"
            return

        # wave complete
        if self.wave_active and not self.spawn_queue and len(self.enemies) == 0:
            self.wave_active = False
            bonus = 15 + self.wave * 2
            self.money += bonus
            self.set_message(f"Wave {self.wave} cleared!  +${bonus}", 3)
            if self.wave >= TOTAL_WAVES:
                self.state = "win"
            else:
                self.intermission = INTERMISSION

    def apply_hit(self, pos, primary, projectile):
        if projectile.splash:
            self.effects.append(
                Effect(pos, projectile.splash + 8, projectile.color, 0.35))
            for enemy in self.enemies.sprites():
                if enemy.hp <= 0 or enemy.escaped:
                    continue
                if pos.distance_to(enemy.pos) <= projectile.splash + enemy.radius:
                    enemy.hp -= projectile.damage
                    if projectile.slow:
                        enemy.apply_slow(projectile.slow, SLOW_FACTOR)
        else:
            if primary is not None and primary.hp > 0 and not primary.escaped:
                primary.hp -= projectile.damage
                if projectile.slow:
                    primary.apply_slow(projectile.slow, SLOW_FACTOR)
            self.effects.append(Effect(pos, 10, projectile.color, 0.2))

    # --------------------------------------------------------------- events
    def handle_event(self, event):
        if event.type == pygame.QUIT:
            return False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.placing = None
                self.selected = None
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if self.state in ("menu", "win", "lose"):
                    self.start_game()
            elif event.key == pygame.K_SPACE:
                if self.state in ("menu", "win", "lose"):
                    self.start_game()
                elif self.state == "playing" and not self.wave_active:
                    if self.wave == 0:
                        self.start_wave()
                    elif self.wave < TOTAL_WAVES and self.intermission > 0:
                        self.money += 5 + int(min(15, self.intermission))
                        self.start_wave()
            elif self.state == "playing":
                if event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    kinds = list(TOWER_TYPES)
                    kind = kinds[event.key - pygame.K_1]
                    self.placing = None if self.placing == kind else kind
                    self.selected = None
                elif event.key == pygame.K_r:
                    self.reset()
                elif event.key == pygame.K_u:
                    self.upgrade_selected()
                elif event.key == pygame.K_x:
                    self.sell_selected()

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = event.pos
            if self.state in ("menu", "win", "lose"):
                if event.button == 1:
                    self.start_game()
                return True
            if event.button == 3:
                self.placing = None
                self.selected = None
                return True
            if event.button != 1:
                return True
            if mx >= GRID_W:
                for rect, kind in self.build_buttons:
                    if rect.collidepoint(mx, my):
                        self.placing = None if self.placing == kind else kind
                        self.selected = None
                        return True
                if (self.next_wave_rect.collidepoint(mx, my)
                        and not self.wave_active):
                    if self.wave == 0:
                        self.start_wave()
                    elif self.wave < TOTAL_WAVES and self.intermission > 0:
                        self.money += 5 + int(min(15, self.intermission))
                        self.start_wave()
                return True
            tile = (mx // TILE, my // TILE)
            if self.placing:
                self.place_tower(self.placing, tile)
            else:
                self.selected = self.tower_at.get(tile)

        return True

    # -------------------------------------------------------------- drawing
    def build_background(self):
        surf = pygame.Surface((GRID_W, GRID_H))
        surf.fill(GRASS_A)
        for row in range(ROWS):
            for col in range(COLS):
                if (col + row) % 2 == 0:
                    pygame.draw.rect(
                        surf, GRASS_B, (col * TILE, row * TILE, TILE, TILE))
        for (c, r) in PATH_TILES:
            if 0 <= c < COLS and 0 <= r < ROWS:
                pygame.draw.rect(
                    surf, PATH, (c * TILE, r * TILE, TILE, TILE))
                pygame.draw.rect(
                    surf, PATH_INNER,
                    (c * TILE + 8, r * TILE + 8, TILE - 16, TILE - 16), 1)
        for col in range(COLS + 1):
            pygame.draw.line(surf, GRID_LINE,
                             (col * TILE, 0), (col * TILE, GRID_H))
        for row in range(ROWS + 1):
            pygame.draw.line(surf, GRID_LINE,
                             (0, row * TILE), (GRID_W, row * TILE))
        # spawn and exit markers
        pygame.draw.rect(surf, (120, 40, 40), (0, 2 * TILE + 6, 8, TILE - 12))
        pygame.draw.rect(surf, (70, 70, 110),
                         (GRID_W - 8, 6 * TILE + 6, 8, TILE - 12))
        return surf

    def text(self, surf, msg, font, color, pos, anchor="topleft"):
        image = font.render(msg, True, color)
        rect = image.get_rect(**{anchor: pos})
        surf.blit(image, rect)
        return rect

    def draw(self):
        self.screen.blit(self.background, (0, 0))
        self.draw_towers()
        self.draw_enemies()
        self.draw_projectiles()
        for effect in self.effects:
            effect.draw(self.screen)
        self.draw_hover()
        self.draw_panel()
        self.draw_message()
        if self.state == "menu":
            self.draw_menu()
        elif self.state in ("win", "lose"):
            self.draw_end()
        pygame.display.flip()

    def draw_towers(self):
        for tower in self.towers:
            pos = (int(tower.pos.x), int(tower.pos.y))

            if tower is self.selected:
                r = int(tower.range)
                range_surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
                pygame.draw.circle(
                    range_surf, (*tower.color, 26), (r, r), r)
                pygame.draw.circle(
                    range_surf, (*tower.color, 110), (r, r), r, 1)
                self.screen.blit(range_surf, (pos[0] - r, pos[1] - r))

            pygame.draw.circle(
                self.screen, (20, 22, 28), (pos[0] + 2, pos[1] + 3), 16)
            pygame.draw.circle(self.screen, tower.color, pos, 15)
            pygame.draw.circle(self.screen, (245, 245, 250), pos, 15, 2)
            barrel = (pos[0] + math.cos(tower.angle) * 21,
                      pos[1] + math.sin(tower.angle) * 21)
            pygame.draw.line(self.screen,
                             tuple(min(255, c + 45) for c in tower.color),
                             pos, barrel, 6)
            pygame.draw.circle(self.screen, (255, 255, 255), pos, 5)
            for i in range(tower.level):
                pygame.draw.circle(
                    self.screen, GOLD, (pos[0] - 6 + i * 6, pos[1] + 21), 2)

    def draw_enemies(self):
        for enemy in self.enemies.sprites():
            pos = (int(enemy.pos.x), int(enemy.pos.y))
            pygame.draw.circle(
                self.screen, (18, 20, 26), (pos[0] + 1, pos[1] + 2), enemy.radius)
            pygame.draw.circle(self.screen, enemy.color, pos, enemy.radius)
            pygame.draw.circle(
                self.screen, tuple(max(0, c - 60) for c in enemy.color),
                pos, enemy.radius, 2)
            if enemy.slow_timer > 0:
                pygame.draw.circle(self.screen, BLUE, pos, enemy.radius + 3, 1)

            bar_w = enemy.radius * 2 + 8
            frac = max(0.0, enemy.hp / enemy.max_hp)
            x = pos[0] - bar_w // 2
            y = pos[1] - enemy.radius - 10
            pygame.draw.rect(self.screen, (30, 32, 40), (x, y, bar_w, 5))
            if frac > 0.5:
                bar_col = GOOD
            elif frac > 0.25:
                bar_col = GOLD
            else:
                bar_col = BAD
            pygame.draw.rect(
                self.screen, bar_col, (x, y, int(bar_w * frac), 5))

    def draw_projectiles(self):
        for projectile in self.projectiles.sprites():
            pos = (int(projectile.pos.x), int(projectile.pos.y))
            pygame.draw.circle(self.screen, projectile.color, pos, 4)
            pygame.draw.circle(self.screen, (255, 255, 255), pos, 2)

    def draw_hover(self):
        if self.state != "playing":
            return
        mx, my = pygame.mouse.get_pos()
        if mx >= GRID_W:
            return
        tile = (mx // TILE, my // TILE)
        if not self.placing:
            return
        kind = self.placing
        center = tile_center(tile)
        ok = (self.can_build(tile)
              and self.money >= TOWER_TYPES[kind]["cost"])
        tint = (*GOOD, 55) if ok else (*BAD, 55)
        ghost = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
        ghost.fill(tint)
        self.screen.blit(ghost, (tile[0] * TILE, tile[1] * TILE))
        pygame.draw.circle(
            self.screen, GOOD if ok else BAD,
            (int(center.x), int(center.y)), TOWER_TYPES[kind]["range"], 1)

    def draw_panel(self):
        pygame.draw.rect(self.screen, PANEL_BG, (GRID_W, 0, PANEL_W, HEIGHT))
        pygame.draw.line(self.screen, (50, 55, 70),
                         (GRID_W, 0), (GRID_W, HEIGHT))
        x = GRID_W + 20
        self.text(self.screen, "TOWER DEFENSE",
                  self.fonts["title"], TEXT, (x, 20))

        # stats card
        pygame.draw.rect(self.screen, PANEL_CARD,
                         (x, 72, 280, 118), border_radius=8)
        self.text(self.screen, "Lives", self.fonts["small"], MUTED,
                  (x + 16, 86))
        self.text(self.screen, str(self.lives), self.fonts["h2"], BAD,
                  (x + 16, 102))
        self.text(self.screen, "Money", self.fonts["small"], MUTED,
                  (x + 106, 86))
        self.text(self.screen, f"${self.money}", self.fonts["h2"], GOLD,
                  (x + 106, 102))
        self.text(self.screen, "Wave", self.fonts["small"], MUTED,
                  (x + 196, 86))
        self.text(self.screen, f"{self.wave}/{TOTAL_WAVES}",
                  self.fonts["h2"], TEXT, (x + 196, 102))
        self.text(self.screen, f"Kills: {self.kills}", self.fonts["small"],
                  MUTED, (x + 16, 150))
        self.text(self.screen, f"Enemies: {len(self.enemies)}",
                  self.fonts["small"], MUTED, (x + 130, 150))

        # build buttons
        self.text(self.screen, "BUILD", self.fonts["h2"], TEXT, (x, 200))
        mouse = pygame.mouse.get_pos()
        for rect, kind in self.build_buttons:
            info = TOWER_TYPES[kind]
            is_selected = self.placing == kind
            hovered = rect.collidepoint(mouse) and self.state == "playing"
            bg = ((52, 60, 80) if is_selected
                  else (44, 50, 66) if hovered else PANEL_CARD)
            pygame.draw.rect(self.screen, bg, rect, border_radius=8)
            if is_selected:
                pygame.draw.rect(self.screen, info["color"], rect, 2,
                                 border_radius=8)
            icon = (rect.x + 26, rect.y + 33)
            pygame.draw.circle(self.screen, info["color"], icon, 13)
            pygame.draw.circle(self.screen, (255, 255, 255), icon, 13, 1)
            self.text(self.screen, info["name"], self.fonts["body"], TEXT,
                      (rect.x + 50, rect.y + 8))
            self.text(self.screen, info["desc"], self.fonts["small"], MUTED,
                      (rect.x + 50, rect.y + 28))
            cost_col = GOLD if self.money >= info["cost"] else BAD
            self.text(self.screen, f"${info['cost']}", self.fonts["body"],
                      cost_col, (rect.right - 30, rect.y + 8),
                      anchor="topright")
            self.text(self.screen, f"[{list(TOWER_TYPES).index(kind) + 1}]",
                      self.fonts["small"], MUTED,
                      (rect.right - 30, rect.y + 32), anchor="topright")

        # wave status box
        box = self.next_wave_rect
        if self.state == "playing":
            if self.wave_active:
                remaining = len(self.spawn_queue) + len(self.enemies)
                pygame.draw.rect(self.screen, PANEL_CARD, box,
                                 border_radius=8)
                self.text(self.screen, f"Wave {self.wave} in progress",
                          self.fonts["body"], TEXT,
                          (box.centerx, box.y + 6), anchor="midtop")
                self.text(self.screen, f"{remaining} enemies remaining",
                          self.fonts["small"], MUTED,
                          (box.centerx, box.y + 28), anchor="midtop")
            else:
                pygame.draw.rect(self.screen, (40, 46, 62), box,
                                 border_radius=8)
                title = ("Start wave 1" if self.wave == 0
                         else f"Next wave in {max(0, int(self.intermission))}s")
                self.text(self.screen, title, self.fonts["body"], GOOD,
                          (box.centerx, box.y + 6), anchor="midtop")
                if self.wave == 0:
                    hint = "Press SPACE"
                else:
                    bonus = 5 + int(min(15, max(0.0, self.intermission)))
                    hint = f"SPACE = +${bonus} bonus"
                self.text(self.screen, hint, self.fonts["small"], MUTED,
                          (box.centerx, box.y + 28), anchor="midtop")

        # selected tower / controls
        y = 536
        if self.selected is not None:
            tower = self.selected
            info = TOWER_TYPES[tower.kind]
            pygame.draw.rect(self.screen, PANEL_CARD, (x, y, 280, 130),
                             border_radius=8)
            self.text(self.screen, f"{info['name']}  Lv {tower.level}/3",
                      self.fonts["body"], TEXT, (x + 14, y + 10))
            self.text(
                self.screen,
                f"Dmg {tower.damage:.0f}   Range {tower.range:.0f}   "
                f"Rate {1 / tower.cooldown:.1f}/s",
                self.fonts["small"], MUTED, (x + 14, y + 34))
            if tower.kind == "cannon":
                self.text(self.screen, f"Splash radius {tower.splash:.0f}",
                          self.fonts["small"], MUTED, (x + 14, y + 52))
            elif tower.kind == "frost":
                self.text(
                    self.screen,
                    f"Slow {int(SLOW_FACTOR * 100)}% for {tower.slow:.1f}s",
                    self.fonts["small"], MUTED, (x + 14, y + 52))
            cost = tower.upgrade_cost
            if cost is None:
                self.text(self.screen, "MAX LEVEL", self.fonts["body"], GOLD,
                          (x + 14, y + 74))
            else:
                col = GOOD if self.money >= cost else BAD
                self.text(self.screen, f"[U] Upgrade  ${cost}",
                          self.fonts["body"], col, (x + 14, y + 74))
            self.text(self.screen, f"[X] Sell  ${tower.sell_value}",
                      self.fonts["body"], MUTED, (x + 14, y + 98))
        else:
            self.text(self.screen, "CONTROLS", self.fonts["h2"], TEXT,
                      (x, y))
            hints = [
                "1 / 2 / 3   select tower",
                "Click grid   build tower",
                "Click tower   inspect it",
                "U upgrade  ·  X sell",
                "SPACE   start wave",
            ]
            for i, line in enumerate(hints):
                self.text(self.screen, line, self.fonts["small"], MUTED,
                          (x, y + 28 + i * 20))

    def draw_message(self):
        if self.message_timer <= 0 or not self.message:
            return
        image = self.fonts["body"].render(self.message, True, TEXT)
        rect = image.get_rect(center=(GRID_W // 2, GRID_H - 34))
        box = rect.inflate(24, 12)
        banner = pygame.Surface(box.size, pygame.SRCALPHA)
        banner.fill((12, 14, 20, 200))
        self.screen.blit(banner, box.topleft)
        self.screen.blit(image, rect)

    def draw_menu(self):
        self.screen.blit(self.overlay, (0, 0))
        cx = WIDTH // 2
        self.text(self.screen, "TOWER DEFENSE", self.fonts["big"], TEXT,
                  (cx, 240), anchor="center")
        self.text(self.screen, "Hold the line for 20 waves",
                  self.fonts["h2"], MUTED, (cx, 300), anchor="center")
        lines = [
            "Build towers on the grass - never on the path",
            "1 / 2 / 3  select a tower     Click a tile to build",
            "U  upgrade     X  sell     SPACE  start next wave early",
            "Survive all 20 waves to win",
        ]
        for i, line in enumerate(lines):
            self.text(self.screen, line, self.fonts["body"], TEXT,
                      (cx, 372 + i * 34), anchor="center")
        self.text(self.screen, "Press ENTER or click to play",
                  self.fonts["h2"], GOOD, (cx, 560), anchor="center")

    def draw_end(self):
        self.screen.blit(self.overlay, (0, 0))
        cx = WIDTH // 2
        if self.state == "win":
            title, color = "VICTORY", GOOD
        else:
            title, color = "DEFEATED", BAD
        self.text(self.screen, title, self.fonts["big"], color,
                  (cx, 260), anchor="center")
        self.text(self.screen, f"Reached wave {self.wave} of {TOTAL_WAVES}",
                  self.fonts["h2"], TEXT, (cx, 330), anchor="center")
        self.text(self.screen, f"Kills: {self.kills}", self.fonts["body"],
                  MUTED, (cx, 368), anchor="center")
        self.text(self.screen, "Press SPACE or click to play again",
                  self.fonts["body"], GOLD, (cx, 470), anchor="center")


def main():
    pygame.init()
    pygame.display.set_caption("Tower Defense")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    game = Game(screen)
    clock = pygame.time.Clock()

    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if not game.handle_event(event):
                running = False
        if not running:
            break
        game.update(dt)
        game.draw()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()

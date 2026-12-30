"""Emberhold. Click to guide the Keeper, launch fireballs and build defenses."""
from pathlib import Path
import asyncio
import json
import math
import os
import random
import sys

import pygame
from pygame.math import Vector2

from emberhold_art import Art, stamp

# ------------------------------------------------------------------ config --
TILE = 48
COLS, ROWS = 20, 15
GRID_W, GRID_H = COLS * TILE, ROWS * TILE
PANEL_W = 320
WIDTH, HEIGHT = GRID_W + PANEL_W, GRID_H
DEFAULT_RESOLUTION = (1920, 1080)
FPS = 60


DURATION = 600
OPENING_DIFFICULTY_SECONDS = 90
BOSS_TIME = 570
BLESSING_DELAY = 0.6
WEB = sys.platform == "emscripten"


def profile_path():
    if WEB:
        return Path("emberhold.profile.v1")
    if sys.platform == "win32":
        root = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return root / "Emberhold" / "profile.json"
    root = Path(os.getenv("XDG_DATA_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".local" / "share"
    return root / "emberhold" / "profile.json"


PROFILE = profile_path()


def read_save(path):
    if WEB:
        import platform
        try:
            value = platform.window.localStorage.getItem(path.name)
        except Exception as error:
            raise OSError("Browser storage unavailable") from error
        if value is None:
            raise FileNotFoundError(path.name)
        return value
    return path.read_text()


def write_save(path, value):
    if WEB:
        import platform
        try:
            platform.window.localStorage.setItem(path.name, value)
        except Exception as error:
            raise OSError("Browser storage unavailable") from error
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(value)
        temp.replace(path)


def write_profile(xp, training):
    write_save(PROFILE, json.dumps({"xp": xp, "training": training}, indent=2))


def load_profile():
    try:
        data = json.loads(read_save(PROFILE))
    except FileNotFoundError:
        data = legacy_profile()
        if data is None:
            return 0, dict.fromkeys(TRAINING, 0)
        migrate = True
    else:
        migrate = False

    if not isinstance(data, dict) or type(data.get("xp")) is not int or data["xp"] < 0:
        raise ValueError("Invalid XP")
    levels = data.get("training")
    if not isinstance(levels, dict):
        raise ValueError("Invalid training")
    training = {stat: levels.get(stat, 0) for stat in TRAINING}
    if any(type(n) is not int or not 0 <= n <= MAX_TRAINING for n in training.values()):
        raise ValueError("Invalid training level")
    if migrate:
        write_profile(data["xp"], training)
    return data["xp"], training


def legacy_profile():
    # Keep XP and purchases from the same installation together.
    if WEB:
        roots = [Path(".")]
    else:
        roots = [Path.home() / ".emberhold"]
        if not getattr(sys, "frozen", False):
            roots.append(Path(__file__).parent)
    for root in roots:
        try:
            xp = int(read_save(root / "emberhold_xp.txt"))
        except FileNotFoundError:
            continue
        try:
            training = json.loads(read_save(root / "emberhold_training.json"))
        except FileNotFoundError:
            training = {}
        return {"xp": xp, "training": training}
    return None


SLOW_FACTOR = 0.45
GOLD = (255, 195, 91)
ICE = (115, 224, 255)
TEXT = (247, 235, 212)
MUTED = (166, 175, 192)
RED = (255, 101, 114)
INK = (17, 18, 30)
draw = pygame.draw

LAYOUTS = ("Twin lanes", "Fork", "Confluence", "Crossroads", "Trident", "Citadel")


def generate_routes(style=None):
    """Build complete routes. Shared tiles may be junctions or crossings."""
    pick = random.randint
    style = style or random.choice(LAYOUTS)
    top, bottom = pick(1, 2), pick(12, 13)
    left, right = pick(2, 4), pick(15, 17)
    mid = pick(6, 8)
    if style == "Twin lanes":
        # Keep the lanes separate until they meet at the Ember.
        paths = [[(0,y),(left,y),(left,bend),(x,bend),(x,y),(right,y),
                  (right,bend),(19,bend),(19,7)]
                 for y,bend,x in [(top,5,pick(8,11)),(bottom,9,pick(8,11))]]
    elif style == "Fork":
        # Both entrances feed both branches. Alternate entrances on each spawn.
        split = pick(7, 9)
        paths = [[(0, entry), (left, entry), (left, 7), (split, 7),
                  (split, branch), (right, branch), (right, 7), (19, 7)]
                 for a, b in [(top, bottom), (bottom, top)]
                 for entry, branch in [(top, a), (bottom, b)]]
    elif style == "Trident":
        # Three approaches join a shared road to the eastern gate.
        join = pick(12, 14)
        paths = [[(0, y), (left, y), (left, bend), (8, bend), (8, y),
                  (join, y), (join, 7), (19, 7)]
                 for y, bend in [(top, 4), (bottom, 10)]]
        bend = random.choice((6, 8))
        paths.append([(0, 7), (6, 7), (6, bend),
                      (10, bend), (10, 7), (join, 7), (19, 7)])
    elif style == "Confluence":
        x = pick(10,12)
        paths = [[(0,y),(left,y),(left,bend),(x,bend),(x,y),(right,y),
                  (right,7),(19,7)] for y,bend in [(top,5),(bottom,9)]]
    elif style == "Crossroads":
        x = pick(6,8)
        paths = [[(0,4),(left,4),(left,10),(right,10),(right,4),(19,4)],
                 [(x,0),(x,top),(right+1,top),(right+1,mid),
                  (left-1,mid),(left-1,bottom),(19,bottom),(19,4)]]
    elif style == "Citadel":
        # Opposing pairs spiral in from all four edges.
        x = pick(9,10)
        west = [(0,top),(x-3,top),(x-3,5),(left,5),(left,7),(x,7)]
        north = [(right,0),(right,5),(x+3,5),(x+3,top),(x,top),(x,7)]
        paths = [west, north] + [[(2*x-a,14-b) for a,b in path]
                                 for path in (west,north)]
        paths[2][0] = (19,14-top)
    else:
        raise ValueError(style)
    if len({path[0] for path in paths}) < 2:
        raise ValueError(f"{style} requires at least two entrances")
    if len({path[-1] for path in paths}) != 1:
        raise ValueError(f"{style} requires one shared Ember")
    flip_x, flip_y = random.getrandbits(1), random.getrandbits(1)
    return style, [[(19-x if flip_x else x, 14-y if flip_y else y)
                    for x,y in path] for path in paths]


def route_length(route):
    return sum(a.distance_to(b) for a, b in zip(route, route[1:]))


def tile_center(tile):
    return Vector2(tile[0] * TILE + TILE / 2, tile[1] * TILE + TILE / 2)


def build_path_tiles(points):
    tiles = set()
    for (c1, r1), (c2, r2) in zip(points, points[1:]):
        if c1 == c2:
            step = 1 if r2 >= r1 else -1
            for r in range(r1, r2 + step, step):
                tiles.add((c1, r))
        else:
            step = 1 if c2 >= c1 else -1
            for c in range(c1, c2 + step, step):
                tiles.add((c, r1))
    return tiles




ENEMY_TYPES = {
    "grunt": dict(hp=55, speed=62, reward=4, radius=11,
                  color=(145, 98, 200), escape=1),
    "runner": dict(hp=40, speed=108, reward=6, radius=9,
                   color=(240, 112, 80), escape=1),
    "tank": dict(hp=230, speed=40, reward=14, radius=14,
                 color=(200, 95, 95), escape=2),
    "wing": dict(hp=70, speed=145, reward=6, radius=12,
                 color=(221, 80, 148), escape=1),
    "brute": dict(hp=390, speed=55, reward=14, radius=17,
                  color=(206, 80, 65), escape=3),
    "boss": dict(hp=44000, speed=72, reward=130, radius=22,
                 color=(195, 120, 255), escape=20),
}

TOWER_TYPES = {
    "turret": dict(name="Sunspire", cost=50, damage=8, range=118, cooldown=0.35,
                   proj_speed=540, splash=0, slow=0,
                   color=GOLD, desc="Rapid single target"),
    "cannon": dict(name="Emberforge", cost=100, damage=46, range=138, cooldown=1.15,
                   proj_speed=340, splash=60, slow=0,
                   color=(255, 150, 80), desc="Splash damage"),
    "frost": dict(name="Winterheart", cost=75, damage=5, range=112, cooldown=0.55,
                  proj_speed=430, splash=0, slow=1.6,
                  color=ICE, desc="Slows enemies"),
}


# ------------------------------------------------------------------ entities
class Enemy(pygame.sprite.Sprite):
    def __init__(self, kind, elapsed, route):
        super().__init__()
        stats = ENEMY_TYPES[kind]
        self.kind = kind
        progress = elapsed / DURATION
        scale = 1
        if kind != "boss":
            # Keep the first blessing accessible, then ramp up as powers accumulate.
            ramp = min(1, max(0, elapsed - OPENING_DIFFICULTY_SECONDS) / 90)
            scale = 1 + 2.6 * min(1, progress * 5) + 33 * progress ** 1.7
            scale *= 1 + .55 * ramp + .55 * progress
        self.max_hp = self.hp = stats["hp"] * scale
        self.base_speed = stats["speed"] * (1 + 0.6 * progress)
        self.reward = stats["reward"] // 2
        self.radius = stats["radius"]
        self.color = stats["color"]
        self.route_length = route_length(route)
        if kind == "boss":
            self.base_speed = self.route_length / 30
        else:
            # Short lanes still need enough time for a player to respond.
            self.base_speed *= max(.55, min(1.15, self.route_length / (48*TILE)))
        self.escape_cost = stats["escape"]

        self.route = route
        self.pos = Vector2(self.route[0])
        self.wp_index = 1
        self.distance_traveled = 0.0
        self.slow_timer = 0.0
        self.slow_factor = 1.0
        self.blade_ready = 0
        self.escaped = False

        self.image = pygame.Surface((2, 2))
        self.rect = self.image.get_rect(
            center=(int(self.pos.x), int(self.pos.y)))

    @property
    def remaining(self):
        return self.route_length - self.distance_traveled

    def apply_slow(self, duration, factor):
        if self.kind in ("wing", "boss"):
            return
        if duration > self.slow_timer or factor < self.slow_factor:
            self.slow_timer = max(self.slow_timer, duration)
            self.slow_factor = min(self.slow_factor, factor)

    def update(self, dt):
        if self.slow_timer > 0:
            self.slow_timer = max(0.0, self.slow_timer - dt)
        factor = self.slow_factor if self.slow_timer > 0 else 1.0

        remaining = self.base_speed * factor * dt
        while remaining > 0 and self.wp_index < len(self.route):
            target = self.route[self.wp_index]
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
        if self.wp_index >= len(self.route):
            self.escaped = True
        self.rect.center = (int(self.pos.x), int(self.pos.y))


class Projectile(pygame.sprite.Sprite):
    def __init__(self, pos, target, speed, damage, color, splash=0, slow=0, source=None):
        super().__init__()
        self.pos = Vector2(pos)
        self.source = source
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
    """Visual impact, independent of combat damage."""

    def __init__(self, pos, radius, color, duration=0.35, kind=None):
        self.kind = kind
        self.pos = Vector2(pos)
        self.radius = radius
        self.color = color
        self.duration = duration
        self.time = duration

    def update(self, dt):
        self.time -= dt


class Tower:
    def __init__(self, kind, tile, buffs):
        self.buffs = buffs
        self.kind = kind
        self.tile = tile
        self.level = 1
        self.cool = 0.0
        self.angle = -math.pi / 2
        self.pos = tile_center(tile)

    @property
    def damage(self):
        return (TOWER_TYPES[self.kind]["damage"] * (1.5 ** (self.level - 1))) * self.buffs["damage"]

    @property
    def range(self):
        return (TOWER_TYPES[self.kind]["range"] + (self.level - 1) * 14) + self.buffs["range"]

    @property
    def cooldown(self):
        return (TOWER_TYPES[self.kind]["cooldown"] * (0.92 ** (self.level - 1))) / self.buffs["cooldown"]

    @property
    def splash(self):
        base = TOWER_TYPES[self.kind]["splash"]
        return (base and base + (self.level - 1) * 6) + self.buffs["splash"]

    @property
    def slow(self):
        base = TOWER_TYPES[self.kind]["slow"]
        return (base and base + (self.level - 1) * 0.2) + self.buffs["slow"]

    @property
    def color(self):
        return TOWER_TYPES[self.kind]["color"]

    @property
    def upgrade_cost(self):
        if self.level >= 3:
            return None
        return int(TOWER_TYPES[self.kind]["cost"] * 0.8 * self.level)

    def find_target(self, enemies):
        """Prioritize the boss, then the shortest distance to the Ember."""
        best = None
        closest = math.inf
        for enemy in enemies:
            if enemy.hp <= 0 or enemy.escaped:
                continue
            if self.pos.distance_to(enemy.pos) <= self.range + enemy.radius:
                if enemy.kind == "boss":
                    return enemy
                if enemy.remaining < closest:
                    closest = enemy.remaining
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
            self.damage, self.color, self.splash, self.slow, self.kind))


# ---------------------------------------------------------------------- game
WISP = dict(name="Keeper", color=(255, 117, 69), damage=20, range=157,
            cooldown=.65, splash=0, slow=0)
MAX_TRAINING = 10
TRAINING = {
    "damage": ("Fireball damage", 6, "per hit"),
    "cooldown": ("Attack speed", .25, "shots/s"),
    "range": ("Attack range", 15, "px"),
    "slow": ("Slow duration", .25, "s"),
    "splash": ("Blast radius", 9, "px"),
}
UNITS = {**TOWER_TYPES, "wisp": WISP}
TRAITS = {
    "damage": ("Damage", .8, "+80% base damage"),
    "cooldown": ("Attack speed", .7, "+70% base fire rate"),
    "range": ("Reach", 65, "+65 px attack range"),
    "splash": ("Blast radius", 55, "+55 px splash radius"),
    "slow": ("Chill", 2, "+2 s slow on hit"),
}

# Each rank replaces the previous one. These attacks never use permanent XP.
POWERS = {
    "orbit": ("Sun blades", GOLD, [
        "3 blades circle the Keeper", "5 blades spin faster",
        "7 blades deal double damage", "A second ring spins in reverse"]),
    "arc": ("Storm link", (192, 154, 255), [
        "Lightning jumps to 4 foes", "Chain through 7 foes",
        "Double the bolt damage", "Bolts strike twice as often"]),
    "nova": ("Winter pulse", ICE, [
        "Blast and chill nearby foes", "Wider, stronger pulses",
        "Pulse twice as often", "Shatter chilled foes for 3x"]),
    "meteor": ("Starfall", (255, 130, 77), [
        "Bombard the largest pack", "Larger blasts hit harder",
        "Double the impact damage", "Meteors fall twice as often"]),
    "hunt": ("Soul seekers", (113, 241, 178), [
        "2 spirits hunt the leaders", "Send 4 spirits per volley",
        "Spirits explode on impact", "8 spirits swarm the road"]),
}
POWER_LIMIT = 3
STAT_LIMITS = {"damage": math.inf, "cooldown": 8, "range": 360, "slow": 5, "splash": 180}


def sound_effects():
    from array import array
    if not pygame.mixer.get_init():
        return {}
    rate, fmt, channels = pygame.mixer.get_init()
    if fmt != -16:
        return {}
    sounds = {}
    for key, start, end, duration in [
        ("fire", 420, 75, .12), ("build", 180, 680, .18),
        ("blessing", 440, 1320, .35), ("hurt", 150, 40, .25),
        ("boss", 95, 29, 1.2), ("won", 330, 990, .9), ("lost", 260, 38, .95),
        ("blast", 120, 35, .14)
    ]:
        samples = array("h")
        for i in range(int(rate * duration)):
            t = i / rate
            phase = math.tau * t * (start + (end-start)*t/(2*duration))
            volume = min(1, t*250) * (1-t/duration)**2
            sample = int(4500 * volume * (math.sin(phase)+.3*math.sin(phase*2.03)))
            samples.extend([sample]*channels)
        sounds[key] = pygame.mixer.Sound(buffer=samples)
    return sounds


class Game:
    def play(self, name):
        if not self.muted and name in self.sounds:
            sound = self.sounds[name]
            if not sound.get_num_channels():
                sound.play()


    def apply_hit(self, pos, primary, projectile):
        if projectile.splash:
            self.play("blast")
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
                armor = primary.kind in ("tank", "brute") and projectile.source == "turret"
                primary.hp -= projectile.damage * (.35 if armor else 1)
                if projectile.slow:
                    primary.apply_slow(projectile.slow, SLOW_FACTOR)
            self.effects.append(Effect(pos, 10, projectile.color, 0.2))

    def __init__(self, screen):
        self.screen = screen
        self.art = Art()
        self.mouse_pos = (-1, -1)
        self.fonts = {}
        self.sounds = sound_effects()
        self.muted = False
        self.cards = [pygame.Rect(142+i*340, 210, 316, 310) for i in range(3)]
        self.buttons = [pygame.Rect(976, 238 + i * 75, 288, 68) for i in range(3)]
        art = pygame.image.load(str(Path(__file__).parent / "assets/emberhold_title.png")).convert()
        self.cover = pygame.transform.smoothscale(art, (WIDTH, HEIGHT))
        self.logo = pygame.font.SysFont("dejavuserif,georgia", 65, bold=True)
        self.story_action = pygame.Rect(94, 470, 496, 60)
        self.story_back = pygame.Rect(88, 548, 190, 45)
        self.action_box = pygame.Rect(976, 628, 288, 54)
        self.reset()
        self.open_menu()

    @property
    def available(self):
        spent = sum(50*n*(n+1)//2 for n in self.training.values())
        return max(0, self.legacy + self.earned - spent)

    @property
    def next_cost(self):
        return min((50 * (level + 1) for level in self.training.values()
                    if level < MAX_TRAINING), default=None)

    def training_hint(self):
        if self.training_error:
            return "Cannot read profile"
        cost = self.next_cost
        if cost is None:
            return "Keeper fully trained"
        if self.available >= cost:
            return "Permanent upgrade available"
        return f"{cost - self.available} more XP for your next upgrade"

    def story_input(self, key, click, event):
        back = key == pygame.K_ESCAPE or (click and self.story_back.collidepoint(event.pos))
        advance = key == pygame.K_RETURN or (click and self.story_action.collidepoint(event.pos))
        if not (back or advance):
            return
        if not self.saved:
            self.save()
            if not self.saved:
                return
        self.open_menu("title" if back else "training")

    def draw_story(self):
        s = self.screen
        s.blit(self.cover, (0, 0))
        draw.rect(s, (10, 28, 35), (54, 100, 588, 520), border_radius=18)
        title = {"lost": "The Ember fell. Your spirit survived.",
                 "won": "The Devourer has fallen.",
                 "retired": "The Keeper returns."}[self.state]
        seconds = int(self.elapsed)
        self.label(f"{self.style.upper()}     /     {seconds//60}:{seconds%60:02}", 94, 148, 23, GOLD)
        self.label(title, 92, 192, 36 if self.state == "lost" else 44)
        self.label(f"+{self.earned:,} XP", 92, 262, 58, ICE)
        self.label(f"{self.available:,} XP available for training", 94, 321, 26)
        if not self.saved:
            self.label("XP save failed. Press Enter to save again.", 94, 393, 23, RED)
        else:
            self.label(self.training_hint(), 94, 381, 25, GOLD)
            if self.next_cost is not None:
                draw.rect(s, (43, 69, 74), (94, 416, 496, 6), border_radius=3)
                width = int(496 * min(1, self.available/self.next_cost))
                draw.rect(s, GOLD, (94, 416, width, 6), border_radius=3)
        action = "Train your Keeper" if self.available >= (self.next_cost or math.inf) else "View training"
        if not self.saved:
            action = "Save XP"
        draw.rect(s, GOLD, self.story_action, border_radius=9)
        self.label(action, 116, 491, 28, INK)
        self.label("ENTER", 503, 494, 21, INK)
        self.label("Esc    Main menu", 94, 562, 22, MUTED)

    def purchase(self, stat):
        level = self.training[stat]
        if self.training_error or level >= MAX_TRAINING or self.available < 50*(level+1):
            return
        updated = dict(self.training)
        updated[stat] += 1
        try:
            write_profile(self.legacy + self.earned, updated)
        except OSError:
            self.menu_error = "Could not save upgrade"
            return
        self.training = updated
        self.menu_error = ""
        self.play("build")

    def open_menu(self, page="title"):
        self.state = page
        self.choice = 0
        self.menu_error = ""
        if page == "title":
            self.menu_boxes = [pygame.Rect(85, 276+i*76, 378, 60) for i in range(3)]
        else:
            self.choice = next((i for i, stat in enumerate(TRAINING)
                                if self.training[stat] < MAX_TRAINING
                                and 50*(self.training[stat]+1) <= self.available), 0)
            self.menu_boxes = [pygame.Rect(62, 162+i*82, 610, 72) for i in range(5)]
            self.menu_boxes.append(pygame.Rect(62, 594, 188, 50))

    def menu_input(self, event, key, click):
        if key == pygame.K_ESCAPE:
            self.open_menu()
        elif key in (pygame.K_UP, pygame.K_DOWN):
            self.choice = (self.choice + (1 if key == pygame.K_DOWN else -1)) % len(self.menu_boxes)
        elif click or event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self.menu_boxes):
                if rect.collidepoint(event.pos):
                    self.choice = i
                    break
            else:
                return True
        if click or (key == pygame.K_RETURN and not getattr(event, "repeat", False)):
            if self.state == "title":
                if self.choice == 0:
                    self.reset()
                elif self.choice == 1:
                    self.open_menu("training")
                else:
                    return False
            elif self.choice == len(TRAINING):
                self.open_menu()
            else:
                self.purchase(list(TRAINING)[self.choice])
        return True

    def draw_menu(self):
        s = self.screen
        s.blit(self.cover, (0, 0))
        title = self.state == "title"
        if title:
            word = self.logo.render("EMBERHOLD", True, TEXT)
            s.blit(word, (80, 107))
            draw.line(s, GOLD, (85, 207), (459, 207), 2)
            self.label("DEFEAT THE DEVOURER", 87, 225, 22, GOLD)
            self.label(f"{self.available:,} XP available", 88, 526, 27, ICE)
            self.label(self.training_hint(), 88, 558, 22, GOLD)
        else:
            self.label("Keeper training", 62, 53, 56, TEXT)
            self.label(f"{self.available:,} XP", 588, 77, 32, ICE, True)
            self.label("Permanent fireball upgrades   /   Select a row to purchase", 64, 115, 23, GOLD)
        for i, box in enumerate(self.menu_boxes):
            active = self.choice == i
            draw.rect(s, (51, 44, 37) if active else (13, 30, 39), box, border_radius=9)
            draw.rect(s, GOLD if active else (68, 98, 102), box, 2 if active else 1, 9)
            if title or i == len(TRAINING):
                name = ("Start run", "Keeper training", "Quit")[i] if title else "Back"
                self.label(name, box.x+22, box.centery-11, 31, GOLD if active else TEXT)
                if active:
                    self.label(">", box.right-30, box.centery, 32, GOLD, True)
                continue
            stat = list(TRAINING)[i]
            name, step, unit = TRAINING[stat]
            n = self.training[stat]
            cost = 50*(n+1)
            base = 1/WISP[stat] if stat == "cooldown" else WISP[stat]
            value = base + step*n
            def fmt(v):
                return f"{v:.2f}".rstrip("0").rstrip(".")
            preview = fmt(value)
            if n < MAX_TRAINING:
                preview += "  >  " + fmt(value+step)
            self.label(name, box.x+20, box.y+12, 27)
            self.label(preview+" "+unit, box.x+20, box.y+42, 21, ICE)
            for j in range(MAX_TRAINING):
                draw.rect(s, GOLD if j<n else (63, 81, 87),
                          (box.x+262+j*17, box.y+29, 13, 14), border_radius=2)
            price = "MAX" if n == MAX_TRAINING else f"{cost} XP"
            self.label(price, box.right-80, box.centery, 26, GOLD if self.available >= cost else MUTED, True)
        error = "Cannot read profile" if self.training_error else self.menu_error
        self.label(error or "Up / Down to select     Enter to confirm     M for sound", 66, 672, 21, RED if error else TEXT)

    def reset(self):
        try:
            self.legacy, self.training = load_profile()
            self.training_error = False
        except (ValueError, OSError):
            self.legacy = 0
            self.training = dict.fromkeys(TRAINING, 0)
            self.training_error = True
        self.style, paths = generate_routes()
        self.path = set().union(*(build_path_tiles(path) for path in paths))
        self.routes = [list(map(tile_center, path)) for path in paths]
        self.entries = [tile_center(tile) for tile in dict.fromkeys(path[0] for path in paths)]
        self.gate = self.routes[0][-1]
        self.spawn_count = 0
        self.art.terrain((GRID_W, GRID_H), TILE, self.routes, self.path)
        self.buffs = {k: dict(damage=1, cooldown=1, range=0,
                              splash=0, slow=0) for k in UNITS}
        spirit = self.buffs["wisp"]
        for stat in ("range", "slow", "splash"):
            spirit[stat] = self.training[stat] * TRAINING[stat][1]
        spirit["cooldown"] += self.training["cooldown"] * TRAINING["cooldown"][1] * WISP["cooldown"]
        self.fire_timer = 0
        self.powers = {}
        self.next_cast = {}
        self.bolts = []
        self.meteors = []
        self.options = []
        self.blessing_counts = {}
        self.blessing_ready_at = 0
        self.state = "playing"
        self.elapsed = self.spawn = self.animation = 0
        self.lives = 10
        self.gold = 225
        self.xp = self.earned = self.level = 0
        self.wisp = Vector2(480, 360)
        if self.wisp.distance_to(self.gate) < TILE:
            self.wisp.y -= TILE * 1.5
        self.goal = self.wisp.copy()
        self.trail = []
        self.pending = self.build = self.boss = None
        self.enemies = pygame.sprite.Group()
        self.projectiles = pygame.sprite.Group()
        self.towers = {}
        self.effects = []
        self.notice = ""
        self.saved = True

    def save(self):
        if self.earned:
            try:
                if self.training_error:
                    raise OSError("Cannot overwrite unreadable profile")
                write_profile(self.legacy + self.earned, self.training)
                self.saved = True
            except OSError:
                self.saved = False

    @property
    def needed(self):
        return 1 + self.level * 4 + max(0, self.level - 7) * 7

    def summon(self):
        # Stretch the old 1:30–10:00 difficulty curve across the full siege.
        t = OPENING_DIFFICULTY_SECONDS + self.elapsed * (1 - OPENING_DIFFICULTY_SECONDS / DURATION)
        kinds = ["grunt", "runner", "tank", "wing", "brute"]
        # Shift the mix towards heavy enemies after the opening minute.
        pressure = max(0, min(1, (self.elapsed - 60) / 240))
        kind = random.choices(kinds, [40 - 12*pressure, 23, 13 + 4*pressure, 16, 8 + 8*pressure])[0]
        route = self.routes[self.spawn_count % len(self.routes)]
        self.spawn_count += 1
        self.enemies.add(Enemy(kind, t, route))
        self.spawn += 1 / (1.05 + 3.2 * t / DURATION)

    def travel(self, dt):
        self.wisp.move_towards_ip(self.goal, 365 * dt)
        self.trail.append(self.wisp.copy())
        self.trail = self.trail[-14:]
        if self.pending and self.wisp == self.goal:
            kind, tile = self.pending
            if kind == "upgrade":
                tower = self.towers[tile]
                cost = tower.upgrade_cost
                tower.level += 1
            else:
                tower = Tower(kind, tile, self.buffs[kind])
                cost = TOWER_TYPES[kind]["cost"]
                self.towers[tile] = tower
            self.gold -= cost
            self.play("build")
            self.effects.append(Effect(self.goal, 35, tower.color))
            if kind != "upgrade":
                # Step aside after construction, but stay at a right-click destination.
                self.goal = tower.pos + (24 if tower.pos.x < GRID_W/2 else -24,
                                         24 if tower.pos.y < GRID_H/2 else -24)
            self.pending = None
            self.notice = ""

    @property
    def fire_damage(self):
        return (WISP["damage"] + self.training["damage"] * TRAINING["damage"][1]) * self.buffs["wisp"]["damage"]

    def roll_blessings(self):
        # The opening kill always offers three different weapons. Later rolls
        # reserve a slot for a weapon already owned and one for a regular stat.
        new = [(k, "power") for k in POWERS if k not in self.powers]
        if not self.powers:
            return random.sample(new, 3)
        if len(self.powers) >= POWER_LIMIT:
            new = []
        upgrades = [(k, "power") for k, n in self.powers.items() if n < len(POWERS[k][2])]
        stats = [(kind, stat) for kind, unit in UNITS.items() for stat in TRAITS
                 if (kind == "wisp" or unit[stat]) and self.buffs[kind][stat] < STAT_LIMITS[stat]]
        picks = [random.choice(stats)]
        if upgrades and (self.level < 4 or random.random() < .72):
            picks.append(random.choice(upgrades))
        if new and (not upgrades or random.random() < .65):
            picks.append(random.choice(new))
        pool = [item for item in stats + new + upgrades if item not in picks]
        picks.extend(random.sample(pool, 3-len(picks)))
        random.shuffle(picks)
        return picks

    def blades(self):
        rank = self.powers.get("orbit", 0)
        if not rank:
            return
        count = min(7, 1 + rank*2)
        rings = [(82, 2.8 if rank == 1 else 4.2)]
        if rank == 4:
            rings.append((143, -3.2))
        for radius, speed in rings:
            for i in range(count):
                angle = self.elapsed*speed + i*math.tau/count
                yield self.wisp + Vector2(radius, 0).rotate_rad(angle), angle

    def attack_powers(self, dt):
        self.bolts = [(path, life-dt) for path, life in self.bolts if life > dt]
        for pos, delay, damage, radius in self.meteors:
            if delay <= dt:
                self.play("blast")
                self.effects.append(Effect(pos, radius, POWERS["meteor"][1], .45, "meteor"))
                for e in self.enemies:
                    if not e.escaped and e.pos.distance_to(pos) <= radius+e.radius:
                        e.hp -= damage
        self.meteors = [(p, d-dt, hit, r) for p,d,hit,r in self.meteors if d > dt]
        for kind, rank in self.powers.items():
            color = POWERS[kind][1]
            if kind == "orbit":
                centers = list(self.blades())
                for e in self.enemies:
                    if e.escaped or e.hp <= 0 or self.elapsed < e.blade_ready:
                        continue
                    if any(e.pos.distance_to(p) <= 17+e.radius for p, _ in centers):
                        e.hp -= 145 if rank < 3 else 290
                        e.blade_ready = self.elapsed + .32
                        self.effects.append(Effect(e.pos, 15, color, .15))
                continue
            if self.elapsed < self.next_cast[kind]:
                continue
            foes = [e for e in self.enemies if not e.escaped and e.hp > 0]
            if not foes:
                continue
            if kind == "arc":
                path = [self.wisp.copy()]
                for i in range(4 if rank == 1 else 7):
                    target = min(foes, key=lambda e: path[-1].distance_squared_to(e.pos), default=None)
                    if not target or target.pos.distance_to(path[-1]) > (310 if i == 0 else 175):
                        break
                    path.append(target.pos.copy())
                    target.hp -= 130 if rank < 3 else 260
                    foes.remove(target)
                if len(path) == 1:
                    continue
                self.bolts.append((path, .19))
                cooldown = .6 if rank == 4 else 1.2
            elif kind == "nova":
                radius = 145 if rank == 1 else 215
                targets = [e for e in foes if e.pos.distance_to(self.wisp) <= radius+e.radius]
                if not targets:
                    continue
                for e in targets:
                    damage = 135 if rank == 1 else 210
                    e.hp -= damage * (3 if rank == 4 and e.slow_timer > 0 else 1)
                    e.apply_slow(1.6, SLOW_FACTOR)
                self.effects.append(Effect(self.wisp, radius, color, .45, "nova"))
                cooldown = 1.15 if rank >= 3 else 2.3
            elif kind == "meteor":
                radius = 100 if rank == 1 else 145
                target = max(foes, key=lambda e: sum(
                    e.pos.distance_squared_to(other.pos) <= radius**2 for other in foes))
                self.meteors.append((target.pos.copy(), .32, (420, 560, 1120, 1120)[rank-1], radius))
                cooldown = 1.4 if rank == 4 else 2.8
            elif kind == "hunt":
                foes.sort(key=lambda e: e.remaining)
                for i in range((2, 4, 4, 8)[rank-1]):
                    origin = self.wisp + Vector2(26, 0).rotate(i*137)
                    self.projectiles.add(Projectile(origin, foes[i % len(foes)], 830,
                        185, color, 65 if rank >= 3 else 0, source=kind))
                cooldown = 1.55
            self.next_cast[kind] = self.elapsed + cooldown

    def fire(self, dt):
        self.fire_timer -= dt
        if self.fire_timer > 0:
            return
        buffs = self.buffs["wisp"]
        target = min((e for e in self.enemies if not e.escaped),
                     key=lambda e: self.wisp.distance_squared_to(e.pos), default=None)
        if target and self.wisp.distance_to(target.pos) <= WISP["range"] + buffs["range"]:
            self.fire_timer = WISP["cooldown"] / buffs["cooldown"]
            self.projectiles.add(Projectile(self.wisp, target, 485,
                self.fire_damage, WISP["color"],
                buffs["splash"], buffs["slow"], "wisp"))
            self.play("fire")

    def update(self, dt):
        self.animation += dt
        if self.state != "playing":
            return
        self.travel(dt)
        for effect in self.effects:
            effect.update(dt)
        self.effects = [e for e in self.effects if e.time > 0]
        self.elapsed += dt
        self.spawn -= dt
        if self.elapsed < DURATION and self.spawn <= 0:
            self.summon()
        if self.elapsed >= BOSS_TIME and self.boss is None:
            self.boss = Enemy("boss", self.elapsed, max(self.routes, key=route_length))
            self.play("boss")
            self.enemies.add(self.boss)
        self.enemies.update(dt)
        self.fire(dt)
        self.attack_powers(dt)
        for tower in self.towers.values():
            tower.update(dt, self)
        self.projectiles.update(dt, self)
        for enemy in self.enemies.sprites():
            if enemy.escaped:
                self.play("hurt")
                self.lives = max(0, self.lives - enemy.escape_cost)
            elif enemy.hp <= 0:
                self.gold += enemy.reward
                self.xp += 1
                self.earned += 1
                self.effects.append(Effect(enemy.pos, 22, enemy.color))
            else:
                continue
            enemy.kill()
        if not self.lives:
            self.state = "lost"
        elif self.elapsed >= DURATION and self.boss.hp <= 0:
            self.state = "won"
        elif self.xp >= self.needed:
            self.options = self.roll_blessings()
            self.blessing_ready_at = self.animation + BLESSING_DELAY
            self.state = "blessing"
        if self.state in ("lost", "won", "blessing"):
            self.play(self.state)
            self.save()

    def choose(self, index):
        if self.state == "blessing":
            kind, stat = self.options[index]
            if stat == "power":
                self.powers[kind] = self.powers.get(kind, 0) + 1
                self.next_cast[kind] = self.elapsed
            else:
                self.buffs[kind][stat] += TRAITS[stat][1]
                key = (kind, stat)
                self.blessing_counts[key] = self.blessing_counts.get(key, 0) + 1
            self.xp -= self.needed
            self.level += 1
            self.state = "playing"
        else:
            self.build = list(TOWER_TYPES)[index]
            self.notice = ""

    def command(self, pos):
        tile = pos[0] // TILE, pos[1] // TILE
        self.notice = ""
        if self.build and (tile in self.towers or tile in self.path):
            self.build = None
        if self.build:
            if self.gold < TOWER_TYPES[self.build]["cost"]:
                self.notice = "Need more sparks"
                return
            self.pending = self.build, tile
            self.goal = tile_center(tile)
            self.build = None
            return
        self.pending = None
        self.goal = Vector2(pos)

    def request_upgrade(self, tower):
        self.build = None
        self.pending = None
        self.goal = tower.pos.copy()
        cost = tower.upgrade_cost
        if cost is None:
            self.notice = "Fully upgraded"
        elif cost > self.gold:
            self.notice = f"Need {cost-self.gold} more sparks"
        else:
            self.notice = ""
            self.pending = "upgrade", tower.tile

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.save()
            return False
        key = event.key if event.type == pygame.KEYDOWN else None
        if key == pygame.K_m:
            self.muted = not self.muted
        click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
        if self.state in ("title", "training"):
            return self.menu_input(event, key, click)
        if self.state in ("lost", "won", "retired"):
            self.story_input(key, click, event)
            return True
        if key == pygame.K_q and self.state == "paused":
            self.save()
            self.state = "retired"
            return True
        if (key == pygame.K_ESCAPE or (click and self.action_box.collidepoint(event.pos))) and self.state in ("playing", "paused"):
            self.state = "paused" if self.state == "playing" else "playing"
        if self.state == "paused":
            return True
        if self.state == "blessing" and self.animation < self.blessing_ready_at:
            return True
        for i, button in enumerate(self.cards if self.state == "blessing" else self.buttons):
            if key == pygame.K_1 + i or (click and button.collidepoint(event.pos)):
                self.choose(i)
                return True
        if self.state == "blessing":
            return True
        right_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 3
        if right_click and self.build and event.pos[0] < GRID_W:
            self.build = None
            self.command(event.pos)
        elif right_click:
            x, y = event.pos
            tower = self.towers.get((x // TILE, y // TILE))
            if tower:
                self.request_upgrade(tower)
            elif x < GRID_W:
                self.command(event.pos)
            else:
                self.pending = self.build = None
                self.notice = ""
        elif click and event.pos[0] < GRID_W:
            self.command(event.pos)
        return True

    def label(self, msg, x, y, size=22, color=TEXT, center=False):
        if size not in self.fonts:
            self.fonts[size] = pygame.font.Font(None,size)
        image = self.fonts[size].render(msg,True,color)
        self.screen.blit(image,image.get_rect(center=(x,y)) if center else (x,y))

    def draw(self):
        if self.state in ("lost", "won", "retired"):
            self.draw_story()
            return
        if self.state in ("title", "training"):
            self.draw_menu()
            return
        s = self.screen
        s.fill(INK)
        self.art.landscape(s, self.towers, self.elapsed)
        s.set_clip((0,0,GRID_W,GRID_H))
        for entry in self.entries:
            self.art.shrine(s, entry, self.elapsed, False)
        self.art.shrine(s, self.gate, self.elapsed, True)
        if self.build or self.state == "paused":
            s.blit(self.art.arrows, (0,0))
        if self.state == "paused":
            draw.circle(s, ICE, self.wisp, WISP["range"] + self.buffs["wisp"]["range"], 1)
        mouse = self.mouse_pos
        if self.build and 0 <= mouse[0] < GRID_W:
            tile = mouse[0]//TILE, mouse[1]//TILE
            stats = TOWER_TYPES[self.build]
            color = RED if tile in self.path or tile in self.towers else stats["color"]
            draw.circle(s,color,tile_center(tile),stats["range"]+self.buffs[self.build]["range"],1)
            marker = pygame.Rect(0,0,TILE-2,TILE-2)
            marker.center = tile_center(tile)
            draw.rect(s,color,marker,2,8)
            if tile not in self.path and tile not in self.towers:
                self.art.tower(s, self.build, tile_center(tile), 1, self.elapsed)
        for tower in self.towers.values():
            self.art.tower(s, tower.kind, tower.pos, tower.level, self.elapsed)
        for effect in self.effects:
            self.art.impact(s, effect)
        for enemy in self.enemies:
            self.art.enemy(s, enemy, self.elapsed)
        self.art.powers(s, self)
        for shot in self.projectiles:
            self.art.projectile(s, shot)
        if self.goal != self.wisp:
            draw.circle(s,GOLD,self.goal,18 if self.pending else 7,2)
        self.art.keeper(s, self.wisp, self.trail, self.elapsed)
        if self.boss and self.boss.hp>0:
            draw.rect(s,INK,(265,10,430,45),border_radius=10)
            self.label("THE DEVOURER",480,27,22,RED,True)
            draw.rect(s,RED,(280,40,400*self.boss.hp/self.boss.max_hp,6))
        s.set_clip(None)
        self.panel()

    def blessings(self):
        s = self.screen
        shade = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        shade.fill((7, 7, 19, 215))
        s.blit(shade, (0, 0))
        self.label(f"LEVEL  {self.level+2}", 640, 115, 26, GOLD, True)
        self.label("Choose a blessing", 640, 158, 52, TEXT, True)
        delay = self.blessing_ready_at - self.animation
        for i, (kind, stat) in enumerate(self.options):
            if stat == "power":
                name, color, descriptions = POWERS[kind]
                rank = self.powers.get(kind, 0)
                heading = "NEW POWER" if not rank else f"RANK {rank+1}"
                detail = descriptions[rank]
                if not rank:
                    preview = f"Uses slot {len(self.powers)+1} of {POWER_LIMIT}"
                else:
                    preview = "Final form" if rank == 3 else "Power upgrade"
            else:
                unit = UNITS[kind]
                heading = "FIREBALL" if kind == "wisp" else f"ALL {unit['name'].upper()}S"
                color = unit["color"]
                name, gain, detail = TRAITS[stat]
                value = self.buffs[kind][stat]
                if stat in ("damage", "cooldown"):
                    preview = f"{value:.2f}x   >   {value+gain:.2f}x"
                else:
                    value += unit[stat]
                    preview = f"{value:g}   >   {value+gain:g}"
            rect = self.cards[i]
            hover = delay <= 0 and rect.collidepoint(self.mouse_pos)
            box = rect.move(0, -6 if hover else 0)
            x, y = box.centerx, box.y
            draw.rect(s, (43,42,60) if hover else (26,27,43), box, border_radius=18)
            draw.rect(s, color, box, 4 if hover else 2, border_radius=18)
            draw.rect(s, color, (x-129,y+20,32,32), border_radius=9)
            self.label(str(i+1),x-113,y+36,25,INK,True)
            self.label(heading,x,y+37,23,color,True)
            center = Vector2(x,y+110)
            draw.circle(s,INK,center,44)
            draw.circle(s,color,center,44,1)
            if kind in TOWER_TYPES:
                stamp(s, self.art.tower_icons[kind], center)
            elif kind in self.art.power_icons:
                stamp(s, self.art.power_icons[kind], center)
            elif kind == "meteor":
                for dx in (-10,0,10):
                    draw.line(s, color, center+(dx-10,12), center+(dx+14,-23), 4)
                draw.circle(s,GOLD,center+(-10,12),14)
            elif stat == "damage" or kind == "arc":
                draw.polygon(s,color,[center+d for d in [(9,-32),(-19,4),(-3,4),(-9,32),(20,-6),(4,-6)]])
            elif stat == "cooldown":
                for dx in (-17,0,17):
                    draw.lines(s,color,False,[center+(dx-6,-17),center+(dx+6,0),center+(dx-6,17)],5)
            elif stat == "slow" or kind == "nova":
                for angle in range(0,360,60):
                    d = Vector2(30,0).rotate(angle)
                    draw.line(s,color,center,center+d,4)
                    for a in (-50,50):
                        draw.line(s,color,center+d*.55,center+d*.55+d.rotate(a)*.35,3)
            else:
                draw.circle(s,color,center,8)
                for angle in range(0,360,45 if stat=="splash" else 90):
                    d = Vector2(31,0).rotate(angle)
                    draw.line(s,color,center+d*.5,center+d,4)
                if stat=="range":
                    draw.circle(s,color,center,23,2)
            self.label(name,x,y+189,36,TEXT,True)
            self.label(detail,x,y+226,25,color,True)
            if kind in TOWER_TYPES:
                count = self.blessing_counts.get((kind, stat), 0)
                self.label(preview, x, y+255, 23, TEXT, True)
                self.label(f"Times picked this run   {count}", x, y+284, 20, MUTED, True)
            else:
                self.label(preview,x,y+270,23,MUTED,True)
        for i, (kind, rank) in enumerate(self.powers.items()):
            name, color, _ = POWERS[kind]
            x = 640 + (i-(len(self.powers)-1)/2)*212
            self.label(f"{name}   {rank}/4", x, 578, 23, color, True)
        if delay > 0:
            draw.rect(s, INK, (520, 624, 240, 4))
            draw.rect(s, GOLD, (520, 624, round(240 * (1 - delay / BLESSING_DELAY)), 4))
        else:
            self.label("Click a card or press 1, 2 or 3   /   Lasts for this run",640,626,23,MUTED,True)

    def panel(self):
        s = self.screen
        mouse = self.mouse_pos
        center = GRID_W + PANEL_W // 2
        bg, border = (10, 28, 35), (47, 76, 80)
        draw.rect(s, bg, (GRID_W, 0, PANEL_W, HEIGHT))
        draw.line(s, border, (GRID_W, 0), (GRID_W, HEIGHT))

        left = max(0, math.ceil(DURATION - self.elapsed))
        self.label(f"{left//60:02}:{left%60:02}", center, 66, 68,
                   RED if left <= 30 else TEXT, True)
        x, y = center-96, 130
        for dx in (-5, 5):
            draw.circle(s, RED, (x+dx, y-4), 6)
        draw.polygon(s, RED, [(x-11,y-1), (x+11,y-1), (x,y+11)])
        self.label(str(self.lives), x+21, y-11, 33)
        stamp(s, self.art.spark, (center+32, y))
        self.label(str(self.gold), center+51, y-11, 33, GOLD)
        draw.line(s, border, (center,118), (center,142))
        self.label(f"Lv {self.level+1}", 986, 179, 21, ICE)
        bar = pygame.Rect(1043, 184, 209, 6)
        draw.rect(s, border, bar, border_radius=3)
        progress = bar.copy()
        progress.width = round(bar.width * min(1, self.xp/self.needed))
        draw.rect(s, ICE, progress, border_radius=3)
        if bar.inflate(0, 18).collidepoint(mouse):
            self.label(f"{self.xp} / {self.needed} XP", center, 210, 19, ICE, True)

        hovered = None
        for i, (kind, stats) in enumerate(TOWER_TYPES.items()):
            rect = self.buttons[i]
            active = self.build == kind
            if rect.collidepoint(mouse):
                hovered = kind
            draw.rect(s, (26, 54, 60) if hovered == kind or active else (17, 39, 47),
                      rect, border_radius=10)
            draw.rect(s, stats["color"] if active else border, rect, 2 if active else 1, 10)
            self.label(str(i+1), rect.x+17, rect.centery, 19, MUTED, True)
            self.art.tower(s, kind, Vector2(rect.x+49, rect.centery), 1, self.elapsed)
            self.label(stats["name"], rect.x+78, rect.centery-9, 25)
            self.label(str(stats["cost"]), rect.right-33, rect.centery, 25,
                       GOLD if self.gold >= stats["cost"] else MUTED, True)

        tower = self.towers.get((mouse[0] // TILE, mouse[1] // TILE))
        if tower and not self.pending and not self.build:
            cost = tower.upgrade_cost
            hint = f"Right-click to upgrade   {cost} sparks" if cost else "Fully upgraded"
            self.label(hint, center, 525, 21, GOLD, True)
            if self.state == "playing" and cost:
                color = GOLD if self.gold >= cost else MUTED
                x, y = tower.pos + (16, -16)
                self.label("U", x+1, y+1, 19, INK, True)
                self.label("U", x, y, 19, color, True)
        elif self.notice:
            self.label(self.notice, center, 525, 23, GOLD, True)
        elif self.pending:
            action = "Upgrading" if self.pending[0] == "upgrade" else "Building"
            self.label(action + "...", center, 525, 22, MUTED, True)
        elif hovered or self.build:
            stats = TOWER_TYPES[hovered or self.build]
            self.label(stats["desc"], center, 525, 23, stats["color"], True)

        if self.state == "blessing":
            self.blessings()
            return
        if self.state in ("playing", "paused"):
            action = "Pause" if self.state == "playing" else "Resume"
            primary = self.state != "playing"
            draw.rect(s, GOLD if primary else border, self.action_box,
                      0 if primary or self.action_box.collidepoint(mouse) else 1, 9)
            self.label(action, 1004, 645, 26, INK if primary else TEXT)
            self.label("ESC", 1190, 648, 19, INK if primary else MUTED)
        if not self.saved:
            self.label("XP save failed", center, 700, 18, RED, True)
        if self.state == "paused":
            draw.rect(s, bg, (236, 232, 488, 256), border_radius=14)
            self.label("Paused", 480, 278, 42, GOLD, True)
            self.label("Hold for 10 minutes and slay the Devourer", 480, 322, 23, TEXT, True)
            self.label("Click to move   /   Right-click to upgrade", 480, 364, 22, TEXT, True)
            sound = "on" if self.muted else "off"
            self.label(f"M   Turn sound {sound}", 480, 398, 21, MUTED, True)
            self.label("Q   End run and keep XP", 480, 450, 21, MUTED, True)


def window_size(desktop):
    # Allow for the OS title bar and taskbar when restoring a maximized window.
    width, height = desktop
    units = max(1, min(DEFAULT_RESOLUTION[0] // 16, (width - 32) // 16,
                       (height - 120) // 9))
    return units * 16, units * 9


class GameWindow:
    """Keep simulation and input in the same coordinates at any window size."""

    def __init__(self):
        size = (WIDTH, HEIGHT) if WEB else window_size(pygame.display.get_desktop_sizes()[0])
        self.window = pygame.display.set_mode(size, 0 if WEB else pygame.RESIZABLE)
        self.canvas = pygame.Surface((WIDTH, HEIGHT)).convert()
        self.minimized = False
        if not WEB and size != DEFAULT_RESOLUTION and pygame.display.get_driver() != "dummy":
            from pygame._sdl2.video import Window
            self.native = Window.from_display_module()
            self.native.maximize()

    def viewport(self):
        return self.canvas.get_rect().fit(self.window.get_rect())

    def mouse_position(self, pos):
        view = self.viewport()
        if not view.collidepoint(pos):
            return (-1, -1)
        return ((pos[0] - view.x) * WIDTH // view.width,
                (pos[1] - view.y) * HEIGHT // view.height)

    def handle_event(self, game, event):
        if event.type == pygame.WINDOWMINIMIZED:
            self.minimized = True
            if game.state == "playing":
                game.state = "paused"
        elif event.type in (pygame.WINDOWRESTORED, pygame.WINDOWMAXIMIZED):
            self.minimized = False
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            pos = self.mouse_position(event.pos)
            if pos == (-1, -1):
                return True
            event = pygame.event.Event(event.type, dict(event.dict, pos=pos))
        return game.handle_event(event)

    def present(self, game):
        view = self.viewport()
        if not view.width or not view.height:
            return
        game.mouse_pos = self.mouse_position(pygame.mouse.get_pos())
        game.draw()
        self.window.fill((0, 0, 0))
        if view.size == self.canvas.get_size():
            self.window.blit(self.canvas, view)
        else:
            pygame.transform.smoothscale(self.canvas, view.size, self.window.subsurface(view))
        pygame.display.flip()


async def main():
    pygame.init()
    pygame.display.set_caption("Emberhold")
    display = GameWindow()
    game = Game(display.canvas)
    clock = pygame.time.Clock()

    if WEB:
        import platform
        display.present(game)
        platform.window.gameReady()

    running = True
    while running:
        if WEB:
            await asyncio.sleep(0)
        dt = min(clock.tick(0 if WEB else FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if not display.handle_event(game, event):
                running = False
        if not running:
            break
        if not display.minimized:
            game.update(dt)
            display.present(game)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    asyncio.run(main())

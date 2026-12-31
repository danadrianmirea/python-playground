"""Emberhold. Click to guide the Keeper, launch fireballs and build defenses."""
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
import asyncio
import json
import math
import os
import random
import sys

import pygame
from pygame.math import Vector2

from emberhold_art import Art, load as load_art, shrine_center, stamp

# ------------------------------------------------------------------ config --
TILE = 48
COLS, ROWS = 20, 15
GRID_W, GRID_H = COLS * TILE, ROWS * TILE
PANEL_W = 320
WIDTH, HEIGHT = GRID_W + PANEL_W, GRID_H
DEFAULT_RESOLUTION = (1920, 1080)
FPS = 60
BACK_KEYS = (pygame.K_ESCAPE, pygame.K_a, pygame.K_LEFT)
CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_d, pygame.K_RIGHT)


DURATION = 300
EMBER_LIVES = 10
FALL_DURATION = 6.0
LEVEL_TIME = f"{DURATION // 60}:{DURATION % 60:02}"
BOSS_TIME = DURATION - 30
BLESSING_INTERVAL = (18, 30)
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


def write_profile(xp, training, cleared):
    write_save(PROFILE, json.dumps({"xp": xp, "training": training, "cleared": cleared}, indent=2))


def load_profile():
    try:
        data = json.loads(read_save(PROFILE))
    except FileNotFoundError:
        data = legacy_profile()
        if data is None:
            return 0, dict.fromkeys(TRAINING, 0), 0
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
    cleared = data.get("cleared", 0)
    if type(cleared) is not int or not 0 <= cleared <= len(LANDS):
        raise ValueError("Invalid campaign progress")
    if migrate:
        write_profile(data["xp"], training, cleared)
    return data["xp"], training, cleared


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
SLOW_IMMUNE = ("wing", "boss")
ARMORED = ("tank", "brute")
GOLD = (255, 195, 91)
ICE = (115, 224, 255)
TEXT = (247, 235, 212)
MUTED = (166, 175, 192)
RED = (255, 101, 114)
INK = (17, 18, 30)
draw = pygame.draw

@dataclass(frozen=True)
class Land:
    name: str
    difficulty: str
    start_rate: float
    end_rate: float
    health: float
    paths: tuple


@dataclass(frozen=True)
class Opening:
    wing_at: int
    extra_tank_at: int
    brute_at: int
    speed: float


# Faster movement offsets the long shared roads on introductory maps.
OPENINGS = (
    Opening(35, 55, 45, 1.35),
    Opening(25, 40, 35, 1.35),
    Opening(15, 30, 25, 1.30),
    Opening(10, 22, 18, 1.18),
)


# Fixed waypoints in grid coordinates. Each path is one turn in the spawn rotation.
LANDS = (
    Land("Hearthvale", "Easy", .78, 1.33, 2.05, (
        ((0,4),(5,4),(5,7),(19,7)),
        ((0,10),(5,10),(5,7),(19,7)))),
    Land("Willow Ford", "Easy", .80, 1.42, 2.35, (
        ((19,2),(13,2),(13,7),(8,7),(8,10),(0,10)),
        ((19,12),(13,12),(13,7),(8,7),(8,10),(0,10)))),
    Land("Cinder Brook", "Easy", .82, 1.50, 2.65, (
        ((0,2),(6,2),(6,6),(10,6),(10,9),(15,9),(15,5),(19,5)),
        ((3,14),(3,11),(10,11),(10,9),(15,9),(15,5),(19,5)))),
    Land("The Twin Mills", "Easy", .85, 1.58, 2.95, (
        ((0,3),(4,3),(4,6),(9,6),(9,3),(14,3),(14,7),(19,7)),
        ((0,11),(4,11),(4,8),(9,8),(9,11),(14,11),(14,7),(19,7)))),
    Land("Ashen Crossing", "Medium", .86, 1.60, 3.85, (
        ((0,3),(5,3),(5,10),(13,10),(13,6),(19,6)),
        ((8,14),(8,2),(16,2),(16,6),(19,6)))),
    Land("Briar Pass", "Medium", .98, 1.85, 4.75, (
        ((19,2),(15,2),(15,7),(12,7),(12,4),(5,4),(5,7),(0,7)),
        ((19,12),(15,12),(15,7),(12,7),(12,10),(5,10),(5,7),(0,7)),
        ((19,2),(15,2),(15,7),(12,7),(12,10),(5,10),(5,7),(0,7)),
        ((19,12),(15,12),(15,7),(12,7),(12,4),(5,4),(5,7),(0,7)))),
    Land("Three Rivers", "Medium", 1.10, 2.10, 5.95, (
        ((0,1),(4,1),(4,4),(11,4),(11,2),(15,2),(15,7),(19,7)),
        ((0,7),(7,7),(7,6),(12,6),(12,7),(19,7)),
        ((0,13),(4,13),(4,10),(11,10),(11,12),(15,12),(15,7),(19,7)))),
    Land("Glasswater", "Hard", 1.23, 2.42, 6.35, (
        ((19,3),(14,3),(14,10),(7,10),(7,7),(0,7)),
        ((10,0),(10,5),(4,5),(4,11),(2,11),(2,7),(0,7)),
        ((17,14),(17,8),(12,8),(12,12),(6,12),(6,7),(0,7)))),
    Land("Thornwatch", "Hard", 1.38, 2.78, 7.12, (
        ((0,2),(4,2),(4,6),(10,6),(10,3),(15,3),(15,7),(19,7)),
        ((0,12),(4,12),(4,8),(10,8),(10,11),(15,11),(15,7),(19,7)),
        ((7,0),(7,4),(11,4),(11,13),(17,13),(17,7),(19,7)),
        ((7,14),(7,10),(12,10),(12,1),(17,1),(17,7),(19,7)))),
    Land("The Last Ember", "Hard", 1.55, 3.20, 7.15, (
        ((0,1),(5,1),(5,5),(11,5),(11,2),(16,2),(16,6),(19,6),(19,7)),
        ((0,13),(5,13),(5,9),(11,9),(11,12),(16,12),(16,8),(19,8),(19,7)),
        ((8,0),(8,10),(13,10),(13,7),(19,7)),
        ((8,14),(8,10),(3,10),(3,7),(19,7)))),
)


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
    "boss": dict(hp=21000, speed=72, reward=130, radius=22,
                 color=(195, 120, 255), escape=20),
}

TOWER_TYPES = {
    "turret": dict(name="Sunspire", cost=50, damage=8, range=118, cooldown=0.35,
                   proj_speed=540, splash=0, slow=0,
                   color=GOLD, desc=("Double damage to Tanks and Brutes.",)),
    "cannon": dict(name="Emberforge", cost=100, damage=46, range=138, cooldown=1.15,
                   proj_speed=340, splash=60, slow=0,
                   color=(255, 150, 80), desc=("Blasts groups of enemies.", "Tanks and Brutes take 35% less damage.")),
    "frost": dict(name="Winterheart", cost=75, damage=5, range=112, cooldown=0.55,
                  proj_speed=430, splash=0, slow=1.6,
                  color=ICE, desc=("Slows and marks enemies.", "Emberforge ignores armor and deals", "35% more damage to marked enemies.")),
}


# ------------------------------------------------------------------ entities
class Enemy(pygame.sprite.Sprite):
    def __init__(self, kind, elapsed, route, health=1):
        super().__init__()
        stats = ENEMY_TYPES[kind]
        self.kind = kind
        progress = elapsed / DURATION
        scale = 1 if kind == "boss" else health * (1 + 9 * progress ** 1.8)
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
        self.frost_timer = 0.0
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
        if self.kind in SLOW_IMMUNE:
            return
        if duration > self.slow_timer or factor < self.slow_factor:
            self.slow_timer = max(self.slow_timer, duration)
            self.slow_factor = min(self.slow_factor, factor)

    def update(self, dt):
        self.frost_timer = max(0.0, self.frost_timer - dt)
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
        """Spread Winterheart slows. Other towers prioritize the boss."""
        best = None
        best_key = (2, math.inf)
        for enemy in enemies:
            if enemy.hp <= 0 or enemy.escaped:
                continue
            if self.pos.distance_to(enemy.pos) <= self.range + enemy.radius:
                priority = 0
                if self.kind == "frost":
                    priority = int(enemy.kind in SLOW_IMMUNE or enemy.slow_timer > .35)
                elif enemy.kind == "boss":
                    return enemy
                key = (priority, enemy.remaining)
                if key < best_key:
                    best_key = key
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
        game.play(self.kind)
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
    "damage": ("Damage", .4, "+40% base damage"),
    "cooldown": ("Attack speed", .35, "+35% base fire rate"),
    "range": ("Reach", 32, "+32 px attack range"),
    "splash": ("Blast radius", 28, "+28 px splash radius"),
    "slow": ("Chill", 1, "+1 s slow on hit"),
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


# Gain and minimum gap in milliseconds. Busy combat cannot steal UI channels.
SOUND_MIX = {
    "hover": (.20, 85), "click": (.36, 60), "back": (.34, 80),
    "error": (.39, 220), "move": (.23, 240), "select": (.36, 80),
    "build": (.56, 100), "upgrade": (.48, 150), "train": (.47, 150),
    "start": (.48, 0), "pause": (.38, 0), "resume": (.34, 0),
    "fire": (.115, 310), "turret": (.21, 145), "cannon": (.32, 240),
    "frost": (.19, 240), "hit": (.18, 140), "blast": (.29, 240),
    "death": (.11, 680), "hurt": (.60, 350), "boss": (.66, 0),
    "orbit": (.22, 400), "arc": (.32, 400), "nova": (.35, 500),
    "meteor": (.38, 650), "hunt": (.27, 540),
    "blessing": (.55, 0), "chosen": (.42, 0), "won": (.58, 0), "lost": (.60, 0),
}


def sound_effects():
    if not pygame.mixer.get_init():
        return {}
    root = Path(__file__).with_name("assets") / "emberhold_sfx"
    pygame.mixer.set_num_channels(len(SOUND_MIX))
    sounds = {}
    for index, (name, (gain, _)) in enumerate(SOUND_MIX.items()):
        # Rotate frequent cues without consuming the gameplay RNG.
        suffixes = ("", "2", "3") if name in ("fire", "death") else ("",)
        clips = [pygame.mixer.Sound(str(root / f"{name}{suffix}.ogg")) for suffix in suffixes]
        for clip in clips:
            clip.set_volume(gain)
        sounds[name] = pygame.mixer.Channel(index), cycle(clips)
    return sounds


class Soundtrack:
    """Keep the soundtrack at a consistent volume across menus and gameplay."""

    def __init__(self):
        self.started = False
        self.volume = 0.0
        self.enabled = bool(pygame.mixer.get_init())

    def update(self, state, muted, dt):
        if not self.enabled:
            return
        muted = muted or state == "falling"
        self.volume = 0.0 if muted else min(.60, self.volume + dt * .768)

        music = pygame.mixer.music
        if not muted and not self.started:
            path = Path(__file__).with_name("assets") / "emberhold_music" / "menu.ogg"
            try:
                music.load(str(path))
                music.set_volume(0)
                music.play(loops=-1)
            except (OSError, pygame.error) as error:
                print(f"Music unavailable: {error}", file=sys.stderr)
                self.enabled = False
                return
            self.started = True
        music.set_volume(self.volume)


class Game:
    def play(self, name):
        if not self.sounds:
            return
        now = pygame.time.get_ticks()
        if now < self.sound_ready.get(name, 0):
            return
        channel, clips = self.sounds[name]
        if name in ("won", "lost", "blessing", "pause", "start"):
            pygame.mixer.fadeout(90)
        channel.play(next(clips))
        self.sound_ready[name] = now + SOUND_MIX[name][1]

    def apply_hit(self, pos, primary, projectile):
        # The Keeper's rapid fire already has a flame cue at launch.
        if projectile.splash:
            if projectile.source != "wisp":
                self.play("blast")
            self.effects.append(
                Effect(pos, projectile.splash + 8, projectile.color, 0.35))
            for enemy in self.enemies.sprites():
                if enemy.hp <= 0 or enemy.escaped:
                    continue
                if pos.distance_to(enemy.pos) <= projectile.splash + enemy.radius:
                    multiplier = 1
                    if projectile.source == "cannon":
                        # Only Winterheart marks bypass armor, even on slow-immune foes.
                        if enemy.frost_timer > 0:
                            multiplier = 1.35
                        elif enemy.kind in ARMORED:
                            multiplier = .65
                    enemy.hp -= self.mastery * projectile.damage * multiplier
                    if projectile.slow:
                        enemy.apply_slow(projectile.slow, SLOW_FACTOR)
        else:
            if primary is not None and primary.hp > 0 and not primary.escaped:
                if projectile.source != "wisp":
                    self.play("hit")
                pierce = primary.kind in ARMORED and projectile.source == "turret"
                primary.hp -= self.mastery * projectile.damage * (2 if pierce else 1)
                if projectile.slow:
                    if projectile.source == "frost":
                        primary.frost_timer = projectile.slow
                    primary.apply_slow(projectile.slow, SLOW_FACTOR)
            self.effects.append(Effect(pos, 10, projectile.color, 0.2))

    def __init__(self, screen):
        self.screen = screen
        self.art = Art()
        self.mouse_pos = (-1, -1)
        self.fonts = {}
        self.sounds = sound_effects()
        self.sound_ready = {}
        self.music_muted = False
        self.cards = [pygame.Rect(142+i*340, 210, 316, 310) for i in range(3)]
        self.buttons = [pygame.Rect(976, 260 + i * 75, 288, 68) for i in range(3)]
        art = load_art("title").convert()
        self.cover = art if art.get_size() == (WIDTH, HEIGHT) else pygame.transform.smoothscale(art, (WIDTH, HEIGHT))
        self.logo = pygame.font.SysFont("dejavuserif,georgia", 65, bold=True)
        self.story_action = pygame.Rect(94, 470, 496, 60)
        self.story_back = pygame.Rect(88, 548, 190, 45)
        self.action_box = pygame.Rect(976, 628, 288, 54)
        self.reset(menu_only=True)
        self.open_menu()

    @property
    def damage_bonus(self):
        return 3 * max(0, sum(self.training.values()) - 20)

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
            return "Keeper upgrade available"
        return f"{cost - self.available} more XP for your next upgrade"

    @property
    def campaign_victory(self):
        return self.state == "won" and self.stage == len(LANDS) - 1

    def story_input(self, key, click, event):
        back = key in BACK_KEYS or (click and not self.campaign_victory
                                   and self.story_back.collidepoint(event.pos))
        advance = ((key in CONFIRM_KEYS and not getattr(event, "repeat", False))
                   or (click and self.story_action.collidepoint(event.pos)))
        if not (back or advance):
            return
        if not self.saved:
            self.save()
            if not self.saved:
                return
        self.play("back" if back else "click")
        self.open_menu("title" if back or self.campaign_victory else "training", outcome=self.state)

    def draw_epilogue(self):
        s = self.screen
        t = self.animation - self.story_start
        self.label("CAMPAIGN COMPLETE", 342, 145, 24, GOLD, True)
        self.label("Congratulations, Keeper!", 342, 193, 49, TEXT, True)
        # One ember rekindles for each land, in campaign order.
        for i in range(len(LANDS)):
            x = 342 + (2*i - len(LANDS) + 1) * 23
            age = t - i * .13
            draw.circle(s, (65, 65, 60), (x, 243), 7)
            if age >= 0:
                pulse = round(2 * math.sin(age * 3))
                draw.circle(s, (111, 58, 32), (x, 243), 12 + pulse)
                draw.circle(s, (238, 116, 38), (x, 243), 8)
                draw.circle(s, GOLD, (x, 243), 5)
                draw.circle(s, TEXT, (x, 243), 2)
        self.label("You defeated the Devourer and saved all ten lands.", 342, 290, 25, GOLD, True)
        self.label("At dawn, the mills begin to turn again.", 342, 334, 26, TEXT, True)
        self.label("In Hearthvale, a child lights the first hearth", 342, 362, 26, TEXT, True)
        self.label("from the flame you kept alive.", 342, 390, 26, TEXT, True)
        if self.saved:
            self.label(f"+{self.earned:,} XP   /   Campaign saved", 342, 438, 22, ICE, True)
        else:
            self.label("Save failed. Press Enter to try again.", 342, 438, 22, RED, True)
        draw.rect(s, GOLD, self.story_action, border_radius=9)
        self.label("Return to main menu" if self.saved else "Save progress", 116, 491, 28, INK)
        self.label("Enter / D / Right", 450, 494, 20, INK)
        self.label("Thank you for playing Emberhold.", 342, 572, 24, MUTED, True)

    def draw_story(self):
        s = self.screen
        s.blit(self.cover, (0, 0))
        draw.rect(s, (10, 28, 35), (54, 100, 588, 520), border_radius=18)
        if self.campaign_victory:
            self.draw_epilogue()
            return
        title = {"lost": "The Ember fell. Your spirit survived.",
                 "won": f"You protected {self.land.name}!",
                 "retired": "The Keeper returns."}[self.state]
        seconds = int(self.elapsed)
        self.label(f"LAND {self.stage+1}   /   {self.land.name.upper()}     /     {seconds//60}:{seconds%60:02}", 94, 148, 23, GOLD)
        if self.state == "lost":
            self.label("Defeat!", 91, 172, 64, RED)
            self.label(title, 94, 222, 29, TEXT)
        else:
            self.label(title, 92, 192, 40)
        self.label(f"+{self.earned:,} XP", 92, 262, 58, ICE)
        self.label(f"{self.available:,} XP available for training", 94, 321, 26)
        if not self.saved:
            self.label("Save failed. Press Enter to save again.", 94, 393, 23, RED)
        else:
            self.label(self.training_hint(), 94, 381, 25, GOLD)
            if self.next_cost is not None:
                draw.rect(s, (43, 69, 74), (94, 416, 496, 6), border_radius=3)
                width = int(496 * min(1, self.available/self.next_cost))
                draw.rect(s, GOLD, (94, 416, width, 6), border_radius=3)
        action = "Train your Keeper" if self.available >= (self.next_cost or math.inf) else "View training"
        if self.saved and self.state == "won":
            next_land = LANDS[self.stage + 1]
            status = "Unlocked" if self.new_clear else "Next"
            self.label(f"{status}   /   {self.stage+2}. {next_land.name}", 94, 435, 24, ICE)
            action = "Train for the next land"
        if self.state == "lost":
            action = "Train and replay"
        if not self.saved:
            action = "Save progress"
        draw.rect(s, GOLD, self.story_action, border_radius=9)
        self.label(action, 116, 491, 28, INK)
        self.label("Enter / D / Right", 450, 494, 20, INK)
        self.label("Esc / A / Left    Main menu", 94, 562, 22, MUTED)

    def purchase(self, stat):
        level = self.training[stat]
        if self.training_error or level >= MAX_TRAINING or self.available < 50*(level+1):
            self.play("error")
            return
        self.set_training_level(stat, level + 1)

    def refund(self, stat):
        level = self.training[stat]
        if self.training_error or level == 0:
            self.play("error")
            return
        # Available XP is derived from ranks, so lifetime XP stays unchanged.
        self.set_training_level(stat, level - 1)

    def set_training_level(self, stat, level):
        updated = dict(self.training)
        updated[stat] = level
        try:
            write_profile(self.legacy + self.earned, updated, self.cleared)
        except OSError:
            self.play("error")
            self.menu_error = "Could not save training"
            return
        self.training = updated
        self.menu_error = ""
        self.play("train")

    def open_menu(self, page="title", *, outcome=None):
        self.training_action = None
        self.state = page
        self.choice = 0
        self.menu_error = ""
        if page == "title":
            self.title_actions = ("Campaign", "Keeper training")
            if not WEB:
                self.title_actions += ("Quit",)
            self.menu_boxes = [pygame.Rect(85, 276+i*76, 378, 60)
                               for i in range(len(self.title_actions))]
            self.menu_boxes.append(pygame.Rect(85, 599, 218, 44))
        elif page in ("confirm_quit", "confirm_retire"):
            self.menu_boxes = [pygame.Rect(264, 350, 206, 50), pygame.Rect(490, 350, 206, 50)]
        elif page == "confirm_reset":
            self.menu_boxes = [pygame.Rect(90, 402, 210, 54), pygame.Rect(320, 402, 270, 54)]
        elif page == "campaign":
            self.choice = min(self.cleared, len(LANDS)-1)
            self.menu_boxes = [pygame.Rect(62, 107+i*51, 610, 45) for i in range(len(LANDS))]
            self.menu_boxes.append(pygame.Rect(62, 630, 188, 50))
            if self.cleared < len(LANDS):
                self.menu_boxes.append(pygame.Rect(270, 630, 402, 50))
        else:
            self.choice = next((i for i, stat in enumerate(TRAINING)
                                if self.training[stat] < MAX_TRAINING
                                and 50*(self.training[stat]+1) <= self.available), 0)
            self.menu_boxes = [pygame.Rect(62, 162+i*82, 610, 72) for i in range(5)]
            self.menu_boxes.append(pygame.Rect(62, 594, 188, 50))
            if outcome == "won" and self.stage + 1 < len(LANDS):
                self.training_action = "next"
            elif outcome in ("lost", "retired"):
                self.training_action = "replay"
            if self.training_action:
                self.menu_boxes.append(pygame.Rect(270, 594, 402, 50))

    @staticmethod
    def refund_box(box):
        return pygame.Rect(box.x + 258, box.y + 35, 175, 30)

    def cancel_menu(self):
        self.play("back")
        if self.state == "confirm_retire":
            self.state = "paused"
        else:
            self.open_menu()

    def menu_input(self, event, key, click):
        if self.state in ("confirm_quit", "confirm_retire") and key in (
                pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d):
            choice = 0 if key in (pygame.K_LEFT, pygame.K_a) else 1
            if self.choice != choice:
                self.choice = choice
                self.play("hover")
            return True
        if self.state == "training" and key in (pygame.K_a, pygame.K_LEFT):
            if self.choice < len(TRAINING) and not getattr(event, "repeat", False):
                self.refund(list(TRAINING)[self.choice])
            return True
        if key in BACK_KEYS:
            if self.state != "title":
                self.cancel_menu()
            return True
        if key == pygame.K_w:
            key = pygame.K_UP
        elif key == pygame.K_s:
            key = pygame.K_DOWN

        if key in (pygame.K_UP, pygame.K_DOWN):
            self.play("hover")
            self.choice = (self.choice + (1 if key == pygame.K_DOWN else -1)) % len(self.menu_boxes)
        elif click or event.type == pygame.MOUSEMOTION:
            for i, rect in enumerate(self.menu_boxes):
                if rect.collidepoint(event.pos):
                    if self.choice != i and not click:
                        self.play("hover")
                    self.choice = i
                    break
            else:
                return True
        if click or (key in CONFIRM_KEYS and not getattr(event, "repeat", False)):
            if self.state == "title":
                self.play("click")
                if self.choice == 0:
                    self.open_menu("campaign")
                elif self.choice == 1:
                    self.open_menu("training")
                elif self.choice == len(self.title_actions):
                    self.open_menu("confirm_reset")
                elif not WEB:
                    self.open_menu("confirm_quit")
            elif self.state in ("confirm_quit", "confirm_retire"):
                if self.choice == 0:
                    self.cancel_menu()
                elif self.state == "confirm_quit":
                    return False
                else:
                    self.save()
                    self.play("back")
                    self.state = "retired"
            elif self.state == "confirm_reset":
                if self.choice == 0:
                    self.play("back")
                else:
                    try:
                        write_profile(0, dict.fromkeys(TRAINING, 0), 0)
                    except OSError:
                        self.play("error")
                        self.menu_error = "Could not save the reset."
                        return True
                    self.reset(menu_only=True)
                    self.play("click")
                self.open_menu()
            elif self.state == "campaign":
                if self.choice == len(LANDS):
                    self.play("back")
                    self.open_menu()
                elif self.choice <= self.cleared or self.choice == len(LANDS) + 1:
                    self.reset(self.cleared if self.choice == len(LANDS) + 1 else self.choice)
                    self.play("start")
                else:
                    self.play("error")
            elif self.choice == len(TRAINING):
                self.play("back")
                self.open_menu()
            elif self.choice == len(TRAINING) + 1:
                self.reset(self.stage + 1 if self.training_action == "next" else self.stage)
                self.play("start")
            else:
                stat = list(TRAINING)[self.choice]
                if click and self.training[stat] and self.refund_box(self.menu_boxes[self.choice]).collidepoint(event.pos):
                    self.refund(stat)
                else:
                    self.purchase(stat)
        return True

    def draw_campaign(self):
        s = self.screen
        self.label("Choose a land", 62, 40, 50)
        self.label(f"{self.cleared} / {len(LANDS)} protected", 567, 62, 25, GOLD, True)
        for i, box in enumerate(self.menu_boxes):
            active = self.choice == i
            if i == len(LANDS) + 1:
                draw.rect(s, TEXT if active else GOLD, box, border_radius=8)
                self.label("Play next", box.centerx, box.centery, 28, INK, True)
                continue
            locked = self.cleared < i < len(LANDS)
            draw.rect(s, (51, 44, 37) if active else (13, 30, 39), box, border_radius=8)
            draw.rect(s, GOLD if active else (68, 98, 102), box, 2 if active else 1, 8)
            if i == len(LANDS):
                self.label("Back", box.x+20, box.y+13, 28)
                continue
            land = LANDS[i]
            color = MUTED if locked else TEXT
            self.label(f"{i+1:02}", box.x+18, box.y+12, 27, color)
            self.label(land.name, box.x+64, box.y+12, 27, color)
            tint = {"Easy": (135, 223, 167), "Medium": GOLD, "Hard": RED}[land.difficulty]
            self.label(land.difficulty, box.x+343, box.y+14, 23, tint)
            status = "Locked" if locked else "Protected" if i < self.cleared else "Defend"
            self.label(status, box.right-115, box.y+14, 23, MUTED if locked else ICE)
        if self.choice == len(LANDS):
            return
        preview = self.cleared if self.choice == len(LANDS) + 1 else self.choice
        land = LANDS[preview]
        draw.rect(s, (10, 28, 35), (755, 154, 430, 408), border_radius=16)
        self.label(land.name, 970, 193, 34, GOLD, True)
        for path in land.paths:
            points = [(799+x*18, 242+y*18) for x,y in path]
            draw.lines(s, (132, 166, 157), False, points, 6)
            draw.circle(s, RED, points[0], 7)
        stamp(s, self.art.spark, points[-1])
        hint = "Defeat the Devourer" if preview == len(LANDS)-1 else "Protect the Ember"
        self.label(f"{hint}   /   {LEVEL_TIME}", 970, 530, 24, TEXT, True)

    def draw_exit_prompt(self):
        quit_game = self.state == "confirm_quit"
        draw.rect(self.screen, (13, 30, 39), (236, 237, 488, 232), border_radius=14)
        self.label("Quit Emberhold?" if quit_game else "End this run?", 480, 281, 40, GOLD, True)
        detail = "Your saved progress will be kept." if quit_game else "You keep your XP, but this run cannot be resumed."
        self.label(detail, 480, 319, 22, TEXT, True)
        for i, box in enumerate(self.menu_boxes):
            active = self.choice == i
            draw.rect(self.screen, RED if i else GOLD, box, 0 if active else 1, 9)
            action = "Quit" if quit_game else "End run"
            self.label(action if i else "Cancel", *box.center, 27, INK if active else TEXT, True)
        self.label("A/D or Left/Right select     Enter confirm     Esc cancel", 480, 434, 20, MUTED, True)

    def draw_menu(self):
        s = self.screen
        s.blit(self.cover, (0, 0))
        if self.state == "confirm_quit":
            self.draw_exit_prompt()
            return
        if self.state == "confirm_reset":
            draw.rect(s, (13, 30, 39), (62, 210, 556, 284), border_radius=14)
            self.label("Reset all progress?", 90, 242, 44, TEXT)
            self.label("Erase all XP, Keeper upgrades and campaign progress.", 90, 309, 24)
            self.label("You'll start at Hearthvale. This cannot be undone.", 90, 342, 24, GOLD)
            for i, box in enumerate(self.menu_boxes):
                color = RED if i else GOLD
                active = self.choice == i
                draw.rect(s, color, box, 0 if active else 1, 9)
                self.label(("Cancel", "Erase all progress")[i], *box.center, 27,
                           INK if active else TEXT, True)
            self.label(self.menu_error or "Esc / A / Left   Back", 90, 465, 21, RED if self.menu_error else MUTED)
            return
        if self.state == "campaign":
            self.draw_campaign()
            self.label("W/S or Up/Down select     Enter, D or Right confirm     A/Left back", 64, 690, 21, TEXT)
            return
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
            ranks = sum(self.training.values())
            bonus = f"+{self.damage_bonus}% to all damage" if ranks > 20 else "+3% to all damage per rank after 20"
            self.label(f"{ranks}/{len(TRAINING)*MAX_TRAINING} upgrades   /   {bonus}", 64, 115, 23, GOLD)
        for i, box in enumerate(self.menu_boxes):
            active = self.choice == i
            if title and i == len(self.title_actions):
                draw.rect(s, RED if active else (68, 98, 102), box, 2 if active else 1, 9)
                self.label("Reset all progress", *box.center, 25, RED if active else TEXT, True)
                continue
            draw.rect(s, (51, 44, 37) if active else (13, 30, 39), box, border_radius=9)
            draw.rect(s, GOLD if active else (68, 98, 102), box, 2 if active else 1, 9)
            if title or i >= len(TRAINING):
                if title:
                    name = self.title_actions[i]
                elif i == len(TRAINING):
                    name = "Back"
                elif self.training_action == "next":
                    name = f"Next land  /  {LANDS[self.stage + 1].name}"
                else:
                    name = f"Replay  /  {self.land.name}"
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
                          (box.x+262+j*17, box.y+(13 if n else 29), 13, 14), border_radius=2)
            if n:
                refund = self.refund_box(box)
                draw.rect(s, (43, 69, 74), refund, border_radius=6)
                self.label(f"Refund {50*n} XP", *refund.center, 21, ICE, True)
            price = "MAX" if n == MAX_TRAINING else f"{cost} XP"
            self.label(price, box.right-80, box.centery, 26, GOLD if self.available >= cost else MUTED, True)
        error = "Cannot read profile" if self.training_error else self.menu_error
        hint = "Up/Down or W/S select     Enter, D or Right confirm"
        if self.state == "training":
            hint = "W/S select     A/Left refund     Enter, D or Right confirm     Esc back"
        hint += "     M unmute music" if self.music_muted else "     M mute music"
        self.label(error or hint, 66, 672, 21, RED if error else TEXT)

    def reset(self, index=0, *, menu_only=False):
        try:
            self.legacy, self.training, self.cleared = load_profile()
            self.training_error = False
        except (ValueError, OSError):
            self.legacy = self.cleared = 0
            self.training = dict.fromkeys(TRAINING, 0)
            self.training_error = True
        if not 0 <= index < len(LANDS) or index > self.cleared:
            raise ValueError("Land is locked")
        self.stage = index
        self.land = LANDS[index]
        paths = self.land.paths
        self.path = set().union(*(build_path_tiles(path) for path in paths))
        self.routes = [list(map(tile_center, path)) for path in paths]
        self.entries = [tile_center(tile) for tile in dict.fromkeys(path[0] for path in paths)]
        self.gate = self.routes[0][-1]
        self.spawn_count = 0
        if not menu_only:
            self.art.terrain((GRID_W, GRID_H), TILE, self.routes, self.path)
        self.buffs = {k: dict(damage=1, cooldown=1, range=0,
                              splash=0, slow=0) for k in UNITS}
        spirit = self.buffs["wisp"]
        for stat in ("range", "slow", "splash"):
            spirit[stat] = self.training[stat] * TRAINING[stat][1]
        spirit["cooldown"] += self.training["cooldown"] * TRAINING["cooldown"][1] * WISP["cooldown"]
        self.mastery = 1 + self.damage_bonus / 100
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
        self.lives = EMBER_LIVES
        self.attacker = None
        self.gold = 225
        self.earned = self.level = 0
        self.kills = self.spark_remainder = 0
        self.schedule_blessing()
        self.goal = Vector2(GRID_W / 2, GRID_H / 2)
        self.origin = shrine_center(self.gate, True, pygame.Rect(0, 0, GRID_W, GRID_H))
        self.wisp = self.origin.copy()
        self.arriving = True
        self.trail = []
        self.pending = self.build = self.boss = None
        self.enemies = pygame.sprite.Group()
        self.projectiles = pygame.sprite.Group()
        self.towers = {}
        self.effects = []
        self.notice = ""
        self.saved = True

    def save(self):
        if self.earned or self.state == "won":
            try:
                if self.training_error:
                    raise OSError("Cannot overwrite unreadable profile")
                write_profile(self.legacy + self.earned, self.training, self.cleared)
                self.saved = True
            except OSError:
                self.saved = False

    @property
    def spawn_rate(self):
        return self.land.start_rate + (self.land.end_rate - self.land.start_rate) * self.elapsed / DURATION

    def summon(self):
        opening = OPENINGS[self.stage] if self.stage < len(OPENINGS) else None
        if opening:
            # A guard leads each push. Introduce faster flankers and heavy
            # guards in stages so the player can anticipate the next group.
            slot = self.spawn_count % 8
            if slot == 0 and self.spawn_count:
                kind = "brute" if self.elapsed >= opening.brute_at else "tank"
            elif slot == 1 and self.elapsed >= opening.wing_at:
                kind = "wing"
            elif slot == 5 and self.elapsed >= opening.wing_at:
                kind = "tank" if self.spawn_count % 16 == 5 else "wing"
            elif slot == 3 and self.elapsed >= opening.extra_tank_at:
                kind = "tank"
            else:
                kind = random.choice(("grunt", "grunt", "runner"))
        else:
            kinds = ["grunt", "runner", "tank", "wing", "brute"]
            pressure = self.elapsed / DURATION
            weights = [40 - 12*pressure, 23, 13 + 4*pressure, 16, 8 + 8*pressure]
            kind = random.choices(kinds, weights)[0]
        route = self.routes[self.spawn_count % len(self.routes)]
        self.spawn_count += 1
        enemy = Enemy(kind, self.elapsed, route, self.land.health)
        spacing = 1
        if opening:
            enemy.base_speed *= opening.speed
            # Four short and four long intervals preserve the average rate.
            spacing = .35 if slot < 4 else 1.65
        # Ease into the last minute instead of stacking sudden health and spawn boosts.
        rush = max(0, (self.elapsed - (DURATION - 60)) / 60)
        if opening:
            spacing *= 1 - .15 * rush
        if self.stage == len(LANDS) - 1:
            # Thin the backlog on the roads before the Devourer arrives.
            enemy.base_speed *= 1 + .12 * rush
            if self.elapsed >= BOSS_TIME - 20:
                spacing *= 1.5
        else:
            enemy.base_speed *= 1 + .35 * rush
        self.enemies.add(enemy)
        self.spawn += spacing / self.spawn_rate

    def travel(self, dt):
        if self.arriving and self.elapsed < .5:
            # Lift clear of the altar until a player command takes over.
            t = min(1, (self.elapsed + dt) / .5)
            inward = 1 if self.origin.x < GRID_W / 2 else -1
            self.wisp = self.origin + (inward * 96*t*t, -60*math.sin(t*2))
        else:
            self.wisp.move_towards_ip(self.goal, 365 * dt)
            if self.wisp == self.goal:
                self.arriving = False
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
            self.play("upgrade" if kind == "upgrade" else "build")
            self.effects.append(Effect(self.goal, 35, tower.color))
            if kind != "upgrade":
                # Step aside after construction, but stay at a right-click destination.
                self.goal = tower.pos + (24 if tower.pos.x < GRID_W/2 else -24,
                                         24 if tower.pos.y < GRID_H/2 else -24)
            self.pending = None
            self.notice = ""

    @property
    def fire_range(self):
        return WISP["range"] + self.buffs["wisp"]["range"]

    @property
    def fire_damage(self):
        return (WISP["damage"] + self.training["damage"] * TRAINING["damage"][1]) * self.buffs["wisp"]["damage"]

    def schedule_blessing(self):
        self.blessing_start = self.elapsed
        delay = random.uniform(*BLESSING_INTERVAL)
        self.next_blessing = min(DURATION, self.elapsed + delay)

    def roll_blessings(self):
        # The first blessing always offers three different weapons. Later rolls
        # reserve a slot for a weapon already owned and one for a regular stat.
        new = [(k, "power") for k in POWERS if k not in self.powers]
        if not self.powers:
            return random.sample(new, 3)
        if len(self.powers) >= POWER_LIMIT:
            new = []
        upgrades = [(k, "power") for k, n in self.powers.items() if n < len(POWERS[k][2])]
        stats = [(kind, stat) for kind, unit in UNITS.items() for stat in TRAITS
                 if (kind == "wisp" or unit[stat]) and self.buffs[kind][stat] < STAT_LIMITS[stat]]
        # Guarantee at least one stat that benefits the current build.
        active = {"wisp"} | {tower.kind for tower in self.towers.values()}
        picks = [random.choice([item for item in stats if item[0] in active])]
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
                self.play("meteor")
                self.effects.append(Effect(pos, radius, POWERS["meteor"][1], .45, "meteor"))
                for e in self.enemies:
                    if not e.escaped and e.pos.distance_to(pos) <= radius+e.radius:
                        e.hp -= self.mastery * damage
        self.meteors = [(p, d-dt, hit, r) for p,d,hit,r in self.meteors if d > dt]
        for kind, rank in self.powers.items():
            color = POWERS[kind][1]
            if kind == "orbit":
                centers = list(self.blades())
                for e in self.enemies:
                    if e.escaped or e.hp <= 0 or self.elapsed < e.blade_ready:
                        continue
                    if any(e.pos.distance_to(p) <= 17+e.radius for p, _ in centers):
                        e.hp -= self.mastery * (145 if rank < 3 else 290)
                        self.play("orbit")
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
                    target.hp -= self.mastery * (130 if rank < 3 else 260)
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
                    e.hp -= self.mastery * damage * (3 if rank == 4 and e.slow_timer > 0 else 1)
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
            if kind != "meteor":
                self.play(kind)
            self.next_cast[kind] = self.elapsed + cooldown

    def fire(self, dt):
        self.fire_timer -= dt
        if self.fire_timer > 0:
            return
        buffs = self.buffs["wisp"]
        target = min((e for e in self.enemies if not e.escaped),
                     key=lambda e: self.wisp.distance_squared_to(e.pos), default=None)
        if target and self.wisp.distance_to(target.pos) <= self.fire_range:
            self.fire_timer = WISP["cooldown"] / buffs["cooldown"]
            self.projectiles.add(Projectile(self.wisp, target, 485,
                self.fire_damage, WISP["color"],
                buffs["splash"], buffs["slow"], "wisp"))
            self.play("fire")

    def update(self, dt):
        self.animation += dt
        if self.state == "falling":
            self.fall_time += dt
            if self.fall_time >= FALL_DURATION:
                self.state = "lost"
                self.story_start = self.animation
            return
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
        if self.stage == len(LANDS)-1 and BOSS_TIME <= self.elapsed < DURATION and self.boss is None:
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
                if 0 < self.lives <= enemy.escape_cost:
                    self.attacker = enemy
                self.play("hurt")
                self.lives = max(0, self.lives - enemy.escape_cost)
            elif enemy.hp <= 0:
                self.play("death")
                # Carry fractional sparks and XP across kills.
                sparks, self.spark_remainder = divmod(3 * enemy.reward + self.spark_remainder, 2)
                self.gold += sparks
                self.kills += 1
                self.earned = self.kills * 5 // 2
                self.effects.append(Effect(enemy.pos, 22, enemy.color))
            else:
                continue
            enemy.kill()
        if not self.lives:
            self.state = "falling"
            self.fall_time = 0.0
            self.build = self.pending = None
            self.play("lost")
            self.save()
        elif self.elapsed >= DURATION and not self.enemies:
            self.state = "won"
            self.story_start = self.animation
            self.new_clear = self.stage == self.cleared
            self.cleared = max(self.cleared, self.stage + 1)
        elif self.next_blessing <= self.elapsed < DURATION:
            self.options = self.roll_blessings()
            self.blessing_ready_at = self.animation + BLESSING_DELAY
            self.state = "blessing"
        if self.state in ("won", "blessing"):
            self.play(self.state)
            self.save()

    def choose(self, index):
        if self.state == "blessing":
            self.play("chosen")
            kind, stat = self.options[index]
            if stat == "power":
                self.powers[kind] = self.powers.get(kind, 0) + 1
                self.next_cast[kind] = self.elapsed
            else:
                self.buffs[kind][stat] += TRAITS[stat][1]
                key = (kind, stat)
                self.blessing_counts[key] = self.blessing_counts.get(key, 0) + 1
            self.level += 1
            self.schedule_blessing()
            self.state = "playing"
        else:
            kind = list(TOWER_TYPES)[index]
            cost = TOWER_TYPES[kind]["cost"]
            self.notice = ""
            if self.build == kind:
                self.build = None
                self.play("back")
            elif self.gold < cost:
                self.build = None
                self.notice = f"Need {cost-self.gold} more sparks"
                self.play("error")
            else:
                self.build = kind
                self.play("select")

    def command(self, pos):
        self.arriving = False
        tile = pos[0] // TILE, pos[1] // TILE
        self.notice = ""
        if self.build and (tile in self.towers or tile in self.path):
            self.build = None
            self.play("back")
        if self.build:
            if self.gold < TOWER_TYPES[self.build]["cost"]:
                self.play("error")
                self.notice = "Need more sparks"
                return
            self.play("click")
            self.pending = self.build, tile
            self.goal = tile_center(tile)
            self.build = None
            return
        self.pending = None
        self.play("move")
        self.goal = Vector2(pos)

    def request_upgrade(self, tower):
        self.arriving = False
        self.build = None
        self.pending = None
        self.goal = tower.pos.copy()
        cost = tower.upgrade_cost
        if cost is None:
            self.play("error")
            self.notice = "Fully upgraded"
        elif cost > self.gold:
            self.play("error")
            self.notice = f"Need {cost-self.gold} more sparks"
        else:
            self.notice = ""
            self.play("click")
            self.pending = "upgrade", tower.tile

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.save()
            return WEB
        key = event.key if event.type == pygame.KEYDOWN else None
        if key == pygame.K_m:
            if not getattr(event, "repeat", False):
                self.music_muted = not self.music_muted
            return True
        click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
        if self.state == "falling" or (self.state == "lost" and self.animation - self.story_start < .4):
            return True
        if self.state in ("title", "training", "campaign", "confirm_reset", "confirm_quit", "confirm_retire"):
            return self.menu_input(event, key, click)
        if self.state in ("lost", "won", "retired"):
            self.story_input(key, click, event)
            return True
        if key == pygame.K_q and self.state == "paused":
            self.play("click")
            self.open_menu("confirm_retire")
            return True
        right_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 3
        if self.state == "playing" and self.build and (key == pygame.K_ESCAPE or right_click):
            self.build = None
            self.notice = ""
            self.play("back")
            return True
        if (key == pygame.K_ESCAPE or (click and self.action_box.collidepoint(event.pos))) and self.state in ("playing", "paused"):
            self.play("pause" if self.state == "playing" else "resume")
            self.state = "paused" if self.state == "playing" else "playing"
        if self.state == "paused":
            return True
        if self.state == "blessing" and self.animation < self.blessing_ready_at:
            return True
        for i, button in enumerate(self.cards if self.state == "blessing" else self.buttons):
            if key == pygame.K_1 + i or (click and button.collidepoint(event.pos)):
                if key is not None and self.state == "playing":
                    if getattr(event, "repeat", False):
                        return True
                    if self.build == list(TOWER_TYPES)[i]:
                        if pygame.Rect(0, 0, GRID_W, GRID_H).collidepoint(self.mouse_pos):
                            self.command(self.mouse_pos)
                        return True
                self.choose(i)
                return True
        if self.state == "blessing":
            return True
        if (click or right_click) and event.pos[0] < GRID_W:
            x, y = event.pos
            tower = self.towers.get((x // TILE, y // TILE))
            if click and tower:
                self.request_upgrade(tower)
            else:
                self.command(tower.pos if tower else event.pos)
        elif right_click:
            self.pending = self.build = None
            self.notice = ""
        return True

    def label(self, msg, x, y, size=22, color=TEXT, center=False):
        if size not in self.fonts:
            self.fonts[size] = pygame.font.Font(None,size)
        image = self.fonts[size].render(msg,True,color)
        self.screen.blit(image,image.get_rect(center=(x,y)) if center else (x,y))

    def draw(self):
        if self.state in ("lost", "won", "retired"):
            self.draw_story()
            if self.state == "lost":
                light = min(255, int(255 * (self.animation - self.story_start) / .4))
                self.screen.fill((light,) * 3, special_flags=pygame.BLEND_RGB_MULT)
            return
        if self.state in ("title", "training", "campaign", "confirm_reset", "confirm_quit"):
            self.draw_menu()
            return
        s = self.screen
        s.fill(INK)
        self.art.landscape(s, self.towers, self.elapsed)
        s.set_clip((0,0,GRID_W,GRID_H))
        for entry in self.entries:
            self.art.shrine(s, entry, self.elapsed, False)
        if self.state != "falling":
            self.art.shrine(s, self.gate, self.elapsed, True)
        if self.build or self.state == "paused":
            s.blit(self.art.arrows, (0,0))
        mouse = self.mouse_pos
        keeper_bounds = pygame.Rect(0, 0, 48, 70)
        keeper_bounds.center = self.wisp + (0, -25)
        if self.state == "paused" or (self.state == "playing" and
                0 <= mouse[0] < GRID_W and keeper_bounds.collidepoint(mouse)):
            draw.circle(s, ICE, self.wisp, self.fire_range, 1)
        tile = mouse[0] // TILE, mouse[1] // TILE
        hovered_tower = self.towers.get(tile)
        if hovered_tower and self.state in ("playing", "paused"):
            draw.circle(s, hovered_tower.color, hovered_tower.pos, hovered_tower.range, 1)
        elif self.build and 0 <= mouse[0] < GRID_W:
            stats = TOWER_TYPES[self.build]
            color = RED if tile in self.path or tile in self.towers else stats["color"]
            draw.circle(s,color,tile_center(tile),stats["range"]+self.buffs[self.build]["range"],1)
            marker = pygame.Rect(0,0,TILE-2,TILE-2)
            marker.center = tile_center(tile)
            draw.rect(s,color,marker,2,8)
            if tile not in self.path and tile not in self.towers:
                self.art.tower(s, self.build, tile_center(tile), 1, self.elapsed)
        for tower in sorted(self.towers.values(), key=lambda t: t.pos.y):
            self.art.tower(s, tower.kind, tower.pos, tower.level, self.elapsed)
        for effect in self.effects:
            self.art.impact(s, effect)
        for enemy in self.enemies:
            self.art.enemy(s, enemy, self.elapsed)
        if self.state == "falling":
            s.set_clip(None)
            self.panel()
            self.art.ember_fall(s, self.origin, self.attacker, self.wisp,
                                self.elapsed + self.fall_time, self.fall_time / FALL_DURATION)
            return
        self.art.powers(s, self)
        for shot in self.projectiles:
            self.art.projectile(s, shot)
        if self.goal != self.wisp and not self.arriving:
            draw.circle(s,GOLD,self.goal,18 if self.pending else 7,2)
        charms = [(kind, POWERS[kind][1]) for kind in self.powers]
        self.art.keeper(s, self.wisp, self.trail, self.elapsed, charms)
        # Keep each remaining life visible above combat effects.
        bar = pygame.Rect(0, 0, EMBER_LIVES * 8 + 5, 13)
        bar.midtop = (self.origin.x, self.origin.y + self.art.ember.get_height() // 2)
        bar.clamp_ip(s.get_clip().inflate(-8, -8))
        draw.rect(s, INK, bar, border_radius=4)
        color = RED if self.lives <= 3 else GOLD if self.lives <= 5 else (97, 226, 151)
        for i in range(EMBER_LIVES):
            segment = (bar.x + 3 + i * 8, bar.y + 3, 7, 7)
            draw.rect(s, color if i < self.lives else (66, 65, 75), segment, border_radius=1)
        if self.boss and self.boss.hp>0:
            draw.rect(s,INK,(265,10,430,45),border_radius=10)
            self.label("THE DEVOURER",480,27,22,RED,True)
            draw.rect(s,RED,(280,40,400*self.boss.hp/self.boss.max_hp,6))
        s.set_clip(None)
        self.panel()
        if self.state == "confirm_retire":
            self.draw_exit_prompt()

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

        self.label(f"{self.stage+1}   /   {self.land.name} ({self.land.difficulty})", center, 20, 22, GOLD, True)
        left = max(0, math.ceil(DURATION - self.elapsed))
        if left:
            self.label(f"{left//60:02}:{left%60:02}", center, 66, 68,
                       RED if left <= 30 else TEXT, True)
        else:
            self.label(f"Enemies left   {len(self.enemies)}", center, 66, 34, GOLD, True)
        x, y = center-96, 130
        for dx in (-5, 5):
            draw.circle(s, RED, (x+dx, y-4), 6)
        draw.polygon(s, RED, [(x-11,y-1), (x+11,y-1), (x,y+11)])
        self.label(str(self.lives), x+21, y-11, 33)
        stamp(s, self.art.spark, (center+32, y))
        self.label(str(self.gold), center+51, y-11, 33, GOLD)
        draw.line(s, border, (center,118), (center,142))
        self.label(f"Lv {self.level+1}", 986, 179, 21, ICE)
        if self.next_blessing < DURATION:
            bar = pygame.Rect(1043, 184, 209, 6)
            draw.rect(s, border, bar, border_radius=3)
            progress = bar.copy()
            remaining = max(0, self.next_blessing - self.elapsed)
            interval = self.next_blessing - self.blessing_start
            progress.width = round(bar.width * (1 - remaining / interval))
            draw.rect(s, ICE, progress, border_radius=3)
            if bar.inflate(0, 18).collidepoint(mouse):
                self.label(f"Next blessing in {math.ceil(remaining)}s", center, 210, 19, ICE, True)

        heading_y = self.buttons[0].top - 23
        self.label("Place towers", center-45, heading_y, 27, TEXT, True)
        self.label("Keys 1–3", center+68, heading_y, 22, MUTED, True)
        hovered = None
        for i, (kind, stats) in enumerate(TOWER_TYPES.items()):
            rect = self.buttons[i]
            active = self.build == kind
            if rect.collidepoint(mouse):
                hovered = kind
            draw.rect(s, (26, 54, 60) if hovered == kind or active else (17, 39, 47),
                      rect, border_radius=10)
            draw.rect(s, stats["color"] if active else border, rect, 2 if active else 1, 10)
            keycap = pygame.Rect(rect.x+9, rect.centery-13, 25, 24)
            accent = GOLD if active or hovered == kind else MUTED
            draw.rect(s, accent, keycap.move(0, 3), border_radius=5)
            draw.rect(s, GOLD if active else INK, keycap, border_radius=5)
            draw.rect(s, accent, keycap, 1, 5)
            self.label(str(i+1), *keycap.center, 23, INK if active else TEXT, True)
            stamp(s, self.art.tower_buttons[kind], (rect.x+61, rect.centery))
            self.label(stats["name"], rect.x+90, rect.centery-9, 25)
            self.label(str(stats["cost"]), rect.right-33, rect.centery, 25,
                       GOLD if self.gold >= stats["cost"] else MUTED, True)

        tower = self.towers.get((mouse[0] // TILE, mouse[1] // TILE))
        if tower and not self.pending and not self.build:
            cost = tower.upgrade_cost
            hint = f"Left-click to upgrade   {cost} sparks" if cost else "Fully upgraded"
            self.label(hint, center, 525, 21, GOLD, True)
            if self.state == "playing" and cost is not None and self.gold >= cost:
                x, y = tower.pos + (16, -16)
                self.label("U", x+1, y+1, 19, INK, True)
                self.label("U", x, y, 19, GOLD, True)
        elif hovered or (self.build and not self.notice and not self.pending):
            stats = TOWER_TYPES[hovered or self.build]
            lines = stats["desc"]
            top = 528 - 11 * (len(lines) - 1)
            for i, line in enumerate(lines):
                y = top + i * 22
                self.label(line, center, y, 20, stats["color"] if i == 0 else TEXT, True)
        elif self.notice:
            self.label(self.notice, center, 525, 23, GOLD, True)
        elif self.pending:
            action = "Upgrading" if self.pending[0] == "upgrade" else "Building"
            self.label(action + "...", center, 525, 22, MUTED, True)

        if self.state == "blessing":
            self.blessings()
            return
        if self.state in ("playing", "paused"):
            music_action = "Unmute music" if self.music_muted else "Mute music"
            keycap = pygame.Rect(1188, 579, 26, 24)
            draw.rect(s, border, keycap, 1, 5)
            self.label("M", *keycap.center, 22, TEXT, True)
            self.label(music_action, 1004, 582, 24, GOLD if self.music_muted else TEXT)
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
            goal = "Defeat the Devourer" if self.stage == len(LANDS)-1 else "Protect the Ember"
            self.label(f"{goal}   /   {LEVEL_TIME}", 480, 322, 23, TEXT, True)
            self.label("Right-click to move   /   Left-click a tower to upgrade", 480, 364, 22, TEXT, True)
            self.label(f"M   {music_action}", 480, 398, 21, MUTED, True)
            if not WEB:
                self.label("F11   Toggle borderless fullscreen", 480, 424, 21, MUTED, True)
            self.label("Q   End run and keep XP", 480, 450, 21, MUTED, True)


def window_size(desktop):
    # Allow for the OS title bar and taskbar when restoring a maximized window.
    width, height = desktop
    units = max(1, min(DEFAULT_RESOLUTION[0] // 16, (width - 32) // 16,
                       (height - 120) // 9))
    return units * 16, units * 9


def x11_maximized():
    # Some X11 managers send only resize events. Check both axes so snapping
    # a window to one side or stretching it manually remains windowed.
    import subprocess
    xid = pygame.display.get_wm_info().get("window")
    if not xid:
        return False
    try:
        state = subprocess.check_output(
            ["xprop", "-id", str(xid), "_NET_WM_STATE"],
            stderr=subprocess.DEVNULL, timeout=.25,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return all(flag in state for flag in (b"MAXIMIZED_VERT", b"MAXIMIZED_HORZ"))


class GameWindow:
    """Keep simulation and input in the same coordinates at any window size."""

    def __init__(self):
        size = (WIDTH, HEIGHT) if WEB else window_size(pygame.display.get_desktop_sizes()[0])
        self.window = pygame.display.set_mode(size, 0 if WEB else pygame.RESIZABLE)
        self.canvas = pygame.Surface((WIDTH, HEIGHT)).convert()
        self.minimized = False
        self.native = None
        self.fullscreen = False
        if not WEB and pygame.display.get_driver() != "dummy":
            from pygame._sdl2.video import Window
            self.native = Window.from_display_module()
            if size != DEFAULT_RESOLUTION:
                self.set_fullscreen(True)

    def set_fullscreen(self, enabled):
        if enabled == self.fullscreen:
            return
        if enabled:
            # SDL desktop fullscreen keeps the monitor's current display mode.
            self.native.set_fullscreen(desktop=True)
        else:
            self.native.set_windowed()
            self.native.restore()
        self.fullscreen = enabled

    def viewport(self):
        return self.canvas.get_rect().fit(self.window.get_rect())

    def mouse_position(self, pos):
        view = self.viewport()
        if not view.collidepoint(pos):
            return (-1, -1)
        return ((pos[0] - view.x) * WIDTH // view.width,
                (pos[1] - view.y) * HEIGHT // view.height)

    def handle_event(self, game, event):
        if self.native is not None:
            if (event.type == pygame.WINDOWSIZECHANGED and not self.fullscreen
                    and pygame.display.get_driver() == "x11"
                    and any(abs(event.x - width) < 100 and abs(event.y - height) < 180
                            for width, height in pygame.display.get_desktop_sizes())
                    and x11_maximized()):
                self.set_fullscreen(True)
            if event.type == pygame.WINDOWMAXIMIZED:
                self.minimized = False
                self.set_fullscreen(True)
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                if not getattr(event, "repeat", False):
                    self.set_fullscreen(not self.fullscreen)
                return True
        if event.type == pygame.WINDOWMINIMIZED:
            self.minimized = True
            if game.state == "playing":
                game.state = "paused"
        elif event.type in (pygame.WINDOWRESTORED, pygame.WINDOWMAXIMIZED):
            self.minimized = False
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            pos = self.mouse_position(event.pos)
            game.mouse_pos = pos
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
    soundtrack = Soundtrack()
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
        soundtrack.update(game.state, game.music_muted or display.minimized, dt)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    asyncio.run(main())

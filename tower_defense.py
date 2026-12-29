"""Emberhold. Click to guide the Keeper, launch fireballs and build defenses."""
from pathlib import Path
import json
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


DURATION = 600
OPENING_DIFFICULTY_SECONDS = 90
BOSS_TIME = 570
SAVE = Path(__file__).with_name("emberhold_xp.txt")
SLOW_FACTOR = 0.45
GOLD = (255, 195, 91)
ICE = (115, 224, 255)
TEXT = (247, 235, 212)
MUTED = (166, 175, 192)
RED = (255, 101, 114)
INK = (17, 18, 30)
draw = pygame.draw

def generate_route():
    pick = random.randint
    style = random.choice(["Switchbacks", "Serpent", "Valley"])
    if style == "Switchbacks":
        points = [(-1, 2)]
        for col in (pick(1,3), pick(6,8), pick(11,13), pick(16,18)):
            points.extend([(col, points[-1][1]), (col, pick(11,13) if points[-1][1]<7 else pick(1,3))])
        points.append((20, points[-1][1]))
    elif style == "Serpent":
        a,b,c = pick(1,3), pick(6,8), pick(10,11)
        left,right = pick(1,3),pick(16,18)
        points = [(-1,a),(right,a),(right,b),(left,b),(left,c),(20,c)]
    else:
        a,b,c = pick(1,3),pick(6,8),pick(10,11)
        x,y,z = pick(2,4),pick(9,11),pick(15,17)
        points = [(-1,a),(x,a),(x,b),(y,b),(y,a),(z,a),(z,c),(x,c),(x,14),(20,14)]
    if random.getrandbits(1):
        points = [(x,14-y) for x,y in points]
    if random.getrandbits(1):
        points = [(19-x,y) for x,y in reversed(points)]
    return style, points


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
        scale = 1 if kind == "boss" else 1 + 2.6 * min(1, progress * 5) + 33 * progress ** 1.7
        self.max_hp = self.hp = stats["hp"] * scale
        self.base_speed = stats["speed"] * (1 + 0.6 * progress)
        self.reward = stats["reward"] // 2
        self.radius = stats["radius"]
        self.color = stats["color"]
        if kind == "boss":
            self.base_speed = sum(a.distance_to(b) for a,b in zip(route, route[1:])) / 30
        self.escape_cost = stats["escape"]

        self.route = route
        self.pos = Vector2(self.route[0])
        self.wp_index = 1
        self.distance_traveled = 0.0
        self.slow_timer = 0.0
        self.slow_factor = 1.0
        self.escaped = False

        self.image = pygame.Surface((2, 2))
        self.rect = self.image.get_rect(
            center=(int(self.pos.x), int(self.pos.y)))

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
    def __init__(self, kind, tile, buffs):
        self.buffs = buffs
        self.kind = kind
        self.tile = tile
        self.level = 1
        self.invested = TOWER_TYPES[kind]["cost"]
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
                if enemy.kind == "boss":
                    return enemy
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
            self.damage, self.color, self.splash, self.slow, self.kind))


# ---------------------------------------------------------------------- game
WISP = dict(name="Keeper", color=(255, 117, 69), damage=20, range=157,
            cooldown=.65, splash=0, slow=0)
PROFILE = SAVE.with_name("emberhold_training.json")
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
    "damage": ("Damage", .35, "+35% base damage"),
    "cooldown": ("Attack speed", .3, "+30% base fire rate"),
    "range": ("Reach", 28, "+28 px attack range"),
    "splash": ("Blast radius", 26, "+26 px splash radius"),
    "slow": ("Chill", .8, "+0.8 s slow on hit"),
}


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
        self.load_training()
        self.action_box = pygame.Rect(976, 628, 288, 54)
        self.reset()
        self.open_menu()

    def load_training(self):
        self.training = dict.fromkeys(TRAINING, 0)
        self.training_error = False
        try:
            data = json.loads(PROFILE.read_text())
            if not isinstance(data, dict):
                raise ValueError
            for stat in TRAINING:
                value = data.get(stat, 0)
                if type(value) is not int or not 0 <= value <= MAX_TRAINING:
                    raise ValueError
                self.training[stat] = value
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            self.training_error = True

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
            return "Cannot read upgrades"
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
        pygame.display.flip()

    def purchase(self, stat):
        level = self.training[stat]
        if self.training_error or level >= MAX_TRAINING or self.available < 50*(level+1):
            return
        updated = dict(self.training)
        updated[stat] += 1
        try:
            temp = PROFILE.with_suffix(".tmp")
            temp.write_text(json.dumps(updated, indent=2))
            temp.replace(PROFILE)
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
        error = "Cannot read upgrades" if self.training_error else self.menu_error
        self.label(error or "Up / Down to select     Enter to confirm     M for sound", 66, 672, 21, RED if error else TEXT)
        pygame.display.flip()

    def reset(self):
        try:
            self.legacy = max(0, int(SAVE.read_text()))
        except (ValueError, OSError):
            self.legacy = 0
        self.style, points = generate_route()
        self.path = build_path_tiles(points)
        self.route = list(map(tile_center, points))
        self.background = self.landscape()
        self.buffs = {k: dict(damage=1, cooldown=1, range=0,
                              splash=0, slow=0) for k in UNITS}
        spirit = self.buffs["wisp"]
        for stat in ("range", "slow", "splash"):
            spirit[stat] = self.training[stat] * TRAINING[stat][1]
        spirit["cooldown"] += self.training["cooldown"] * TRAINING["cooldown"][1] * WISP["cooldown"]
        self.fire_timer = 0
        self.options = []
        self.state = "playing"
        self.elapsed = self.spawn = self.animation = 0
        self.lives = 10
        self.gold = 225
        self.xp = self.earned = self.level = 0
        self.wisp = Vector2(480, 360)
        self.goal = self.wisp.copy()
        self.trail = []
        self.pending = self.selected = self.build = self.boss = None
        self.enemies = pygame.sprite.Group()
        self.projectiles = pygame.sprite.Group()
        self.towers = {}
        self.effects = []
        self.notice = ""
        self.saved = True

    def save(self):
        if self.earned:
            try:
                SAVE.write_text(str(self.legacy + self.earned))
                self.saved = True
            except OSError:
                self.saved = False

    @property
    def needed(self):
        return 8 + self.level * 3

    def summon(self):
        # Stretch the old 1:30–10:00 difficulty curve across the full siege.
        t = OPENING_DIFFICULTY_SECONDS + self.elapsed * (1 - OPENING_DIFFICULTY_SECONDS / DURATION)
        kinds = ["grunt"]
        for start, kind in [(8, "runner"), (23, "tank"), (55, "wing"), (85, "brute")]:
            if t >= start:
                kinds.append(kind)
        kind = random.choices(kinds, [40, 23, 13, 16, 8][:len(kinds)])[0]
        self.enemies.add(Enemy(kind, t, self.route))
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
                tower.invested += cost
                tower.level += 1
            else:
                tower = Tower(kind, tile, self.buffs[kind])
                cost = tower.invested
                self.towers[tile] = tower
            self.gold -= cost
            self.play("build")
            self.effects.append(Effect(self.goal, 35, tower.color))
            # Hover between tiles so the finished structure stays visible.
            self.goal = tower.pos + (24 if tower.pos.x < GRID_W/2 else -24,
                                     24 if tower.pos.y < GRID_H/2 else -24)
            self.pending = None
            self.notice = ""

    @property
    def fire_damage(self):
        return (WISP["damage"] + self.training["damage"] * TRAINING["damage"][1]) * self.buffs["wisp"]["damage"]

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
            self.boss = Enemy("boss", self.elapsed, self.route)
            self.play("boss")
            self.enemies.add(self.boss)
        self.enemies.update(dt)
        self.fire(dt)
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
            pool = []
            for kind, stats in UNITS.items():
                for stat in TRAITS:
                    if kind == "wisp" or stats[stat]:
                        pool.append((kind, stat))
            self.options = random.sample(pool, 3)
            self.state = "blessing"
        if self.state in ("lost", "won", "blessing"):
            self.play(self.state)
            self.save()

    def choose(self, index):
        kind = list(TOWER_TYPES)[index]
        if self.state == "blessing":
            kind, stat = self.options[index]
            self.buffs[kind][stat] += TRAITS[stat][1]
            self.xp -= self.needed
            self.level += 1
            self.state = "playing"
        else:
            self.selected = None
            self.build = kind
            self.notice = ""

    def command(self, pos):
        tile = pos[0] // TILE, pos[1] // TILE
        self.notice = ""
        self.selected = self.towers.get(tile)
        if self.selected:
            self.pending = None
            self.build = None
        elif self.build:
            if tile in self.path:
                self.notice = "Choose open ground"
                return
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
        self.selected = tower
        self.build = None
        cost = tower.upgrade_cost
        if cost is None:
            self.notice = "Fully upgraded"
        elif cost > self.gold:
            self.notice = f"Need {cost-self.gold} more sparks"
        else:
            self.notice = ""
            self.pending = "upgrade", tower.tile
            self.goal = tower.pos.copy()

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
        if key == pygame.K_ESCAPE and self.state == "paused":
            self.save()
            self.state = "retired"
            return True
        if (key == pygame.K_SPACE or (click and self.action_box.collidepoint(event.pos))) and self.state in ("playing", "paused"):
            self.state = "paused" if self.state == "playing" else "playing"
        if self.state == "paused":
            return True
        for i, button in enumerate(self.cards if self.state == "blessing" else self.buttons):
            if key == pygame.K_1 + i or (click and button.collidepoint(event.pos)):
                self.choose(i)
                return True
        if self.state == "blessing":
            return True
        right_click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 3
        if right_click:
            tower = self.towers.get((event.pos[0] // TILE, event.pos[1] // TILE))
            if tower:
                self.request_upgrade(tower)
                return True
        if key == pygame.K_ESCAPE or right_click:
            self.selected = self.pending = self.build = None
            self.notice = ""
        elif click and event.pos[0] < GRID_W:
            self.command(event.pos)
        elif self.selected:
            tower = self.selected
            if key == pygame.K_u:
                self.request_upgrade(tower)
            elif key == pygame.K_x:
                self.pending = None
                self.gold += tower.sell_value
                del self.towers[tower.tile]
                self.selected = None
                self.notice = ""
        return True

    def landscape(self):
        surface = pygame.Surface((GRID_W, GRID_H))
        rng = random.Random(18)
        surface.fill((27, 49, 51))
        for x in range(COLS):
            for y in range(ROWS):
                rect = pygame.Rect(x*TILE, y*TILE, TILE, TILE)
                draw.rect(surface, (29, 55 + rng.randrange(6), 55), rect.inflate(-1,-1), 5)
        for width, color in [(53, INK), (48, (109, 91, 83)), (42, (74, 65, 69))]:
            draw.lines(surface, color, False, self.route, width)
            for point in self.route:
                draw.circle(surface, color, point, width//2)
        for _ in range(3500):
            x, y = rng.randrange(GRID_W), rng.randrange(GRID_H)
            if (x//TILE, y//TILE) in self.path:
                draw.line(surface, (91, 79, 78), (x,y), (x+3,y))
            else:
                draw.line(surface, rng.choice([(45,79,67),(22,46,49)]), (x,y), (x+2,y-4))
        for a,b in zip(self.route,self.route[1:]):
            d = (b-a).normalize()
            p = (a+b)/2
            n = d.rotate(90)*5
            draw.lines(surface, (143,119,99), False, [p+n-d*3,p+d*3,p-n-d*3], 2)
        return surface

    def flame(self, p, size):
        x,y = p
        for scale,color in [(1, (255,85,27)),(.72,GOLD),(.42,(255,255,208))]:
            r = size*scale
            sway = math.sin(self.animation*11 + scale*4)*r*.45
            draw.polygon(self.screen,color,[(x-r,y),(x-r*.6,y-r*1.1),
                (x+sway,y-r*2.3),(x+r*.5,y-r*.8),(x+r,y)])
            draw.circle(self.screen,color,p,int(r))

    def monster(self, enemy):
        p,r,c = enemy.pos, enemy.radius, enemy.color
        pulse = math.sin(self.animation*10+p.x*.03)
        def poly(color, points):
            draw.polygon(self.screen,color,[p+Vector2(x,y)*r for x,y in points])
        for side in (-1,1):
            if enemy.kind in ("wing","boss"):
                poly(c,[(0,0),(side*2,-1+pulse*.65),(side*1.6,.6),(side,.3),(side,1)])
            if enemy.kind in ("brute","boss","tank"):
                poly(TEXT,[(side*.3,-.6),(side*1.1,-1.6),(side*.85,0)])
            if enemy.kind == "runner":
                poly(c,[(side,0),(side*1.4,-1.4),(0,-.7)])
        draw.circle(self.screen,c,p,r)
        draw.circle(self.screen,INK,p,r-2)
        if enemy.kind in ("tank","brute"):
            poly(c,[(-1,-.4),(0,-1),(1,-.4),(0,-.15)])
        for side in (-1,1):
            poly(RED if enemy.kind=="boss" else c,[(side*.7,-.2),(side*.18,.12),(side*.5,.34)])
        if enemy.hp < enemy.max_hp:
            draw.rect(self.screen,INK,(p.x-r,p.y-r-6,2*r,4))
            draw.rect(self.screen,RED,(p.x-r,p.y-r-6,2*r*enemy.hp/enemy.max_hp,3))

    def label(self, msg, x, y, size=22, color=TEXT, center=False):
        if size not in self.fonts:
            self.fonts[size] = pygame.font.Font(None,size)
        image = self.fonts[size].render(msg,True,color)
        self.screen.blit(image,image.get_rect(center=(x,y)) if center else (x,y))

    def tower_art(self, kind, p, level):
        s, color = self.screen, TOWER_TYPES[kind]["color"]
        radius = 10 + 3 * level
        draw.circle(s, INK, p, radius + 2)
        draw.circle(s, color, p, radius, 1)
        if level == 3:
            draw.circle(s, color, p, 22, 2)

        def crystal(center, axis, width, shade):
            side = axis.normalize().rotate(90) * width
            tip, foot = center + axis, center - axis * .65
            draw.polygon(s, shade, [tip, center + side, foot, center - side])
            draw.polygon(s, color, [tip, center - side, foot])
            draw.line(s, TEXT, tip, center, 2)

        if kind == "turret":
            bronze = (197, 99, 29)
            for sign in (-1, 1):
                if level >= 2:
                    crystal(p + (sign*11, 3), Vector2(sign*4, -11), 4, bronze)
                if level == 3:
                    draw.polygon(s, GOLD, [p+(sign*5, 10), p+(sign*22, 1),
                                           p+(sign*14, 14), p+(0, 20)])
                    draw.line(s, TEXT, p+(sign*15, 11), p+(0, 17), 2)
            crystal(p, Vector2(0, -11-level*4), 5+level, bronze)
        elif kind == "cannon":
            # The furnace grows from an iron bowl into a fortified kiln.
            draw.circle(s, (130, 45, 28), p, radius-2)
            for angle in range(0, 360, 60 if level == 1 else 45):
                axis = Vector2(0, radius).rotate(angle)
                side = axis.normalize().rotate(90) * 4
                block = [p+axis*k+side*j for k,j in ((.65,-1),(1,-1),(1,1),(.65,1))]
                draw.polygon(s, (61, 43, 48), block)
                draw.line(s, color, block[1], block[2], 2)
            if level >= 2:
                for sign in (-1, 1):
                    vent = p + (sign*14, -4)
                    draw.rect(s, INK, (vent.x-4, vent.y, 9, 14), 0, 2)
                    draw.line(s, color, vent, vent+(0, 8), 3)
                    self.flame(vent, 5 if level == 3 else 3)
            self.flame(p+(0, 3), 3+level*2)
        else:
            for angle in range(0, 360, 60):
                arm = Vector2(0, -radius).rotate(angle)
                draw.line(s, color, p, p+arm, 2)
                if level >= 2:
                    for side in (-1, 1):
                        joint = p + arm*.48
                        draw.line(s, color, joint, joint+arm.rotate(side*45)*.44, 2)
                if level == 3:
                    crystal(p+arm*.71, arm*.49, 4, (45, 132, 211))
            draw.circle(s, TEXT, p, level+2)

    def draw(self):
        if self.state in ("lost", "won", "retired"):
            self.draw_story()
            return
        if self.state in ("title", "training"):
            self.draw_menu()
            return
        s = self.screen
        s.fill(INK)
        s.blit(self.background,(0,0))
        s.set_clip((0,0,GRID_W,GRID_H))
        entry = (0,self.route[0].y)
        exit_pos = (945,self.route[-1].y)
        draw.circle(s, (67,27,73),entry,27)
        draw.circle(s, (202,91,224),entry,23,3)
        draw.circle(s, GOLD,exit_pos,22,2)
        self.flame(exit_pos,14)
        draw.circle(s,(73,94,83),self.wisp,WISP["range"]+self.buffs["wisp"]["range"],1)
        mouse = pygame.mouse.get_pos()
        if self.build and mouse[0]<GRID_W:
            tile = mouse[0]//TILE, mouse[1]//TILE
            stats = TOWER_TYPES[self.build]
            color = RED if tile in self.path or tile in self.towers else stats["color"]
            draw.circle(s,color,tile_center(tile),stats["range"]+self.buffs[self.build]["range"],1)
            draw.circle(s,color,tile_center(tile),17,2)
        if self.selected:
            draw.circle(s,self.selected.color,self.selected.pos,self.selected.range,1)
        for tower in self.towers.values():
            self.tower_art(tower.kind, tower.pos, tower.level)
        for enemy in self.enemies:
            self.monster(enemy)
        for shot in self.projectiles:
            if shot.source == "wisp":
                tail = (shot.pos-shot.target.pos).normalize() if shot.pos != shot.target.pos else Vector2()
                for i in range(6,0,-1):
                    draw.circle(s,(255,160-i*19,28),shot.pos+tail*i*3,8-i)
                draw.circle(s,GOLD,shot.pos,7)
                draw.circle(s,TEXT,shot.pos,4)
            else:
                draw.circle(s,shot.color,shot.pos,6 if shot.splash else 3)
        for effect in self.effects:
            effect.draw(s)
        if self.goal != self.wisp:
            draw.circle(s,GOLD,self.goal,18 if self.pending else 7,2)
        for i,p in enumerate(self.trail):
            draw.circle(s,(170+6*i,60+7*i,25),p,1+i//2)
        p = self.wisp + (0, math.sin(self.animation*5)*3)
        for i in range(9):
            a = self.animation*3+i*2.4
            draw.circle(s,GOLD,p+(17*math.sin(a),20*math.cos(a)-8),2)
        self.flame(p,11)
        if self.boss and self.boss.hp>0:
            draw.rect(s,INK,(265,10,430,45),border_radius=10)
            self.label("THE DEVOURER",480,27,22,RED,True)
            draw.rect(s,RED,(280,40,400*self.boss.hp/self.boss.max_hp,6))
        s.set_clip(None)
        self.panel()
        pygame.display.flip()

    def blessings(self):
        s = self.screen
        shade = pygame.Surface(s.get_size(), pygame.SRCALPHA)
        shade.fill((7, 7, 19, 215))
        s.blit(shade, (0, 0))
        self.label(f"LEVEL  {self.level+2}", 640, 115, 26, GOLD, True)
        self.label("Choose a blessing", 640, 158, 52, TEXT, True)
        for i, (kind, stat) in enumerate(self.options):
            unit = UNITS[kind]
            color = unit["color"]
            name, gain, detail = TRAITS[stat]
            rect = self.cards[i]
            hover = rect.collidepoint(pygame.mouse.get_pos())
            box = rect.move(0, -6 if hover else 0)
            x, y = box.centerx, box.y
            draw.rect(s, (43,42,60) if hover else (26,27,43), box, border_radius=18)
            draw.rect(s, color, box, 4 if hover else 2, border_radius=18)
            draw.rect(s, color, (x-129,y+20,32,32), border_radius=9)
            self.label(str(i+1),x-113,y+36,25,INK,True)
            self.label(unit["name"].upper(),x,y+37,23,color,True)
            center = Vector2(x,y+110)
            draw.circle(s,INK,center,44)
            draw.circle(s,color,center,44,1)
            if stat == "damage":
                draw.polygon(s,color,[center+d for d in [(9,-32),(-19,4),(-3,4),(-9,32),(20,-6),(4,-6)]])
            elif stat == "cooldown":
                for dx in (-17,0,17):
                    draw.lines(s,color,False,[center+(dx-6,-17),center+(dx+6,0),center+(dx-6,17)],5)
            elif stat == "slow":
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
            value = self.buffs[kind][stat]
            if stat in ("damage", "cooldown"):
                preview = f"{value:.2f}x   >   {value+gain:.2f}x"
            else:
                value += unit[stat]
                preview = f"{value:g}   >   {value+gain:g}"
            self.label(preview,x,y+270,23,MUTED,True)
        self.label("Click a card or press 1, 2 or 3   /   Lasts for this run",640,578,24,MUTED,True)

    def panel(self):
        s = self.screen
        mouse = pygame.mouse.get_pos()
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
        self.flame((center+32, y+3), 7)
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
            self.tower_art(kind, Vector2(rect.x+49, rect.centery), 1)
            self.label(stats["name"], rect.x+78, rect.centery-9, 25)
            self.label(str(stats["cost"]), rect.right-33, rect.centery, 25,
                       GOLD if self.gold >= stats["cost"] else MUTED, True)

        if self.notice:
            self.label(self.notice, center, 525, 23, GOLD, True)
        elif self.pending:
            action = "Upgrading" if self.pending[0] == "upgrade" else "Building"
            self.label(action + "...", center, 525, 22, MUTED, True)
        elif hovered or self.build:
            stats = TOWER_TYPES[hovered or self.build]
            self.label(stats["desc"], center, 525, 23, stats["color"], True)
        elif self.selected:
            t = self.selected
            self.label(f'{TOWER_TYPES[t.kind]["name"]}   Lv {t.level}', center, 518, 24, t.color, True)
            upgrade = f"Upgrade  {t.upgrade_cost}" if t.upgrade_cost else "Max level"
            self.label(f"{upgrade}     /     X  Sell  {t.sell_value}", center, 550, 21, TEXT, True)
            if t.upgrade_cost:
                self.label("Right-click to upgrade", center, 579, 20, MUTED, True)

        if self.state == "blessing":
            self.blessings()
            return
        if self.state in ("playing", "paused"):
            action = "Pause" if self.state == "playing" else "Resume"
            primary = self.state != "playing"
            draw.rect(s, GOLD if primary else border, self.action_box,
                      0 if primary or self.action_box.collidepoint(mouse) else 1, 9)
            self.label(action, 1004, 645, 26, INK if primary else TEXT)
            self.label("SPACE", 1190, 648, 19, INK if primary else MUTED)
        if not self.saved:
            self.label("XP save failed", center, 700, 18, RED, True)
        if self.state == "paused":
            draw.rect(s, bg, (236, 232, 488, 256), border_radius=14)
            self.label("Paused", 480, 278, 42, GOLD, True)
            self.label("Hold for 10 minutes and slay the Devourer", 480, 322, 23, TEXT, True)
            self.label("Click to move   /   Right-click to upgrade", 480, 364, 22, TEXT, True)
            sound = "on" if self.muted else "off"
            self.label(f"M   Turn sound {sound}", 480, 398, 21, MUTED, True)
            self.label("Esc   End run and keep XP", 480, 450, 21, MUTED, True)


def main():
    pygame.init()
    pygame.display.set_caption("Emberhold")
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

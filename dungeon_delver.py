"""
Dungeon Delver - a small procedural roguelike built with Pygame.

Explore randomly generated dungeons, fight monsters with bump attacks,
collect gold and potions, level up, and descend ten floors to escape.

Controls:
    Move            Arrow keys / WASD / hjkl (y u b n for diagonals);
                    hold a direction to keep moving
    Wait a turn     Space
    Drink potion    Q
    Descend stairs  Enter or .   (stand on the > tile)
    Restart         R            (after death or victory)
    Quit            Esc
"""

import random

import pygame

# ---------------------------------------------------------------------------
# Window / layout
# ---------------------------------------------------------------------------
WINDOW_W = 1024
WINDOW_H = 720
TILE = 18
HUD_H = 44
VIEW_TOP = HUD_H
VIEW_TILES_W = WINDOW_W // TILE                    # 56 tiles across
VIEW_TILES_H = (WINDOW_H - HUD_H - 90) // TILE     # 32 tiles down
LOG_TOP = VIEW_TOP + VIEW_TILES_H * TILE            # 620

# ---------------------------------------------------------------------------
# World settings
# ---------------------------------------------------------------------------
MAP_W = 80
MAP_H = 50
FOV_RADIUS = 9
DEPTH_MAX = 10
FPS = 60

# Auto-repeat for held movement keys (milliseconds)
REPEAT_DELAY = 220       # pause after the first step before repeating
REPEAT_INTERVAL = 90     # time between repeated steps

WALL = 0
FLOOR = 1

# Game states
TITLE = 0
PLAYING = 1
DEAD = 2
WIN = 3

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
BLACK = (0, 0, 0)
WHITE = (240, 240, 240)
GRAY = (140, 140, 155)
RED = (230, 70, 70)
GREEN = (110, 220, 110)
YELLOW = (240, 220, 90)
CYAN = (110, 210, 230)
MAGENTA = (225, 120, 230)
GOLD_COLOR = (255, 205, 70)
PLAYER_COLOR = (255, 245, 190)
STAIRS_COLOR = (255, 215, 90)

WALL_LIT = (82, 82, 102)
WALL_DIM = (38, 38, 48)
FLOOR_LIT = (34, 34, 44)
FLOOR_DIM = (19, 19, 25)
HUD_BG = (14, 14, 19)
LOG_BG = (9, 9, 12)

# ---------------------------------------------------------------------------
# Monsters (hp and dmg are ranges that get a depth bonus)
# ---------------------------------------------------------------------------
MONSTERS = [
    {"name": "rat", "glyph": "r", "color": (175, 135, 105),
     "hp": (3, 5), "dmg": (1, 2), "xp": 3, "min_depth": 1},
    {"name": "bat", "glyph": "b", "color": (175, 110, 215),
     "hp": (2, 4), "dmg": (1, 2), "xp": 4, "min_depth": 1},
    {"name": "goblin", "glyph": "g", "color": (110, 205, 110),
     "hp": (6, 9), "dmg": (2, 3), "xp": 8, "min_depth": 2},
    {"name": "skeleton", "glyph": "s", "color": (225, 225, 205),
     "hp": (10, 14), "dmg": (3, 4), "xp": 14, "min_depth": 3},
    {"name": "orc", "glyph": "O", "color": (230, 145, 70),
     "hp": (14, 20), "dmg": (4, 6), "xp": 22, "min_depth": 4},
    {"name": "troll", "glyph": "T", "color": (110, 185, 145),
     "hp": (24, 32), "dmg": (6, 8), "xp": 40, "min_depth": 6},
]

# ---------------------------------------------------------------------------
# Movement keys
# ---------------------------------------------------------------------------
KEYMAP = {
    pygame.K_UP: (0, -1), pygame.K_w: (0, -1), pygame.K_k: (0, -1), pygame.K_KP8: (0, -1),
    pygame.K_DOWN: (0, 1), pygame.K_s: (0, 1), pygame.K_j: (0, 1), pygame.K_KP2: (0, 1),
    pygame.K_LEFT: (-1, 0), pygame.K_a: (-1, 0), pygame.K_h: (-1, 0), pygame.K_KP4: (-1, 0),
    pygame.K_RIGHT: (1, 0), pygame.K_d: (1, 0), pygame.K_l: (1, 0), pygame.K_KP6: (1, 0),
    pygame.K_y: (-1, -1), pygame.K_KP7: (-1, -1),
    pygame.K_u: (1, -1), pygame.K_KP9: (1, -1),
    pygame.K_b: (-1, 1), pygame.K_KP1: (-1, 1),
    pygame.K_n: (1, 1), pygame.K_KP3: (1, 1),
}


# ---------------------------------------------------------------------------
# Geometry / generation helpers
# ---------------------------------------------------------------------------
def line(x0, y0, x1, y1):
    """Bresenham line between two tiles, both endpoints included."""
    points = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return points


def compute_fov(grid, x0, y0, radius):
    """Raycast field of view: every tile within the radius gets one ray."""
    visible = {(x0, y0)}
    for tx in range(max(0, x0 - radius), min(MAP_W, x0 + radius + 1)):
        for ty in range(max(0, y0 - radius), min(MAP_H, y0 + radius + 1)):
            if (tx - x0) ** 2 + (ty - y0) ** 2 > radius * radius:
                continue
            if (tx, ty) == (x0, y0):
                continue
            blocked = False
            for (x, y) in line(x0, y0, tx, ty):
                if (x, y) == (tx, ty):
                    break
                if (x, y) != (x0, y0) and grid[y][x] == WALL:
                    blocked = True
                    break
            if not blocked:
                visible.add((tx, ty))
    return visible


def rooms_overlap(a, b, pad=1):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + pad <= bx
        or bx + bw + pad <= ax
        or ay + ah + pad <= by
        or by + bh + pad <= ay
    )


def carve_room(grid, room):
    x, y, w, h = room
    for yy in range(y, y + h):
        for xx in range(x, x + w):
            grid[yy][xx] = FLOOR


def room_center(room):
    x, y, w, h = room
    return (x + w // 2, y + h // 2)


def connect(grid, a, b):
    """Carve an L-shaped corridor between two points."""
    ax, ay = a
    bx, by = b
    if random.random() < 0.5:
        for x in range(min(ax, bx), max(ax, bx) + 1):
            grid[ay][x] = FLOOR
        for y in range(min(ay, by), max(ay, by) + 1):
            grid[y][bx] = FLOOR
    else:
        for y in range(min(ay, by), max(ay, by) + 1):
            grid[y][ax] = FLOOR
        for x in range(min(ax, bx), max(ax, bx) + 1):
            grid[by][x] = FLOOR


def random_room_tile(room, occupied):
    x, y, w, h = room
    for _ in range(25):
        tx = random.randint(x, x + w - 1)
        ty = random.randint(y, y + h - 1)
        if (tx, ty) not in occupied:
            return (tx, ty)
    return None


def pick_monster(depth):
    """Weight monsters by how recently they became available for this depth."""
    pool = [m for m in MONSTERS if m["min_depth"] <= depth]
    weights = [max(1, 9 - abs(depth - m["min_depth"] - 2) * 2) for m in pool]
    return random.choices(pool, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------
class Player:
    def __init__(self):
        self.x = 0
        self.y = 0
        self.hp = 30
        self.max_hp = 30
        self.power = 3
        self.level = 1
        self.xp = 0
        self.xp_to_next = 10
        self.gold = 0
        self.potions = 2


class Enemy:
    def __init__(self, x, y, name, glyph, color, hp, dmg, xp):
        self.x = x
        self.y = y
        self.name = name
        self.glyph = glyph
        self.color = color
        self.hp = hp
        self.dmg = dmg
        self.xp = xp
        self.awake = False
        self.last_known = None


class Item:
    def __init__(self, x, y, kind, amount=0):
        self.x = x
        self.y = y
        self.kind = kind
        self.amount = amount


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Dungeon Delver")
        self.clock = pygame.time.Clock()

        self.glyph_font = pygame.font.SysFont("consolas", 16, bold=True)
        self.font = pygame.font.SysFont("consolas", 17)
        self.small_font = pygame.font.SysFont("consolas", 15)
        self.mid_font = pygame.font.SysFont("consolas", 26)
        self.big_font = pygame.font.SysFont("consolas", 46, bold=True)

        self.glyph_cache = {}
        self.state = TITLE
        self.player = None
        self.depth = 0
        self.messages = []
        self.grid = []
        self.rooms = []
        self.visible = set()
        self.explored = set()
        self.enemies = []
        self.items = []
        self.stairs = (0, 0)
        self.held_keys = []
        self.repeat_at = 0

    # -- game lifecycle -----------------------------------------------------
    def new_game(self):
        self.player = Player()
        self.messages = []
        self.held_keys = []
        self.state = PLAYING
        self.start_level(1)

    def start_level(self, depth):
        self.depth = depth
        self.grid = [[WALL] * MAP_W for _ in range(MAP_H)]
        self.enemies = []
        self.items = []
        self.visible = set()
        self.explored = set()
        self.generate_rooms()

        sx, sy = room_center(self.rooms[0])
        self.player.x = sx
        self.player.y = sy

        far = max(
            self.rooms[1:],
            key=lambda r: abs(room_center(r)[0] - sx) + abs(room_center(r)[1] - sy),
        )
        self.stairs = room_center(far)

        occupied = {(sx, sy), self.stairs}
        for i, room in enumerate(self.rooms):
            if i == 0:
                continue

            count = random.choices((0, 1, 2), weights=(45, 40, 15))[0]
            if room == far:
                count = max(1, count)
            if depth >= 3 and random.random() < 0.3:
                count += 1
            for _ in range(count):
                pos = random_room_tile(room, occupied)
                if pos is None:
                    continue
                occupied.add(pos)
                m = pick_monster(depth)
                hp = random.randint(*m["hp"]) + depth
                dmg = random.randint(*m["dmg"]) + depth // 3
                self.enemies.append(
                    Enemy(pos[0], pos[1], m["name"], m["glyph"], m["color"], hp, dmg, m["xp"])
                )

            roll = random.random()
            if roll < 0.30:
                pos = random_room_tile(room, occupied)
                if pos is not None:
                    occupied.add(pos)
                    self.items.append(Item(pos[0], pos[1], "potion"))
            elif roll < 0.55:
                pos = random_room_tile(room, occupied)
                if pos is not None:
                    occupied.add(pos)
                    self.items.append(Item(pos[0], pos[1], "gold", random.randint(5, 20)))

        self.update_fov()
        self.log(f"You descend to depth {depth}.", CYAN)

    def generate_rooms(self):
        self.rooms = []
        first = (3, 3, 9, 7)
        carve_room(self.grid, first)
        self.rooms.append(first)

        target = 10 + random.randint(0, 3)
        attempts = 0
        while len(self.rooms) < target and attempts < 400:
            attempts += 1
            w = random.randint(6, 11)
            h = random.randint(5, 8)
            x = random.randint(2, MAP_W - w - 3)
            y = random.randint(2, MAP_H - h - 3)
            room = (x, y, w, h)
            if any(rooms_overlap(room, other) for other in self.rooms):
                continue
            carve_room(self.grid, room)
            connect(self.grid, room_center(self.rooms[-1]), room_center(room))
            self.rooms.append(room)

        if len(self.rooms) < 3:
            extra = (MAP_W - 14, MAP_H - 12, 10, 8)
            carve_room(self.grid, extra)
            connect(self.grid, room_center(self.rooms[0]), room_center(extra))
            self.rooms.append(extra)

        # A couple of loop corridors so the map is not a pure tree.
        for _ in range(2):
            a, b = random.sample(self.rooms, 2)
            connect(self.grid, room_center(a), room_center(b))

    # -- vision -------------------------------------------------------------
    def update_fov(self):
        self.visible = compute_fov(self.grid, self.player.x, self.player.y, FOV_RADIUS)
        self.explored |= self.visible

    # -- queries ------------------------------------------------------------
    def walkable(self, x, y):
        return 0 <= x < MAP_W and 0 <= y < MAP_H and self.grid[y][x] == FLOOR

    def enemy_at(self, x, y):
        for enemy in self.enemies:
            if enemy.x == x and enemy.y == y:
                return enemy
        return None

    def has_los(self, x0, y0, x1, y1):
        for x, y in line(x0, y0, x1, y1)[1:-1]:
            if self.grid[y][x] == WALL:
                return False
        return True

    # -- player actions -----------------------------------------------------
    def handle_key(self, key):
        if key in KEYMAP:
            if key in self.held_keys:
                return
            self.held_keys.append(key)
            self.repeat_at = pygame.time.get_ticks() + REPEAT_DELAY
            dx, dy = KEYMAP[key]
            if self.try_move(dx, dy):
                self.end_turn()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_PERIOD):
            self.try_descend()
        elif key == pygame.K_q:
            self.quaff()
        elif key == pygame.K_SPACE:
            self.end_turn()

    def process_repeats(self):
        """Keep stepping while a movement key is held down."""
        if self.state != PLAYING or not self.held_keys:
            return
        now = pygame.time.get_ticks()
        if now < self.repeat_at:
            return
        self.repeat_at = now + REPEAT_INTERVAL
        dx, dy = KEYMAP[self.held_keys[-1]]
        if self.try_move(dx, dy):
            self.end_turn()

    def try_move(self, dx, dy):
        nx = self.player.x + dx
        ny = self.player.y + dy
        enemy = self.enemy_at(nx, ny)
        if enemy is not None:
            self.attack_enemy(enemy)
            return True
        if not self.walkable(nx, ny):
            return False
        self.player.x = nx
        self.player.y = ny
        self.pick_up()
        return True

    def attack_enemy(self, enemy):
        dmg = random.randint(1, self.player.power)
        enemy.hp -= dmg
        if enemy.hp <= 0:
            self.enemies.remove(enemy)
            self.log(f"You slay the {enemy.name}! (+{enemy.xp} XP)", YELLOW)
            self.gain_xp(enemy.xp)
            if random.random() < 0.35:
                self.items.append(
                    Item(enemy.x, enemy.y, "gold", random.randint(3, 12))
                )
        else:
            self.log(f"You hit the {enemy.name} for {dmg}.", WHITE)

    def gain_xp(self, amount):
        p = self.player
        p.xp += amount
        while p.xp >= p.xp_to_next:
            p.xp -= p.xp_to_next
            p.level += 1
            p.xp_to_next = int(p.xp_to_next * 1.6)
            p.max_hp += 8
            p.hp = min(p.hp + 8, p.max_hp)
            p.power += 1
            self.log(f"Level up! You are now level {p.level}.", GREEN)

    def pick_up(self):
        for item in list(self.items):
            if item.x == self.player.x and item.y == self.player.y:
                self.items.remove(item)
                if item.kind == "gold":
                    self.player.gold += item.amount
                    self.log(f"You pick up {item.amount} gold.", GOLD_COLOR)
                else:
                    self.player.potions += 1
                    self.log("You pick up a healing potion.", MAGENTA)

    def try_descend(self):
        if (self.player.x, self.player.y) != self.stairs:
            self.log("You must stand on the stairs (>) to descend.", GRAY)
            return
        if self.depth >= DEPTH_MAX:
            self.state = WIN
            return
        self.start_level(self.depth + 1)

    def quaff(self):
        p = self.player
        if p.potions <= 0:
            self.log("You have no potions.", GRAY)
            return
        if p.hp >= p.max_hp:
            self.log("You are already at full health.", GRAY)
            return
        p.potions -= 1
        heal = max(15, p.max_hp // 3)
        healed = min(heal, p.max_hp - p.hp)
        p.hp += healed
        self.log(f"You drink a potion and recover {healed} HP.", GREEN)
        self.end_turn()

    # -- turn flow ----------------------------------------------------------
    def end_turn(self):
        self.update_fov()
        self.enemy_turn()
        if self.state == PLAYING:
            self.update_fov()

    def enemy_turn(self):
        p = self.player
        for enemy in list(self.enemies):
            if self.state != PLAYING:
                return
            if not enemy.awake:
                close = max(abs(enemy.x - p.x), abs(enemy.y - p.y)) <= 1
                if (enemy.x, enemy.y) in self.visible or close:
                    enemy.awake = True
                else:
                    continue

            if self.has_los(enemy.x, enemy.y, p.x, p.y):
                enemy.last_known = (p.x, p.y)

            if max(abs(enemy.x - p.x), abs(enemy.y - p.y)) <= 1:
                self.enemy_attack(enemy)
                continue

            if enemy.last_known is None:
                continue
            tx, ty = enemy.last_known
            if (enemy.x, enemy.y) == (tx, ty):
                enemy.last_known = None
                continue
            step = self.step_toward(enemy, tx, ty)
            if step is not None:
                nx = enemy.x + step[0]
                ny = enemy.y + step[1]
                if (nx, ny) != (p.x, p.y):
                    enemy.x = nx
                    enemy.y = ny

    def step_toward(self, enemy, tx, ty):
        dx = (tx > enemy.x) - (tx < enemy.x)
        dy = (ty > enemy.y) - (ty < enemy.y)
        for sx, sy in ((dx, dy), (dx, 0), (0, dy)):
            if sx == 0 and sy == 0:
                continue
            nx = enemy.x + sx
            ny = enemy.y + sy
            if self.walkable(nx, ny) and self.enemy_at(nx, ny) is None:
                return (sx, sy)
        return None

    def enemy_attack(self, enemy):
        dmg = random.randint(max(1, enemy.dmg - 1), enemy.dmg)
        self.player.hp -= dmg
        self.log(f"The {enemy.name} hits you for {dmg}.", RED)
        if self.player.hp <= 0:
            self.player.hp = 0
            self.state = DEAD

    # -- message log --------------------------------------------------------
    def log(self, text, color=WHITE):
        self.messages.append((text, color))
        if len(self.messages) > 100:
            del self.messages[0]

    # -- drawing ------------------------------------------------------------
    def draw(self):
        self.screen.fill(BLACK)
        if self.state == TITLE:
            self.draw_title()
        else:
            self.draw_world()
            self.draw_hud()
            self.draw_log()
            if self.state == DEAD:
                self.draw_end(False)
            elif self.state == WIN:
                self.draw_end(True)
        pygame.display.flip()

    def draw_world(self):
        p = self.player
        cam_x = max(0, min(MAP_W - VIEW_TILES_W, p.x - VIEW_TILES_W // 2))
        cam_y = max(0, min(MAP_H - VIEW_TILES_H, p.y - VIEW_TILES_H // 2))

        for sy in range(VIEW_TILES_H):
            for sx in range(VIEW_TILES_W):
                mx = cam_x + sx
                my = cam_y + sy
                if not (0 <= mx < MAP_W and 0 <= my < MAP_H):
                    continue
                visible = (mx, my) in self.visible
                if not visible and (mx, my) not in self.explored:
                    continue
                if self.grid[my][mx] == WALL:
                    color = WALL_LIT if visible else WALL_DIM
                else:
                    color = FLOOR_LIT if visible else FLOOR_DIM
                pygame.draw.rect(
                    self.screen, color,
                    (sx * TILE, VIEW_TOP + sy * TILE, TILE, TILE),
                )

        if self.stairs in self.visible or self.stairs in self.explored:
            x, y = self.tile_screen(*self.stairs, cam_x, cam_y)
            self.draw_glyph(">", STAIRS_COLOR, x, y)

        for item in self.items:
            if (item.x, item.y) in self.visible:
                x, y = self.tile_screen(item.x, item.y, cam_x, cam_y)
                if item.kind == "potion":
                    self.draw_glyph("!", MAGENTA, x, y)
                else:
                    self.draw_glyph("$", GOLD_COLOR, x, y)

        for enemy in self.enemies:
            if (enemy.x, enemy.y) in self.visible:
                x, y = self.tile_screen(enemy.x, enemy.y, cam_x, cam_y)
                self.draw_glyph(enemy.glyph, enemy.color, x, y)

        x, y = self.tile_screen(p.x, p.y, cam_x, cam_y)
        self.draw_glyph("@", PLAYER_COLOR, x, y)

    def tile_screen(self, tx, ty, cam_x, cam_y):
        return (
            (tx - cam_x) * TILE + TILE // 2,
            VIEW_TOP + (ty - cam_y) * TILE + TILE // 2,
        )

    def draw_glyph(self, char, color, cx, cy):
        key = (char, color)
        img = self.glyph_cache.get(key)
        if img is None:
            img = self.glyph_font.render(char, True, color)
            self.glyph_cache[key] = img
        self.screen.blit(img, (cx - img.get_width() // 2, cy - img.get_height() // 2))

    def draw_hud(self):
        p = self.player
        pygame.draw.rect(self.screen, HUD_BG, (0, 0, WINDOW_W, HUD_H))
        pygame.draw.line(self.screen, (45, 45, 58), (0, HUD_H - 1), (WINDOW_W, HUD_H - 1))

        ratio = p.hp / p.max_hp if p.max_hp else 0
        bar_x, bar_y, bar_w, bar_h = 12, 11, 220, 22
        pygame.draw.rect(self.screen, (58, 22, 24), (bar_x, bar_y, bar_w, bar_h))
        if ratio > 0.6:
            bar_color = GREEN
        elif ratio > 0.3:
            bar_color = YELLOW
        else:
            bar_color = RED
        pygame.draw.rect(self.screen, bar_color, (bar_x, bar_y, int(bar_w * ratio), bar_h))
        pygame.draw.rect(self.screen, (200, 200, 210), (bar_x, bar_y, bar_w, bar_h), 2)
        hp_img = self.small_font.render(f"HP {p.hp}/{p.max_hp}", True, WHITE)
        self.screen.blit(
            hp_img,
            (bar_x + bar_w // 2 - hp_img.get_width() // 2,
             bar_y + bar_h // 2 - hp_img.get_height() // 2),
        )

        self.blit_text(f"Lv {p.level}", self.font, WHITE, 252, 13)
        self.blit_text(f"Depth {self.depth}", self.font, WHITE, 316, 13)
        self.blit_text(f"Gold {p.gold}", self.font, GOLD_COLOR, 408, 13)
        self.blit_text(f"Potions {p.potions}", self.font, MAGENTA, 500, 13)

        hint = self.font.render("Q: potion   Space: wait   Enter: descend", True, GRAY)
        self.screen.blit(hint, (WINDOW_W - hint.get_width() - 12, 13))

    def draw_log(self):
        pygame.draw.rect(self.screen, LOG_BG, (0, LOG_TOP, WINDOW_W, WINDOW_H - LOG_TOP))
        pygame.draw.line(self.screen, (45, 45, 58), (0, LOG_TOP), (WINDOW_W, LOG_TOP))
        y = LOG_TOP + 7
        for text, color in self.messages[-5:]:
            self.blit_text(text, self.small_font, color, 14, y)
            y += 17

    def draw_title(self):
        self.screen.fill((8, 8, 14))
        cx = WINDOW_W // 2
        self.draw_centered("@", self.big_font, PLAYER_COLOR, cx, 105)
        self.draw_centered("DUNGEON DELVER", self.big_font, YELLOW, cx, 180)
        self.draw_centered("A procedural roguelike", self.mid_font, GRAY, cx, 235)

        lines = [
            "Move: Arrow keys / WASD / hjkl   (y u b n for diagonals)",
            "Wait: Space        Drink potion: Q        Descend: Enter or .",
            "Bump into a monster to attack it.",
            "Explore all ten floors and step on the > stairs to escape.",
        ]
        for i, text in enumerate(lines):
            self.draw_centered(text, self.font, (185, 185, 195), cx, 330 + i * 32)

        self.draw_centered("Press ENTER to enter the dungeon", self.mid_font, GREEN, cx, 505)

    def draw_end(self, win):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 195))
        self.screen.blit(overlay, (0, 0))
        cx = WINDOW_W // 2
        if win:
            self.draw_centered("YOU ESCAPED THE DUNGEON!", self.big_font, GREEN, cx, 245)
        else:
            self.draw_centered("YOU DIED", self.big_font, RED, cx, 245)
        self.draw_centered(f"Depth reached: {self.depth}", self.mid_font, WHITE, cx, 320)
        self.draw_centered(
            f"Gold collected: {self.player.gold}      Level: {self.player.level}",
            self.mid_font, WHITE, cx, 365,
        )
        self.draw_centered("Press R to play again or ESC to quit", self.font, GRAY, cx, 440)

    def blit_text(self, text, font, color, x, y):
        self.screen.blit(font.render(text, True, color), (x, y))

    def draw_centered(self, text, font, color, cx, cy):
        img = font.render(text, True, color)
        self.screen.blit(img, (cx - img.get_width() // 2, cy - img.get_height() // 2))

    # -- main loop ----------------------------------------------------------
    def run(self):
        running = True
        while running:
            self.clock.tick(FPS)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYUP:
                    if event.key in self.held_keys:
                        self.held_keys.remove(event.key)
                elif event.type == pygame.WINDOWFOCUSLOST:
                    self.held_keys = []
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif self.state == TITLE:
                        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            self.new_game()
                    elif self.state == PLAYING:
                        self.handle_key(event.key)
                    elif event.key == pygame.K_r:
                        self.new_game()
            self.process_repeats()
            self.draw()
        pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()

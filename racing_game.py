# racing_game.py - Top-down racing game

from array import array

import asyncio
import zlib
import sys
import pygame
import math
import random
from pathlib import Path

# Initialize pygame
pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()

# Keep world coordinates independent of the HUD.
CANVAS_SIZE = (1280, 720)
HUD_HEIGHT = 64
WORLD_WIDTH, WORLD_HEIGHT = CANVAS_SIZE[0], CANVAS_SIZE[1] - HUD_HEIGHT
WORLD_SIZE = (WORLD_WIDTH, WORLD_HEIGHT)
window = pygame.display.set_mode(CANVAS_SIZE, pygame.RESIZABLE)
screen = pygame.Surface(CANVAS_SIZE).convert()
pygame.display.set_caption("Apex Rush")

# Game constants
FPS = 60
# Ignore long interruptions instead of replaying seconds of stale input.
MAX_FRAME_MS = 250
# Scale vehicle physics only. Countdown and lap timers follow simulation time.
RACE_PACE = 0.8
DIRECTION_KEYS = {
    pygame.K_w: pygame.K_UP, pygame.K_s: pygame.K_DOWN,
    pygame.K_a: pygame.K_LEFT, pygame.K_d: pygame.K_RIGHT,
}
# Also recognize the physical WASD cluster on other keyboard layouts.
DIRECTION_SCANCODES = {
    pygame.KSCAN_W: pygame.K_UP, pygame.KSCAN_S: pygame.K_DOWN,
    pygame.KSCAN_A: pygame.K_LEFT, pygame.KSCAN_D: pygame.K_RIGHT,
}

def direction_key(event):
    """Use the same arrow and WASD bindings for driving and menu navigation."""
    if event.key in DIRECTION_KEYS:
        return DIRECTION_KEYS[event.key]
    char = getattr(event, "unicode", "").lower()
    if len(char) == 1 and ord(char) in DIRECTION_KEYS:
        return DIRECTION_KEYS[ord(char)]
    return DIRECTION_SCANCODES.get(getattr(event, "scancode", None), event.key)


WHITE = (247, 246, 232)
RED = (252, 50, 45)
GREEN = (126, 238, 120)
YELLOW = (255, 219, 69)
INK = (20, 27, 35)
PLAYER_MARK = (198, 255, 54)
font = pygame.font.Font(None, 36)
start_font = pygame.font.Font(None, 116)
small_font = pygame.font.Font(None, 24)
marker_font = pygame.font.Font(None, 19)
clock = pygame.time.Clock()

Vector = pygame.Vector2
TOP = 98
FINISH = (685, TOP)
GRID = [(633, TOP - 30), (609, TOP + 30), (571, TOP - 30), (547, TOP + 30)]


def rounded_loop(corners):
    """Round each corner with a quadratic curve between adjacent midpoints."""
    points = list(map(Vector, corners))
    curve = []
    for i, point in enumerate(points):
        start = (points[i-1] + point) / 2
        end = (points[(i+1) % len(points)] + point) / 2
        for step in range(48):
            t = step / 48
            curve.append(start.lerp(point, t).lerp(point.lerp(end, t), t))
    return curve


def oval():
    return [Vector(x, TOP + 215) + Vector(215, 0).rotate(angle)
            for x, start in [(960, -90), (320, 90)]
            for angle in range(start, start+181, 2)]


def sample_loop(curve):
    """Space samples evenly, starting on the shared finish straight."""
    first = next(i for i, p in enumerate(curve) if p.x >= FINISH[0] and p.y == TOP)
    points = [Vector(FINISH)] + curve[first:] + curve[:first] + [Vector(FINISH)]
    lengths = [a.distance_to(b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    count = round(total / 32) * 4
    segment = 0
    start = 0
    samples = []
    for i in range(count):
        distance = i * total / count
        while start + lengths[segment] <= distance:
            start += lengths[segment]
            segment += 1
        t = (distance - start) / lengths[segment]
        samples.append(points[segment].lerp(points[segment+1], t))
    return samples


class Track:
    def __init__(self, name, width, curve, difficulty=None):
        self.difficulty = difficulty
        self.name = name
        self.width = width
        self.path = sample_loop(curve)
        self.ai_targets = self.path[::8]
        self.normals = [(self.path[(i+1) % len(self.path)] - self.path[i-1]).normalize().rotate(90)
                        for i in range(len(self.path))]
        self.background = None

    def prepare(self):
        if self.background is None:
            self.background = landscape(self)
            self.preview = pygame.transform.smoothscale(self.background, (640, 328))
        return self

    def nearest(self, position):
        return min(self.path, key=position.distance_squared_to)

    def path_index(self, car):
        return self.path.index(self.nearest(Vector(car.x, car.y)))

    def progress(self, car):
        """Estimate race order from the centerline, independently of lap scoring."""
        i = self.path_index(car)
        point = self.path[i]
        tangent = self.normals[i].rotate(-90)
        fraction = (Vector(car.x, car.y) - point).dot(tangent) / 8
        if i == 0 and car.x < FINISH[0]:
            i = len(self.path)
        return car.net_crossings + (i + fraction) / len(self.path)

    def edge(self, offset):
        return [p + n * offset for p, n in zip(self.path, self.normals)]


def circuit(name, difficulty, width, corners):
    return Track(name, width, rounded_loop(corners), difficulty)


# Cup order. Each loop starts clockwise along the same grid and finish straight.
TRACKS = [
    Track("Park Oval", 78, oval(), "Easy"),
    circuit("Sunset Bay", "Easy", 74, [
        (138, 98), (580, 98), (1150, 98), (1180, 278), (775, 558),
        (475, 568), (108, 323)]),
    circuit("Meadow Loop", "Easy", 70, [
        (242, 98), (580, 98), (1030, 98), (1195, 203), (1090, 573),
        (482, 573), (415, 373), (85, 378), (122, 198)]),
    circuit("Twin Lakes", "Medium", 65, [
        (145, 98), (580, 98), (1112, 98), (1210, 503), (948, 588),
        (655, 278), (332, 588), (70, 518)]),
    circuit("Falcon Point", "Medium", 62, [
        (152, 98), (580, 98), (1158, 98), (1195, 273), (678, 253),
        (670, 413), (1150, 408), (1105, 586), (235, 566), (70, 363)]),
    circuit("Mill Creek", "Medium", 60, [
        (115, 98), (580, 98), (872, 98), (918, 283), (1210, 263),
        (1158, 583), (745, 568), (588, 293), (355, 573), (85, 538),
        (70, 416), (385, 303), (62, 208)]),
    circuit("Harbor S", "Medium", 58, [
        (108, 98), (580, 98), (1165, 98), (1188, 263), (438, 247),
        (392, 434), (1142, 413), (1195, 588), (625, 578), (85, 573)]),
    circuit("Copper Pass", "Hard", 55, [
        (122, 98), (580, 98), (940, 98), (895, 268), (1210, 248),
        (1172, 578), (925, 588), (895, 383), (655, 428), (692, 578),
        (310, 568), (348, 393), (62, 428), (122, 263)]),
    circuit("Switchback", "Hard", 53, [
        (92, 98), (580, 98), (1180, 98), (1195, 268), (895, 243),
        (932, 408), (1195, 428), (1172, 583), (655, 568), (685, 258),
        (430, 248), (448, 583), (70, 563), (70, 428), (230, 403),
        (223, 253), (70, 273)]),
    circuit("Summit GP", "Hard", 50, [
        (100, 98), (580, 98), (1188, 98), (1172, 333), (1195, 583),
        (775, 558), (722, 418), (978, 423), (962, 243), (512, 278),
        (558, 568), (100, 588), (78, 418), (325, 423), (325, 248),
        (100, 273)]),
]


COMPLEXITIES = ("Easy", "Medium", "High")


def circuit_routes():
    """Enumerate simple loops on a 6 by 4 grid, reserving the top straight."""
    routes = {level: [] for level in COMPLEXITIES}
    path = [(1, 0), (2, 0), (3, 0), (4, 0)]

    def extend(x, y):
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            cell = (x + dx, y + dy)
            if cell == path[0]:
                if len(path) < 16 or max(p[1] for p in path) < 3:
                    continue
                turns = sum(a[0] != c[0] and a[1] != c[1]
                            for a, c in zip(path, path[2:] + path[:2]))
                if turns <= 6:
                    routes["Easy"].append(tuple(path))
                elif turns <= 10:
                    routes["Medium"].append(tuple(path))
                elif turns >= 14:
                    routes["High"].append(tuple(path))
            elif 0 <= cell[0] < 6 and 0 <= cell[1] < 4 and cell not in path:
                path.append(cell)
                extend(*cell)
                path.pop()

    extend(*path[-1])
    return routes


ROUTES = circuit_routes()


def generate_track(seed, complexity="Medium"):
    """Vary the loop, road width and corner positions without moving the grid."""
    rng = random.Random(seed)
    route = rng.choice(ROUTES[complexity])
    width = rng.randint(50, 54) if complexity == "High" else rng.randint(55, 59)
    corners = []
    for x, y in route:
        px = 100 + 216 * x + rng.randint(-10, 10)
        py = TOP + 158 * y + (rng.randint(-10, 10) if y else 0)
        corners.append((px, py))
    track = Track(f"Seed {complexity[0]}{seed}", width, rounded_loop(corners), complexity)
    track.seed = seed
    track.route = route
    return track


def fresh_cup_track(level, used):
    while True:
        track = generate_track(random.randrange(10000000, 100000000), level)
        if track.route not in used:
            return track


CUP_LEVELS = ("Easy",) * 3 + ("Medium",) * 4 + ("High",) * 3


def generate_cup(previous=()):
    """Keep layouts distinct and avoid reusing the previous cup's routes."""
    tracks = []
    used = {track.route for track in previous}
    for level in CUP_LEVELS:
        track = fresh_cup_track(level, used)
        used.add(track.route)
        tracks.append(track)
    return tracks


def track_code(track):
    return f"{track.difficulty[0]}{track.seed}"


def parse_track_code(code, level=None):
    code = code.strip().upper()
    for name in COMPLEXITIES:
        if code.startswith(name[0]):
            level, code = name, code[1:]
            break
    if not level or not code.isascii() or not code.isdigit() or len(code) > 9:
        raise ValueError("Invalid track seed")
    return int(code), level


class SlotMismatch(ValueError):
    pass


def cup_track_from_code(code, index):
    seed, level = parse_track_code(code)
    required = CUP_LEVELS[index]
    if level != required:
        raise SlotMismatch(f"Race {index + 1} needs {required}. You pasted {level}.")
    return generate_track(seed, level)


def cup_code(tracks):
    # Keep standard lineups compatible with releases that only understand CUP1.
    if (tuple(t.difficulty for t in tracks) == CUP_LEVELS
            and all(10000000 <= t.seed < 100000000 for t in tracks)
            and len({t.route for t in tracks}) == len(tracks)):
        body = "CUP1-" + "-".join(str(t.seed) for t in tracks)
    else:
        body = "CUP2-" + "-".join(track_code(t) for t in tracks)
    return f"{body}-{zlib.crc32(body.encode()):08X}"


def decode_cup(code):
    body, _, checksum = code.strip().upper().rpartition("-")
    version, *seeds = body.split("-")
    if len(seeds) != len(CUP_LEVELS) or checksum != f"{zlib.crc32(body.encode()):08X}":
        raise ValueError("Invalid cup seed")
    if version == "CUP2":
        return [cup_track_from_code(seed, i) for i, seed in enumerate(seeds)]
    if version != "CUP1" or any(len(seed) != 8 or not seed.isascii() or not seed.isdigit()
                                or seed.startswith("0") for seed in seeds):
        raise ValueError("Invalid cup seed")
    tracks = [generate_track(int(seed), level) for seed, level in zip(seeds, CUP_LEVELS)]
    if len({track.route for track in tracks}) != len(tracks):
        raise ValueError("Duplicate track layout")
    return tracks


def landscape(track):
    rng = random.Random(72)
    ground = pygame.Surface(WORLD_SIZE).convert()
    ground.fill((74, 145, 71))
    for x in range(0, WORLD_WIDTH, 84):
        ground.fill((79, 151, 74), (x, 0, 42, WORLD_HEIGHT))
    for _ in range(39000):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        shade = rng.choice([(62, 132, 64), (103, 164, 77), (88, 155, 69)])
        pygame.draw.line(ground, shade, (x, y), (x+1, y-rng.randrange(3)))

    for _ in range(425):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        r = rng.randint(10, 23)
        pos = Vector(x, y)
        if pos.distance_to(track.nearest(pos)) < track.width + r + 20:
            continue
        pygame.draw.circle(ground, (44, 108, 57), (x+4, y+6), r)
        pygame.draw.circle(ground, (23, 86, 54), (x, y), r)
        for dx, dy in [(3, 1), (-4, 3), (0, -5)]:
            center = (x + dx*r//10, y + dy*r//10)
            pygame.draw.circle(ground, (36, rng.randint(103, 132), 60), center, r*3//5)
            pygame.draw.circle(ground, (85, 155, 64), (center[0]-2, center[1]-3), r//3)

    road = ground.copy()
    # The asphalt pixels define both the visible road and the collision mask.
    asphalt = pygame.Surface(WORLD_SIZE, pygame.SRCALPHA)
    # Sweep discs along the path so tight inside bends cannot fold over.
    for point in track.path:
        pygame.draw.circle(road, WHITE, point, track.width + 8)
        pygame.draw.circle(asphalt, (69, 73, 78), point, track.width)
    for side in (-1, 1):
        edge = track.edge(side * track.width)
        border = track.edge(side * (track.width + 8))
        for i in range(len(edge)):
            bend = track.normals[i].distance_to(track.normals[i-1]) > 0.01
            color = RED if bend and i % 4 < 2 else WHITE
            pygame.draw.polygon(road, color, [edge[i-1], border[i-1], border[i], edge[i]])
    track.mask = pygame.mask.from_surface(asphalt)
    for _ in range(120000):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        if track.mask.get_at((x, y)):
            v = rng.randint(55, 84)
            asphalt.set_at((x, y), (v, v+4, v+9))
    road.blit(asphalt, (0, 0))

    for x, y in GRID:
        pygame.draw.lines(road, WHITE, False,
                          [(x-22,y-15), (x+24,y-15), (x+24,y+15), (x-22,y+15)], 2)
    for row in range(math.ceil(track.width / 4)):
        for col in range(3):
            color = WHITE if (row+col)%2 else INK
            road.fill(color, (FINISH[0]-12+8*col, TOP-track.width+8*row, 8, min(8, 2*track.width-8*row)))
    return road


def formula_car(color):
    sprite = pygame.Surface((44, 24), pygame.SRCALPHA)
    for x in (8, 32):
        pygame.draw.line(sprite, INK, (x, 3), (x, 21), 3)
        for y in (0, 17):
            pygame.draw.rect(sprite, (12, 15, 20), (x-5, y, 11, 7), border_radius=2)
            sprite.fill((66, 70, 76), (x-3, y+1, 7, 1))
    for x in (0, 39):
        sprite.fill(color, (x, 2, 5, 20))
        sprite.fill(WHITE, (x+1, 3, 1, 18))
    pygame.draw.polygon(sprite, color, [(3,9),(15,4),(27,4),(30,9),(43,10),
                                        (43,14),(30,15),(27,20),(15,20),(3,15)])
    for y in (6, 17):
        sprite.fill(WHITE, (15, y, 11, 1))
    sprite.fill(WHITE, (29, 11, 12, 2))
    pygame.draw.circle(sprite, INK, (22, 12), 5)
    pygame.draw.circle(sprite, YELLOW, (22, 12), 3)
    sprite.fill(INK, (23, 10, 2, 4))
    return sprite


def format_time(milliseconds):
    minutes, remainder = divmod(milliseconds, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{millis // 10:02d}"


class Car:
    """A race car."""

    def __init__(self, x, y, color, name="Player", is_player=False, start_angle=0):
        self.x = x
        self.y = y
        self.color = color
        self.name = name
        self.is_player = is_player

        # Car physics
        self.angle = start_angle  # radians, 0 = right
        self.speed = 0
        self.max_speed = 6 if is_player else 5
        self.acceleration = 0.15
        self.braking = 0.2
        self.friction = 0.05 * RACE_PACE
        self.turn_speed = 0.04  # radians per simulation step

        self.sprite = formula_car(color)
        self.net_crossings = -1  # The grid is behind the stripe.
        self.laps_completed = 0
        self.total_laps = 5
        self.finished = False
        self.lap_started_at = 0
        self.best_lap = None
        self.on_kerb = False
        self.race_time = 0

    def accelerate(self):
        self.speed = min(self.speed + self.acceleration * RACE_PACE, self.max_speed)

    def brake(self):
        self.speed = max(self.speed - self.braking * RACE_PACE, -self.max_speed / 2)

    def turn_left(self):
        if abs(self.speed) > 0.5:
            self.angle -= self.turn_speed * RACE_PACE * (self.speed / self.max_speed)

    def turn_right(self):
        if abs(self.speed) > 0.5:
            self.angle += self.turn_speed * RACE_PACE * (self.speed / self.max_speed)

    def update(self, track, race_ms):
        """Update car position and state."""
        if self.finished:
            return

        self.race_time = race_ms

        # Apply friction
        if abs(self.speed) < self.friction:
            self.speed = 0
        elif self.speed > 0:
            self.speed -= self.friction
        elif self.speed < 0:
            self.speed += self.friction

        previous_x = self.x
        distance = self.speed * RACE_PACE
        self.x += math.cos(self.angle) * distance
        self.y += math.sin(self.angle) * distance

        self._resolve_track_contact(track)
        self._check_finish(previous_x, track)

    def _check_finish(self, previous_x, track):
        line_x, line_y = FINISH
        if abs(self.y - line_y) > track.width:
            return
        if self.x < line_x <= previous_x:
            self.net_crossings -= 1
            return
        if not previous_x < line_x <= self.x:
            return

        self.net_crossings += 1
        # Re-crossing after reversing must not award a lap or reset its timer.
        if self.net_crossings <= self.laps_completed:
            return
        duration = self.race_time - self.lap_started_at
        if self.best_lap is None or duration < self.best_lap:
            self.best_lap = duration
        self.laps_completed += 1
        if self.laps_completed == self.total_laps:
            self.finished = True
        else:
            self.lap_started_at = self.race_time

    def _rotated_sprite(self):
        return pygame.transform.rotozoom(self.sprite, -math.degrees(self.angle), 1)

    def _resolve_track_contact(self, track):
        was_on_kerb = self.on_kerb
        self.on_kerb = False
        position = Vector(self.x, self.y)
        inward = track.nearest(position) - position
        if inward.length() < track.width - 29:
            return

        sprite = self._rotated_sprite()
        mask = pygame.mask.from_surface(sprite)
        area = mask.count()
        rect = sprite.get_rect(center=(round(self.x), round(self.y)))
        if track.mask.overlap_area(mask, rect.topleft) == area:
            return

        # Keep tangential movement and push only the overlapping pixels clear.
        inward.normalize_ip()
        while track.mask.overlap_area(mask, rect.topleft) < area:
            self.x += inward.x
            self.y += inward.y
            rect.center = round(self.x), round(self.y)
        self.on_kerb = True
        # Apply the impact penalty once, then use normal kerb drag while sliding.
        if self.is_player and not was_on_kerb:
            self.speed *= 0.85
        else:
            self.speed *= 0.94 ** RACE_PACE

    def draw(self, surface):
        sprite = self._rotated_sprite()
        rect = sprite.get_rect(center=(round(self.x), round(self.y)))
        if self.is_player:
            # Outline the rotated silhouette without enlarging the collision mask.
            outline = pygame.mask.from_surface(sprite).outline()
            points = [(rect.x + x, rect.y + y) for x, y in outline]
            pygame.draw.lines(surface, INK, True, points, 7)
            pygame.draw.lines(surface, PLAYER_MARK, True, points, 5)
        surface.blit(sprite, rect)
        if self.is_player:
            self._draw_marker(surface, rect)

    def _draw_marker(self, surface, rect):
        # Keep the pointer clear of the wings and flip it near the top edge.
        above = rect.top >= 26
        direction = 1 if above else -1
        x = rect.centerx
        tip = rect.top - 4 if above else rect.bottom + 4
        base = tip - direction * 5
        tag = pygame.Rect(0, 0, 24, 16)
        tag.center = (x, base - direction * 8)
        tag.clamp_ip(surface.get_rect())
        pygame.draw.rect(surface, PLAYER_MARK, tag, border_radius=4)
        pygame.draw.polygon(surface, PLAYER_MARK, [(x-4, base), (x+4, base), (x, tip)])
        text = marker_font.render("P1", True, INK)
        surface.blit(text, text.get_rect(center=tag.center))


class AICar(Car):
    """AI-controlled car."""

    # Top speed multiplier and acceleration per frame.
    PACE = {"Hard": (1.0, 0.15), "Medium": (0.98, 0.148), "Easy": (0.96, 0.146)}

    def __init__(self, x, y, color, name, start_angle=0, *, difficulty="Hard", base_speed=None):
        super().__init__(x, y, color, name, is_player=False, start_angle=start_angle)
        self.difficulty = difficulty
        speed_factor, self.acceleration = self.PACE[difficulty]
        if base_speed is None:
            base_speed = 5.5 + random.uniform(0.3, 0.8)
        self.max_speed = base_speed * speed_factor
        self.steering_noise = random.uniform(-0.005, 0.005)
        self.target_index = 1

    def update(self, track, race_ms):
        if self.finished:
            return
        previous_x = self.x
        super().update(track, race_ms)

        # Steering targets guide the AI only. Lap scoring never checks them.
        if self.target_index == 0:
            if previous_x < FINISH[0] <= self.x and abs(self.y - TOP) <= track.width:
                self.target_index = 1
        elif track.ai_targets[self.target_index].distance_to((self.x, self.y)) < track.width:
            self.target_index = (self.target_index + 1) % len(track.ai_targets)

    def update_ai(self, track):
        """AI steering logic."""
        if self.finished:
            return

        target = track.ai_targets[self.target_index]

        # Calculate angle to target
        dx = target[0] - self.x
        dy = target[1] - self.y
        target_angle = math.atan2(dy, dx)

        # Calculate angle difference
        angle_diff = target_angle - self.angle
        # Normalize to [-pi, pi]
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi

        turn = (0.105 + self.steering_noise) * RACE_PACE
        self.angle += max(-turn, min(turn, angle_diff))
        if abs(angle_diff) > 0.55 and self.speed > 4:
            self.brake()
        else:
            self.accelerate()


TRIAL = "Time Trial"
SINGLE = "Single Race"
CUP = "Cup"
RANDOM_CUP = "Random Cup"
CUP_MODES = (CUP, RANDOM_CUP)
RANDOM = "Random Track"
POINTS = (10, 6, 4, 2)
CONTINUE = pygame.Rect(490, 608, 300, 58)


def label(surface, message, face, color, x, y):
    text = face.render(message, True, color)
    surface.blit(text, text.get_rect(center=(x, y)))


class TitleMenu:
    def __init__(self):
        image = pygame.image.load(Path(__file__).with_name("assets") / "apex.png").convert()
        self.poster = pygame.Surface(CANVAS_SIZE).convert()
        # Anchor the car on the right and blend the sky into the menu.
        art = pygame.transform.smoothscale(image, (960, 816))
        self.poster.fill(art.get_at((0, 250)))
        art = art.convert_alpha()
        for x in range(160):
            art.fill((255, 255, 255, round(255 * x / 159)), (x, 0, 1, 816),
                     pygame.BLEND_RGBA_MULT)
        self.poster.blit(art, (320, -56))
        title = pygame.font.Font(None, 115)
        title.set_italic(True)
        for word, color, y in [("APEX", WHITE, 161), ("RUSH", YELLOW, 237)]:
            label(self.poster, word, title, color, 210, y)
        self.show_modes(False)

    def show_modes(self, choosing):
        self.choosing = choosing
        self.options = (TRIAL, SINGLE, CUP, RANDOM_CUP, RANDOM) if choosing else ("New Game",)
        if not choosing and sys.platform != "emscripten":
            self.options += ("Exit",)
        self.selected = 0
        self.buttons = [pygame.Rect(70, (305 if choosing else 335) + i * 64, 280, 54)
                        for i in range(len(self.options))]

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.show_modes(False)
            elif direction_key(event) in (pygame.K_UP, pygame.K_LEFT, pygame.K_DOWN, pygame.K_RIGHT):
                step = -1 if direction_key(event) in (pygame.K_UP, pygame.K_LEFT) else 1
                self.selected = (self.selected + step) % len(self.options)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return self.options[self.selected]
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            for i, button in enumerate(self.buttons):
                if button.collidepoint(event.pos):
                    self.selected = i
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        return self.options[i]

    def draw(self, surface):
        surface.blit(self.poster, (0, 0))
        for i, button in enumerate(self.buttons):
            active = i == self.selected
            pygame.draw.rect(surface, YELLOW if active else INK, button, border_radius=5)
            pygame.draw.rect(surface, YELLOW if active else WHITE, button, 2, border_radius=5)
            label(surface, self.options[i].upper(), font, INK if active else WHITE, *button.center)
        if self.choosing:
            label(surface, "ESC   /   BACK", small_font, WHITE, 210, 646)


class Championship:
    def __init__(self):
        self.results = {}

    def record(self, finishers):
        for place, car in enumerate(finishers):
            self.results.setdefault(car.name, []).append(place)

    def points(self, name):
        return sum(POINTS[p] for p in self.results[name])

    def standings(self):
        def rank(name):
            places = self.results[name]
            counts = tuple(places.count(i) for i in range(len(POINTS)))
            return self.points(name), counts, -places[-1]
        return sorted(self.results, key=rank, reverse=True)


class RaceMenu:
    def __init__(self, mode=SINGLE):
        self.mode = mode
        self.tracks = generate_cup() if mode == RANDOM_CUP else TRACKS
        laps = (3, 5, 7, 10)
        if mode == TRIAL:
            laps += (None,)
        opponents = (0, 1, 2, 3) if mode == RANDOM else (1, 2, 3)
        self.choices = [range(len(self.tracks)), laps, opponents]
        self.values = [0, 5, 3]
        self.fields = {TRIAL: [0, 1], SINGLE: [0, 1, 2], CUP: [1, 2], RANDOM_CUP: [1, 2], RANDOM: [3, 1, 2]}[mode]
        self.selected = self.fields[0]
        self.rows = {field: pygame.Rect(792, 220 + i * 76, 408, 62)
                     for i, field in enumerate(self.fields)}
        self.navigation = [*self.fields, "start"]
        self.preview_index = 0
        self.preview_arrows = {}
        self.regenerate_buttons = {}
        self.seed_actions = {}
        self.seed_status = ""
        self.clipboard_pending = False
        if mode in CUP_MODES:
            self.preview_arrows = {-1: pygame.Rect(80, 152, 60, 48),
                                   1: pygame.Rect(660, 152, 60, 48)}
            self.navigation.insert(0, "preview")
        if mode == RANDOM_CUP:
            self.regenerate_buttons = {
                "REGENERATE THIS TRACK": pygame.Rect(80, 600, 310, 42),
                "REGENERATE ALL": pygame.Rect(410, 600, 310, 42),
            }
            self.seed_actions = {"COPY TRACK SEED": pygame.Rect(80, 548, 310, 42),
                                 "PASTE TRACK SEED": pygame.Rect(410, 548, 310, 42)}
            self.navigation[1:1] = [*self.seed_actions, *self.regenerate_buttons]
            cup_actions = {"COPY CUP SEED": pygame.Rect(792, 566, 198, 44),
                                 "PASTE CUP SEED": pygame.Rect(1002, 566, 198, 44)}
            self.seed_actions.update(cup_actions)
            self.navigation.extend(cup_actions)
        self.start = pygame.Rect(792, 464, 408, 64)
        self.title = pygame.font.Font(None, 68)

    def load_cup(self, code):
        try:
            self.tracks = decode_cup(code)
        except SlotMismatch as error:
            self.seed_status = str(error)
            return
        except ValueError:
            self.seed_status = "Invalid cup seed. Cup unchanged."
            return
        self.preview_index = 0
        self.seed_status = "Cup loaded • 10 tracks"

    def load_code(self, code):
        index = self.preview_index
        try:
            self.tracks[index] = cup_track_from_code(code, index)
        except SlotMismatch as error:
            self.seed_status = str(error)
            return
        except ValueError:
            self.seed_status = "Use a track seed starting with E, M or H."
            return
        self.seed_status = f"Race {index + 1} updated"

    def seed_action(self, action):
        self.share_seed(action.startswith("PASTE"), "TRACK" in action)

    def share_seed(self, paste, track):
        self.clipboard_load = self.load_code if track else self.load_cup
        self.copy_message = "Track seed copied" if track else "Cup seed copied"
        code = track_code(self.tracks[self.preview_index]) if track else cup_code(self.tracks)
        if sys.platform == "emscripten":
            import platform
            self.clipboard_pending = True
            self.seed_status = ""
            platform.window.apexClipboard("paste" if paste else "copy", code, "track" if track else "cup")
            return
        try:
            if hasattr(pygame.scrap, "get_text"):
                if paste:
                    self.clipboard_load(pygame.scrap.get_text() or "")
                else:
                    pygame.scrap.put_text(code)
            else:
                if not pygame.scrap.get_init():
                    pygame.scrap.init()
                # Pygame 2.6 on X11 rejects plain SCRAP_TEXT on writes.
                utf8 = "text/plain;charset=utf-8"
                if paste:
                    data = (pygame.scrap.get(utf8) or pygame.scrap.get("UTF8_STRING")
                            or pygame.scrap.get(pygame.SCRAP_TEXT) or b"")
                    self.clipboard_load(data.decode().strip("\x00"))
                else:
                    mime = utf8 if pygame.display.get_driver() == "x11" else pygame.SCRAP_TEXT
                    pygame.scrap.put(mime, code.encode() + b"\x00")
            if not paste:
                self.seed_status = self.copy_message
        except (pygame.error, UnicodeError, AttributeError, NotImplementedError):
            self.seed_status = "Clipboard unavailable"

    def poll_clipboard(self):
        import platform
        result = platform.window.apexClipboardResult
        if result:
            self.clipboard_pending = False
            if result.startswith("paste:"):
                self.clipboard_load(result[6:])
            else:
                self.seed_status = self.copy_message if result == "copied" else ""

    def regenerate(self, action):
        self.seed_status = ""
        if action == "REGENERATE ALL":
            self.tracks = generate_cup(self.tracks)
        else:
            level = self.tracks[self.preview_index].difficulty
            used = {track.route for track in self.tracks}
            self.tracks[self.preview_index] = fresh_cup_track(level, used)

    def adjust(self, step):
        if self.selected == "preview":
            self.seed_status = ""
            self.preview_index = max(0, min(self.preview_index + step, len(self.tracks) - 1))
            return
        choices = self.choices[self.selected]
        index = choices.index(self.values[self.selected]) + step
        if 0 <= index < len(choices):
            self.values[self.selected] = choices[index]

    def handle_event(self, event):
        if self.clipboard_pending:
            return False
        if event.type == pygame.KEYDOWN:
            if (self.seed_actions and getattr(event, "mod", 0) & (pygame.KMOD_CTRL | pygame.KMOD_META)
                    and event.key in (pygame.K_c, pygame.K_v)):
                self.share_seed(event.key == pygame.K_v, bool(event.mod & pygame.KMOD_SHIFT))
                return False
            if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                if self.selected in self.seed_actions:
                    self.seed_action(self.selected)
                    return False
                if self.selected in self.regenerate_buttons:
                    self.regenerate(self.selected)
                    return False
                return True
            key = direction_key(event)
            if key in (pygame.K_UP, pygame.K_DOWN):
                step = -1 if key == pygame.K_UP else 1
                index = (self.navigation.index(self.selected) + step) % len(self.navigation)
                self.selected = self.navigation[index]
            elif key in (pygame.K_LEFT, pygame.K_RIGHT) and (
                    self.selected in self.rows or self.selected == "preview"):
                self.adjust(-1 if key == pygame.K_LEFT else 1)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for action, rect in self.seed_actions.items():
                if rect.collidepoint(event.pos):
                    self.selected = action
                    self.seed_action(action)
                    return False
            for step, rect in self.preview_arrows.items():
                if rect.collidepoint(event.pos):
                    self.selected = "preview"
                    self.adjust(step)
                    return False
            for action, rect in self.regenerate_buttons.items():
                if rect.collidepoint(event.pos):
                    self.selected = action
                    self.regenerate(action)
                    return False
            if self.start.collidepoint(event.pos):
                return True
            for i, rect in self.rows.items():
                if rect.collidepoint(event.pos):
                    self.selected = i
                    if event.pos[0] >= rect.right - 54:
                        self.adjust(1)
                    elif event.pos[0] < rect.left + 54:
                        self.adjust(-1)
        return False

    def _draw_cup_preview(self, surface):
        track = self.tracks[self.preview_index]
        label(surface, "TRACK PREVIEW", small_font, YELLOW, 400, 130)
        surface.blit(track.prepare().preview, (80, 212))
        header = pygame.Rect(80, 152, 640, 48)
        pygame.draw.rect(surface, (35, 46, 58), header, border_radius=8)
        if self.selected == "preview":
            pygame.draw.rect(surface, YELLOW, header, 2, border_radius=8)
        caption = f"Race {self.preview_index + 1}/{len(self.tracks)}   •   {track.name}   •   {track.difficulty}"
        label(surface, caption, font, WHITE, *header.center)
        for step, rect in self.preview_arrows.items():
            enabled = 0 <= self.preview_index + step < len(self.tracks)
            color = YELLOW if enabled else (98, 112, 126)
            x, y = rect.center
            pygame.draw.lines(surface, color, False, [(x - step * 5, y - 9),
                              (x + step * 5, y), (x - step * 5, y + 9)], 4)
        if self.seed_status:
            label(surface, self.seed_status, small_font, YELLOW, 996, 630)
        for action, rect in (self.regenerate_buttons | self.seed_actions).items():
            pygame.draw.rect(surface, (35, 46, 58), rect, border_radius=8)
            if self.selected == action:
                pygame.draw.rect(surface, YELLOW, rect, 2, border_radius=8)
            label(surface, action, small_font, WHITE, *rect.center)

    def draw(self, surface):
        surface.fill(INK)

        def label(message, face, color, x, y):
            text = face.render(message, True, color)
            surface.blit(text, text.get_rect(center=(x, y)))

        cup = self.mode in CUP_MODES
        label(self.mode.upper(), self.title, WHITE, 640, 90 if cup else 130)
        track, laps, opponents = self.values[:3]
        if cup:
            self._draw_cup_preview(surface)
        else:
            surface.blit(self.tracks[track].prepare().preview, (80, 200))
        if not cup and self.mode != RANDOM:
            difficulty = self.tracks[track].difficulty
            label(f"Track {track + 1} of {len(self.tracks)}   /   {difficulty}",
                  small_font, YELLOW, 400, 552)
        options = [("TRACK", self.tracks[track].name), ("LAPS", "Infinite" if laps is None else str(laps)),
                   ("OPPONENTS", str(opponents))]
        if self.mode == RANDOM:
            options.append(("COMPLEXITY", self.values[3]))
        if self.mode in CUP_MODES:
            summary = f"All {len(self.tracks)} tracks in order"
            if self.mode == RANDOM_CUP:
                levels = [t.difficulty for t in self.tracks]
                summary = "  /  ".join(f"{levels.count(level)} {level}" for level in COMPLEXITIES)
            label(summary, font, WHITE, 996, 397)
            label("Points per race    10 / 6 / 4 / 2", small_font, YELLOW, 996, 428)
        elif self.mode == TRIAL:
            label("Solo time trial", font, WHITE, 996, 397)
            label("Beat your best lap. Esc to pause.", small_font, YELLOW, 996, 428)
        for i, rect in self.rows.items():
            name, value = options[i]
            pygame.draw.rect(surface, (35, 46, 58), rect, border_radius=8)
            if self.selected == i:
                pygame.draw.rect(surface, YELLOW, rect, 2, border_radius=8)
            label(name, small_font, YELLOW, rect.centerx, rect.centery - 12)
            label(value, font, WHITE, rect.centerx, rect.centery + 12)
            low, high = self.choices[i][0], self.choices[i][-1]
            if low != high:
                muted = (98, 112, 126)
                label("<", font, WHITE if self.values[i] != low else muted,
                      rect.left + 27, rect.centery)
                label(">", font, WHITE if self.values[i] != high else muted,
                      rect.right - 27, rect.centery)

        pygame.draw.rect(surface, YELLOW, self.start, border_radius=8)
        label("START CUP" if cup else "START RACE", font, INK, *self.start.center)
        if cup:
            label(f"Starts at Race 1    •    {self.tracks[0].name}",
                  small_font, WHITE, self.start.centerx, self.start.bottom + 27)
        if self.selected == "start":
            pygame.draw.rect(surface, WHITE, self.start.inflate(10, 10), 3, border_radius=12)
        label("Arrows or WASD to navigate     /     Enter or Space to select     /     Esc to go back",
              small_font, WHITE, 640, 680 if self.mode == RANDOM_CUP else 660)


class RandomMenu(RaceMenu):
    def __init__(self):
        super().__init__(RANDOM)
        self.choices.append(COMPLEXITIES)
        self.values.append("Medium")
        self.navigation = [*self.fields, "generate", "start", "seed", "copy", "paste"]
        self.start.top = 530
        self.seed_box = pygame.Rect(80, 542, 300, 52)
        self.copy_button = pygame.Rect(390, 542, 160, 52)
        self.paste_button = pygame.Rect(560, 542, 160, 52)
        self.generate_button = pygame.Rect(792, 448, 408, 62)
        self.editing = False
        self.tracks = []
        self.generate()

    def adjust(self, step):
        previous = self.values[3]
        super().adjust(step)
        if previous != self.values[3]:
            self.generate(self.seed)

    def generate(self, seed=None):
        if seed is None:
            # A different seed can still produce the same basic layout.
            while True:
                seed = random.randrange(10000000, 100000000)
                track = generate_track(seed, self.values[3])
                if not self.tracks or track.route != self.tracks[0].route:
                    break
        else:
            track = generate_track(seed, self.values[3])
        self.seed = seed
        self.tracks = [track]
        self.code = track_code(track)
        self.editing = False
        self.seed_status = "Click the seed to edit or paste"

    def apply_seed(self):
        if not self.editing:
            return True
        return self.load_code(self.draft)

    def load_code(self, code):
        try:
            seed, level = parse_track_code(code, self.values[3])
        except ValueError:
            self.seed_status = "Enter 1 to 9 digits, optionally after E, M or H"
            return False
        self.values[3] = level
        self.generate(seed)
        return True

    def clipboard(self, paste=False):
        if paste or self.apply_seed():
            self.share_seed(paste, track=True)

    @staticmethod
    def is_generate_key(event):
        if getattr(event, "mod", 0) & (pygame.KMOD_CTRL | pygame.KMOD_META):
            return False
        return (event.key == pygame.K_g or getattr(event, "scancode", None) == pygame.KSCAN_G
                or getattr(event, "unicode", "").lower() == "g")

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if getattr(event, "mod", 0) & (pygame.KMOD_CTRL | pygame.KMOD_META):
                if event.key in (pygame.K_c, pygame.K_v):
                    self.clipboard(event.key == pygame.K_v)
                return False
            if self.is_generate_key(event):
                self.generate()
                return False
            if self.editing:
                if event.key == pygame.K_RETURN:
                    self.apply_seed()
                elif event.key == pygame.K_BACKSPACE:
                    self.draft = self.draft[:-1]
                elif event.key == pygame.K_ESCAPE:
                    self.editing = False
                    self.seed_status = "Click the seed to edit or paste"
                else:
                    char = getattr(event, "unicode", "").upper()
                    if not self.draft and char in ("E", "M", "H"):
                        self.draft = char
                    elif char.isdecimal() and len(self.draft.lstrip("EMH")) < 9:
                        self.draft += char
                return False
            if event.key in (pygame.K_RETURN, pygame.K_SPACE):
                if self.selected == "generate":
                    self.generate()
                    return False
                if self.selected in ("copy", "paste"):
                    self.clipboard(self.selected == "paste")
                    return False
                if self.selected == "seed":
                    self.begin_edit()
                    return False
            if event.key == pygame.K_TAB:
                self.begin_edit()
                return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.seed_box.collidepoint(event.pos):
                self.begin_edit()
                return False
            if self.generate_button.collidepoint(event.pos):
                self.generate()
                return False
            if self.paste_button.collidepoint(event.pos):
                self.clipboard(True)
                return False
            if self.copy_button.collidepoint(event.pos):
                self.clipboard()
                return False
            if self.editing and not self.apply_seed():
                return False
        return super().handle_event(event)

    def begin_edit(self):
        self.selected = "seed"
        self.editing = True
        self.draft = ""
        self.seed_status = "Enter to preview    /    Esc to cancel"

    def draw(self, surface):
        super().draw(surface)
        pygame.draw.rect(surface, YELLOW, self.generate_button, border_radius=8)
        label(surface, "GENERATE TRACK  [G]", font, INK, *self.generate_button.center)
        pygame.draw.rect(surface, (35, 46, 58), self.copy_button, border_radius=8)
        label(surface, "COPY SEED", small_font, YELLOW, *self.copy_button.center)
        pygame.draw.rect(surface, (35, 46, 58), self.paste_button, border_radius=8)
        label(surface, "PASTE SEED", small_font, YELLOW, *self.paste_button.center)
        pygame.draw.rect(surface, YELLOW if self.editing else WHITE, self.seed_box, 2, 8)
        for name, rect in (("generate", self.generate_button), ("copy", self.copy_button),
                           ("seed", self.seed_box), ("paste", self.paste_button)):
            if self.selected == name:
                pygame.draw.rect(surface, WHITE, rect.inflate(10, 10), 3, border_radius=12)
        value = self.draft + "|" if self.editing else self.code
        label(surface, f"SEED   {value}", small_font, WHITE, *self.seed_box.center)
        label(surface, self.seed_status, small_font, WHITE, 400, 614)


class Game:
    """Main game class."""

    def __init__(self, menu, championship=None):
        self.menu = menu
        track, laps, opponents = menu.values[:3]
        self.cup = championship
        if menu.mode in CUP_MODES:
            self.cup = championship or Championship()
        elif menu.mode == TRIAL:
            opponents = 0
        self.track = menu.tracks[track].prepare()
        self.game_over = False
        self.won = False
        self.showing_standings = False
        self.held_keys = {}
        self.paused = False
        self.last_frame_ms = pygame.time.get_ticks()
        self.step_remainder = 0
        self.race_steps = 0
        self.pause_choice = 0
        self.countdown = 3 * FPS
        self.go_frames = 0
        self.finished_positions = []
        self.background = self.track.background
        self.player = Car(*GRID[0], RED, is_player=True)
        self.cars = [self.player]
        # Add rivals in descending difficulty as the opponent count increases.
        rivals = [
            ((255, 157, 30), "Blaze", "Hard"),
            ((30, 218, 248), "Storm", "Medium"),
            ((182, 101, 255), "Shadow", "Easy"),
        ]
        # Share the speed roll so random variation cannot outweigh the small pace gaps.
        base_speed = 5.5 + random.uniform(0.3, 0.8)
        for i, (color, name, difficulty) in enumerate(rivals[:opponents], 1):
            self.cars.append(AICar(*GRID[i], color, name, difficulty=difficulty,
                                   base_speed=base_speed))
        for car in self.cars:
            car.total_laps = laps
            car.turn_speed = 0.04 + (78 - self.track.width) * 0.0025

    def _overlay_buttons(self):
        x, y = screen.get_rect().center
        actions = ["RESTART RACE", "EXIT TO MAIN MENU"]
        if self.paused:
            actions.insert(0, "RESUME")
            top = y - 57
            return [(action, pygame.Rect(x - 150, top + 64 * i, 300, 50))
                    for i, action in enumerate(actions)]
        top = y + self._results_height() // 2 - 82
        if self.cup:
            return [("CONTINUE", pygame.Rect(x - 134, top, 268, 52))]
        return [(action, pygame.Rect(x - 276 + 284 * i, top, 268, 52))
                for i, action in enumerate(actions)]

    def _results_height(self):
        return 344 if self.menu.mode == TRIAL else 270 + 52 * len(self.cars)

    def _resume(self):
        self.paused = False
        self.pause_choice = 0
        self.last_frame_ms = pygame.time.get_ticks()

    def _select_pause_option(self, index):
        action, _ = self._overlay_buttons()[index]
        if action == "RESUME":
            self._resume()
        elif action == "RESTART RACE":
            self.__init__(self.menu, self.cup)
        elif action == "CONTINUE":
            self.showing_standings = True
        else:
            return True
        return False

    def _handle_overlay(self, event):
        buttons = self._overlay_buttons()
        if event.type == pygame.KEYDOWN:
            key = direction_key(event)
            if key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                step = -1 if key in (pygame.K_UP, pygame.K_LEFT) else 1
                self.pause_choice = (self.pause_choice + step) % len(buttons)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return self._select_pause_option(self.pause_choice)
        elif event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
            for i, (_, rect) in enumerate(buttons):
                if rect.collidepoint(event.pos):
                    self.pause_choice = i
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        return self._select_pause_option(i)
        return False

    def handle_event(self, event):
        """Return True when the player requests the main menu."""
        if self.cup and (self.won or self.game_over) and not self.showing_standings:
            return self._handle_overlay(event)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if self.game_over or self.won:
                return True
            if not self.paused:
                self.paused = True
                self.pause_choice = 0
                self.held_keys.clear()
            else:
                self._resume()
            return False
        if self.paused or (not self.cup and (self.won or self.game_over)):
            return self._handle_overlay(event)
        if self.showing_standings:
            advance = (event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE))
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                advance = CONTINUE.collidepoint(event.pos)
            if advance:
                if self.menu.values[0] == len(self.menu.tracks) - 1:
                    return True
                self.menu.values[0] += 1
                self.__init__(self.menu, self.cup)
            return False
        if event.type == pygame.WINDOWFOCUSLOST:
            self.held_keys.clear()
        elif event.type == pygame.KEYDOWN:
            scan = getattr(event, "scancode", None)
            action = direction_key(event)
            self.held_keys[scan or event.key] = action
        elif event.type == pygame.KEYUP:
            self.held_keys.pop(getattr(event, "scancode", None) or event.key, None)

    def advance(self, now_ms, suspended=False):
        """Run fixed physics steps, retaining fractional steps across rendered frames."""
        elapsed = now_ms - self.last_frame_ms
        self.last_frame_ms = now_ms
        if suspended or self.paused or self.game_over or self.won:
            return
        if not 0 < elapsed <= MAX_FRAME_MS:
            return
        # Accumulate in milliseconds times FPS so 1/60 s never rounds to 16 ms.
        steps, self.step_remainder = divmod(self.step_remainder + elapsed * FPS, 1000)
        for _ in range(steps):
            self.update()

    def update(self):
        """Advance the entire race by one fixed simulation step."""
        if self.paused or self.game_over or self.won:
            return

        if self.countdown > 0:
            self.countdown -= 1
            if not self.countdown:
                self.go_frames = FPS * 3 // 4
            return
        self.race_steps += 1
        race_ms = self.race_steps * 1000 // FPS
        if self.go_frames:
            self.go_frames -= 1

        actions = () if self.player.finished else self.held_keys.values()
        if pygame.K_UP in actions:
            self.player.accelerate()
        if pygame.K_DOWN in actions:
            self.player.brake()
        if pygame.K_LEFT in actions:
            self.player.turn_left()
        if pygame.K_RIGHT in actions:
            self.player.turn_right()

        # Update player
        self.player.update(self.track, race_ms)

        # Update AI cars
        for car in self.cars:
            if car.is_player:
                continue
            car.update_ai(self.track)
            car.update(self.track, race_ms)

        for car in self.cars:
            if car.finished and car not in self.finished_positions:
                self.finished_positions.append(car)

        if len(self.finished_positions) < len(self.cars):
            return
        if self.cup:
            self.cup.record(self.finished_positions)
        self.won = self.finished_positions[0] is self.player
        self.game_over = not self.won

    def draw(self, surface):
        hud = surface.subsurface((0, 0, surface.get_width(), HUD_HEIGHT))
        world = surface.subsurface((0, HUD_HEIGHT), WORLD_SIZE)
        self._draw_world(world)
        if (self.game_over or self.won) and not self.showing_standings:
            hud.fill(INK)
            self._draw_overlay(surface)
            return
        self._draw_hud(hud)
        if self.showing_standings:
            self._draw_standings(surface)
        elif self.paused:
            self._draw_overlay(surface)
        elif self.countdown or self.go_frames:
            self._draw_start_overlay(surface)

    def _draw_standings(self, surface):
        round_number = self.menu.values[0] + 1
        final = round_number == len(self.menu.tracks)
        panel = pygame.Rect(292, 110, 696, 590)
        pygame.draw.rect(surface, INK, panel, border_radius=16)
        heading = "FINAL CUP STANDINGS" if final else "CUP STANDINGS"
        label(surface, heading, self.menu.title, WHITE, 640, 176)
        label(surface, f"Round {round_number} / {len(self.menu.tracks)}    •    {self.track.name}",
              font, YELLOW, 640, 228)
        columns = [355, 485, 630, 755, 900]
        for x, text in zip(columns, ["RANK", "DRIVER", "FINISH", "POINTS", "TOTAL"]):
            label(surface, text, small_font, WHITE, x, 295)
        for i, name in enumerate(self.cup.standings()):
            place = self.cup.results[name][-1]
            row = [i+1, name, place+1, f"+{POINTS[place]}", self.cup.points(name)]
            y = 344 + i * 54
            pygame.draw.rect(surface, (35, 46, 58), (315, y-23, 650, 46), border_radius=6)
            for x, value in zip(columns, row):
                label(surface, str(value), font, YELLOW if i == 0 else WHITE, x, y)
        pygame.draw.rect(surface, YELLOW, CONTINUE, border_radius=6)
        action = "MAIN MENU" if final else "NEXT RACE"
        label(surface, action, font, INK, *CONTINUE.center)

    def _draw_overlay(self, surface):
        shade = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 145))
        surface.blit(shade, (0, 0))
        buttons = self._overlay_buttons()
        x, y = surface.get_rect().center
        if self.paused:
            height = 120 + 64 * len(buttons)
            pygame.draw.rect(surface, INK, (x - 180, y - height // 2, 360, height), border_radius=14)
            label(surface, "RACE PAUSED", font, WHITE, x, y - height // 2 + 50)
        else:
            self._draw_results(surface)
        for i, (action, rect) in enumerate(buttons):
            selected = i == self.pause_choice
            pygame.draw.rect(surface, YELLOW if selected else (35, 46, 58), rect, border_radius=8)
            label(surface, action, small_font, INK if selected else WHITE, *rect.center)

    def _draw_results(self, surface):
        panel = pygame.Rect(0, 0, 616, self._results_height())
        panel.center = surface.get_rect().center
        x, top = panel.centerx, panel.top
        pygame.draw.rect(surface, INK, panel, border_radius=16)
        trial = self.menu.mode == TRIAL
        heading = "TIME TRIAL" if trial else "RACE RESULTS"
        label(surface, heading, self.menu.title, WHITE, x, top + 54)
        laps = self.player.laps_completed if trial else self.player.total_laps
        subtitle = f"{self.track.name}    •    {laps} {'lap' if laps == 1 else 'laps'}"
        label(surface, subtitle, font, YELLOW, x, top + 102)
        if trial:
            for offset, title, value in ((-142, "TOTAL TIME", self.player.race_time),
                                         (142, "BEST LAP", self.player.best_lap)):
                label(surface, title, small_font, WHITE, x + offset, top + 158)
                time = format_time(value) if value is not None else "--:--.--"
                label(surface, time, self.menu.title, YELLOW, x + offset, top + 207)
            return

        columns = (x - 218, x - 50, x + 157)
        for column, title in zip(columns, ("RANK", "DRIVER", "TIME")):
            label(surface, title, small_font, WHITE, column, top + 146)
        for rank, car in enumerate(self.finished_positions, 1):
            y = top + 188 + (rank - 1) * 52
            pygame.draw.rect(surface, (35, 46, 58), (x - 276, y - 22, 552, 44), border_radius=6)
            color = YELLOW if car is self.player else WHITE
            time = format_time(car.race_time)
            for column, value in zip(columns, (str(rank), car.name, time)):
                label(surface, value, font, color, column, y)

    def _draw_start_overlay(self, surface):
        center = surface.get_rect().center
        label = str(math.ceil(self.countdown / FPS)) if self.countdown else "GO!"
        color = YELLOW if self.countdown else GREEN
        pygame.draw.circle(surface, INK, center, 92)
        pygame.draw.circle(surface, color, center, 86, 4)
        text = start_font.render(label, True, color)
        bounds = text.get_bounding_rect()
        surface.blit(text, bounds.move(center[0] - bounds.centerx,
                                       center[1] - bounds.centery), bounds)

    def _draw_world(self, surface):
        surface.blit(self.background, (0, 0))
        for car in self.cars:
            if car is not self.player:
                car.draw(surface)
        self.player.draw(surface)

    def _draw_hud(self, surface):
        if self.player.finished:
            position = self.finished_positions.index(self.player) + 1
        else:
            player_progress = self.track.progress(self.player)
            position = len(self.finished_positions) + 1 + sum(
                self.track.progress(c) > player_progress for c in self.cars if not c.finished)
        lap = self.player.laps_completed + 1
        limit = self.player.total_laps
        lap_display = str(lap) if limit is None else f"{min(lap, limit)} / {limit}"
        best = format_time(self.player.best_lap) if self.player.best_lap is not None else "--:--.--"
        surface.fill(INK)
        width, height = surface.get_size()
        row = height // 2

        def centered(message, face, color, x, y):
            text = face.render(message, True, color)
            surface.blit(text, text.get_rect(center=(x, y)))

        lap_time = format_time(self.player.race_time - self.player.lap_started_at)
        total_time = format_time(self.player.race_time)
        stats = [
            ("LAP", lap_display),
            ("KM/H", str(int(abs(self.player.speed) * RACE_PACE * 30))),
            ("POSITION", f"{position} / {len(self.cars)}"),
            ("LAP TIME", lap_time),
            ("BEST LAP", best),
            ("TOTAL TIME", total_time),
        ]
        # Give the two timers more space than the short race stats.
        left = 0
        for (label, value), percent in zip(stats, (11, 9, 11, 16, 16, 16)):
            right = left + width * percent // 100
            x = (left + right) // 2
            centered(label, small_font, YELLOW, x, row - 13)
            centered(value, font, WHITE, x, row + 12)
            surface.fill((58, 68, 78), (right, 12, 1, height - 24))
            left = right

        status_x = (left + width) // 2

        status = "GET READY" if self.countdown else self.menu.mode.upper()
        if self.player.finished:
            status = "FINISHED"
        centered(status, small_font, YELLOW, status_x, row - 12)
        hint = "Arrows / WASD"
        if self.player.finished and len(self.finished_positions) < len(self.cars):
            hint = "Waiting for rivals"
        elif self.menu.mode == RANDOM_CUP:
            hint = f"Round {self.menu.values[0]+1}  /  {self.track.difficulty}"
        elif self.menu.mode == RANDOM or (self.cup and (self.won or self.game_over)):
            hint = self.track.name
        centered(hint, small_font, WHITE, status_x, row + 12)


class RaceAudio:
    """Synthesize race and menu effects using the pygame mixer."""

    def __init__(self):
        self.enabled = bool(pygame.mixer.get_init())
        self.muted = False
        self.player = None
        if not self.enabled:
            return

        self.rate, _, self.channels = pygame.mixer.get_init()
        pygame.mixer.set_reserved(1)
        self.kerb = pygame.mixer.Channel(0)
        noise = random.Random(12)
        self.scrape = self.sound(noise.uniform(-0.15, 0.15) for _ in range(self.rate // 5))
        self.effects = {
            "click": self.notes(0.055, 660),
            "tick": self.notes(0.14, 440),
            "go": self.notes(0.32, 880),
            "lap": self.notes(0.10, 659, 988),
            "win": self.notes(0.15, 523, 659, 784, 1047, 1319),
            "finish": self.notes(0.18, 587, 440, 392),
        }

    def sound(self, samples):
        pcm = array("h")
        for sample in samples:
            pcm.extend([int(sample * 32767)] * self.channels)
        return pygame.mixer.Sound(buffer=pcm)

    def notes(self, duration, *frequencies):
        length = int(duration * self.rate)

        def samples():
            for frequency in frequencies:
                for i in range(length):
                    envelope = min(1, i / 180, (length - i) / (length * 0.45))
                    angle = math.tau * frequency * i / self.rate
                    yield envelope * (0.18 * math.sin(angle) + 0.035 * math.sin(2 * angle))
        return self.sound(samples())

    def play(self, name):
        if self.enabled and not self.muted:
            self.effects[name].play()

    def toggle(self):
        if self.enabled:
            self.muted = not self.muted
            pygame.mixer.stop()
            self.play("click")

    def update(self, game):
        if not self.enabled:
            return
        if game is None:
            if self.player is not None:
                self.kerb.stop()
                self.player = None
            return
        car = game.player
        if car is not self.player:
            self.kerb.stop()
            self.player = car
            self.count = None
            self.laps = 0
            self.finished = False
        if game.paused:
            pygame.mixer.stop()
            return
        count = math.ceil(game.countdown / FPS)
        if count != self.count:
            self.play("tick" if count else "go")
            self.count = count
        if game.won or game.game_over or car.finished:
            self.kerb.stop()
            if not self.finished:
                self.play("win" if game.finished_positions and game.finished_positions[0] is car else "finish")
                self.finished = True
            return
        if car.laps_completed != self.laps:
            self.play("lap")
            self.laps = car.laps_completed
        speed = min(1, abs(car.speed) / car.max_speed)
        if car.on_kerb and speed > 0.05 and not self.muted:
            if not self.kerb.get_busy():
                self.kerb.play(self.scrape, loops=-1)
            self.kerb.set_volume(speed)
        else:
            self.kerb.stop()


class MenuRepeat:
    """Repeat only navigation keys, leaving driving and one-shot actions alone."""

    def __init__(self):
        self.held = None

    def observe(self, event, current):
        if event.type in (pygame.WINDOWFOCUSLOST, pygame.MOUSEBUTTONDOWN):
            self.held = None
        elif event.type == pygame.KEYUP:
            if self.held and event.key == self.held.key:
                self.held = None
        elif event.type == pygame.KEYDOWN:
            self.held = None
            if isinstance(current, Game) and not current.paused:
                return
            if getattr(current, "editing", False):
                return
            if direction_key(event) in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
                self.held = event
                self.next_repeat = pygame.time.get_ticks() + 400

    def due(self):
        now = pygame.time.get_ticks()
        if self.held and now >= self.next_repeat:
            self.next_repeat = now + 120
            return self.held


def viewport():
    """Fit the fixed game canvas inside the current window without stretching."""
    rect = screen.get_rect().fit(window.get_rect())
    rect.width = max(1, rect.width)
    rect.height = max(1, rect.height)
    return rect


def canvas_position(pos):
    rect = viewport()
    return ((pos[0] - rect.x) * screen.get_width() // rect.width,
            (pos[1] - rect.y) * screen.get_height() // rect.height)


web_backdrop = None
web_backdrop_key = None
scaled_frame = None


def present(scene):
    global web_backdrop, web_backdrop_key, scaled_frame
    rect = viewport()
    if rect.size != window.get_size():
        if sys.platform == "emscripten":
            # Extend the scene's colors beyond the playable area without cropping the track.
            size = window.get_size()
            if web_backdrop_key != (id(scene), size):
                colors = pygame.transform.smoothscale(screen, (24, 14))
                colors.fill((145, 145, 145), special_flags=pygame.BLEND_RGB_MULT)
                web_backdrop = pygame.transform.smoothscale(colors, size)
                web_backdrop_key = (id(scene), size)
            window.blit(web_backdrop, (0, 0))
        else:
            window.fill(INK)
    frame = screen
    if rect.size != CANVAS_SIZE:
        # A subsurface inherits the wider window's row stride. The WASM scaler
        # needs tightly packed rows, so scale separately and let blit handle offsets.
        if scaled_frame is None or scaled_frame.get_size() != rect.size:
            scaled_frame = pygame.Surface(rect.size, 0, screen)
        frame = pygame.transform.smoothscale(screen, rect.size, scaled_frame)
    window.blit(frame, rect)
    pygame.display.flip()


async def main():
    audio = RaceAudio()
    title = TitleMenu()
    setups = {mode: RaceMenu(mode) for mode in (TRIAL, SINGLE, CUP)}
    setups[RANDOM] = RandomMenu()
    current = title
    repeat = MenuRepeat()
    minimized = False
    if sys.platform == "emscripten":
        import platform
        document = platform.document
    while True:
        if sys.platform != "emscripten":
            clock.tick(FPS)
        if isinstance(current, RaceMenu) and current.clipboard_pending:
            current.poll_clipboard()
        suspended = minimized or (sys.platform == "emscripten" and document.hidden)
        for event in pygame.event.get():
            if event.type in (pygame.WINDOWMINIMIZED, pygame.WINDOWRESTORED):
                minimized = event.type == pygame.WINDOWMINIMIZED
                suspended = True
            if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                event.pos = canvas_position(event.pos)
            if isinstance(current, RaceMenu) and current.clipboard_pending and event.type != pygame.QUIT:
                continue
            repeat.observe(event, current)
            if event.type == pygame.QUIT:
                return
            if (event.type == pygame.KEYDOWN and event.key == pygame.K_m
                    and not getattr(current, "editing", False)):
                audio.toggle()
                continue
            if not isinstance(current, Game):
                if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1) or (
                    event.type == pygame.KEYDOWN and (
                        direction_key(event) in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT,
                                                 pygame.K_RIGHT, pygame.K_RETURN, pygame.K_SPACE,
                                                 pygame.K_ESCAPE)
                        or (isinstance(current, RandomMenu) and current.is_generate_key(event))
                    )
                ):
                    audio.play("click")
            if current is title:
                choice = title.handle_event(event)
                if choice == "Exit":
                    return
                if choice == "New Game":
                    title.show_modes(True)
                elif choice == RANDOM_CUP:
                    current = RaceMenu(RANDOM_CUP)
                    if choice in setups:
                        current.values[1:] = setups[choice].values[1:]
                    setups[choice] = current
                elif choice in setups:
                    current = setups[choice]
                    current.selected = current.fields[0]
                    if choice == CUP:
                        current.values[0] = 0
                        current.preview_index = 0
            elif isinstance(current, RaceMenu):
                if (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                        and not getattr(current, "editing", False)):
                    current = title
                elif current.handle_event(event):
                    current = Game(current)
            elif current.handle_event(event):
                title.show_modes(False)
                current = title

        repeated = repeat.due()
        if repeated:
            current.handle_event(repeated)
            if not isinstance(current, Game):
                audio.play("click")

        if isinstance(current, Game):
            if suspended:
                current.held_keys.clear()
            current.advance(pygame.time.get_ticks(), suspended)
        audio.update(current if isinstance(current, Game) else None)
        current.draw(screen)
        if current is title and audio.enabled:
            text = "M  /  SOUND OFF" if audio.muted else "M  /  SOUND ON"
            label(screen, text, small_font, WHITE, 210, 684)
        present(current)
        await asyncio.sleep(0)


if __name__ == "__main__":
    asyncio.run(main())

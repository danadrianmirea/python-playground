# racing_game.py - Top-down racing game

import pygame
import math
import random
import sys

# Initialize pygame
pygame.init()

# Keep world coordinates independent of the HUD.
WORLD_WIDTH = 900
WORLD_HEIGHT = 700
WORLD_SIZE = (WORLD_WIDTH, WORLD_HEIGHT)
HUD_HEIGHT = 64
screen = pygame.display.set_mode((WORLD_WIDTH, WORLD_HEIGHT + HUD_HEIGHT))
pygame.display.set_caption("Racing Game")

# Game constants
FPS = 60
DRIVE_KEYS = {
    pygame.K_w: pygame.K_UP, pygame.K_s: pygame.K_DOWN,
    pygame.K_a: pygame.K_LEFT, pygame.K_d: pygame.K_RIGHT,
}
# Also recognize the physical WASD cluster on other keyboard layouts.
DRIVE_SCANCODES = {
    pygame.KSCAN_W: pygame.K_UP, pygame.KSCAN_S: pygame.K_DOWN,
    pygame.KSCAN_A: pygame.K_LEFT, pygame.KSCAN_D: pygame.K_RIGHT,
}

WHITE = (247, 246, 232)
RED = (252, 50, 45)
GREEN = (126, 238, 120)
YELLOW = (255, 219, 69)
INK = (20, 27, 35)
font = pygame.font.Font(None, 36)
start_font = pygame.font.Font(None, 116)
small_font = pygame.font.Font(None, 24)
clock = pygame.time.Clock()

# The road follows a constant-radius offset from a horizontal segment.
LEFT, RIGHT, MID = 310, 590, 350
RADIUS, HALF_WIDTH = 215, 78
TOP = MID - RADIUS
FINISH = (480, TOP)
GRID = [(428, TOP - 30), (404, TOP + 30), (366, TOP - 30), (342, TOP + 30)]
Vector = pygame.Vector2


def arc(x, start):
    return [Vector(x, MID) + Vector(RADIUS, 0).rotate(a)
            for a in range(start, start + 181, 30)]


TRACK_WAYPOINTS = [Vector(FINISH), *arc(RIGHT, -90), *arc(LEFT, 90)]


def radial_offset(x, y):
    return Vector(x - max(LEFT, min(RIGHT, x)), y - MID)


def oval(surface, color, radius):
    pygame.draw.rect(surface, color, (LEFT, MID-radius, RIGHT-LEFT, 2*radius))
    for x in (LEFT, RIGHT):
        pygame.draw.circle(surface, color, (x, MID), radius)


def road_mask():
    """Use the same two ovals as the asphalt, excluding the painted kerbs."""
    surface = pygame.Surface(WORLD_SIZE, pygame.SRCALPHA)
    oval(surface, WHITE, RADIUS + HALF_WIDTH)
    oval(surface, (0, 0, 0, 0), RADIUS - HALF_WIDTH)
    return pygame.mask.from_surface(surface)


ROAD_MASK = road_mask()


def landscape():
    rng = random.Random(72)
    ground = pygame.Surface(WORLD_SIZE).convert()
    ground.fill((74, 145, 71))
    for x in range(0, WORLD_WIDTH, 84):
        ground.fill((79, 151, 74), (x, 0, 42, WORLD_HEIGHT))
    for _ in range(29000):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        shade = rng.choice([(62, 132, 64), (103, 164, 77), (88, 155, 69)])
        pygame.draw.line(ground, shade, (x, y), (x+1, y-rng.randrange(3)))

    for _ in range(320):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        r = rng.randint(10, 23)
        if abs(radial_offset(x, y).length() - RADIUS) < HALF_WIDTH + r + 20:
            continue
        if 225 < x < 675 and 260 < y < 440:
            continue
        pygame.draw.circle(ground, (44, 108, 57), (x+4, y+6), r)
        pygame.draw.circle(ground, (23, 86, 54), (x, y), r)
        for dx, dy in [(3, 1), (-4, 3), (0, -5)]:
            center = (x + dx*r//10, y + dy*r//10)
            pygame.draw.circle(ground, (36, rng.randint(103, 132), 60), center, r*3//5)
            pygame.draw.circle(ground, (85, 155, 64), (center[0]-2, center[1]-3), r//3)

    road = ground.copy()
    inner, outer = RADIUS-HALF_WIDTH, RADIUS+HALF_WIDTH
    oval(road, WHITE, outer+8)
    oval(road, (69, 73, 78), outer)
    oval(road, WHITE, inner)
    hole = pygame.Surface(WORLD_SIZE, pygame.SRCALPHA)
    oval(hole, WHITE, inner-8)
    hole.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    road.blit(hole, (0, 0))
    for _ in range(90000):
        x, y = rng.randrange(WORLD_WIDTH), rng.randrange(WORLD_HEIGHT)
        if inner+1 < radial_offset(x, y).length() < outer-1:
            v = rng.randint(55, 84)
            road.set_at((x, y), (v, v+4, v+9))

    # Red and white kerbs on the bends.
    for x, start in [(LEFT, 90), (RIGHT, -90)]:
        for radius in (inner-8, outer):
            for a in range(start, start+180, 12):
                points = [Vector(x, MID) + Vector(r, 0).rotate(angle)
                          for r in (radius+1, radius+7)
                          for angle in (a, a+6)]
                pygame.draw.polygon(road, RED, [points[i] for i in (0,1,3,2)])

    for x, y in GRID:
        pygame.draw.lines(road, WHITE, False,
                          [(x-22,y-15), (x+24,y-15), (x+24,y+15), (x-22,y+15)], 2)
    for row in range(20):
        for col in range(3):
            color = WHITE if (row+col)%2 else INK
            road.fill(color, (FINISH[0]-12+8*col, TOP-80+8*row, 8, 8))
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
        self.friction = 0.05
        self.turn_speed = 0.04  # radians per frame

        self.sprite = formula_car(color)
        self.current_waypoint = 1
        self.laps_completed = 0
        self.total_laps = 3
        self.finished = False
        self.started_at = None
        self.lap_started_at = 0
        self.race_time = 0

    def accelerate(self):
        self.speed = min(self.speed + self.acceleration, self.max_speed)

    def brake(self):
        self.speed = max(self.speed - self.braking, -self.max_speed / 2)

    def turn_left(self):
        if abs(self.speed) > 0.5:
            self.angle -= self.turn_speed * (self.speed / self.max_speed)

    def turn_right(self):
        if abs(self.speed) > 0.5:
            self.angle += self.turn_speed * (self.speed / self.max_speed)

    def update(self, track_waypoints):
        """Update car position and state."""
        if self.finished:
            return

        now = pygame.time.get_ticks()
        if self.started_at is None:
            self.started_at = now
        self.race_time = now - self.started_at

        # Apply friction
        if abs(self.speed) < self.friction:
            self.speed = 0
        elif self.speed > 0:
            self.speed -= self.friction
        elif self.speed < 0:
            self.speed += self.friction

        previous_x = self.x
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed

        self._resolve_track_contact()

        target = track_waypoints[self.current_waypoint]
        if self.current_waypoint == 0:
            if self.y < MID and previous_x < FINISH[0] <= self.x:
                self.laps_completed += 1
                self.current_waypoint = 1
                if self.laps_completed == self.total_laps:
                    self.finished = True
                else:
                    self.lap_started_at = self.race_time
        elif target.distance_to((self.x, self.y)) < 80:
            self.current_waypoint = (self.current_waypoint+1) % len(track_waypoints)

    def _rotated_sprite(self):
        return pygame.transform.rotozoom(self.sprite, -math.degrees(self.angle), 1)

    def _resolve_track_contact(self):
        offset = radial_offset(self.x, self.y)
        deviation = offset.length() - RADIUS
        # The sprite's half-diagonal is only a quick rejection test.
        if abs(deviation) < HALF_WIDTH - 27:
            return

        sprite = self._rotated_sprite()
        mask = pygame.mask.from_surface(sprite)
        area = mask.count()
        rect = sprite.get_rect(center=(round(self.x), round(self.y)))
        if ROAD_MASK.overlap_area(mask, rect.topleft) == area:
            return

        # Keep tangential movement and push only the overlapping pixels clear.
        inward = offset.normalize() * (-1 if deviation > 0 else 1)
        while ROAD_MASK.overlap_area(mask, rect.topleft) < area:
            self.x += inward.x
            self.y += inward.y
            rect.center = round(self.x), round(self.y)
        self.speed *= 0.94

    def draw(self, surface):
        sprite = self._rotated_sprite()
        surface.blit(sprite, sprite.get_rect(center=(round(self.x), round(self.y))))


class AICar(Car):
    """AI-controlled car."""

    def __init__(self, x, y, color, name, start_angle=0):
        super().__init__(x, y, color, name, is_player=False, start_angle=start_angle)
        self.max_speed = 5.5 + random.uniform(0.3, 0.8)
        self.steering_noise = random.uniform(-0.005, 0.005)

    def update_ai(self, waypoints):
        """AI steering logic."""
        if self.finished:
            return

        # Look ahead to the current target waypoint
        target = waypoints[self.current_waypoint]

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

        # Steer towards target - stronger steering
        steer_strength = 0.07
        if angle_diff > 0.03:
            self.angle += steer_strength + self.steering_noise
        elif angle_diff < -0.03:
            self.angle -= steer_strength + self.steering_noise

        if abs(angle_diff) > 0.8:
            self.ai_target_speed = self.max_speed * 0.7
        elif abs(angle_diff) > 0.5:
            self.ai_target_speed = self.max_speed * 0.85
        else:
            self.ai_target_speed = self.max_speed

        # Accelerate or brake to reach target speed
        if self.speed < self.ai_target_speed:
            self.accelerate()
        elif self.speed > self.ai_target_speed + 1.0:
            self.brake()


class Game:
    """Main game class."""

    def __init__(self):
        self.waypoints = TRACK_WAYPOINTS
        self.game_over = False
        self.won = False
        self.held_keys = {}
        self.countdown = 3 * FPS
        self.go_frames = 0
        self.finished_positions = []
        self.background = landscape()
        self.player = Car(*GRID[0], RED, is_player=True)
        self.cars = [self.player, AICar(*GRID[1], (255, 157, 30), "Blaze"),
                     AICar(*GRID[2], (30, 218, 248), "Storm"),
                     AICar(*GRID[3], (182, 101, 255), "Shadow")]

    def handle_event(self, event):
        """Handle keyboard input."""
        if event.type == pygame.WINDOWFOCUSLOST:
            self.held_keys.clear()
        elif event.type == pygame.KEYDOWN:
            if self.game_over or self.won:
                if event.key == pygame.K_SPACE:
                    self.__init__()
                return
            scan = getattr(event, "scancode", None)
            action = DRIVE_KEYS.get(event.key, DRIVE_SCANCODES.get(scan, event.key))
            self.held_keys[scan or event.key] = action
        elif event.type == pygame.KEYUP:
            self.held_keys.pop(getattr(event, "scancode", None) or event.key, None)

    def update(self):
        """Update game state."""
        if self.game_over or self.won:
            return

        if self.countdown > 0:
            self.countdown -= 1
            if self.countdown:
                return
            self.go_frames = FPS * 3 // 4
        elif self.go_frames:
            self.go_frames -= 1

        actions = self.held_keys.values()
        if pygame.K_UP in actions:
            self.player.accelerate()
        if pygame.K_DOWN in actions:
            self.player.brake()
        if pygame.K_LEFT in actions:
            self.player.turn_left()
        if pygame.K_RIGHT in actions:
            self.player.turn_right()

        # Update player
        self.player.update(self.waypoints)

        # Update AI cars
        for car in self.cars:
            if car.is_player:
                continue
            car.update_ai(self.waypoints)
            car.update(self.waypoints)

        # Check finish
        finished_cars = [c for c in self.cars if c.finished and c not in self.finished_positions]
        for car in finished_cars:
            self.finished_positions.append(car)

        if self.player.finished:
            player_pos = self.finished_positions.index(self.player) + 1
            if player_pos == 1:
                self.won = True
            else:
                self.game_over = True

        # Check if all AI finished (player lost)
        ai_finished = sum(1 for c in self.cars if not c.is_player and c.finished)
        if ai_finished >= 3 and not self.player.finished:
            self.game_over = True

    def draw(self, surface):
        hud = surface.subsurface((0, 0, surface.get_width(), HUD_HEIGHT))
        world = surface.subsurface((0, HUD_HEIGHT), WORLD_SIZE)
        self._draw_world(world)
        self._draw_hud(hud)
        if self.countdown or self.go_frames:
            self._draw_start_overlay(surface)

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
        for car in reversed(self.cars):
            car.draw(surface)
        x, y = round(self.player.x), round(self.player.y)-19
        pygame.draw.polygon(surface, YELLOW, [(x-6,y-8),(x+6,y-8),(x,y)])

    def _draw_hud(self, surface):
        def progress(car):
            index = car.current_waypoint
            distance = self.waypoints[index].distance_to((car.x, car.y))
            return car.laps_completed, index or len(self.waypoints), -distance

        position = sorted(self.cars, key=progress, reverse=True).index(self.player)+1
        lap = min(self.player.laps_completed+1, self.player.total_laps)
        surface.fill(INK)
        width, height = surface.get_size()
        row = height // 2

        def centered(message, face, color, x, y):
            text = face.render(message, True, color)
            surface.blit(text, text.get_rect(center=(x, y)))

        lap_time = format_time(self.player.race_time - self.player.lap_started_at)
        total_time = format_time(self.player.race_time)
        if self.game_over or self.won:
            centered("YOU WIN!" if self.won else "GAME OVER", font,
                     YELLOW if self.won else RED, width // 8, row)
            results = "    ".join(f"{i}. {car.name}"
                                  for i, car in enumerate(self.finished_positions, 1))
            centered(results, small_font, WHITE, width // 2, row - 12)
            centered(f"Lap  {lap_time}      Total  {total_time}", small_font,
                     YELLOW, width // 2, row + 12)
            centered("SPACE to restart", small_font, YELLOW, width * 7 // 8, row)
            return

        stats = [
            ("LAP", f"{lap} / {self.player.total_laps}"),
            ("KM/H", str(int(abs(self.player.speed) * 30))),
            ("POSITION", f"{position} / {len(self.cars)}"),
            ("LAP TIME", lap_time),
            ("TOTAL TIME", total_time),
        ]
        # Give the two timers more space than the short race stats.
        left = 0
        for (label, value), percent in zip(stats, (12, 12, 12, 17, 17)):
            right = left + width * percent // 100
            x = (left + right) // 2
            centered(label, small_font, YELLOW, x, row - 13)
            centered(value, font, WHITE, x, row + 12)
            surface.fill((58, 68, 78), (right, 12, 1, height - 24))
            left = right

        status_x = (left + width) // 2

        status = "GET READY" if self.countdown else "RACING"
        centered(status, small_font, YELLOW, status_x, row - 12)
        centered("Arrow keys or WASD to drive", small_font, WHITE, status_x, row + 12)


def main():
    """Main game loop."""
    game = Game()
    running = True

    while running:
        clock.tick(FPS)

        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            game.handle_event(event)

        # Update
        game.update()

        # Draw
        game.draw(screen)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
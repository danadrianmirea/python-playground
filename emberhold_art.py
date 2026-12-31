"""Battlefield rendering. All distances are in the game's logical canvas pixels."""
import math
import random
from functools import lru_cache
from pathlib import Path

import pygame as pg
from pygame.math import Vector2 as Vec

ASSETS = Path(__file__).with_name("assets")
GOLD = (255, 190, 62)
ICE = (115, 224, 255)
WHITE = (255, 249, 218)
VIOLET = (186, 98, 255)
FIRE = (255, 100, 25)
TAU = math.tau
LANE_COLORS = ((106, 215, 237), (255, 164, 98), (166, 230, 129), (220, 153, 255))
SHOW_TREES = False
TREE_SPRITES = (4, 5, 6)
draw = pg.draw


def unit(angle):
    return Vec(math.cos(angle), math.sin(angle))


def center(s, image, p, blend=0):
    s.blit(image, image.get_rect(center=p), special_flags=blend)


def shrine_center(pos, gate, bounds):
    size = (98, 102) if gate else (84, 86)
    rect = pg.Rect((0, 0), size)
    rect.center = pos + (0, -13 if gate else 0)
    rect.clamp_ip(bounds.inflate(-6, -6))
    return Vec(rect.center)


@lru_cache(maxsize=60)
def keeper_flame(frame):
    """Layer tapered, travelling flame fronts around a steady pair of eyes."""
    phase = TAU * frame / 60
    image = pg.Surface((288, 312), pg.SRCALPHA)
    def point(x, y):
        return round(3*(48+x)), round(3*(79+y))

    def tongue(x, y, width, length, curl, wave, color):
        left, right = [], []
        for i in range(25):
            t = i / 24
            bend = curl*t + t*(8*math.sin(6*t-wave) + 4*math.sin(10*t-phase*3))
            r = width * (1-t)**1.15 * (1 + .14*math.sin(11*t-wave))
            left.append(point(x+bend-r, y-length*t))
            right.append(point(x+bend+r, y-length*t))
        draw.polygon(image, color, left + right[::-1])

    for side in (-1, 1):
        wave = phase*3 + side
        tongue(side*18, 3, 5, 39+9*math.sin(wave), side*8, wave, (255,91,9,175))
        tongue(side*14, 2, 8, 41+8*math.cos(wave), side*6, wave, (255,161,10))
    for width, length, color in [(22,68,(242,75,5)),(21,62,(255,152,8)),
                                 (18,52,(255,215,58)),(14,39,(255,249,163))]:
        tongue(0, -2, width, length+6*math.sin(phase*2), -15, phase*2 + (22-width)*.12, color)
        draw.circle(image, color, point(0,-2), width*3)
    for side in (-1, 1):
        tongue(side*11, -1, 6, 32+6*math.sin(phase*4+side), side*7,
               phase*3+side, (255,253,192))
    for radius in range(18, 0, -1):
        f = radius/18
        draw.circle(image, (255, int(94+134*f*f), int(6+45*f**3)), point(0,-3), radius*3)
    for x in (-7, 7):
        draw.circle(image, (255,192,42), point(x,-2), 14)
        draw.circle(image, WHITE, point(x,-2), 10)
    return pg.transform.smoothscale(image.premul_alpha(), (96,104))


def load(name):
    suffix = "jpg" if (ASSETS / "emberhold_title.jpg").is_file() and name in ("title", "grass") else "png"
    return pg.image.load(str(ASSETS / f"emberhold_{name}.{suffix}"))


def sprite(sheet, bounds, size):
    area = sheet.subsurface(bounds)
    area = area.subsurface(area.get_bounding_rect(min_alpha=60))
    # Filter premultiplied pixels to avoid black fringes around small sprites.
    return pg.transform.smoothscale(area.copy().premul_alpha(), size)


def stamp(s, image, p):
    center(s, image, p, pg.BLEND_PREMULTIPLIED)


@lru_cache(maxsize=160)
def halo(color, radius):
    image = pg.Surface((radius*2, radius*2))
    for r in range(radius, 0, -1):
        brightness = (1 - r / radius)**2
        draw.circle(image, tuple(int(c*brightness) for c in color), (radius, radius), r)
    return image


def glow(s, p, color, radius):
    center(s, halo(color, radius), p, pg.BLEND_RGB_ADD)


@lru_cache(maxsize=32)
def shadow(width):
    img = pg.Surface((width, width//2), pg.SRCALPHA)
    for i in range(5):
        draw.ellipse(img, (3, 10, 19, 30+i*27), img.get_rect().inflate(-i*3, -i*2))
    return img


def shade(s, p, width):
    center(s, shadow(width), p)


def trail_texture(size, rng):
    """Weathered soil, with broad tonal variation and fine grit."""
    ground = pg.Surface(size)
    ground.fill((85, 59, 45))
    for scale, strength in [(64, 32), (14, 22), (4, 10), (1, 6)]:
        w, h = (n//scale for n in size)
        noise = rng.randbytes(w*h)
        # Use a palette so that the light patches are slightly warmer.
        layer = pg.image.frombytes(noise, (w,h), "P")
        layer.set_palette([(v, int(v*.88), int(v*.65)) for v in range(256)])
        layer = pg.transform.smoothscale(layer.convert(), size)
        layer.set_alpha(strength)
        ground.blit(layer, (0,0))
    return ground


def soil(s, routes, rng):
    """Unify the routes into one feathered mask, including forks and crossings."""
    size = s.get_size()
    mask = pg.Surface(size)
    samples = []
    for route in routes:
        for a,b in zip(route, route[1:]):
            length = int(a.distance_to(b))
            tangent = (b-a)/length
            normal = tangent.rotate(90)
            for i in range(0, length+1, 3):
                p = a + tangent*i
                p += normal * (3*math.sin(i*.047) + 1.4*math.cos(i*.081) + rng.uniform(-1,1))
                samples.append((p, normal))
    for radius, value in [(27, 44), (22, 126), (18, 220), (15, 255)]:
        for p, _ in samples:
            draw.circle(mask, (value,)*3, p, radius+rng.randint(-2,2))
    dirt = trail_texture(size, rng)
    for p, normal in samples:
        for _ in range(rng.randrange(2)):
            offset = rng.uniform(-22,22)
            pos = p + normal * offset
            x, y = pos
            w = rng.choice([1,1,2,2,3,4])
            c = rng.choice([(98,72,57),(145,110,80),(120,92,72),(160,128,95)])
            draw.ellipse(dirt, (73,54,46), (x,y,w+1,w*.6+2))
            draw.ellipse(dirt, c, (x,y-1,w+1,w*.6+1))
        if rng.random() < .025:
            x,y = p + normal*rng.uniform(-15,15)
            w = rng.randint(4,9)
            rock = [(x-w,y),(x-w*.6,y-4),(x+w*.4,y-5),(x+w,y),(x+2,y+4),(x-w*.6,y+3)]
            draw.polygon(dirt, (137,112,89), rock)
            draw.lines(dirt, (92,72,60),False,rock[3:],2)
            draw.lines(dirt, (169,140,109),False,rock[:3])
    # Combine grass and earth using complementary masks.
    alpha = pg.transform.smoothscale(pg.transform.smoothscale(mask, (size[0]//3,size[1]//3)), size)
    dirt.blit(alpha, (0,0), special_flags=pg.BLEND_RGB_MULT)
    inverse = pg.Surface(size)
    inverse.fill((255,)*3)
    inverse.blit(alpha,(0,0),special_flags=pg.BLEND_RGB_SUB)
    s.blit(inverse,(0,0),special_flags=pg.BLEND_RGB_MULT)
    s.blit(dirt,(0,0),special_flags=pg.BLEND_RGB_ADD)
    for p, normal in samples:
        sign = rng.choice([-1,1])
        foot = p + normal * sign * rng.uniform(19,28)
        for _ in range(rng.randint(1,2)):
            tip = foot + (rng.randint(-5,5), -rng.randint(2,7))
            draw.line(s, rng.choice([(27,56,37),(77,105,47),(97,123,55),(55,82,40)]),foot,tip)
        if rng.random() < .04:
            draw.circle(s, (217,155,73),foot,1)


def lane_tint(image, color):
    """Add a soft colored rim while preserving the original sprite's alpha."""
    result = image.copy()
    bounds = image.get_rect()
    for x in range(image.get_width()):
        for y in range(image.get_height()):
            pixel = image.get_at((x, y))
            if not pixel.a:
                continue
            edge = any(not bounds.collidepoint(x+dx, y+dy) or
                       image.get_at((x+dx, y+dy)).a < 80
                       for dx, dy in ((-1,0),(1,0),(0,1),(0,-1)))
            amount = .65 if edge else .19
            tint = pg.Color(*(round(c*pixel.a/255) for c in color), pixel.a)
            result.set_at((x,y), pixel.lerp(tint, amount))
    return result


def route_markers(routes, colors, tile):
    # Shared segments get a single group of chevrons in travel order.
    segments = {}
    for route in routes:
        color = colors[tuple(route[0])]
        for a,b in zip(route, route[1:]):
            lanes = segments.setdefault((tuple(a),tuple(b)), [])
            if color not in lanes:
                lanes.append(color)
    markers = []
    crossings = set()
    for start, end in segments:
        a, b = Vec(start), Vec(end)
        if a.x != b.x:
            for c, d in segments:
                if c[0] == d[0] and min(a.x,b.x) < c[0] < max(a.x,b.x) and min(c[1],d[1]) < a.y < max(c[1],d[1]):
                    crossings.add((c[0], a.y))
    for (start,end), lanes in segments.items():
        a, b = Vec(start), Vec(end)
        forward = (b-a).normalize()
        side = forward.rotate(90)*6
        length = round(a.distance_to(b)/tile)
        count = max(1, round(length/2.5))
        for i in range(count):
            point = a.lerp(b, (i+.5)/count)
            if any(point.distance_to(crossing) < tile*.43 for crossing in crossings):
                point += forward * (tile*.5)
            for j,color in enumerate(lanes):
                p = point + forward * (j-(len(lanes)-1)/2)*11
                markers.append((color, [p+side-forward*4, p+forward*4, p-side-forward*4]))
    return markers


class Art:
    def __init__(self, *, export=None):
        # Web releases contain the final premultiplied sprites. Use the same
        # crop and scale code here at build time as on the desktop.
        packed = (ASSETS / "emberhold_title.jpg").is_file()
        sheets = {}

        def frame(name, atlas, bounds, size):
            filename = f"emberhold_{name}.png"
            if packed:
                return pg.image.load(str(ASSETS / filename)).convert_alpha()
            if atlas not in sheets:
                sheets[atlas] = load(atlas).convert_alpha()
            image = sprite(sheets[atlas], bounds, size)
            if export is not None:
                pg.image.save(image, str(export / filename))
            return image

        self.grass = load("grass").convert()
        # The painted atlas uses slightly different gutters for each row.
        self.sprites = {}
        sizes = [(32,51),(51,53),(51,52),(34,31),
                 (42,62),(61,56),(57,55),(30,24),
                 (30,32),(36,29),(37,40),(45,39),
                 (48,48),(94,90),(23,21),(15,21)]
        rows = [0,313,620,934,1254]
        for i, size in enumerate(sizes):
            row, col = divmod(i, 4)
            x = [0,313,626,939,1254]
            bounds = (x[col],rows[row],x[col+1]-x[col],rows[row+1]-rows[row])
            self.sprites[i] = frame(f"unit_{i}", "sprites", bounds, size)
        self.ember = frame("ember", "shrines", (0, 0, 887, 887), (98, 102))
        self.portal = frame("portal", "shrines", (887, 0, 887, 887), (84, 86))
        self.spark = pg.transform.smoothscale(self.sprites[0], (15,23))
        self.power_icons = {
            "hunt": frame("hunt", "sprites", (940,936,314,318), (45,62)),
            "orbit": frame("orbit", "sprites", (626,936,312,318), (62,57)),
        }
        self.blades = [pg.transform.rotate(self.sprites[14], a) for a in range(0,360,12)]
        self.seekers = [pg.transform.rotate(self.sprites[15], a) for a in range(0,360,12)]
        self.enemies = {}
        for i, kind in enumerate(("grunt","runner","tank","wing","brute","boss"), 8):
            img = self.sprites[i]
            for color in LANE_COLORS:
                variant = img if kind == "boss" else lane_tint(img, color)
                self.enemies[kind,color] = (variant, pg.transform.flip(variant, True, False))
        self.tower_icons = {}
        self.tower_buttons = {}
        self.towers = {}
        for row, kind in enumerate(("turret","cannon","frost")):
            for col in range(3):
                x = (0,407,805,1254)
                y = (0,394,774,1254)
                bounds = (x[col],y[row],x[col+1]-x[col],y[row+1]-y[row])
                if col == 0:
                    self.tower_icons[kind] = frame(f"{kind}_icon", "towers", bounds, ((48,64,54)[row], 68))
                    self.tower_buttons[kind] = frame(f"{kind}_button", "towers", bounds, ((33,42,36)[row], 46))
                # Grow upward while keeping the footprint within one tile.
                width = ((37,43,48),(43,46,48),(39,44,48))[row][col]
                self.towers[kind,col+1] = frame(f"{kind}_rank_{col}", "towers", bounds, (width, 54 + col*8))
        self.forest = []
        self.motes = []

    def terrain(self, size, tile, routes, path):
        # Keep art generation independent of combat RNG and blessing rolls.
        rng = random.Random(str(routes))
        ground = pg.transform.smoothscale(pg.transform.flip(self.grass, rng.randrange(2), rng.randrange(2)),size)
        # Soften the grass without blurring the path or interactive sprites.
        wash = pg.Surface(size)
        wash.fill((15, 44, 44))
        wash.set_alpha(66)
        ground.blit(wash, (0, 0))
        soil(ground, routes, rng)
        self.forest.clear()
        cols, rows = size[0]//tile, size[1]//tile
        groves = [Vec(rng.randrange(cols),rng.randrange(rows)) for _ in range(9)]
        for y in range(rows):
            for x in range(cols):
                if (x,y) in path:
                    continue
                edge = x in (0, cols-1) or y in (0, rows-1)
                dense = edge or any(g.distance_to((x,y)) < 1.55 for g in groves)
                if rng.random() > (.72 if dense else .12):
                    continue
                index = rng.choice((4,4,5,5,6,6,7,3) if dense else (3,4,7,7))
                scale = rng.uniform(.74,1.02) if dense else rng.uniform(.5,.72)
                pos = Vec((x+.5)*tile+rng.randint(-12,12),(y+.5)*tile+rng.randint(-12,12))
                if dense and index in TREE_SPRITES and rng.random() < .32:
                    undergrowth = rng.choice((4, 7, 7, 3))
                    offset = (rng.choice((-15,15)),12)
                    if SHOW_TREES or undergrowth not in TREE_SPRITES:
                        img = pg.transform.smoothscale_by(self.sprites[undergrowth], .66)
                        self.forest.append(((x,y),pos+offset,img))
                if SHOW_TREES or index not in TREE_SPRITES:
                    img = pg.transform.smoothscale_by(self.sprites[index], scale)
                    self.forest.append(((x,y),pos,img))
        self.forest.sort(key=lambda plant: plant[1].y)
        entries = dict.fromkeys(tuple(route[0]) for route in routes)
        self.lanes = dict(zip(entries, LANE_COLORS))
        markers = route_markers(routes, self.lanes, tile)
        self.arrows = pg.Surface(size, pg.SRCALPHA)
        for color, points in markers:
            draw.lines(self.arrows, (*color, 175), False, points, 2)

        self.motes = [(Vec(rng.randrange(size[0]),rng.randrange(size[1])),rng.random()*TAU)
                      for _ in range(15)]
        self.ground = ground
        self.forest_count = -1
        self.woodland = ground.copy()

    def landscape(self, s, towers, time):
        if self.forest_count != len(towers):
            self.woodland.blit(self.ground,(0,0))
            # Leave breathing room around constructed defenses.
            for tile,p,img in self.forest:
                if tile not in towers and all(p.distance_squared_to(t.pos) > 42**2 for t in towers.values()):
                    shade(self.woodland,p+(0,img.get_height()*.27),img.get_width())
                    stamp(self.woodland,img,p)
            self.woodland.fill((211, 221, 227), special_flags=pg.BLEND_RGB_MULT)
            self.woodland.blit(self.arrows, (0,0))
            self.forest_count = len(towers)
        s.blit(self.woodland,(0,0))
        for pos, phase in self.motes:
            wave = math.sin(time*1.6+phase*4)
            if wave > .15:
                p = pos + unit(time*.55+phase)*8
                glow(s,p,(56,59,12),8)
                draw.circle(s,(int(230*wave),int(223*wave),95),p,1)

    def shrine(self, s, pos, time, gate):
        image = self.ember if gate else self.portal
        # Keep edge landmarks fully visible without moving the route endpoints.
        p = shrine_center(pos, gate, s.get_clip())
        rect = image.get_rect(center=p)
        color = FIRE if gate else self.lanes[tuple(pos)]
        pulse = math.sin(time * (5 if gate else 3))
        shade(s, (p.x, rect.bottom - 9), rect.width)
        glow(s, p, FIRE if gate else (134, 32, 235), int(rect.width * .86 + pulse * 4))
        stamp(s, image, p)
        if gate:
            core = p + (0, -11)
            glow(s, core, (180, 90, 8), 37 + int(5 * pulse))
            for i in range(9):
                phase = (time * .62 + i * .37) % 1
                v = core + (math.sin(i*17 + time*2) * 21, 12 - phase * 52)
                draw.circle(s, WHITE if i % 3 == 0 else GOLD, v, 1)
        else:
            # Leave the void dark and trace the spiral with each lane's tint.
            core = p + (0, 4)
            for i in range(8):
                phase = (time * .56 + i / 8) % 1
                v = core + unit(time * 2 + i * 2.4) * (23 - 16 * phase)
                glow(s, v, color, 6)
                draw.circle(s, color, v, 1)

    def ember_fall(self, s, origin, attacker, keeper, time, t):
        """The last attacker strikes, the shrine cools and the Keeper escapes."""
        def ease(start, end):
            u = min(1, max(0, (t-start)/(end-start)))
            return u*u*(3-2*u)

        gloom = ease(0, .38)
        s.fill((255-int(214*gloom), 255-int(218*gloom), 255-int(186*gloom)),
               special_flags=pg.BLEND_RGB_MULT)
        impact = ease(.12, .18) * (1-ease(.18, .42))
        cold = ease(.18, .59)
        core = origin + (0, -11)
        shade(s, origin + (0, 42), 98)
        shrine = self.ember.copy()
        shrine.fill((255-int(203*cold), 255-int(207*cold), 255-int(188*cold)),
                    special_flags=pg.BLEND_RGB_MULT)
        stamp(s, shrine, origin + (3*impact*math.sin(135*t), 3*impact))
        glow(s, core, FIRE, int(88*(1-cold))+1)
        if attacker:
            lane = self.lanes[tuple(attacker.route[0])]
            direction = (attacker.route[-1]-attacker.route[-2]).normalize()
            foe = self.enemies[attacker.kind, lane][direction.x < 0]
            reach = 44*(1-ease(0, .17)) + 32*ease(.18, .34)
            pos = core - direction*reach + (0, 20-20*impact)
            glow(s, pos, VIOLET, 40)
            stamp(s, foe, pos)
        if impact:
            glow(s, core, WHITE, int(154*impact)+1)
            draw.circle(s, GOLD, core, int(95*ease(.14,.42)), max(1, round(3*impact)))
        # A burst of sparks falls under gravity and cools to ash.
        for i in range(46):
            age = (t-.16)*3.2 - (i%7)*.045
            life = .55 + (i%9)*.1
            if 0 < age < life:
                v = unit(i*2.4)*(40+i%8*18) - Vec(0, 95)
                q = core + v*age + (0, 155*age*age)
                color = pg.Color(*GOLD).lerp((43, 29, 44), age/life)
                draw.line(s, color, q, q-v*.03, 1+i%3)

        # Pull the spirit clear of the shrine before it rises out of view.
        refuge = origin + (110 if origin.x < s.get_width()/2 else -110, 0)
        refuge.y = max(115, origin.y-40)
        arc = ease(.04, .5)
        lift = ease(.54, .91)
        pos = keeper.lerp(refuge, arc) - (0, 65*math.sin(math.pi*arc) + (refuge.y+105)*lift)
        self.keeper(s, pos, (), time, ())
        light = round(255*(1-ease(.72, .96)))
        s.fill((light,)*3, special_flags=pg.BLEND_RGB_MULT)

    def tower(self, s, kind, pos, rank, time):
        image = self.towers[kind,rank]
        # Keep spires on the northern border inside the battlefield.
        base = max(pos.y + 20, image.get_height())
        p = Vec(pos.x, base - image.get_height()/2)
        shade(s, (pos.x, base-6), image.get_width()+6)
        stamp(s,image,p)
        tint = {"turret":(90,57,4),"cannon":(128,26,2),"frost":(5,56,97)}[kind]
        glow(s,p+(0,-6),tint,12+rank*3+int(math.sin(time*4+pos.x)*2))

    def enemy(self, s, enemy, time):
        p, kind = enemy.pos, enemy.kind
        color = self.lanes[tuple(enemy.route[0])]
        img = self.enemies[kind,color][enemy.route[enemy.wp_index].x < p.x]
        w,h = img.get_size()
        flying = kind in ("wing", "boss")
        bob = math.sin(time*6+p.x*.03)*4 if flying else math.sin(enemy.distance_traveled*.32)*1.4
        shade(s,p+(0, h*.29), int(w*.88))
        stamp(s,img,p+(0,bob-h*.1))
        if enemy.slow_timer > 0:
            glow(s,p+(0,9),(16,94,156),w//2+6)
            draw.arc(s,ICE,(p.x-w*.4,p.y+5,w*.8,10),math.pi,TAU,2)
        if enemy.hp < enemy.max_hp and kind != "boss":
            box = pg.Rect(p.x-w*.32, p.y-h*.58-5, w*.64, 4)
            draw.rect(s,(24,11,21),box)
            box.inflate_ip(-2,-2)
            box.width = max(1,int(box.width*enemy.hp/enemy.max_hp))
            draw.rect(s,(255,97,96),box)

    @lru_cache(maxsize=5)
    def keeper_charm(self, kind, color):
        """Render once at 4x so the tiny silhouettes stay legible in motion."""
        image = pg.Surface((72, 72), pg.SRCALPHA)
        draw.circle(image, (35, 18, 19), (36, 36), 36)
        draw.circle(image, color, (36, 36), 32, 4)
        if kind in self.power_icons:
            stamp(image, self.power_icons[kind], (36, 36))
        elif kind == "arc":
            draw.polygon(image, color, [(45,12),(18,40),(33,40),(26,60),(54,31),(39,31)])
        elif kind == "nova":
            for angle in range(0, 360, 60):
                ray = Vec(23, 0).rotate(angle)
                draw.line(image, color, (36,36), Vec(36,36) + ray, 6)
        elif kind == "meteor":
            draw.polygon(image, color, [(15,39),(53,16),(40,53)])
            draw.circle(image, color, (28,43), 14)
            draw.circle(image, GOLD, (28,43), 8)
        return pg.transform.smoothscale(image.premul_alpha(), (18, 18))

    def keeper(self, s, pos, trail, time, powers):
        p = pos + (0, math.sin(time*5)*2)
        shade(s, pos + (0, 18), 46)
        # A tapered wake of coals fades as the Keeper comes to rest.
        for i in range(0, len(trail), 2):
            q = trail[i]
            if q.distance_squared_to(pos) > 36:
                q = q + (math.sin(time*9 + i)*4, -10 + i*.4)
                glow(s, q, FIRE, 7 + i)
                draw.circle(s, GOLD, q, 1 + i//4)

        heart = p + (0, -11)
        pulse = math.sin(time * 4)
        glow(s, heart, FIRE, 55 + round(pulse * 4))
        drift = pos.x - trail[0].x if trail else 0
        flame = keeper_flame(int(time * 40) % 60)
        scale = min(1, .12 + time * 2.6)
        tilt = max(-23, min(23, drift * .28))
        if tilt or scale < 1:
            flame = pg.transform.rotozoom(flame, tilt, scale)
        stamp(s, flame, heart + Vec(0, -27 * scale).rotate(-tilt))
        for i in range(9):
            phase = (time * .94 + i / 9) % 1
            q = heart + Vec((-1)**i * (20 + 6*math.sin(time*5+i)) - phase*10,
                            9 - phase*73) * scale
            draw.circle(s, WHITE if i % 3 == 0 else GOLD, q, 1)

        # A shallow arc hugs the flame, with no markers for unfilled slots.
        for i, (kind, color) in enumerate(powers):
            offset = i - (len(powers) - 1) / 2
            anchor = p + (19 * offset, 23 - 7 * offset**2)
            stamp(s, self.keeper_charm(kind, color), anchor)

    def projectile(self, s, shot):
        p = shot.pos
        delta = shot.target.pos-p
        direction = delta.normalize() if delta.length_squared() else Vec(1,0)
        if shot.source == "hunt":
            glow(s,p,(24,180,111),22)
            stamp(s,self.seekers[round((direction.angle_to((0,1)))/12)%30],p)
        elif shot.source in ("wisp","cannon"):
            for i in range(3,0,-1):
                q = p-direction*i*4
                glow(s,q,(109,30,3),14-i)
                draw.circle(s,FIRE,q,6-i)
            glow(s,p,FIRE,14)
            draw.circle(s,GOLD,p,6)
            draw.circle(s,WHITE,p,4)
        else:
            tail = p-direction*14
            draw.line(s,shot.color,tail,p,2)
            draw.aaline(s,WHITE,tail,p)
            glow(s,p,shot.color,8)

    def powers(self, s, game):
        for p, angle in game.blades():
            radial = p-game.wisp
            sign = 1 if radial.length_squared() < 10000 else -1
            tail = game.wisp + radial.rotate(-sign*10)
            draw.aaline(s, (205,144,55), tail, p)
            glow(s,p,(105,59,8),17)
            stamp(s,self.blades[round(-math.degrees(angle)*sign/12)%30],p)
        for path, life in game.bolts:
            for a,b in zip(path, path[1:]):
                delta = b-a
                normal = delta.rotate(90) / max(1, delta.length())
                points = [a]
                for i in range(1,9):
                    points.append(a.lerp(b,i/9)+normal*math.sin(i*17+int(life*28))*min(9,delta.length()*.1))
                points.append(b)
                q = points[3]
                side = normal*10
                draw.lines(s,VIOLET,False,[q,q+side,q+side*1.5+delta*.14],1)
                draw.lines(s,(123,61,243),False,points,3)
                draw.aalines(s,(215,172,255),False,points)
                if life > .06:
                    draw.aalines(s,WHITE,False,points)
                glow(s,b,VIOLET,19)
        for pos, delay, _, radius in game.meteors:
            box = pg.Rect(0,0,radius*2,radius*2)
            box.center = pos
            for i in range(8):
                angle = i*TAU/8 + delay
                draw.arc(s,(252,130,62),box,angle,angle+.53,2)
                q = pos+unit(angle)*radius
                draw.line(s,GOLD,q,q-unit(angle)*8,2)
            glow(s,pos,(113,33,1),radius)
            head = pos + Vec(210,-600)*delay
            for i in range(8,0,-1):
                q = head+Vec(3,-9)*i
                glow(s,q,(116,31,5),29-i*2)
                draw.circle(s,FIRE,q,16-i*2)
            draw.circle(s,GOLD,head,15)
            glow(s,head,FIRE,37)
            draw.circle(s,WHITE,head,10)

    def impact(self, s, effect):
        p, tint = effect.pos, effect.color
        age = 1-effect.time/effect.duration
        fade = 1-age
        extent = effect.radius
        r = max(1,round(extent*(1-fade**3)))
        color = tuple(int(c*(1-age*.66)) for c in tint)
        # Frequent splash hits share the same space. Keep large rings for
        # named abilities, and use short, local sparks for ordinary impacts.
        if effect.kind is None:
            if age > .55:
                return
            r = min(r, 24)
            extent = min(extent, 30)
        if extent >= 40:
            # One soft flash at the center, then a thinning wave of shards.
            if age < .45:
                glow(s,p,tint, min(50, int(extent)))
            if effect.kind == "nova":
                draw.circle(s,color,p,r,2)
                for i in range(6):
                    d = unit(i*TAU/6 + math.pi/6)
                    for side in (-1, 1):
                        joint = p + d*r*.66
                        draw.aaline(s,color,joint,joint + d.rotate(side*45)*r*.23)
                    draw.aaline(s,color,p+d*r*.42,p+d*r*.9)
                for i in range(18):
                    d = unit(i*TAU/18)
                    tip = p+d*r
                    base = tip - d*(16 if i%2 else 29)*fade
                    side = d.rotate(90)*5*fade
                    draw.polygon(s,color,[base+side,tip,base-side])
                    if age < .65:
                        draw.aaline(s,WHITE,base,tip)
            elif effect.kind == "meteor" and age < .65:
                for i in range(7):
                    d = unit(i*TAU/7)
                    jag = d.rotate(90)*r*.08
                    draw.lines(s,color,False,[p+d*12,p+d*r*.35+jag,
                                   p+d*r*.56-jag,p+d*r*.84],max(1,int(3*fade)))
                box = pg.Rect(0,0,2*r,2*r)
                box.center = p
                for i in range(6):
                    a = i*TAU/6 + p.x
                    draw.arc(s,color,box,a,a+.65, max(1,int(3*fade)))
        elif age < .5:
            glow(s,p,tint,16)
        for i in range(3 if extent < 40 else 9):
            d = unit(i*2.4+p.x)
            tip = p+d*(r*(.45+.55*(i*7%11)/10))
            draw.line(s,color,tip,tip-d*(1+7*fade),2 if fade>.5 else 1)

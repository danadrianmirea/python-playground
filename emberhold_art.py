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
draw = pg.draw


def unit(angle):
    return Vec(math.cos(angle), math.sin(angle))


def center(s, image, p, blend=0):
    s.blit(image, image.get_rect(center=p), special_flags=blend)


def load(name):
    return pg.image.load(str(ASSETS / f"emberhold_{name}.png"))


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
    for scale, strength in [(64, 32), (14, 22), (4, 17), (1, 13)]:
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
        for _ in range(rng.randrange(4)):
            offset = rng.uniform(-22,22)
            pos = p + normal * offset
            x, y = pos
            w = rng.choice([1,1,2,2,3,4])
            c = rng.choice([(98,72,57),(145,110,80),(120,92,72),(160,128,95)])
            draw.ellipse(dirt, (73,54,46), (x,y,w+1,w*.6+2))
            draw.ellipse(dirt, c, (x,y-1,w+1,w*.6+1))
        if rng.random() < .05:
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
        for _ in range(rng.randint(1,4)):
            tip = foot + (rng.randint(-5,5), -rng.randint(2,7))
            draw.line(s, rng.choice([(27,56,37),(77,105,47),(97,123,55),(55,82,40)]),foot,tip)
        if rng.random() < .12:
            draw.circle(s, (217,155,73),foot,1)


class Art:
    def __init__(self):
        self.grass = load("grass").convert()
        sheet = load("sprites").convert_alpha()
        # The painted atlas uses slightly different gutters for each row.
        self.sprites = {}
        sizes = [(32,51),(51,53),(51,52),(34,31),
                 (42,62),(61,56),(57,55),(30,24),
                 (30,32),(36,29),(37,40),(45,39),
                 (48,48),(94,90),(30,27),(17,24)]
        rows = [0,313,620,934,1254]
        for i, size in enumerate(sizes):
            row, col = divmod(i, 4)
            x = [0,313,626,939,1254]
            bounds = (x[col],rows[row],x[col+1]-x[col],rows[row+1]-rows[row])
            self.sprites[i] = sprite(sheet, bounds, size)
        self.spark = pg.transform.smoothscale(self.sprites[0], (15,23))
        self.keeper_frames = [pg.transform.rotate(self.sprites[0], a) for a in range(-30,31,3)]
        self.power_icons = {
            "hunt": sprite(sheet, (940,936,314,318), (45,62)),
            "orbit": sprite(sheet, (626,936,312,318), (62,57)),
        }
        self.blades = [pg.transform.rotate(self.sprites[14], a) for a in range(0,360,12)]
        self.seekers = [pg.transform.rotate(self.sprites[15], a) for a in range(0,360,12)]
        self.enemies = {}
        for i, kind in enumerate(("grunt","runner","tank","wing","brute","boss"), 8):
            img = self.sprites[i]
            self.enemies[kind] = (img, pg.transform.flip(img, True, False))
        self.towers = {}
        sheet = load("towers").convert_alpha()
        for row, kind in enumerate(("turret","cannon","frost")):
            for col in range(3):
                x = (0,407,805,1254)
                y = (0,394,774,1254)
                bounds = (x[col],y[row],x[col+1]-x[col],y[row+1]-y[row])
                width = ((24,35,46),(32,40,47),(27,38,47))[row][col]
                self.towers[kind,col+1] = sprite(sheet,bounds,(width,34+col*7))
        self.forest = []
        self.motes = []

    def terrain(self, size, tile, routes, path):
        # Keep art generation independent of combat RNG and blessing rolls.
        rng = random.Random(str(routes))
        ground = pg.transform.smoothscale(pg.transform.flip(self.grass, rng.randrange(2), rng.randrange(2)),size)
        soil(ground, routes, rng)
        self.forest.clear()
        cols, rows = size[0]//tile, size[1]//tile
        groves = [Vec(rng.randrange(cols),rng.randrange(rows)) for _ in range(16)]
        for y in range(rows):
            for x in range(cols):
                if (x,y) in path:
                    continue
                edge = x in (0, cols-1) or y in (0, rows-1)
                dense = edge or any(g.distance_to((x,y)) < 1.8 for g in groves)
                if rng.random() > (.85 if dense else .23):
                    continue
                index = rng.choice((4,4,5,5,6,6,7,3) if dense else (3,4,7,7))
                original = self.sprites[index]
                scale = rng.uniform(.78,1.22) if dense else rng.uniform(.55,.82)
                img = pg.transform.smoothscale_by(original,scale)
                pos = Vec((x+.5)*tile+rng.randint(-12,12),(y+.5)*tile+rng.randint(-12,12))
                if dense and index in (4,5,6) and rng.random() < .7:
                    undergrowth = self.sprites[rng.choice((4, 7, 7, 3))]
                    self.forest.append(((x,y),pos+(rng.choice((-15,15)),12),
                                        pg.transform.smoothscale_by(undergrowth,.66)))
                self.forest.append(((x,y),pos,img))
        self.forest.sort(key=lambda plant: plant[1].y)
        # Direction markers appear only while choosing where to build.
        self.directions = []
        for route in routes:
            for a,b in zip(route, route[1:]):
                count = max(1, round(a.distance_to(b)/(tile*3)))
                forward = (b-a).normalize()
                for i in range(count):
                    point = a.lerp(b, (i+.5)/count)
                    side = forward.rotate(90)*4
                    self.directions.append([point+side-forward*3,point+forward*3,point-side-forward*3])

        self.motes = [(Vec(rng.randrange(size[0]),rng.randrange(size[1])),rng.random()*TAU)
                      for _ in range(38)]
        self.ground = ground
        self.forest_count = -1
        self.woodland = ground.copy()

    def landscape(self, s, towers, time):
        if self.forest_count != len(towers):
            self.woodland.blit(self.ground,(0,0))
            for tile,p,img in self.forest:
                if tile not in towers:
                    shade(self.woodland,p+(0,img.get_height()*.27),img.get_width())
                    stamp(self.woodland,img,p)
            self.forest_count = len(towers)
        s.blit(self.woodland,(0,0))
        for pos, phase in self.motes:
            wave = math.sin(time*1.6+phase*4)
            if wave > .15:
                p = pos + unit(time*.55+phase)*8
                glow(s,p,(56,59,12),8)
                draw.circle(s,(int(230*wave),int(223*wave),95),p,1)

    def shrine(self, s, pos, time, gate):
        bounds = s.get_clip()
        p = Vec(max(26, min(pos.x, bounds.right-26)), max(27,min(pos.y,bounds.bottom-27)))
        color = FIRE if gate else VIOLET
        shade(s,p+(0,13),52)
        glow(s,p,color,55)
        stamp(s,self.sprites[1 if gate else 2],p)
        core = p+(0,-9 if gate else 2)
        glow(s,core,(125,69,8) if gate else (86,15,113),20+int(4*math.sin(time*6)))
        for i in range(9):
            phase = (time*.68+i*.37)%1
            if gate:
                v = core + (math.sin(i*17+time*3)*13,-phase*27)
            else:
                v = core + unit(time*3+i*2.4)*(phase*17)
            draw.circle(s,WHITE if i%3==0 else color,v,1)

    def tower(self, s, kind, pos, rank, time):
        image = self.towers[kind,rank]
        p = pos + (0, 14-image.get_height()/2+rank)
        shade(s,pos+(0,10),image.get_width()+6)
        stamp(s,image,p)
        tint = {"turret":(90,57,4),"cannon":(128,26,2),"frost":(5,56,97)}[kind]
        glow(s,p+(0,-6),tint,12+rank*3+int(math.sin(time*4+pos.x)*2))

    def enemy(self, s, enemy, time):
        p, kind = enemy.pos, enemy.kind
        img = self.enemies[kind][enemy.route[enemy.wp_index].x < p.x]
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

    def keeper(self, s, pos, trail, time):
        p = pos + (0, math.sin(time*5)*2)
        shade(s,pos+(0,14),30)
        for i in range(0,len(trail),2):
            q = trail[i]
            if q.distance_squared_to(pos) > 16:
                glow(s,q,FIRE,8+i)
                draw.circle(s,GOLD,q+(math.sin(time*9+i)*4,-7+i*.4),1+i//5)
        glow(s,p,FIRE,50+int(math.sin(time*7)*4))
        drift = (p.x-trail[0].x) if trail else 0
        tilt = max(-10, min(10, round(drift*.11+math.sin(time*4)*1.5)))
        stamp(s,self.keeper_frames[10+tilt],p+(-tilt*.55,-11))
        for i in range(10):
            phase = (time*.9+i*.13)%1
            q = p + (math.cos(i*13+time*3)*19,-phase*42+6)
            draw.circle(s,GOLD if i%2 else WHITE,q,1)

    def projectile(self, s, shot):
        p = shot.pos
        delta = shot.target.pos-p
        direction = delta.normalize() if delta.length_squared() else Vec(1,0)
        if shot.source == "hunt":
            glow(s,p,(24,180,111),22)
            stamp(s,self.seekers[round((direction.angle_to((0,1)))/12)%30],p)
        elif shot.source in ("wisp","cannon"):
            for i in range(5,0,-1):
                q = p-direction*i*4
                glow(s,q,(109,30,3),14-i)
                draw.circle(s,FIRE,q,6-i)
            glow(s,p,FIRE,20)
            draw.circle(s,GOLD,p,6)
            draw.circle(s,WHITE,p,4)
        else:
            tail = p-direction*14
            draw.line(s,shot.color,tail,p,4)
            draw.aaline(s,WHITE,tail,p)
            glow(s,p,shot.color,13)

    def powers(self, s, game):
        for p, angle in game.blades():
            radial = p-game.wisp
            sign = 1 if radial.length_squared() < 10000 else -1
            arc = [game.wisp+radial.rotate(-i*sign*4) for i in range(6)]
            for i in range(5):
                draw.line(s, (255-24*i,182-24*i,52),arc[i],arc[i+1], max(1,4-i))
            glow(s,p,(146,78,10),22)
            stamp(s,self.blades[round(-math.degrees(angle)*sign/12)%30],p)
        for path, life in game.bolts:
            for a,b in zip(path, path[1:]):
                delta = b-a
                normal = delta.rotate(90) / max(1, delta.length())
                points = [a]
                for i in range(1,9):
                    points.append(a.lerp(b,i/9)+normal*math.sin(i*17+int(life*28))*min(9,delta.length()*.1))
                points.append(b)
                for index in (3,6):
                    q = points[index]
                    side = normal*(14 if index==3 else -14)
                    draw.lines(s,VIOLET,False,[q,q+side,q+side*1.5+delta*.14],1)
                draw.lines(s,(123,61,243),False,points,5)
                draw.lines(s,(215,172,255),False,points,3)
                if life > .06:
                    draw.aalines(s,WHITE,False,points)
                glow(s,b,VIOLET,30)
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
        if extent >= 40:
            # One soft flash at the center, then a thinning wave of shards.
            if age < .45:
                glow(s,p,tint, min(50, int(extent)))
            if effect.kind == "nova":
                draw.circle(s,color,p,r,2)
                draw.circle(s,color,p,int(r*.94),1)
                for i in range(6):
                    d = unit(i*TAU/6 + math.pi/6)
                    for side in (-1, 1):
                        joint = p + d*r*.66
                        draw.aaline(s,color,joint,joint + d.rotate(side*45)*r*.23)
                    draw.aaline(s,color,p+d*r*.42,p+d*r*.9)
                for i in range(30):
                    d = unit(i*TAU/30)
                    tip = p+d*r
                    base = tip - d*(16 if i%2 else 29)*fade
                    side = d.rotate(90)*5*fade
                    draw.polygon(s,color,[base+side,tip,base-side])
                    if age < .65:
                        draw.aaline(s,WHITE,base,tip)
            elif age < .75:
                if effect.kind == "meteor":
                    for i in range(12):
                        d = unit(i*TAU/12)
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
        for i in range(6 if extent < 40 else 17):
            d = unit(i*2.4+p.x)
            tip = p+d*(r*(.45+.55*(i*7%11)/10))
            draw.line(s,color,tip,tip-d*(1+7*fade),2 if fade>.5 else 1)

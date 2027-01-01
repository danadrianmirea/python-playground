"""Last Burn • run with python last_burn.py"""
import math
import asyncio
import sys
from pathlib import Path
from collections import deque
import random
import time
from functools import lru_cache

import pygame as pg

from last_burn_systems import SYSTEMS, TYPES

V = pg.Vector2
STEP = 1 / 120
PLAYBACK_RATE = 2.0  # Simulation seconds per real second
WARP_TIME = .9       # Escape animation length in real seconds
# Per real second at normal gameplay speed.
THRUST_RATE = 40.0
FUEL_RATE = 12.0
LOW_FUEL = .20
EFFECT_LEVELS = {"engine": .85, "impact": .52, "escape": .48, "miss": .19,
                 "warning": .16, "select": .22}
RESULT_CUES = {"Impact": "impact", "Escaped": "escape", "Missed exit": "miss"}
KEY_ANGLES = {pg.K_s: 0, pg.K_DOWN: 0, pg.K_a: -90, pg.K_LEFT: -90,
              pg.K_d: 90, pg.K_RIGHT: 90, pg.K_w: 180, pg.K_UP: 180}
SIDEBAR = 198
NOZZLE_RADIUS = 105
NOZZLES = {0: ('Front', 'Braking'), 180: ('Rear', 'Accelerating'),
           -90: ('Left', 'Pushing right'), 90: ('Right', 'Pushing left')}


ASSETS = Path(__file__).resolve().parent / "assets/last_burn"
WEB = sys.platform == "emscripten"
TUTORIAL = SYSTEMS[:6]
FIRST = TUTORIAL[0]
GATE, OUT, SUN, SYSTEM_RADIUS = FIRST.gate, FIRST.out, FIRST.center, FIRST.size
WHITE = '#eff5ff'
MUTED = '#9bafc8'
MINT = '#64f3cb'
GOLD = '#ffc071'
RED = '#ff776e'
PANEL = '#101d31'


def advance(p, v, system=FIRST, tick=0, stride=1):
    # Kick-drift-kick with moving sources sampled at the ends of the step.
    t = tick * STEP
    dt = STEP * stride
    half = v + gravity(p, system, t) * (dt / 2)
    p = p + half * dt
    t += dt
    if system.warp:
        entry, exit_pos, angle = system.warp
        if p.distance_squared_to(entry) <= TYPES['rift'][0]**2:
            p = exit_pos.copy()
            half = half.rotate(angle)
    v = half + gravity(p, system, t) * (dt / 2)
    for cloud in system.mist:
        if p.distance_squared_to(cloud.center) < cloud.radius**2:
            v *= math.exp(-.034*dt)
    for obj in system.solids:
        if p.distance_squared_to(obj.at(t)) <= obj.radius**2:
            return p, v, 'Impact'
    for center, inner, outer, rocks in system.belts:
        if inner <= p.distance_squared_to(center) <= outer:
            for rock in rocks:
                if p.distance_squared_to(rock.at(t)) <= rock.radius**2:
                    return p, v, 'Impact'
    if system.inside(p) and v.dot(system.out) > v.length() * system.limit:
        return p, v, 'Escaped'
    if p.distance_squared_to(system.center) > system.size**2:
        return p, v, 'Missed exit'
    return p, v, None


def gravity(p, system, t):
    a = V()
    for obj in system.masses:
        d = obj.at(t) - p
        a += d * (obj.mu / max(1, d.length_squared()) ** 1.5)
    return a


class Prediction:
    """Extend the exact simulation incrementally, retiring points as we fly."""
    def __init__(self, p, v, system, tick):
        self.p, self.v, self.system, self.tick = p, v, system, tick
        self.points = deque()
        self.result = None

    def extend(self, now, budget, stride=1):
        while self.points and self.points[0][0] <= now:
            self.points.popleft()
        end = min(now + 2880, self.tick + budget * stride)
        while self.tick < end and not self.result:
            self.p, self.v, self.result = advance(self.p, self.v, self.system, self.tick, stride)
            self.tick += stride
            if stride > 1 or self.tick % 12 == 0 or self.result:
                self.points.append((self.tick, self.p))


def forecast(p, v, system=FIRST, tick=0):
    prediction = Prediction(p, v, system, tick)
    prediction.extend(tick, 2880)
    return [p for _,p in prediction.points], prediction.result


class Flight:
    def __init__(self, system=FIRST):
        self.system = system
        self.p, self.v = V(), V(95, 0)
        self.fuel = system.fuel
        self.result = None
        self.elapsed = 0
        self.trails = [[]]
        self.flame = V()
        self.flash = 0

    def burn(self, impulse, fuel_per_unit=1.0):
        if self.result or not impulse or not self.fuel:
            return
        cost = min(self.fuel, impulse.length() * fuel_per_unit)
        self.fuel -= cost
        impulse = impulse.normalize() * (cost / fuel_per_unit)
        self.v += impulse
        self.flame, self.flash = impulse, .24

    def tick(self):
        if self.result:
            return
        if self.elapsed % 8 == 0:
            self.trails[-1].append(self.p)
            self.trails[-1] = self.trails[-1][-800:]
        old = self.p
        self.p, self.v, self.result = advance(self.p, self.v, self.system, self.elapsed)
        if self.p.distance_squared_to(old) > 500**2:
            self.trails.append([])
        self.elapsed += 1
        self.flash = max(0, self.flash - STEP)


@lru_cache(None)
def font(size, bold):
    return pg.font.SysFont('dejavusans', size, bold)


@lru_cache(256)
def rendered_label(message, size, color, bold):
    return font(size, bold).render(message, True, color)


def label(s, message, pos, size=14, color=WHITE, align='midleft', bold=False):
    img = rendered_label(message, size, color, bold)
    s.blit(img, img.get_rect(**{align: pos}))


def panel(s, rect):
    pg.draw.rect(s, PANEL, rect, border_radius=13)
    pg.draw.rect(s, '#304460', rect, 1, border_radius=13)


def arrow(s, a, b, color, width=2):
    if a == b:
        return
    d = (b-a).normalize()
    pg.draw.line(s, color, a, b, width)
    pg.draw.polygon(s, color, [b, b-d*10+d.rotate(90)*5, b-d*10-d.rotate(90)*5])


@lru_cache(None)
def planet(kind):
    return pg.image.load(str(ASSETS / (kind+'.png')))


@lru_cache(28)
def scaled_planet(kind, radius):
    size = 3*radius
    image = pg.transform.smoothscale(planet(kind),(size,size))
    return image.convert_alpha() if pg.display.get_surface() else image


@lru_cache(2)
def background(width, height, menu):
    image = pg.image.load(str(ASSETS/'sky.jpg'))
    if pg.display.get_surface():
        image = image.convert()
    image = pg.transform.smoothscale(image,(width,height))
    if menu:
        center = V(width*.84,height*.52)
        r = round(min(width*.19,height*.31))
        for factor in (1.24,1.52,1.84):
            pg.draw.circle(image,'#305675',center,round(r*factor),1)
        giant = scaled_planet('giant',r)
        image.blit(giant,giant.get_rect(center=center))
    else:
        image.fill((165,175,195),special_flags=pg.BLEND_RGB_MULT)
    return image


@lru_cache(8)
def halo(radius, color):
    image = pg.Surface((radius*2,radius*2))
    for r in range(radius,0,-1):
        pg.draw.circle(image,tuple(int(k*(1-r/radius)**2) for k in color),(radius,radius),r)
    return image


def glow(s,p,r,color):
    s.blit(halo(r,color),p-V(r,r),special_flags=pg.BLEND_RGB_ADD)


@lru_cache(6)
def gate_art(bearing, tolerance):
    """The inner light seam is the actual escape radius. The casing sits outside."""
    s = pg.Surface((640,640),pg.SRCALPHA)
    c = V(320,320)
    rng = random.Random(72)

    def at(angle,r):
        return c + V(r,0).rotate(bearing+angle)

    def band(start,end,inner,outer,color):
        count = max(2,math.ceil((end-start)/2))
        angles = [start+(end-start)*i/count for i in range(count+1)]
        pg.draw.polygon(s,color,[at(a,outer) for a in angles]+
                        [at(a,inner) for a in reversed(angles)])

    # A translucent lens keeps the star field and projected flight path visible.
    for r in range(318,239,-1):
        pg.draw.circle(s,(11,245,219,round(138*((318-r)/78)**3)),c,r)
    for r in range(240,0,-1):
        k = (r/240)**5
        pg.draw.circle(s,(6,round(21+158*k),round(55+125*k),round(148+90*k)),c,r)
    for i in range(340):
        a = rng.uniform(-180,180)
        radius = rng.uniform(75,233)
        pg.draw.aaline(s,(95,246,242,rng.randrange(35,145)),at(a,radius),
                       at(a+1.6,radius+rng.uniform(-2,4)))
    band(-tolerance,tolerance,207,239,(76,255,197,135))
    band(-tolerance,tolerance,230,240,'#c7fff2')
    pg.draw.circle(s,'#62fff3',c,240,3)
    pg.draw.circle(s,'#0c2438',c,250,9)
    pg.draw.circle(s,'#3b889b',c,251,2)
    # Armoured petals, recessed tracks and luminous inserts.
    for i in range(8):
        start = tolerance+3+i*(354-2*tolerance)/8
        end = start+(354-2*tolerance)/8-2
        mid = (start+end)/2
        band(start,end,245,270,'#08172c')
        band(start+1,end-1,252,268,'#47667f')
        band(start+1,end-1,265,268,'#9cbace')
        band(start+3,end-3,255,264,'#1a344f')
        band(start+4,end-4,257,260,'#44e8e2')
        band(mid-5,mid+5,246,278,'#0f1d35')
        band(mid-4,mid+4,250,276,'#64849a')
        band(mid-3,mid+3,252,272,'#263f58')
        band(mid-2,mid+2,251,265,'#8effff')
        for side in (-1,1):
            band(mid+side*8-0.6,mid+side*8+0.6,252,266,'#b1d5df')
    for sign in (-1,1):
        axis = sign*tolerance
        def fin(color, coords):
            pg.draw.polygon(s,color,[at(axis+sign*a,r) for a,r in coords])
        fin('#0a1832',[(-3,218),(-3,286),(2,299),(9,277),(8,247)])
        fin('#a8c9dc',[(-2,223),(-2,281),(2,294),(7,274),(5,249)])
        fin('#335276',[(0,233),(0,281),(2,294),(7,274),(5,249)])
        fin(GOLD,[(-2,223),(-2,281),(0,286),(0,237)])
    return s


@lru_cache(8)
def portal(r,bearing,tolerance):
    size = round(r*640/240)
    return pg.transform.smoothscale(gate_art(bearing,tolerance),(size,size))


def chevron(s,p,d,size,color):
    n = d.rotate(90)
    points = [(0,-1),(.85,0),(0,1),(-.49,1),(.27,0),(-.49,-1)]
    pg.draw.polygon(s,color,[p+(d*x+n*y)*size for x,y in points])


def draw_gate(s,g,r,system,t):
    if not s.get_rect().inflate(3*r+50,3*r+50).collidepoint(g):
        return
    d = system.out
    if r < 24:
        glow(s,g,32,(8,97,96))
        pg.draw.circle(s,'#0a2133',g,max(11,r))
        pg.draw.circle(s,MINT,g,max(11,r),2)
        chevron(s,g,d,6,WHITE)
        label(s,'EXIT',g-V(0,max(11,r)+11),11,MINT,'center',True)
        return
    image = portal(r,round(d.as_polar()[1],4),system.tolerance)
    s.blit(image,image.get_rect(center=g))
    # Particle streaks spiral inward. Their phase follows the simulation clock.
    if r >= 48:
        for i in range(52):
            u = (i*.618+t*.29)%1
            a = i*137.5+t*12+u*48
            radius = r*(.96-.61*u)
            col = (37,90+int(149*(1-u)),146+int(95*(1-u)))
            pg.draw.aaline(s,col,g+V(radius,0).rotate(a),
                           g+V(radius+r*.019,0).rotate(a-3))
    for sign in (-1,1):
        p = g+d.rotate(sign*system.tolerance)*r
        glow(s,p,32,(218,123,36))
        pg.draw.circle(s,'#fff2c6',p,max(2,round(r*.024)))
    for i in range(3):
        pulse = .5+.5*math.cos(t*4.5-i*1.6)
        p = g+d*(i-1)*r*.23
        glow(s,p,32,(5,round(70*pulse),round(60*pulse)))
        chevron(s,p,d,r*.20,pg.Color('#399d9d').lerp(pg.Color('#d7ffed'),pulse))


@lru_cache(4)
def mist(radius):
    image = pg.Surface((2*radius,2*radius),pg.SRCALPHA)
    for r in range(radius,0,-2):
        pg.draw.circle(image,(84,119,255,round(30+70*(1-r/radius))), (radius,radius),r)
    return image


def ship(s, p, d, scale, flame=None):
    n = d.rotate(90)
    def shape(color, coords):
        pg.draw.polygon(s,color,[p+(x*d+y*n)*scale for x,y in coords])
    if scale >= 1 and not flame:
        glow(s,p-d*12,32,(8,90,175))
        shape('#33bbff',[(-9,-4),(-26,0),(-9,4)])
        shape('#cbffff',[(-9,-2),(-20,0),(-9,2)])
    if flame:
        exhaust = -flame.normalize()
        cross = exhaust.rotate(90)
        tip = p+exhaust*(34+min(28,flame.length()*.6))
        glow(s,p+exhaust*19,42,(255,103,23))
        pg.draw.polygon(s,GOLD,[p+cross*7,p-cross*7,tip])
        pg.draw.polygon(s,WHITE,[p+cross*4,p-cross*4,p.lerp(tip,.8)])
    for side in (-1,1):
        shape('#729bd1',[(9,0),(-15,13*side),(-10,2*side)])
        shape('#ebfbff',[(9,0),(-15,13*side),(-9,6*side)])
        shape('#ff8550',[(-9,8*side),(-15,13*side),(-12,7*side)])
    shape('#294166',[(20,0),(-7,-7),(-12,0),(-7,7)])
    shape(WHITE,[(20,0),(-6,-6),(-9,0),(-6,6)])
    shape('#87afd0',[(20,0),(-9,0),(-6,6)])
    shape('#113059',[(10,0),(0,-3),(-4,0),(0,3)])
    shape('#30f9ff',[(7,0),(0,-2),(-2,0)])


class Game:
    def __init__(self, screen):
        self.s = screen
        self.origin = V(screen.get_rect().center)
        rng = random.Random(98)
        self.stars = [(rng.random(),rng.random(),rng.choice([45,65,90,135,210])) for _ in range(240)]
        self.blocked_keys = set()
        self.muted = False
        self.music_started = False
        self.effects_muted = False
        self.effects = {}
        if pg.mixer.get_init():
            for name in EFFECT_LEVELS:
                try:
                    self.effects[name] = pg.mixer.Sound(str(ASSETS / (name + ".ogg")))
                except (pg.error, OSError) as exc:
                    print("Sound unavailable:", exc)
        self.in_menu = True
        self.level = 0
        self.reset()

    def reset(self, level=None):
        if level is not None:
            self.level = level
        self.system = TUTORIAL[self.level]
        self.stop_effects()
        self.f = Flight(self.system)
        self.finish_time = 0
        self.zoom = .60
        portal(round(self.system.radius*self.zoom), round(self.system.out.as_polar()[1],4), self.system.tolerance)
        # Build textures before flight so approaching a new body never has to paint it.
        for obj in self.system.bodies:
            if obj.kind not in ("rift", "hole", "mist"):
                scaled_planet(obj.kind, round(obj.radius*self.zoom))
        self.follow = True
        self.mouse_nozzle = self.pan = None
        self.held_keys = set()
        self.taps = set()
        self.powered = False
        self.coast_preview = None
        self.paused = False
        self.saved_view = None
        self.clock = 0
        self.cache_key = None
        self.aim = None
        self.path, self.outcome = [], None
        self.track()

    def render_position(self):
        # Extrapolate only the sub-tick remainder, never across a full step.
        return self.f.p if self.f.result else self.f.p + self.f.v*self.clock

    def focus_ship(self):
        if self.saved_view is not None:
            self.zoom = self.saved_view[1]
        self.saved_view = self.pan = None
        self.zoom = max(.45, self.zoom)
        self.follow = True
        self.track()

    def track(self):
        self.cam = self.render_position() + V(self.s.get_width()*.21,0)/self.zoom

    def project(self,p):
        return (p-self.cam)*self.zoom + self.origin

    def heading(self):
        v = self.f.v
        return v.normalize() if v else V(1,0)

    @property
    def flight_width(self):
        return self.s.get_width() - SIDEBAR

    def nozzle_at(self, point):
        """Return the clicked exhaust side in ship coordinates, fixed in screen pixels."""
        if self.paused or self.f.result or not self.f.fuel or point[0] >= self.flight_width:
            return None
        offset = V(point) - self.project(self.render_position())
        if not 0 < offset.length_squared() <= NOZZLE_RADIUS**2:
            return None
        nose = self.heading()
        along, across = offset.dot(nose), offset.dot(nose.rotate(90))
        if abs(along) >= abs(across):
            return 0 if along > 0 else 180
        return 90 if across > 0 else -90

    def draw_nozzles(self, pos):
        if self.paused or self.f.result or not self.f.fuel:
            return
        selected = self.mouse_nozzle
        if selected is None and pg.mouse.get_focused() and self.pan is None:
            selected = self.nozzle_at(pg.mouse.get_pos())
        if selected is None:
            return
        for angle in (0,90,180,-90):
            d = self.heading().rotate(angle)
            active = angle == selected
            tint = GOLD if active else '#526f88'
            points = [pos+d.rotate(a)*NOZZLE_RADIUS for a in range(-39,40,3)]
            pg.draw.lines(self.s,tint,False,points,3 if active else 1)
            if active:
                pg.draw.circle(self.s,tint,pos+d*NOZZLE_RADIUS,4)

    def draw_sidebar(self):
        s, f = self.s, self.f
        h = s.get_height()
        x = self.flight_width
        left, right = x+20, x+SIDEBAR-20
        pg.draw.rect(s,'#091426',(x,0,SIDEBAR,h))
        pg.draw.line(s,'#233852',(x,0),(x,h))
        label(s,f'TUTORIAL   {self.level+1:02} / {len(TUTORIAL):02}',(left,34),12,MINT,bold=True)
        label(s,self.system.name,(left,64),19,WHITE,bold=True)
        pg.draw.line(s,'#233852',(left,94),(right,94))
        low = f.fuel <= LOW_FUEL*self.system.fuel + 1e-8
        color = RED if low else MINT
        fraction = f.fuel/self.system.fuel
        title = 'Empty' if not f.fuel else ('Low fuel' if low else 'Fuel')
        label(s,title,(left,127),14,RED if low else MUTED)
        label(s,f'{math.ceil(fraction*100-1e-9)}%',(right,127),17,color,'midright',True)
        pg.draw.rect(s,'#263b53',(left,146,right-left,6),border_radius=3)
        pg.draw.rect(s,color,(left,146,round((right-left)*fraction),6),border_radius=3)
        label(s,'Speed',(left,185),14,MUTED)
        label(s,f'{f.v.length():.1f}',(right,185),17,WHITE,'midright',True)
        pg.draw.line(s,'#233852',(left,214),(right,214))
        shortcuts = [('M','Back' if self.saved_view else 'Map'),
                     ('Space','Resume' if self.paused else 'Pause'),
                     ('R','Restart'),('Esc','Menu')]
        if f.result:
            shortcuts.pop(1)
        if not self.follow:
            shortcuts.insert(0,('F','Follow ship'))
        if self.paused:
            shortcuts[:0] = [('N','Music off' if self.muted else 'Music on'),
                             ('B','SFX off' if self.effects_muted else 'SFX on')]
        # Compress the input reference when a short window leaves no room above
        # the shortcut list.
        list_top = h - 34 - (len(shortcuts)-1)*31 - 8
        roomy = list_top >= 423
        heading_y, heading_size, body_y, body_gap, body_size = (
            (249, 14, 272, 19, 13) if roomy else (232, 13, 251, 16, 12))
        keys_y, row_y, row_step, key_size = (322, 345, 20, 13) if roomy else (292, 312, 16, 12)
        if self.mouse_nozzle is not None:
            side, action = NOZZLES[self.mouse_nozzle]
            label(s,side+' thruster',(left,heading_y),heading_size+1,GOLD,bold=True)
            label(s,action,(left,body_y),body_size+1,WHITE)
        elif not f.result and not self.paused:
            label(s,'Hold near the ship',(left,heading_y),heading_size,WHITE,bold=True)
            label(s,'Fire the thruster on',(left,body_y),body_size,MUTED)
            label(s,'the side you click.',(left,body_y+body_gap),body_size,MUTED)
        if not f.result and not self.paused:
            label(s,'Keyboard',(left,keys_y),heading_size,WHITE,bold=True)
            for i,(key,action) in enumerate([('S / ↓','Accelerate'),
                                             ('W / ↑','Brake'),
                                             ('A / ←','Thrust left'),
                                             ('D / →','Thrust right')]):
                y = row_y + i*row_step
                label(s,action,(left,y),key_size,MUTED)
                label(s,key,(right,y),key_size,WHITE,'midright',True)
        for i,(key,action) in enumerate(reversed(shortcuts)):
            y = h-34-i*31
            label(s,action,(left,y),13,MUTED)
            label(s,key,(right,y),13,WHITE,'midright',True)

    def stop_effects(self):
        for effect in self.effects.values():
            effect.stop()

    def cue(self, name):
        if self.effects_muted or name not in self.effects:
            return
        effect = self.effects[name]
        if not effect.get_num_channels():
            channel = effect.play()
            if channel:
                channel.set_volume(EFFECT_LEVELS[name])

    def burn(self, impulse):
        before = self.f.fuel
        self.f.burn(impulse, FUEL_RATE / THRUST_RATE)
        spent = before - self.f.fuel
        if spent > 0:
            self.cache_key = None
            self.coast_preview = None
            if self.f.fuel <= LOW_FUEL * self.system.fuel + 1e-8 < before:
                self.cue("warning")
        return spent > 0

    def apply_controls(self):
        # Aliases share a thruster. Opposing inputs cancel and diagonals
        # share the same acceleration and fuel budget as a single axis.
        angles = {KEY_ANGLES[k] for k in self.held_keys | self.taps}
        self.taps.clear()
        if self.mouse_nozzle is not None:
            # Exhaust points out of the selected nozzle, acceleration is opposite.
            angles.add({0:180, 180:0, -90:90, 90:-90}[self.mouse_nozzle])
        forward = (0 in angles) - (180 in angles)
        side = (90 in angles) - (-90 in angles)
        if not (forward or side) or not self.f.fuel:
            return False
        power = THRUST_RATE * STEP / PLAYBACK_RATE / math.hypot(forward, side)
        d = self.heading()
        axial = max(-self.f.v.length(), forward * power)
        return self.burn(d * axial + d.rotate(90) * (side * power))

    def engine_audio(self):
        engine = self.effects.get("engine")
        if not engine:
            return
        if self.powered and not self.effects_muted and not self.f.result:
            if not engine.get_num_channels():
                engine.set_volume(EFFECT_LEVELS["engine"])
                engine.play(loops=-1)
        elif engine.get_num_channels():
            engine.stop()

    def sync_thrust(self, pressed):
        if self.in_menu:
            self.blocked_keys = {key for key in KEY_ANGLES if pressed[key]}
            return
        down = {key for key in KEY_ANGLES if pressed[key]}
        self.blocked_keys.intersection_update(down)
        if self.paused:
            self.blocked_keys.update(down)
        self.held_keys = down - self.blocked_keys

    def start_music(self):
        if self.music_started or self.muted or not pg.mixer.get_init():
            return
        try:
            pg.mixer.music.load(str(ASSETS/'orbit.ogg'))
            pg.mixer.music.set_volume(.35)
            pg.mixer.music.play(-1)
            self.music_started = True
        except (pg.error, OSError) as exc:
            print("Music unavailable:", exc)
            self.muted = True

    def event(self,e):
        if e.type == pg.KEYDOWN and e.key == pg.K_b:
            self.effects_muted = not self.effects_muted
            self.stop_effects()
            self.cue("select")
            return
        if e.type == pg.KEYDOWN and e.key == pg.K_n:
            self.muted = not self.muted
            if self.music_started:
                pg.mixer.music.set_volume(0 if self.muted else .35)
            else:
                self.start_music()
            return
        if self.in_menu:
            if ((e.type == pg.KEYDOWN and e.key == pg.K_RETURN) or
                    (e.type == pg.MOUSEBUTTONDOWN and e.button == 1 and
                     self.tutorial_button().collidepoint(e.pos))):
                self.reset(0)
                self.in_menu = False
                self.cue("select")
                self.start_music()
            return
        if (e.type == pg.MOUSEBUTTONDOWN and e.button == 1
                and self.f.result in ('Impact', 'Missed exit')):
            self.reset()
            return
        if e.type == pg.KEYDOWN:
            if e.key == pg.K_r:
                self.reset()
            elif pg.K_1 <= e.key < pg.K_1 + len(TUTORIAL):
                self.reset(e.key - pg.K_1)
            elif e.key == pg.K_RETURN and self.f.result == 'Escaped':
                if self.level+1 == len(TUTORIAL):
                    self.in_menu = True
                else:
                    self.reset(self.level+1)
            elif e.key == pg.K_m:
                self.cue("select")
                self.pan = self.mouse_nozzle = None
                if self.saved_view is not None:
                    self.follow, self.zoom, self.cam = self.saved_view
                    self.saved_view = None
                    if self.follow:
                        self.track()
                else:
                    self.saved_view = self.follow, self.zoom, self.cam.copy()
                    self.follow = False
                    self.zoom = min(self.flight_width-80, self.s.get_height()-110)/(2*self.system.size)
                    self.cam = self.system.center + V(SIDEBAR/2,0)/self.zoom
            elif e.key == pg.K_SPACE and not self.f.result:
                self.cue("select")
                self.paused = not self.paused
                self.blocked_keys.update(self.held_keys)
                self.held_keys.clear()
                self.taps.clear()
                self.powered = False
                self.f.flash = 0
                self.engine_audio()
                self.mouse_nozzle = self.aim = None
                if not self.paused:
                    self.focus_ship()
            elif e.key in KEY_ANGLES:
                if self.paused:
                    self.blocked_keys.add(e.key)
                elif e.key not in self.blocked_keys:
                    self.held_keys.add(e.key)
                    self.taps.add(e.key)  # Preserve sub-frame taps for one step.
            elif e.key == pg.K_f:
                self.focus_ship()
            elif e.key == pg.K_ESCAPE:
                self.stop_effects()
                self.mouse_nozzle = self.pan = None
                self.in_menu = True
        elif e.type == pg.KEYUP:
            self.blocked_keys.discard(e.key)
            self.held_keys.discard(e.key)
        elif e.type == pg.WINDOWFOCUSLOST:
            self.mouse_nozzle = self.pan = None
            self.held_keys.clear()
            self.taps.clear()
        elif e.type == pg.MOUSEWHEEL:
            offset = V(pg.mouse.get_pos()) - V(self.s.get_rect().center)
            old = self.zoom
            self.zoom = min(2.5,max(.015,old*1.15**e.y))
            self.cam += offset*(1/old-1/self.zoom)
            self.follow = False
        elif e.type == pg.MOUSEBUTTONDOWN and e.pos[0] < self.flight_width:
            if e.button == 1:
                self.mouse_nozzle = self.nozzle_at(e.pos)
            if e.button in (2,3) or (e.button == 1 and self.mouse_nozzle is None):
                self.pan = V(e.pos)
        elif e.type == pg.MOUSEMOTION and self.pan is not None:
            self.cam -= (V(e.pos)-self.pan)/self.zoom
            self.follow = False
            self.pan = V(e.pos)
        elif e.type == pg.MOUSEBUTTONUP:
            self.pan = None
            if e.button == 1:
                self.mouse_nozzle = None

    def update(self,dt):
        if self.in_menu:
            return
        # Ignore long suspensions, but keep up through ordinary dropped frames.
        dt = 0 if self.paused else min(dt, .5)
        if not self.f.result:
            self.clock += dt * PLAYBACK_RATE
        while self.clock + 1e-12 >= STEP:
            was_powered = self.powered
            self.powered = self.apply_controls()
            if was_powered and not self.powered:
                self.f.flash = 0
            self.f.tick()
            self.clock = max(0., self.clock - STEP)
            if self.f.result:
                self.stop_effects()
                self.cue(RESULT_CUES[self.f.result])
                self.clock = 0
                break
        self.engine_audio()
        if not self.f.fuel:
            self.mouse_nozzle = None
        if self.f.result:
            self.finish_time += dt
            self.mouse_nozzle = None
        if self.follow:
            self.track()
        f = self.f
        if self.powered and not f.result:
            # Rapidly changing aim uses a coarser preview. Rebuild at full
            # physics resolution as soon as the burst is committed.
            if self.aim is None:
                self.aim = Prediction(f.p, f.v, self.system, f.elapsed)
            self.aim.extend(f.elapsed, 64, stride=12)
            if self.aim.result or self.aim.tick >= f.elapsed + 2880:
                self.path = [p for _,p in self.aim.points]
                self.outcome = self.aim.result
                self.aim = None
            self.cache_key = None
            return
        # Keep a full-length guide on release while the exact path catches up.
        if self.cache_key is None and not f.result and (self.aim or self.path):
            self.coast_preview = Prediction(f.p, f.v, self.system, f.elapsed)
            self.coast_preview.extend(f.elapsed, 240, stride=12)
        self.aim = None
        key = (self.level, f.result)
        if self.cache_key != key:
            self.prediction = Prediction(f.p, f.v, self.system, f.elapsed)
            self.cache_key = key
        if not f.result:
            self.prediction.extend(f.elapsed, 140 if self.level < 5 else 64)
        guide = self.prediction
        if self.coast_preview:
            if f.result or guide.result or guide.tick >= self.coast_preview.tick:
                self.coast_preview = None
            else:
                guide = self.coast_preview
        self.path = [p for tick,p in guide.points if tick > f.elapsed]
        self.outcome = guide.result

    def draw_world(self):
        s, system, z = self.s, self.system, self.zoom
        t = self.f.elapsed * STEP + (0 if self.f.result else self.clock)
        pg.draw.circle(s, '#bb5362', self.project(system.center), round(system.size*z), 2)
        rings = set()
        for obj in system.bodies:
            if obj.orbit:
                ring = (*obj.center, obj.orbit)
                if ring not in rings:
                    pg.draw.circle(s, '#1c3049', self.project(obj.center), round(obj.orbit*z), 1)
                    rings.add(ring)
        for obj in system.bodies:
            p = self.project(obj.at(t))
            kind = obj.kind
            r = max(2, round(obj.radius*z))
            if not s.get_rect().inflate(r*5,r*5).collidepoint(p):
                continue
            if kind == 'rift':
                for i in range(3):
                    a = 2*t+i*math.tau/3
                    pg.draw.lines(s,'#56fffe',False,[p+V(r*j/32,0).rotate_rad(a+j*.11) for j in range(1,33)],2)
                pg.draw.circle(s,MINT,p,r,1)
                label(s,'IN',p-V(0,r+12),11,MINT,'center')
                continue
            if kind == 'comet':
                tail = (p-self.project(obj.center)).rotate(-90 if obj.speed>0 else 90)
                tangent = tail.normalize()
                for j in range(20,0,-1):
                    pg.draw.circle(s,(24,190-j*8,230-j*8),p+tangent*r*j*.25,max(1,int(r*(1-j/21))))
            if kind == 'hole':
                pg.draw.circle(s,'#080616',p,r)
                pg.draw.circle(s,GOLD,p,r,3)
                pg.draw.ellipse(s,'#ff9944',(p.x-r*2,p.y-r*.4,r*4,r*.8),2)
                continue
            if kind == 'mist':
                s.blit(mist(r),p-V(r,r))
                continue
            img = scaled_planet(kind,r)
            s.blit(img,img.get_rect(center=p))
            if kind == 'repulsor' and r >= 7:
                for i in range(6):
                    d = V(1,0).rotate(i*60)
                    arrow(s,p+d*r,p+d*(r+14),'#fa8bff')
        if system.warp:
            _, dest, _ = system.warp
            p = self.project(dest)
            pg.draw.circle(s,MINT,p,max(2,round(100*z)),2)
            label(s,'OUT',p,11,MINT,'center')
        g = self.project(system.gate)
        radius = round(system.radius*z)
        draw_gate(s,g,radius,system,t)
        if self.f.result == 'Escaped' and self.finish_time < WARP_TIME:
            self.draw_warp_gate(g,radius)
        return g

    def warp_ship(self, g, progress):
        """Pose of the ship as the gate pulls it straight into its core."""
        offset = self.project(self.render_position()) - g
        pos = g + offset*(1 - progress)
        heading = self.heading()
        if offset.length_squared() > 1e-9:
            turn = heading.angle_to(-offset)
            heading = heading.rotate(turn*min(1., progress*3))
        return pos, heading, 1.15*(1 - progress)

    def draw_warp_gate(self, g, r):
        s, t = self.s, self.finish_time
        e = (t / WARP_TIME)**2
        # Inward-spiralling streaks accelerate as the gate draws the ship in.
        for i in range(40):
            phase = (i/40 + t*(1.1 + 1.4*e)) % 1
            radius = r*(1 - phase)
            if radius < 2:
                continue
            angle = i*137.5 + t*260 + phase*150
            length = max(3, r*(.05 + .10*phase))
            a = g + V(radius,0).rotate(angle)
            b = g + V(max(0,radius - length),0).rotate(angle + 9)
            colour = (round(70 + 130*phase), round(190 + 55*phase), round(180 + 65*phase))
            pg.draw.aaline(s, colour, a, b)
        shades = [(8,48,52),(12,82,84),(18,122,120),(28,172,164),(58,240,220)]
        glow(s, g, min(160,max(12,round(r*.55))), shades[min(4,int(e*4.999))])

    def draw_warp_wake(self, g, progress):
        for k in range(10,0,-1):
            e0 = max(0., progress - k*.03)
            e1 = max(0., progress - (k-1)*.03)
            if e1 <= e0:
                continue
            a, _, _ = self.warp_ship(g, e0)
            b, _, _ = self.warp_ship(g, e1)
            fade = 1 - k/11
            colour = (round(30 + 150*fade), round(110 + 130*fade), round(140 + 105*fade))
            pg.draw.aaline(self.s, colour, a, b)

    def draw_warp_burst(self, g, r):
        age = self.finish_time - WARP_TIME
        if not 0 <= age < .7:
            return
        s = self.s
        u = age / .7
        fade = 1 - u
        if age < .24:
            k = 1 - age / .24
            glow(s, g, 96, (round(12*k), round(130*k), round(148*k)))
        radius = max(2, round(r*(.4 + 1.1*(1 - (1-u)**2))))
        width = max(1, round(4*fade))
        clip = s.get_clip() or s.get_rect()
        box = pg.Rect(round(g.x - radius - width), round(g.y - radius - width),
                      round(2*(radius + width)) + 1,
                      round(2*(radius + width)) + 1).clip(clip)
        if box.w and box.h:
            ring = pg.Surface(box.size, pg.SRCALPHA)
            pg.draw.circle(ring, (100,243,203,round(200*fade)),
                           (round(g.x - box.x), round(g.y - box.y)), radius, width)
            s.blit(ring, box.topleft)
        tint = pg.Color(MINT)
        spread = 1 - (1-u)**3
        for i in range(54):
            d = V(1,0).rotate(i*137.5)
            point = g + d*(r*(.1 + .5*spread) + spread*55*math.sin(i*8)**2)
            colour = tint.lerp(pg.Color('#193247'), 1 - fade)
            pg.draw.line(s, colour, point, point + d*(2 + 12*fade), 1 + int(fade))

    def audio_status(self):
        music = "off" if self.muted else "on"
        effects = "off" if self.effects_muted else "on"
        return f"N   Music {music}     B   SFX {effects}"

    def tutorial_button(self):
        w,h = self.s.get_size()
        return pg.Rect(round(w*.105), round(h*.60), 248, 58)

    def draw_menu(self):
        s = self.s
        w,h = s.get_size()
        t = pg.time.get_ticks() / 1000
        center = V(w*.84,h*.52)
        r = round(min(w*.19,h*.31))
        sky = background(w,h,True)
        s.blit(sky,(0,0))
        for kind, size, pos in [
            ('moon',r//6,center+V(r*1.52,0).rotate(-134+t*3)),
            ('ice',r//4,center+V(r*1.84,0).rotate(133-t*2))]:
            image = scaled_planet(kind,size)
            s.blit(image,image.get_rect(center=pos))
        angle = 186 + 30*math.sin(t*.23)
        for i in range(45):
            point = center+V(r*1.24,0).rotate(angle-i*1.4)
            pg.draw.circle(s,MINT,point,2 if i<17 else 1)
        ship(s,center+V(r*1.24,0).rotate(angle),V(0,1).rotate(angle),1.25)
        button = self.tutorial_button()
        x = button.x
        size = round(min(w*.086,h*.145))
        label(s,'O R B I T A L   F L I G H T', (x,h*.25),15,MINT,bold=True)
        label(s,'LAST BURN',(x-5,h*.38),size,WHITE,bold=True)
        label(s,'Six systems. Limited fuel. Find your way out.',(x,h*.49),max(14,size//5),MUTED)
        hover = button.collidepoint(pg.mouse.get_pos())
        pg.draw.rect(s,WHITE if hover else MINT,button,border_radius=10)
        label(s,'PLAY TUTORIAL',button.center,20,PANEL,'center',True)
        label(s,'Click or press Enter',(x,button.bottom+25),14,WHITE)
        label(s,self.audio_status(),(x,h-36),14,WHITE)

    def draw(self):
        if self.in_menu:
            self.draw_menu()
            return
        self.origin.update(self.s.get_rect().center)
        s, f, z = self.s, self.f, self.zoom
        w,h = self.flight_width,s.get_height()
        s.set_clip((0,0,w,h))
        s.blit(background(w,h,self.in_menu),(0,0))
        for x,y,b in self.stars:
            pos = ((x*w-self.cam.x*b*.0006)%w,(y*h-self.cam.y*b*.0006)%h)
            pg.draw.circle(s,(b,b,min(255,b+35)),pos,1.6 if b>180 else 1)
        g = self.draw_world()
        remaining = self.system.size - f.p.distance_to(self.system.center)
        if remaining < 350 and not f.result:
            label(s, f'System boundary in {math.ceil(remaining)} units', (w//2, 31), 15, RED, 'center', True)
        elif not f.result and f.elapsed < 720:
            label(s, self.system.hint, (w//2, 31), 14, WHITE, 'center')
        for line in f.trails:
            if len(line)>1:
                pg.draw.lines(s,'#477699',False,[self.project(p) for p in line],2)
        color = MINT if self.outcome=='Escaped' else WHITE
        for i,p in enumerate(self.path):
            pg.draw.circle(s,RED if self.outcome in ('Impact', 'Missed exit') and i>=len(self.path)-10 else color,self.project(p),2 if i%5==0 else 1)
        pos = self.project(self.render_position())
        escaped = f.result == 'Escaped'
        warp = min(1., self.finish_time / WARP_TIME)**2 if escaped else 0.
        ship_pos, ship_dir, ship_scale = pos, self.heading(), 1.15
        if escaped:
            ship_pos, ship_dir, ship_scale = self.warp_ship(g, warp)
        tail = f.trails[-1][-18:]
        for j,point in enumerate(tail):
            strength = (j+1)/len(tail)
            end = self.project(tail[j+1]) if j+1<len(tail) else pos
            pg.draw.line(s,(45,110+int(100*strength),152+int(100*strength)),
                         self.project(point),end,1+int(3*strength))
        if escaped and warp < 1:
            self.draw_warp_wake(g, warp)
        if f.result != 'Impact' and (not escaped or warp < 1):
            ship(s,ship_pos,ship_dir,ship_scale,f.flame if f.flash and not escaped else None)
        if f.flash and not f.result:
            age = (f.elapsed % 24)/24 if self.powered else 1-f.flash/.24
            for i in range(12):
                direction = -f.flame.normalize().rotate(17*math.sin(i*9))
                spark = pos + direction*(14+age*(25+i*4))
                pg.draw.aaline(s,GOLD,spark,spark+direction*4)
        if f.result == 'Impact' and self.finish_time < 1:
            age = self.finish_time
            if age < .32:
                glow(s,pos,96,(185,68,16))
            for i in range(54):
                d = V(1,0).rotate(i*137.5)
                point = pos+d*(12+(1-(1-age)**3)*(35+91*math.sin(i*8)**2))
                pg.draw.line(s,GOLD,point,point+d*(1-age)*13,1+int(2*(1-age)))
        if escaped:
            self.draw_warp_burst(g, round(self.system.radius*z))
        self.draw_nozzles(pos)
        targets = [(g,'EXIT',MINT)]
        if not (escaped and warp >= 1):
            targets.append((ship_pos,'SHIP',WHITE))
        for target,name,tint in targets:
            safe = pg.Rect(46,58,w-92,h-104)
            if name == "EXIT" and safe.inflate(60,40).collidepoint(target):
                continue
            if not safe.collidepoint(target):
                origin = V(safe.center)
                line = safe.clipline(origin,target)
                if line:
                    edge = V(line[1])
                    unit = (target-origin).normalize()
                    if name == 'EXIT':
                        beacon = edge-unit*14
                        glow(s,beacon,32,(6,82,76))
                        pg.draw.circle(s,'#0c2438',beacon,17)
                        pg.draw.circle(s,MINT,beacon,17,2)
                        for offset in (-4,3):
                            chevron(s,beacon+unit*offset,unit,7,WHITE)
                        label(s,name,edge-unit*54,12,tint,'center',True)
                    else:
                        arrow(s,edge-unit*16,edge,tint)
                        label(s,name,edge-unit*43,13,tint,'center',True)
        s.set_clip(None)
        self.draw_sidebar()
        if self.paused:
            label(s,'PAUSED',(w//2,72),20,GOLD,'center',True)
        warp_done = not escaped or self.finish_time >= WARP_TIME
        if warp_done and (f.result or self.system.inside(f.p)):
            panel(s,(w//2-180,94,360,68))
            title, hint = 'Follow the gate chevrons', 'Adjust course inside the circle'
            if f.result == 'Escaped':
                final = self.level+1 == len(TUTORIAL)
                title = 'Tutorial complete' if final else 'Escaped'
                hint = 'Enter   Main menu' if final else 'Enter   Next level     R   Retry'
            elif f.result:
                title, hint = f.result, 'Press R or click to fly again'
            label(s,title,(w//2,115),19,MINT if f.result=='Escaped' else GOLD,'center',True)
            label(s,hint,(w//2,143),14,WHITE,'center')


def monitor_hz(window):
    """Query the display containing the SDL window, including on classic Pygame."""
    try:
        if hasattr(pg.display, 'get_current_refresh_rate'):
            hz = pg.display.get_current_refresh_rate()
            return hz if hz > 0 else 60

        # Pygame 2.6 lacks pygame-ce's refresh-rate API. Use its own SDL2
        # instance, since window IDs are local to the library that created them.
        import ctypes as c

        class Mode(c.Structure):
            _fields_ = [('format', c.c_uint32), ('width', c.c_int), ('height', c.c_int),
                        ('rate', c.c_int), ('driverdata', c.c_void_p)]

        sdl = c.CDLL('SDL2.dll' if sys.platform == 'win32' else pg.base.__file__)
        sdl.SDL_GetWindowFromID.argtypes = [c.c_uint32]
        sdl.SDL_GetWindowFromID.restype = c.c_void_p
        sdl.SDL_GetWindowDisplayIndex.argtypes = [c.c_void_p]
        sdl.SDL_GetCurrentDisplayMode.argtypes = [c.c_int, c.POINTER(Mode)]
        handle = sdl.SDL_GetWindowFromID(window.id)
        if handle:
            display = sdl.SDL_GetWindowDisplayIndex(handle)
            mode = Mode()
            if display >= 0 and sdl.SDL_GetCurrentDisplayMode(display, c.byref(mode)) == 0:
                return mode.rate if mode.rate > 0 else 60
    except (AttributeError, OSError, pg.error):
        pass
    return 60


class FramePacer:
    """Absolute deadlines avoid accumulating millisecond rounding and sleep jitter."""
    def __init__(self, window):
        self.window = window
        self.hz = monitor_hz(window)
        self.deadline = time.perf_counter()
        self.next_check = self.deadline + 1

    def wait(self):
        now = time.perf_counter()
        if now >= self.next_check:
            self.hz = monitor_hz(self.window)
            self.next_check = now + 1
        period = 1 / self.hz
        self.deadline += period
        remaining = self.deadline - now
        if remaining < -period:
            # Drop missed presentation deadlines, never simulate extra frames.
            self.deadline = now
        elif remaining > 0:
            if remaining > .0003:
                time.sleep(remaining - .0003)
            while time.perf_counter() < self.deadline:
                pass


async def main():
    pg.init()
    screen = pg.display.set_mode((1200,760),0 if WEB else pg.RESIZABLE)
    pg.display.set_caption('Last Burn')
    if not WEB:
        from pygame._sdl2 import Window
        window = Window.from_display_module()
        window.maximize()
    game = Game(screen)
    if not WEB:
        game.start_music()
    if WEB:
        import platform
        game.draw()
        pg.display.flip()
        platform.window.gameReady()
    pacer = None if WEB else FramePacer(window)
    show_fps = False
    frame_count = 0
    fps = 0
    last_time = sample_start = time.perf_counter()
    while True:
        if WEB:
            await asyncio.sleep(0)
        else:
            pacer.wait()
        now = time.perf_counter()
        dt, last_time = now-last_time, now
        frame_count += 1
        if now - sample_start >= .5:
            fps = round(frame_count / (now - sample_start))
            frame_count = 0
            sample_start = now
        for event in pg.event.get():
            if event.type == pg.KEYDOWN and event.key == pg.K_F3:
                show_fps = not show_fps
            if event.type == pg.QUIT:
                pg.quit()
                return
            if not WEB and event.type == pg.VIDEORESIZE and (event.w<800 or event.h<540):
                pg.display.set_mode((max(800,event.w),max(540,event.h)),pg.RESIZABLE)
            game.event(event)
        if pg.key.get_focused():
            game.sync_thrust(pg.key.get_pressed())
        game.update(dt)
        game.draw()
        if show_fps:
            target = f"{pacer.hz} Hz" if pacer else "browser"
            label(screen, f"{fps} FPS  /  {target}", (game.flight_width-16, 20),
                  14, MINT, 'midright', True)
        pg.display.flip()


if __name__ == '__main__':
    asyncio.run(main())

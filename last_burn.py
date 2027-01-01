"""Last Burn • run with python last_burn.py"""
import math
from collections import deque
import random
import time
from functools import lru_cache

import pygame as pg

from last_burn_systems import SYSTEMS, TYPES

V = pg.Vector2
STEP = 1 / 120
PLAYBACK_RATE = 2.0  # Simulation seconds per real second
KEY_BURST = 5
REPEAT_DELAY = 0.25
REPEAT_INTERVAL = 0.10
THRUSTERS = (
    (pg.K_s, pg.K_DOWN, 0, 'S ↓ REAR'),
    (pg.K_a, pg.K_LEFT, -90, 'A ← LEFT'),
    (pg.K_d, pg.K_RIGHT, 90, 'D → RIGHT'),
    (pg.K_w, pg.K_UP, 180, 'W ↑ BRAKE'),
)
KEY_ANGLES = {key: angle for letter, arrow_key, angle, _ in THRUSTERS
              for key in (letter, arrow_key)}

FIRST = SYSTEMS[0]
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

    def burn(self, impulse):
        if self.result or not impulse or not self.fuel:
            return
        cost = min(self.fuel, impulse.length())
        self.fuel -= cost
        impulse = impulse.normalize() * cost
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


def label(s, message, pos, size=14, color=WHITE, align='midleft', bold=False):
    img = font(size, bold).render(message, True, color)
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
    _, _, light, dark = TYPES[kind]
    index = 0 if kind in ('sun','red','dwarf') else 1
    img = pg.Surface((768, 768), pg.SRCALPHA)
    rng = random.Random(index)
    hi, lo = pg.Color('#'+light), pg.Color('#'+dark)
    for r in range(380, 199, -4):
        pg.draw.circle(img, (*hi[:3], int((1-(r-200)/180)**3 * (150 if not index else 50))), (384,384), r)
    for r in range(200, 0, -1):
        offset = (200-r)*.69
        pg.draw.circle(img, lo.lerp(hi, (1-r/200)**.66), (384-offset,384-offset), r)
    for _ in range(950 if index == 0 else 75):
        y = rng.randrange(-198,199)
        extent = math.sqrt(39601-y*y)
        x = rng.uniform(-extent,extent)
        end = min(extent,x+rng.uniform(3,24 if not index else 140))
        col = img.get_at((int(384+x),384+y)).lerp(rng.choice([lo,hi]),.23)
        pg.draw.line(img,col,(384+x,384+y),(384+end,384+y),rng.randrange(1,6))
    pg.draw.circle(img,hi,(384,384),200,2)
    return img


@lru_cache(28)
def scaled_planet(kind, radius):
    size = int(radius*3.84)
    return pg.transform.smoothscale(planet(kind),(size,size))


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
    if flame:
        arrow(s,p,p-flame.normalize()*(24+flame.length()*.6),GOLD,5)
    shape(GOLD,[(14,-3),(19,-2),(19,2),(14,3)])
    shape(WHITE,[(19,0),(-13,-12),(-8,0),(-13,12)])
    shape('#4986ae',[(8,0),(-7,-5),(-4,0),(-7,5)])
    shape(MINT,[(-9,-4),(-13,0),(-9,4)])


class Game:
    def __init__(self, screen):
        self.s = screen
        rng = random.Random(98)
        self.stars = [(rng.random(),rng.random(),rng.choice([45,65,90,135,210])) for _ in range(950)]
        self.blocked_keys = set()
        self.level = 0
        self.reset()

    def reset(self, level=None):
        if level is not None:
            self.level = level
        self.system = SYSTEMS[self.level]
        self.f = Flight(self.system)
        self.zoom = .60
        # Build textures before flight so approaching a new body never has to paint it.
        for obj in self.system.bodies:
            if obj.kind not in ("rift", "hole", "mist"):
                scaled_planet(obj.kind, round(obj.radius*self.zoom))
        self.follow = True
        self.drag = self.pan = None
        self.held_keys = {}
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
        return (p-self.cam)*self.zoom + V(self.s.get_rect().center)

    def heading(self):
        v = self.f.v
        return v.normalize() if v else V(1,0)

    def controls(self):
        h = self.s.get_height()
        return [(V(69 + i*92,h-81), angle, name)
                for i, (_, _, angle, name) in enumerate(THRUSTERS)]

    def thrust(self, angle, power):
        power = min(power, self.f.fuel)
        if angle == 180:
            if power >= self.f.v.length():
                return -self.f.v
            return -self.heading() * power
        return self.heading().rotate(angle) * power

    def impulse(self):
        if not self.drag:
            return V()
        start, angle, cursor = self.drag
        return self.thrust(angle, start.distance_to(cursor)**1.5 * .025)

    def fire_key(self, key):
        self.f.burn(self.thrust(KEY_ANGLES[key], KEY_BURST))
        self.cache_key = None

    def sync_thrust(self, pressed):
        # A level reset clears repeat timers without generating a new KEYDOWN.
        # Also retire stale timers if a KEYUP was lost.
        down = {key for key in KEY_ANGLES if pressed[key]}
        self.blocked_keys.intersection_update(down)
        for key in list(self.held_keys):
            if key not in down:
                del self.held_keys[key]
        if self.paused:
            self.blocked_keys.update(down)
        elif not self.f.result:
            for key in KEY_ANGLES:
                if key in down and key not in self.held_keys and key not in self.blocked_keys:
                    self.start_thrust(key)

    def start_thrust(self, key):
        self.fire_key(key)
        self.held_keys[key] = REPEAT_DELAY

    def event(self,e):
        if e.type == pg.KEYDOWN:
            if e.key == pg.K_r:
                self.reset()
            elif pg.K_0 <= e.key <= pg.K_9:
                self.reset((e.key - pg.K_1) % 10)
            elif e.key == pg.K_RETURN and self.f.result == 'Escaped':
                self.reset((self.level+1) % len(SYSTEMS))
            elif e.key == pg.K_m:
                self.pan = None
                if self.saved_view is not None:
                    self.follow, self.zoom, self.cam = self.saved_view
                    self.saved_view = None
                    if self.follow:
                        self.track()
                else:
                    self.saved_view = self.follow, self.zoom, self.cam.copy()
                    self.follow = False
                    self.zoom = min(self.s.get_width()-80, self.s.get_height()-280)/(2*self.system.size)
                    self.cam = self.system.center + V(0,12/self.zoom)
            elif e.key == pg.K_SPACE and not self.f.result:
                self.paused = not self.paused
                self.blocked_keys.update(self.held_keys)
                self.held_keys.clear()
                self.drag = self.aim = None
                if not self.paused:
                    self.focus_ship()
            elif e.key in KEY_ANGLES:
                if self.paused:
                    self.blocked_keys.add(e.key)
                elif e.key not in self.blocked_keys:
                    self.start_thrust(e.key)
            elif e.key == pg.K_f:
                self.focus_ship()
            elif e.key == pg.K_ESCAPE:
                self.drag = None
        elif e.type == pg.KEYUP:
            self.blocked_keys.discard(e.key)
            self.held_keys.pop(e.key, None)
        elif e.type == pg.WINDOWFOCUSLOST:
            self.held_keys.clear()
        elif e.type == pg.MOUSEWHEEL:
            offset = V(pg.mouse.get_pos()) - V(self.s.get_rect().center)
            old = self.zoom
            self.zoom = min(2.5,max(.015,old*1.15**e.y))
            self.cam += offset*(1/old-1/self.zoom)
            self.follow = False
        elif e.type == pg.MOUSEBUTTONDOWN:
            if e.button in (2,3) or e.button == 1 and e.pos[1] < self.s.get_height()-130:
                self.pan = V(e.pos)
            elif e.button == 1 and not self.paused and not self.f.result and self.f.fuel:
                for pos, angle, _ in self.controls():
                    if abs(pos.x-e.pos[0])<43 and abs(pos.y+10-e.pos[1])<42:
                        self.drag = V(e.pos), angle, V(e.pos)
        elif e.type == pg.MOUSEMOTION:
            if self.drag:
                self.drag = self.drag[0], self.drag[1], V(e.pos)
            if self.pan is not None:
                self.cam -= (V(e.pos)-self.pan)/self.zoom
                self.follow = False
                self.pan = V(e.pos)
        elif e.type == pg.MOUSEBUTTONUP:
            self.pan = None
            if e.button == 1 and self.drag:
                self.drag = self.drag[0], self.drag[1], V(e.pos)
                self.f.burn(self.impulse())
                self.cache_key = None
                self.drag = None

    def update(self,dt):
        dt = 0 if self.paused else min(dt, .1)
        for key in self.held_keys:
            self.held_keys[key] -= dt
            if self.held_keys[key] <= 1e-9:
                self.fire_key(key)
                self.held_keys[key] += REPEAT_INTERVAL
        self.clock += dt * PLAYBACK_RATE
        while self.clock >= STEP:
            self.f.tick()
            self.clock -= STEP
        if self.f.result:
            self.drag = None
        if self.follow:
            self.track()
        f = self.f
        if self.drag:
            # Rapidly changing aim uses a coarser preview. Rebuild at full
            # physics resolution as soon as the burst is committed.
            if self.aim is None:
                self.aim = Prediction(f.p, f.v+self.impulse(), self.system, f.elapsed)
            self.aim.extend(f.elapsed, 84, stride=12)
            if self.aim.result or self.aim.tick >= f.elapsed + 2880:
                self.path = [p for _,p in self.aim.points]
                self.outcome = self.aim.result
                self.aim = None
            self.cache_key = None
            return
        self.aim = None
        key = (self.level, f.result)
        if self.cache_key != key:
            self.prediction = Prediction(f.p, f.v+self.impulse(), self.system, f.elapsed)
            self.cache_key = key
        if not f.result:
            self.prediction.extend(f.elapsed, 140 if self.level < 5 else 64)
        self.path = [p for _,p in self.prediction.points]
        self.outcome = self.prediction.result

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
                pg.draw.line(s,'#315976',p,p+tail.normalize()*r*4,max(1,r//3))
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
        pg.draw.circle(s,'#103336',g,radius)
        pg.draw.circle(s,MINT,g,radius,2)
        for a in (-system.tolerance,system.tolerance):
            pg.draw.line(s,'#327268',g,g+system.out.rotate(a)*radius,2)
        arrow(s,g-system.out*radius*.5,g+system.out*radius*.8,MINT,3)
        label(s,'EXIT',g+V(0,-radius-16),14,MINT,'center',True)
        return g

    def draw(self):
        s, f, z = self.s, self.f, self.zoom
        w,h = s.get_size()
        s.fill('#060e20')
        for x,y,b in self.stars:
            pos = ((x*w-self.cam.x*b*.0006)%w,(y*h-self.cam.y*b*.0006)%h)
            pg.draw.circle(s,(b,b,min(255,b+35)),pos,1.6 if b>180 else 1)
        g = self.draw_world()
        remaining = self.system.size - f.p.distance_to(self.system.center)
        if remaining < 350 and not f.result:
            label(s, f'System boundary in {math.ceil(remaining)} units', (w//2, 105), 15, RED, 'center', True)
        elif not f.result and f.elapsed < 720:
            label(s, self.system.hint, (w//2, 100), 14, WHITE, 'center')
        for line in f.trails:
            if len(line)>1:
                pg.draw.lines(s,'#477699',False,[self.project(p) for p in line],2)
        color = MINT if self.outcome=='Escaped' else WHITE
        for i,p in enumerate(self.path):
            pg.draw.circle(s,RED if self.outcome in ('Impact', 'Missed exit') and i>=len(self.path)-10 else color,self.project(p),2 if i%5==0 else 1)
        pos = self.project(self.render_position())
        ship(s,pos,self.heading(),1,f.flame if f.flash else None)
        dv = self.impulse()
        if dv:
            arrow(s,pos,pos+dv.normalize()*(30+dv.length()),GOLD,3)
        for target,name,tint in [(g,'EXIT',MINT),(pos,'SHIP',WHITE)]:
            safe = pg.Rect(64,112,w-128,h-295)
            if not safe.collidepoint(target):
                origin = V(safe.center)
                line = safe.clipline(origin,target)
                if line:
                    edge = V(line[1])
                    unit = (target-origin).normalize()
                    arrow(s,edge-unit*16,edge,tint)
                    label(s,name,edge-unit*43,13,tint,'center',True)
        panel(s,(18,16,w-36,62))
        label(s,'LAST BURN',(36,38),19,WHITE,bold=True)
        label(s,f'{self.level+1:02}   /   {self.system.name.upper()}',(36,60),11,MUTED)
        status = f.result or ("PAUSED" if self.paused else "IN FLIGHT")
        label(s,status.upper(),(w*.33,47),16,RED if f.result in ('Impact', 'Missed exit') else MINT,'center',True)
        label(s,f'SPEED   {f.v.length():.1f}',(w*.47,36),14)
        label(s,'1–9 / 0   Levels    M   Back' if self.saved_view else '1–9 / 0   Levels    M   Map',(w*.47,59),11,MUTED)
        label(s,f'{z:.0%}    /    {"FOLLOW" if self.follow else "FREE CAM"}',(w-38,47),13,MUTED,'midright')
        panel(s,(18,h-132,w-36,114))
        for center,angle,name in self.controls():
            active = self.drag and self.drag[1]==angle
            tint = GOLD if active else MINT
            pg.draw.rect(s,'#243b54' if active else '#192c43',(center.x-41,center.y-41,82,84),border_radius=9)
            d = self.heading().rotate(angle)
            ship(s,center,self.heading(),.64)
            arrow(s,center+d*13,center+d*26,tint)
            pg.draw.circle(s,GOLD,center-d*13,3)
            label(s,name,center+V(0,35),10,WHITE,'center',True)
        x = 409
        label(s,f'FUEL   {f.fuel:.1f} / {self.system.fuel}',(x,h-103),14,WHITE,bold=True)
        pg.draw.rect(s,'#314760',(x,h-84,180,8))
        pg.draw.rect(s,GOLD,(x,h-84,180*f.fuel/self.system.fuel,8))
        pg.draw.rect(s,MINT,(x,h-84,180*max(0,f.fuel-dv.length())/self.system.fuel,8))
        label(s,f'Burst   {dv.length():.1f}' if self.drag else ("Thrust disabled" if self.paused else "Tap, hold or drag"),(x,h-51),14,GOLD)
        if w>=790:
            label(s,"Space   Resume" if self.paused else "Space   Pause    R   Retry",(604,h-103),13)
            label(s,'Drag: pan   Wheel: zoom',(604,h-77),13,MUTED)
            label(s,'F   Follow    Esc   Cancel',(604,h-51),13,MUTED)
        if w>=1100:
            label(s,'ENTER THE EXIT',(w-41,h-99),13,MINT,'midright',True)
            label(s,f'Match the arrow within {self.system.tolerance}°',(w-41,h-72),13,WHITE,'midright')
            label(s,f'Preview   {24 / PLAYBACK_RATE:g} seconds',(w-41,h-49),12,MUTED,'midright')
        if self.drag:
            a,_,b = self.drag
            pg.draw.line(s,GOLD,a,b,2)
            pg.draw.circle(s,GOLD,b,6,2)
            label(s,f'{dv.length():.1f}',b-V(0,22),15,GOLD,'center',True)
        if f.result or self.system.inside(f.p):
            panel(s,(w//2-180,94,360,68))
            label(s,f.result or 'Align with the exit arrow',(w//2,115),19,MINT if f.result=='Escaped' else GOLD,'center',True)
            label(s,('Enter   Next level     R   Retry' if f.result=='Escaped' else 'Press R to fly again') if f.result else 'Adjust course inside the circle',(w//2,143),14,WHITE,'center')


def main():
    from pygame._sdl2 import Window

    pg.init()
    screen = pg.display.set_mode((1200,760),pg.RESIZABLE)
    pg.display.set_caption('Last Burn')
    # Let the window manager reserve space for desktop panels and decorations.
    window = Window.from_display_module()
    window.maximize()
    game = Game(screen)
    clock = pg.time.Clock()
    last_time = time.perf_counter()
    while True:
        clock.tick(120)
        now = time.perf_counter()
        dt, last_time = now-last_time, now
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            if event.type == pg.VIDEORESIZE and (event.w<800 or event.h<540):
                pg.display.set_mode((max(800,event.w),max(540,event.h)),pg.RESIZABLE)
            game.event(event)
        if pg.key.get_focused():
            game.sync_thrust(pg.key.get_pressed())
        game.update(dt)
        game.draw()
        pg.display.flip()


if __name__ == '__main__':
    main()

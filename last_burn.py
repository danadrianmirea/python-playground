"""Last Burn • run with python last_burn.py"""
import math
import random
from functools import lru_cache

import pygame as pg

V = pg.Vector2
STEP = 1 / 120
FUEL = 125
GATE = V(2480, -320)
RADIUS = 218
OUT = V(1, -0.22).normalize()
LIMIT = math.cos(math.radians(32))
# Center, radius, gravitational parameter, highlight and shadow
BODIES = [
    (V(1110, 420), 145, 4300000, 'ffdb88', 'ed5229'),
    (V(580, -365), 86, 780000, '8bdbe9', '24518d'),
    (V(1670, -110), 102, 1100000, 'ffb68f', '863755'),
    (V(2110, -800), 55, 350000, 'cab7fd', '615099'),
]
WHITE = '#eff5ff'
MUTED = '#9bafc8'
MINT = '#64f3cb'
GOLD = '#ffc071'
RED = '#ff776e'
PANEL = '#101d31'


SUN = BODIES[0][0]
SYSTEM_RADIUS = 2300


def gravity(p):
    a = V()
    for center, _, mu, *_ in BODIES:
        d = center - p
        a += d * (mu / max(1, d.length_squared()) ** 1.5)
    return a


def inside(p):
    return p.distance_squared_to(GATE) <= RADIUS ** 2


def advance(p, v):
    half = v + gravity(p) * (STEP / 2)
    p = p + half * STEP
    v = half + gravity(p) * (STEP / 2)
    if any(p.distance_squared_to(c) <= r*r for c, r, *_ in BODIES):
        return p, v, 'Impact'
    if inside(p) and v.dot(OUT) > v.length() * LIMIT:
        return p, v, 'Escaped'
    if p.distance_squared_to(SUN) > SYSTEM_RADIUS ** 2:
        return p, v, 'Missed exit'
    return p, v, None


def forecast(p, v):
    points = []
    for i in range(24 * 120):
        p, v, result = advance(p, v)
        if i % 12 == 0 or result:
            points.append(p)
        if result:
            break
    return points, result


class Flight:
    def __init__(self):
        self.p, self.v = V(), V(95, 0)
        self.fuel = FUEL
        self.paused = True
        self.result = None
        self.elapsed = 0
        self.trail = []
        self.pending = V()
        self.flame = V()
        self.flash = 0

    def burn(self, impulse):
        if self.result or not impulse or not self.fuel:
            return
        cost = min(self.fuel, impulse.length())
        self.fuel -= cost
        impulse = impulse.normalize() * cost
        if self.paused:
            self.pending += impulse
        else:
            self.v += impulse
            self.flame, self.flash = impulse, .24

    def toggle(self):
        if self.result:
            return
        self.paused = not self.paused
        if not self.paused and self.pending:
            self.v += self.pending
            self.flame, self.flash = self.pending, .24
            self.pending = V()

    def tick(self):
        if self.paused or self.result:
            return
        if self.elapsed % 8 == 0:
            self.trail.append(self.p)
            self.trail = self.trail[-800:]
        self.p, self.v, self.result = advance(self.p, self.v)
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
def planet(index):
    _, _, _, light, dark = BODIES[index]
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


def ship(s, p, d, scale, flame=None):
    n = d.rotate(90)
    def shape(color, coords):
        pg.draw.polygon(s,color,[p+(x*d+y*n)*scale for x,y in coords])
    if flame:
        arrow(s,p,p-flame.normalize()*(24+flame.length()*.6),GOLD,5)
    shape(WHITE,[(19,0),(-13,-12),(-8,0),(-13,12)])
    shape('#4986ae',[(8,0),(-7,-5),(-4,0),(-7,5)])
    shape(MINT,[(-9,-4),(-13,0),(-9,4)])


class Game:
    def __init__(self, screen):
        self.s = screen
        rng = random.Random(98)
        self.stars = [(rng.random(),rng.random(),rng.choice([45,65,90,135,210])) for _ in range(950)]
        self.reset()

    def reset(self):
        self.f = Flight()
        self.zoom = .60
        self.follow = True
        self.drag = self.pan = None
        self.clock = 0
        self.cache_key = None
        self.track()

    def track(self):
        self.cam = self.f.p + V(self.s.get_width()*.21,0)/self.zoom

    def project(self,p):
        return (p-self.cam)*self.zoom + V(self.s.get_rect().center)

    def heading(self):
        v = self.f.v + self.f.pending
        return v.normalize() if v else V(1,0)

    def controls(self):
        h = self.s.get_height()
        return [(V(69,h-81),0,'REAR'),(V(161,h-81),90,'PORT'),(V(253,h-81),-90,'STBD')]

    def impulse(self):
        if not self.drag:
            return V()
        start, angle, cursor = self.drag
        return self.heading().rotate(angle)*min(self.f.fuel, start.distance_to(cursor)**1.5 * .025)

    def event(self,e):
        if e.type == pg.KEYDOWN:
            if e.key == pg.K_r:
                self.reset()
            elif e.key == pg.K_SPACE:
                self.f.toggle()
                self.cache_key = None
            elif e.key == pg.K_f:
                self.follow = True
                self.track()
            elif e.key == pg.K_ESCAPE:
                self.drag = None
        elif e.type == pg.MOUSEWHEEL:
            offset = V(pg.mouse.get_pos()) - V(self.s.get_rect().center)
            old = self.zoom
            self.zoom = min(2.5,max(.16,old*1.15**e.y))
            self.cam += offset*(1/old-1/self.zoom)
            self.follow = False
        elif e.type == pg.MOUSEBUTTONDOWN:
            if e.button in (2,3) or e.button == 1 and e.pos[1] < self.s.get_height()-130:
                self.pan = V(e.pos)
            elif e.button == 1 and not self.f.result and self.f.fuel:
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
        self.clock += min(dt,.1)
        while self.clock >= STEP:
            self.f.tick()
            self.clock -= STEP
        if self.f.result:
            self.drag = None
        if self.follow:
            self.track()
        key = (self.f.elapsed//10, tuple(self.f.v + self.f.pending + self.impulse()) if self.f.paused else None,
               tuple(self.impulse()), self.f.flash > .22, self.f.result)
        if self.cache_key != key:
            self.path, self.outcome = forecast(self.f.p,self.f.v+self.f.pending+self.impulse()) if not self.f.result else ([],None)
            self.cache_key = key

    def draw(self):
        s, f, z = self.s, self.f, self.zoom
        w,h = s.get_size()
        s.fill('#060e20')
        for x,y,b in self.stars:
            pos = ((x*w-self.cam.x*b*.0006)%w,(y*h-self.cam.y*b*.0006)%h)
            pg.draw.circle(s,(b,b,min(255,b+35)),pos,1.6 if b>180 else 1)
        pg.draw.circle(s, '#bb5362', self.project(SUN), round(SYSTEM_RADIUS*z), 2)
        remaining = SYSTEM_RADIUS - f.p.distance_to(SUN)
        if remaining < 350 and not f.result:
            label(s, f'System boundary in {math.ceil(remaining)} units', (w//2, 105), 15, RED, 'center', True)
        for i,(c,r,*_) in enumerate(BODIES):
            p = self.project(c)
            radius = int(r*z*1.92)
            if s.get_rect().collidepoint(p) or s.get_rect().inflate(radius*2,radius*2).collidepoint(p):
                img = pg.transform.smoothscale(planet(i),(radius*2,radius*2))
                s.blit(img,p-V(radius,radius))
        g = self.project(GATE)
        radius = int(RADIUS*z)
        pg.draw.circle(s,'#103336',g,radius)
        pg.draw.circle(s,MINT,g,radius,2)
        for a in (-32,32):
            pg.draw.line(s,'#327268',g,g+OUT.rotate(a)*radius,2)
        arrow(s,g-OUT*radius*.5,g+OUT*radius*.8,MINT,3)
        label(s,'EXIT',g+V(0,-radius-16),14,MINT,'center',True)
        if len(f.trail)>1:
            pg.draw.lines(s,'#477699',False,[self.project(p) for p in f.trail],2)
        color = MINT if self.outcome=='Escaped' else WHITE
        for i,p in enumerate(self.path):
            pg.draw.circle(s,RED if self.outcome in ('Impact', 'Missed exit') and i>=len(self.path)-10 else color,self.project(p),2 if i%5==0 else 1)
        pos = self.project(f.p)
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
        label(s,'01   /   FIRST LIGHT',(36,60),11,MUTED)
        status = f.result or ('PAUSED' if f.paused else 'IN FLIGHT')
        label(s,status.upper(),(w*.33,47),16,RED if f.result in ('Impact', 'Missed exit') else GOLD if f.paused else MINT,'center',True)
        label(s,f'SPEED   {f.v.length():.1f}',(w*.47,47),14)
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
        x = 317
        label(s,f'FUEL   {f.fuel:.1f} / {FUEL}',(x,h-103),14,WHITE,bold=True)
        pg.draw.rect(s,'#314760',(x,h-84,180,8))
        pg.draw.rect(s,GOLD,(x,h-84,180*f.fuel/FUEL,8))
        pg.draw.rect(s,MINT,(x,h-84,180*max(0,f.fuel-dv.length())/FUEL,8))
        label(s,f'Burst   {dv.length():.1f}' if self.drag else ('Burn queued' if f.pending else 'Drag a thruster'),(x,h-51),14,GOLD)
        if w>=790:
            label(s,'SPACE   Pause / fly     R   Retry',(525,h-103),13)
            label(s,'Drag map   Pan     Wheel   Zoom',(525,h-77),13,MUTED)
            label(s,'F   Follow ship     Esc   Cancel drag',(525,h-51),13,MUTED)
        if w>=1070:
            label(s,'ENTER THE EXIT',(w-41,h-99),13,MINT,'midright',True)
            label(s,'Match the arrow within 32°',(w-41,h-72),13,WHITE,'midright')
            label(s,'Preview   24 seconds',(w-41,h-49),12,MUTED,'midright')
        if self.drag:
            a,_,b = self.drag
            pg.draw.line(s,GOLD,a,b,2)
            pg.draw.circle(s,GOLD,b,6,2)
            label(s,f'{dv.length():.1f}',b-V(0,22),15,GOLD,'center',True)
        if f.result or inside(f.p):
            panel(s,(w//2-180,94,360,68))
            label(s,f.result or 'Align with the exit arrow',(w//2,115),19,MINT if f.result=='Escaped' else GOLD,'center',True)
            label(s,'Press R to fly again' if f.result else 'Adjust course inside the circle',(w//2,143),14,WHITE,'center')


def main():
    pg.init()
    screen = pg.display.set_mode((1200,760),pg.RESIZABLE)
    pg.display.set_caption('Last Burn')
    game = Game(screen)
    clock = pg.time.Clock()
    while True:
        dt = clock.tick(60)/1000
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return
            if event.type == pg.VIDEORESIZE and (event.w<800 or event.h<540):
                pg.display.set_mode((max(800,event.w),max(540,event.h)),pg.RESIZABLE)
            game.event(event)
        game.update(dt)
        game.draw()
        pg.display.flip()


if __name__ == '__main__':
    main()

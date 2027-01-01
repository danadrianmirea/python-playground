"""Campaign layouts. Coordinates are in world units, angular speeds in radians per second."""
from dataclasses import dataclass
import math
from pygame import Vector2 as V

# Radius, gravity in thousands, highlight, shadow
TYPES = {
    'sun': (145,4300,'ffdb88','ed5229'),
    'ice': (86,780,'8bdbe9','24518d'),
    'rock': (102,1100,'ffb68f','863755'),
    'moon': (55,350,'cab7fd','615099'),
    'giant': (185,4900,'ffdda0','9a5548'),
    'dwarf': (48,2600,'ffffff','649ae9'),
    'red': (245,5700,'ff9872','b52636'),
    'hole': (68,6800,'ffcb87','090717'),
    'repulsor': (80,-2400,'fa8bff','6733ac'),
    'comet': (36,110,'b1ffff','408bbc'),
    'asteroid': (38,0,'ada0a2','504355'),
    'mist': (330,0,'6688ff','172648'),
    'rift': (100,0,'56fffe','21427c'),
}


@dataclass
class Body:
    kind: str
    center: V
    orbit: float = 0
    speed: float = 0
    phase: float = 0

    def __post_init__(self):
        self.radius, mu, *_ = TYPES[self.kind]
        self.mu = mu * 1000

    def at(self, t):
        if not self.orbit:
            return self.center
        a = self.phase + self.speed*t
        return self.center + V(math.cos(a), math.sin(a))*self.orbit


def body(kind, x, y, *orbit):
    return Body(kind, V(x,y), *orbit)


def belt(x,y,count,radius):
    return [body('asteroid',x,y,radius,.105,i*math.tau/count) for i in range(count)]


class System:
    def __init__(self, name, hint, size, gate, angle, tolerance, radius, fuel, bodies, warp=None):
        self.name, self.hint, self.size = name, hint, size
        self.gate, self.out = V(gate), V(1,0).rotate(angle)
        self.tolerance, self.radius, self.fuel = tolerance, radius, fuel
        self.limit = math.cos(math.radians(tolerance))
        self.bodies = bodies
        self.center = bodies[0].center
        self.warp = warp
        self.masses = [b for b in bodies if b.mu]
        self.solids = [b for b in bodies if b.kind not in ('mist','rift','asteroid')]
        # A ship outside an asteroid belt's annulus cannot hit any of its rocks.
        belts = {}
        for rock in bodies:
            if rock.kind == 'asteroid':
                belts.setdefault((*rock.center, rock.orbit, rock.radius), []).append(rock)
        self.belts = [(V(x,y), max(0,orbit-r)**2, (orbit+r)**2, rocks)
                      for (x,y,orbit,r), rocks in belts.items()]
        self.mist = [b for b in bodies if b.kind == 'mist']

    def inside(self,p):
        return p.distance_squared_to(self.gate) <= self.radius**2


b = body
SYSTEMS = [
    System('First Light','Enter the jump gate heading in the direction of the chevrons.',2300,(2480,-320),-12.4,32,218,125,[
        b('sun',1110,420),b('ice',580,-365),b('rock',1670,-110),b('moon',2110,-800)]),
    System('High Tide','Skim the gas giant and climb past its moons.',2600,(3040,-810),-15,31,215,125,[
        b('giant',1500,240),b('rock',800,-590),b('moon',1260,-180),b('ice',2270,25),b('moon',2460,-1150)]),
    System('Cold Front','Blue nebulae slow the ship. Save thrust for the far side.',2950,(3600,570),-10,30,205,120,[
        b('sun',1750,-560),b('mist',1150,265),b('ice',650,540),b('rock',1830,270),
        b('dwarf',2640,990),b('moon',3180,-80)]),
    System('Clockwork','Watch the moon orbits and the sweeping comet.',3300,(4130,-760),-8,28,200,120,[
        b('giant',1970,340),b('moon',1970,340,630,.19),b('moon',1970,340,385,-.29,2),
        b('ice',960,-580),b('rock',2940,-50),b('comet',2940,-50,560,.24),b('dwarf',3470,-1400)]),
    System('Twin Suns','The two stars trade places. Time your crossing.',3700,(4700,780),15,26,195,115,[
        b('sun',2340,0,600,.078),b('sun',2340,0,600,.078,math.pi),
        b('ice',900,500),b('rock',1380,-430),b('moon',3410,-170),b('giant',3830,1080),
        b('comet',3830,1080,655,-.16)]),
    System('Shatter Belt','Slip through the moving gaps around the red giant.',4200,(5320,-1240),-6,25,190,115,[
        b('red',2550,190),b('giant',1090,-820),b('ice',1570,430),b('dwarf',3850,-340),
        b('rock',4460,-1750),b('moon',4800,-730),*belt(2550,190,13,970)]),
    System('Bend Space','Cyan spiral jumps to its twin and turns velocity 35° clockwise.',4800,(6270,1080),27,24,185,110,[
        b('red',3130,10),b('ice',780,-590),b('giant',1550,635),b('rift',1900,-490),
        b('hole',3230,-860),b('mist',3200,860),b('dwarf',4200,-830),b('rock',5110,980),
        b('comet',5110,980,510,.22),b('moon',5580,10)],(V(1900,-490),V(4510,-240),35)),
    System('Inversion','Violet planets repel. Use their push to round the stars.',5300,(6990,-1050),-24,22,180,105,[
        b('sun',3400,400),b('repulsor',920,240),b('rock',1640,-765),b('mist',2110,-340),
        b('repulsor',2670,-930),b('dwarf',3500,-700),b('giant',4600,-40),
        b('moon',4600,-40,590,.15),b('repulsor',5240,-1300),b('ice',5890,-15),b('comet',5890,-15,770,-.18)]),
    System('Dark Passage','Black holes pull hard. Give the golden rings a wide berth.',6000,(8080,1330),-16,20,175,100,[
        b('hole',4010,-110),b('ice',730,-505),b('giant',1520,570),b('repulsor',2320,-500),
        b('dwarf',2830,930),b('mist',3470,680),b('moon',4010,-110,710,.18),
        b('repulsor',4900,1100),b('red',5470,-380),b('comet',5470,-380,910,.12),
        b('hole',6630,1430),b('rock',7390,400)]),
    System('Last Burn','Cross the belt. The spiral turns you 25° counterclockwise.',7200,(9650,-2100),-10,18,165,95,[
        b('sun',4800,0,690,.09),b('red',4800,0,690,.09,math.pi),
        b('giant',1130,-560),b('moon',1130,-560,495,.22),b('repulsor',1790,-800),
        b('mist',2140,-850),b('dwarf',2530,1020),b('rift',3250,100),
        *belt(4800,0,15,1750),b('hole',5690,-1320),b('rock',6430,900),
        b('giant',7350,-950),b('comet',7350,-950,770,-.14),b('repulsor',7960,420),
        b('dwarf',8490,-1740),b('ice',9180,-730)],(V(3250,100),V(6820,280),-25)),
]

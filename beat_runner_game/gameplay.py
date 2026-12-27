from bisect import bisect_left
from math import hypot
from dataclasses import dataclass, replace
from .levels import Item, PORTALS

STEP = 1 / 240  # beats
FORMS = ("runner", "hopper", "rocket", "sphere", "glider")
TIPS = {
    "shield": "Jump for the cyan shield to break the fence",
    "dive": "Tap inside the purple ring to dive below the saw",
    "gate": "Jump through high gaps • stay down for low gaps",
    "flip": "Gravity reversed • jump away from the rail",
    "orb": "Tap again inside the gold ring",
    "rocket": "Hold to climb • release to dive",
    "sphere": "Tap to switch gravity",
    "glider": "Hold to rise • release to descend",
    "hopper": "Hold to charge • release to jump",
    "pad": "Cyan pads launch automatically",
    "moving": "Jump again from the platform",
    "platform": "Jump again from the platform",
    "break": "Jump before it breaks",
    "low": "Low gravity • longer jumps",
    "mini": "Mini mode",
    "dash": "Automatic dash",
    "laser": "Jump the pink beam",
    "fast": "Speed up",
    "normal": "Normal speed",
    "runner": "Tap to jump",
}


@dataclass(frozen=True)
class PracticePoint:
    """Progress before a phrase, never the player's transient physics or inputs."""

    beat: int
    score: int
    combo: int
    best: int
    points: float
    count: int
    gems: int

    @classmethod
    def capture(cls, run, beat):
        return cls(
            beat, run.score, run.combo, run.best, run.points, run.count, run.gems
        )

    def resume(self, level):
        # Remove the preceding phrase from both collision and drawing. The
        # new phrase's low-gravity portal and Rush strip start slightly early.
        start = self.beat
        chart = replace(
            level,
            items=[o for o in level.items if o.t >= start - 0.25],
            rushes=[span for span in level.rushes if span[0] >= start - 0.5],
            guides=[t for t in level.guides if t >= start],
        ).prepare()
        r = Run(chart)
        r.b = max(0, start - 2)
        r.lead_in_end = start
        r.score, r.combo, r.best = self.score, self.combo, self.best
        r.points, r.count, r.gems = self.points, self.count, self.gems
        return r


class Run:
    def __init__(self, level):
        self.lv = level
        self.lead_in_end = 0
        self.b = self.y = self.v = self.score = self.combo = self.best = self.points = (
            self.count
        ) = 0
        self.gravity = 1
        self.form = "runner"
        self.grounded = True
        self.dead = self.mini = self.low = self.held = False
        self.buffer = self.dash = self.press = self.popup = -10
        self.label = ""
        self.used = set()
        self.broken = {}
        self.gems = 0
        self.shield = False
        self.targets = set(level.guides)
        self.cues = []
        self.short_arc = False

    @property
    def rush(self):
        return any(a <= self.b < b for a, b in self.lv.rushes)

    def nearby(self):
        items = self.lv.items
        i = bisect_left(items, Item(self.b - 8, ""))
        return items[i : bisect_left(items, Item(self.b + 6, ""), lo=i)]

    @property
    def accuracy(self):
        return round(self.points / max(1, self.count) * 100, 1)

    def grade(self, t):
        ms = (self.b - t) * 60000 / self.lv.bpm
        d = abs(ms)
        value, self.label = (
            (1000, "PERFECT")
            if d <= 35
            else (
                (750, "GREAT")
                if d <= 70
                else (500, "GOOD") if d <= 110 else (0, "EARLY" if ms < 0 else "LATE")
            )
        )
        self.combo = self.combo + 1 if value else 0
        self.best = max(self.best, self.combo)
        self.count += 1
        self.points += value / 1000
        self.score += value * (1 + (self.combo >= 10) + (self.combo >= 30))
        self.popup = self.b
        self.cues.append("jump")

    def launch(self, power=1, auto=False):
        self.short_arc = self.rush and not auto
        self.v = (480 if self.short_arc else 300) * power * self.gravity
        self.grounded = False
        self.buffer = -10
        if not auto:
            t = min(
                (n for n in self.targets if abs(n - self.b) < 0.5),
                key=lambda n: abs(n - self.b),
                default=round(self.b),
            )
            self.grade(t)

    def action(self, down):
        if self.held == down:
            return
        self.held = down
        if down:
            self.press = self.b
        if self.form in ("glider", "rocket"):
            return
        if self.form == "hopper":
            if not down and self.grounded:
                self.launch(0.9 + min(0.3, self.b - self.press))
        elif down:
            if self.form == "sphere":
                self.gravity *= -1
                self.grade(round(self.b))
            else:
                self.buffer = self.b + 0.17
                self.jump()

    def jump(self):
        for o in self.nearby():
            if (
                o.kind in ("orb", "dive")
                and o not in self.used
                and abs(o.t - self.b) < 0.23
                and abs(self.y - o.h) < 50
            ):
                self.used.add(o)
                if o.kind == "dive":
                    self.v = -700
                    self.buffer = -10
                    self.grade(o.t)
                else:
                    self.launch()
                return
        if self.grounded:
            self.launch()

    def step(self):
        prev = self.b
        self.b += STEP
        local = self.nearby()
        if self.buffer >= self.b:
            self.jump()
        for o in local:
            if o in self.used or o.t > self.b or o.kind not in (*PORTALS, "pad"):
                continue
            self.used.add(o)
            k = o.kind
            if k == "flip":
                self.gravity *= -1
            if k in FORMS:
                self.form = k
                if k == "runner":
                    self.gravity = 1
                    self.y = self.v = 0
            if k == "low":
                self.low = True
            if k == "mini":
                self.mini = True
            if k == "normal":
                self.low = self.mini = False
            if k in ("pad", "dash"):
                self.launch(1.32, True)
                if k == "dash":
                    self.dash = self.b + 1.95
        old = self.y
        if self.form == "glider":
            self.v = 180 if self.held else -180
        else:
            acc = (
                -1066 if self.short_arc else -250 if self.low else -400
            ) * self.gravity
            if self.form == "rocket":
                acc = 430 if self.held else -430
            self.v += acc * STEP
        self.y += self.v * STEP
        self.grounded = False
        pit = False
        for o in local:
            dt = o.t - self.b
            k = o.kind
            if abs(dt) <= o.w / 2:
                if k == "pit":
                    pit = True
                if k in ("platform", "moving", "break") and self.b < self.broken.get(
                    o, 1e9
                ):
                    if old >= o.height(prev) - 0.1 and self.y <= o.height(self.b):
                        self.y = o.height(self.b)
                        self.v = 0
                        self.grounded = True
                        if k == "break":
                            self.broken.setdefault(o, self.b + 0.8)
        if self.y <= 0 and not pit and old >= 0:
            self.y = self.v = 0
            self.grounded = self.gravity == 1
        if self.y >= 285:
            self.y = 285
            self.v = 0
            self.grounded = self.gravity == -1
        if self.grounded:
            self.short_arc = False
        if self.y < -35:
            self.dead = True
        for o in local:
            dx = abs(self.lv.span(self.b, o.t))
            if dx > 35:
                continue
            dy = abs(self.y - o.h)
            r = 6 if self.mini else 11
            if o.kind == "crystal" and o not in self.used and hypot(dx, dy) < 32:
                self.used.add(o)
                self.gems += 1
                self.score += 1500
                self.cues.append("gem")
            if o.kind == "shield" and o not in self.used and hypot(dx, dy) < 34:
                self.shield = True
                self.used.add(o)
                self.cues.append("gem")
            if o.kind == "fence" and o not in self.used and dx < r + 5:
                if not self.shield:
                    self.dead = True
                else:
                    self.shield = False
                    self.used.add(o)
                    self.score += 500
                    self.cues.append("smash")
            if o.kind == "gate" and dx < r + 6 and dy > 49 - r:
                self.dead = True
            if self.b < self.dash:
                continue
            if o.kind == "saw" and hypot(dx, dy - 6) < r + 16:
                self.dead = True
            if (
                o.kind in ("spike", "tall")
                and dx < r + 12
                and dy
                < (58 if o.kind == "tall" else 32) * (1 - max(0, dx - r) / 12) - 15 + r
            ):
                self.dead = True
            if o.kind == "laser" and dx < r + 4 and dy < 65 and self.b % 2 > 0.3:
                self.dead = True

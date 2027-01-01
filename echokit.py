"""Echo Kit — a growing drum memory game. Run with python echokit.py."""
import asyncio
from functools import lru_cache
import math
from pathlib import Path
import random
import sys

import pygame as pg

WEB = sys.platform == "emscripten"
SIZE = 1152, 648
ASSETS = Path(__file__).with_name("assets") / "echokit"
NAMES = ("Kick", "Snare", "Hi-hat", "Tom", "Splash", "Claves")
KEYS = "asdfgh"
INK, PAPER, GOLD = "#191d29", "#fff1d2", "#ffbe43"
COLORS = ("#ff694b", "#ffbe43", "#60cfb7", "#ad99ff", "#ff96b0", "#88bfff")
SAVE = Path.home() / ".echokit" / "best"


def record(score=None):
    if WEB:
        import platform
        storage = platform.window.localStorage
        if score is None:
            return int(storage.getItem("echokit.best") or 0)
        storage.setItem("echokit.best", str(score))
    elif score is None:
        return int(SAVE.read_text())
    else:
        SAVE.parent.mkdir(exist_ok=True)
        SAVE.write_text(str(score))


class Run:
    def __init__(self):
        try:
            self.best = max(0, record())
        except Exception:
            self.best = 0
        self.unsaved = False
        self.state = "menu"
        self.score = 0
        self.pattern = []
        self.feedback = ""

    def start(self):
        self.score = 0
        self.new_best = False
        self.pattern = []
        self.extend()

    def extend(self):
        n = len(self.pattern)
        choices = list(range(min(6, 3 + n // 2)))
        if n and (n < 4 or self.pattern[-1][0] == self.pattern[-2][0]):
            choices.remove(self.pattern[-1][0])
        gap = random.choice([500, 500, 250, 750] if n >= 3 else [600])
        self.pattern.append((random.choice(choices), gap))
        self.state = "listen"
        self.index = 0
        self.delay = 750
        self.feedback = ""

    def update(self, ms):
        if self.state not in ("clear", "listen"):
            return
        self.delay -= ms
        if self.delay > 0:
            return
        if self.state == "clear":
            self.extend()
        elif self.index == len(self.pattern):
            self.state = "play"
            self.index = 0
        else:
            pad = self.pattern[self.index][0]
            self.index += 1
            self.delay += self.pattern[self.index][1] if self.index < len(self.pattern) else 550
            return pad

    def hit(self, pad, now):
        if self.state != "play":
            return
        expected, gap = self.pattern[self.index]
        if pad != expected:
            self.state = "over"
            self.feedback = f"Hit {self.index + 1} needed {NAMES[expected]}   /   You played {NAMES[pad]}"
            return
        tight = self.index and abs(now - self.last - gap) <= 115
        self.feedback = "In time!  +15" if tight else "Correct  +10"
        self.last = now
        self.score += 15 if tight else 10
        self.index += 1
        if self.score > self.best:
            self.best = self.score
            self.new_best = True
            try:
                record(self.best)
                self.unsaved = False
            except Exception:
                self.unsaved = True
        if self.index == len(self.pattern):
            self.state = "clear"
            self.delay = 950

    def pause(self):
        if self.state == "pause":
            self.state = self.previous
        elif self.state in ("listen", "play", "clear", "studio"):
            self.previous = self.state
            self.state = "pause"


@lru_cache(None)
def font(size):
    return pg.font.Font(None, size)


def label(surface, text, size, x, y, color=INK, angle=0):
    image = font(size).render(str(text), True, color)
    if angle:
        image = pg.transform.rotate(image, angle)
    surface.blit(image, image.get_rect(center=(x, y)))


def box(s, rect, color, radius=14, width=0):
    pg.draw.rect(s, color, rect, width, border_radius=radius)


def instrument(s, i, x, y):
    """Screen-printed drum kit pictograms."""
    def oval(w, h, dy, fill, line=4):
        rect = (x-w//2, y+dy-h//2, w, h)
        pg.draw.ellipse(s, fill, rect)
        pg.draw.ellipse(s, INK, rect, line)

    def stick(a, b, width=10):
        ends = [(x+u, y+v) for u, v in (a, b)]
        for color, w in ((INK, width+7), (PAPER, width)):
            pg.draw.line(s, color, *ends, w)
            for p in ends:
                pg.draw.circle(s, color, p, w//2)

    if i == 0:
        for sign in (-1, 1):
            stick((sign*34, 20), (sign*49, 41), 4)
        oval(92, 92, 0, INK)
        oval(82, 82, 0, PAPER)
        oval(65, 65, 0, PAPER, 2)
        oval(18, 18, 17, INK)
    elif i in (1, 3):
        h = 30 if i == 1 else 56
        oval(106, 40, h//2, PAPER)
        box(s, (x-53, y-h//2, 106, h), INK, 0)
        oval(100, 34, h//2-6, INK)
        for u in (-39, -15, 15, 39):
            box(s, (x+u-3, y-h//2+16, 6, h-5), PAPER, 3)
        oval(106, 40, -h//2, PAPER)
        oval(89, 29, -h//2, PAPER, 2)
        if i == 1:
            stick((-20, -14), (44, -49), 5)
    elif i in (2, 4):
        stick((0, -37), (0, 40), 5)
        if i == 2:
            oval(120, 32, 6, PAPER)
        oval(128, 42, -8, PAPER)
        for w in (102, 80, 57):
            oval(w, w//3, -9, PAPER, 2)
        oval(35, 18, -15, INK)
        oval(12, 8, -20, PAPER, 1)
    else:
        stick((-40, -38), (30, 39), 14)
        stick((-32, 38), (42, -38), 14)


@lru_cache(None)
def poster():
    art = pg.Surface(SIZE)
    art.fill(PAPER)
    x, y = 880, 315
    for radius in range(354, 96, -8):
        pg.draw.circle(art, INK if radius == 354 else "#343643", (x, y), radius,
                       0 if radius == 354 else 2)
    pg.draw.circle(art, COLORS[0], (x, y), 147)
    for r in (130, 134, 139):
        pg.draw.circle(art, INK, (x, y), r, 2)
    instrument(art, 1, x, y)
    for i, a in enumerate(range(0, 360, 60)):
        t = math.radians(a+30)
        pos = x+int(215*math.cos(t)), y+int(215*math.sin(t))
        pg.draw.circle(art, COLORS[i], pos, 58)
        label(art, KEYS[i].upper(), 78, *pos, INK, 12)
    label(art, "ECHO", 188, 240, 119, INK, 6)
    label(art, "KIT", 185, 225, 237, COLORS[0], 6)
    label(art, "DRUM MEMORY GAME", 28, 245, 321)
    return art


PADS = [pg.Rect(45 + i % 3 * 360, 165 + i // 3 * 205, 342, 185) for i in range(6)]
PAUSE = pg.Rect(974, 29, 132, 47)
MENUS = {
    "menu": ["Start game", "Free play", "How to play"] + ([] if WEB else ["Quit"]),
    "pause": ["Resume", "Restart", "Main menu"],
    "over": ["Play again", "Main menu"],
    "help": ["Main menu"],
}


class Game:
    def __init__(self):
        self.run = Run()
        self.s = pg.Surface(SIZE)
        self.sounds = [pg.mixer.Sound(str(ASSETS / (name.lower() + (".ogg" if WEB else ".wav"))))
                       for name in NAMES] if pg.mixer.get_init() else []
        self.focus = self.now = 0
        self.mouse = (-1, -1)
        self.flash = [0]*6
        self.running = True

    def buttons(self):
        state = self.run.state
        for i, action in enumerate(MENUS.get(state, [])):
            x, y = (245, 380) if state == "menu" else (576, 500 if state == "help" else 350)
            yield action, pg.Rect(x-174, y+i*61-24, 348, 49)

    def choose(self, action):
        r = self.run
        if action == "Quit":
            self.running = False
        elif action == "Resume":
            r.pause()
        elif action == "Main menu":
            r.state = "menu"
        elif action == "How to play":
            r.state = "help"
        elif action == "Free play" or (action == "Restart" and r.previous == "studio"):
            r.state = "studio"
            r.feedback = ""
        else:
            r.start()
        self.focus = 0

    def sound(self, i):
        self.flash[i] = self.now + 170
        if self.sounds:
            self.sounds[i].play()

    def event(self, e):
        r = self.run
        if e.type == pg.QUIT:
            self.running = False
        if e.type == pg.WINDOWFOCUSLOST and r.state != "pause":
            r.pause()
            self.focus = 0
        key = e.key if e.type == pg.KEYDOWN else None
        click = e.type == pg.MOUSEBUTTONDOWN and e.button == 1
        if key in (pg.K_ESCAPE, pg.K_p) or (click and r.state not in MENUS and PAUSE.collidepoint(self.mouse)):
            if r.state in ("help", "over"):
                r.state = "menu"
            else:
                r.pause()
            self.focus = 0
            return
        if r.state in MENUS:
            items = list(self.buttons())
            if key in (pg.K_DOWN, pg.K_UP):
                self.focus = (self.focus + (1 if key == pg.K_DOWN else -1)) % len(items)
            for i, (action, rect) in enumerate(items):
                if (click or e.type == pg.MOUSEMOTION) and rect.collidepoint(self.mouse):
                    self.focus = i
                    if click:
                        self.choose(action)
                        return
            if key in (pg.K_RETURN, pg.K_SPACE):
                self.choose(items[self.focus][0])
        elif r.state in ("play", "studio"):
            for i, rect in enumerate(PADS):
                if key == ord(KEYS[i]) or (click and rect.collidepoint(self.mouse)):
                    self.sound(i)
                    if r.state == "studio":
                        r.feedback = NAMES[i]
                    else:
                        r.hit(i, self.now)
                    break

    def update(self, ms):
        if self.run.state != "pause":
            self.now += ms
            pad = self.run.update(ms)
            if pad is not None:
                self.sound(pad)

    def board(self):
        s, r = self.s, self.run
        s.fill(INK)
        studio = r.state == "studio"
        title = {"studio": "FREE PLAY", "play": "YOUR TURN", "listen": "LISTEN",
                 "clear": "NAILED IT!"}[r.state]
        label(s, "ECHO KIT", 47, 134, 54, GOLD)
        if not studio:
            label(s, f"ROUND   {len(r.pattern):02}", 30, 365, 54, PAPER)
            label(s, f"SCORE   {r.score}", 30, 570, 54, PAPER)
        label(s, f"BEST   {r.best}", 30, 811, 54, GOLD)
        box(s, PAUSE, PAPER, 10, 2)
        label(s, "II   Pause", 26, *PAUSE.center, PAPER)
        label(s, title, 53, 576, 120, COLORS[2] if r.state == "play" else PAPER)
        if not studio:
            n = len(r.pattern)
            step = min(24, 310/n)
            for i in range(n):
                pg.draw.circle(s, GOLD if i < r.index else "#515765",
                               (int(755+i*step), 119), max(1, min(7, int(step*.38))))
        for i, rect in enumerate(PADS):
            active = self.now < self.flash[i]
            face = rect.move(0, 7 if active else 0)
            x, y = face.center
            box(s, rect.move(0, 8), "#080b13", 22)
            box(s, face, PAPER if active else COLORS[i], 22)
            if active or (rect.collidepoint(self.mouse) and r.state in ("play", "studio")):
                box(s, face, COLORS[i] if active else PAPER, 22, 7 if active else 3)
            box(s, (x-151, y-74, 42, 42), INK, 10)
            label(s, KEYS[i].upper(), 34, x-130, y-52, PAPER)
            instrument(s, i, x, y-18)
            label(s, NAMES[i].upper(), 33, x, y+56)
        hint = "Watch the pads and listen" if r.state == "listen" else "Click a pad or use its key"
        label(s, r.feedback or hint, 31, 576, 602, PAPER)

    def draw(self):
        s, r = self.s, self.run
        if r.state == "menu":
            s.blit(poster(), (0, 0))
            label(s, f"BEST SCORE    {r.best}", 27, 245, 613)
        elif r.state in MENUS:
            s.fill(INK)
            box(s, (168, 64, 816, 520), PAPER, 34)
            title = {"help": "HOW TO PLAY", "pause": "PAUSED", "over": "GAME OVER"}[r.state]
            label(s, title, 91, 576, 155)
            if r.state == "help":
                for i, line in enumerate((
                        "Listen for the pattern and watch the pads light up.",
                        "On YOUR TURN, click the pads or use A S D / F G H.",
                        "Repeat the whole pattern. Each round adds one hit.",
                        "Earn 10 per hit and 5 extra for matching the rhythm.",
                        "A wrong pad ends the run. Press Esc or P to pause.")):
                    label(s, line, 31, 576, 237+i*44)
            else:
                result = "NEW BEST" if r.state == "over" and r.new_best else "BEST"
                stats = f"Score   {r.score}      /      {result}   {r.best}"
                label(s, "Free play" if r.state == "pause" and r.previous == "studio" else stats,
                      38, 576, 225)
                if r.state == "over":
                    label(s, r.feedback, 28, 576, 274)
        else:
            self.board()
        for i, (action, rect) in enumerate(self.buttons()):
            box(s, rect.move(0, 4), INK)
            box(s, rect, GOLD if self.focus == i else PAPER)
            box(s, rect, INK, 14, 3)
            label(s, action, 32, *rect.center)
        if not self.sounds or r.unsaved:
            box(s, (730, 609, 422, 39), INK)
            label(s, "Audio unavailable" if not self.sounds else "Best saved for this session only",
                  25, 940, 629, GOLD)


async def main():
    pg.mixer.pre_init(48000, -16, 2, 512)
    pg.init()
    pg.display.set_caption("Echo Kit")
    window = pg.display.set_mode(SIZE, 0 if WEB else pg.RESIZABLE)
    game = Game()
    clock = pg.time.Clock()
    first = True
    while game.running:
        ms = min(100, clock.tick(0 if WEB else 60))
        view = game.s.get_rect().fit(window.get_rect())
        for event in pg.event.get():
            if hasattr(event, "pos") and view.w and view.h:
                game.mouse = ((event.pos[0]-view.x)*SIZE[0]//view.w,
                              (event.pos[1]-view.y)*SIZE[1]//view.h)
            game.event(event)
        game.update(ms)
        game.draw()
        window.fill(INK)
        if view.size == SIZE:
            window.blit(game.s, view)
        elif view.w and view.h:
            pg.transform.smoothscale(game.s, view.size, window.subsurface(view))
        pg.display.flip()
        if WEB:
            if first:
                import platform
                platform.window.gameReady()
                first = False
            await asyncio.sleep(0)
    pg.quit()


if __name__ == "__main__":
    asyncio.run(main())

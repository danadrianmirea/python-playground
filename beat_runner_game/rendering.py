from pathlib import Path
import pygame as p
from math import sin, cos, pi
from functools import lru_cache
from .score import SONGS
from .gameplay import TIPS
from .levels import PORTALS, TRACK_IDS

# Keep simulation distances independent of pixel density. The 16:9 layout
# is projected onto the native canvas before rasterizing any primitives.
CANVAS = (1920, 1080)
W, H = 1152, 648
SCALE = CANVAS[0] / W
FONTS = Path(__file__).resolve().parents[1] / "assets" / "beat_runner" / "fonts"
X, Y = 240, 496
INK = (9, 10, 28)
WHITE = (245, 246, 255)
MUTED = (161, 171, 208)
GOLD = (255, 207, 95)
RED = (255, 74, 130)
CYAN = (74, 245, 236)
VIOLET = (179, 135, 255)


def set_resolution(size):
    global SCALE
    SCALE = size[0] / W
    for cache in (font, label, halo, sky, sunset, skyline):
        cache.cache_clear()


def px(value):
    return round(value * SCALE)


def point(pos):
    return px(pos[0]), px(pos[1])


def pixel_rect(rect):
    x, y, w, h = rect
    return p.Rect(px(x), px(y), px(x + w) - px(x), px(y + h) - px(y))


class D:
    """Map layout units to physical pixels at draw time, including stroke widths."""

    @staticmethod
    def rect(s, c, rect, width=0, border_radius=0):
        if width or border_radius:
            p.draw.rect(s, c, pixel_rect(rect), px(width), px(border_radius))
        else:
            # Classic pygame clamps negative fill origins without shrinking
            # the width, so a scrolling pit can paint over the remaining rail.
            visible = pixel_rect(rect).clip(s.get_rect())
            if visible:
                s.fill(c, visible)

    @staticmethod
    def circle(s, c, center, radius, width=0):
        p.draw.circle(s, c, point(center), px(radius), px(width))

    @staticmethod
    def ellipse(s, c, rect, width=0):
        p.draw.ellipse(s, c, pixel_rect(rect), px(width))

    @staticmethod
    def line(s, c, start, end, width=1):
        p.draw.line(s, c, point(start), point(end), px(width))

    @staticmethod
    def lines(s, c, closed, points, width=1):
        p.draw.lines(s, c, closed, [point(pos) for pos in points], px(width))

    @staticmethod
    def polygon(s, c, points, width=0):
        vertices = [point(pos) for pos in points]
        p.draw.polygon(s, c, vertices, px(width))
        p.draw.aalines(s, c, True, vertices)


@lru_cache(None)
def font(size, hero=False):
    name = "Lato-BoldItalic.ttf" if hero else "Lato-Bold.ttf"
    return p.font.Font(str(FONTS / name), px(size))


@lru_cache(128)
def label(msg, size, c, hero):
    return font(size, hero).render(msg, True, c)


def text(s, msg, x, y, size=18, c=WHITE, align="left", hero=False):
    img = label(str(msg), size, c, hero)
    r = img.get_rect(centery=px(y))
    setattr(r, align, px(x))
    s.blit(img, r)


@lru_cache(256)
def tint(c, f):
    return tuple(int(k * f) for k in c[:3])


@lru_cache(120)
def halo(color, r):
    r = px(r)
    a = p.Surface((2 * r, 2 * r))
    for j in range(r, 0, -2):
        p.draw.circle(a, tint(color, 0.46 * (1 - j / r) ** 2), (r, r), j)
    return a


def glow(s, c, x, y, r):
    s.blit(halo(tuple(c), r), point((x - r, y - r)), special_flags=p.BLEND_RGB_ADD)


@lru_cache(3)
def sky(c):
    s = p.Surface(point((W, H)))
    for i in range(s.get_height()):
        f = min(i / px(Y), 1) ** 2
        p.draw.line(
            s,
            tuple(int(a + f * (b * 0.27 + d)) for a, b, d in zip(INK, c, (30, 0, 45))),
            (0, i),
            (s.get_width(), i),
        )
    return s


@lru_cache(1)
def sunset():
    radius = px(102)
    cx = cy = radius
    s = p.Surface((2 * radius + 1, 2 * radius + 1))
    s.set_colorkey((0, 0, 0), p.RLEACCEL)
    for dy in range(-radius, radius + 1):
        i = round(dy / SCALE)
        if i > 0 and i % 14 < 2 + i // 24:
            continue
        w = round((radius**2 - dy**2) ** 0.5)
        p.draw.line(
            s, (231, 148 - i, 155 + i // 2), (cx - w, cy + dy), (cx + w, cy + dy)
        )
    return s


def building_height(i, index, n):
    return 56 + (i * 87 + i * i * 31 + index * 17) % 149 - 30 * n


@lru_cache(6)
def skyline(c, index, n):
    # Tile each parallax layer, leaving only animated lights for the frame loop.
    base = (32, 26, 68) if not n else (15, 15, 43)
    y = 206
    s = p.Surface(point((1350, y)))
    s.set_colorkey((0, 0, 0), p.RLEACCEL)
    for k in range(-2, 32):
        i = k % 25
        x = k * 54 - 100
        h = building_height(i, index, n)
        if index in (6, 9):
            D.circle(s, base, (x, y), h)
        elif index in (3, 5, 8):
            D.polygon(s, base, [(x - 90, y), (x, y - h), (x + 90, y)])
        else:
            D.rect(s, base, (x, y - h, 55, h))
            D.rect(s, tint(c, 0.4), (x + 8, y - h, 3, 28))
            for j in range(4):
                D.rect(s, tint(c, 0.19), (x + 26, y - h + 16 + j * 11, 16, 3))
    return s


def scenery(s, b, c, index=0, fx=True, menu=False):
    s.blit(sky(c), (0, 0))
    for i in range(90):
        x = (i * 371 - b * 5 + 3) % (W + 6) - 3
        y = i * i * 57 % 400
        D.circle(s, MUTED, (x, y), 1 + (i % 9 == 0))
    if fx:
        for i in range(10):
            # The widest light beam extends 162 units right of its origin.
            x = (i * 163 - b * 15 + 44) % 1450 - 164
            if index == 6:
                D.circle(
                    s, tint(c, 0.35), (x, 470 - (b * 28 + i * 77) % 350), 5 + i % 6, 1
                )
            elif index in (3, 5, 8):
                D.line(
                    s,
                    tint(c, 0.42),
                    (x, 480),
                    (x + 50, 480 - (b * 44 + i * 117) % 260),
                    2,
                )
            elif index == 9:
                D.ellipse(
                    s,
                    tint(c, 0.4),
                    (620 - i * 12, 295 - i * 4, 380 + i * 24, 64 + i * 8),
                    1,
                )
            else:
                D.polygon(s, tint(c, 0.095), [(x, 470), (x + 120, 120), (x + 162, 120)])
    x = 517 if menu else 814
    if fx:
        glow(s, c, x, 383 if menu else 327, 251)
    s.blit(sunset(), point((x - 102, (383 if menu else 327) - 102)))
    for n in range(2):
        layer = skyline(c, index, n)
        x = px((-b * (10 + 14 * n)) % 1350)
        y = px(Y) - layer.get_height()
        s.blit(layer, (x, y))
        s.blit(layer, (x - layer.get_width(), y))
        if fx:
            for i in range(25):
                x = (i * 54 - b * (10 + 14 * n)) % 1350 - 100
                D.rect(s, tint(c, 0.26), (x, Y - 25 - int(18 * sin(i + b * pi)), 4, 46))
                if index not in (3, 5, 6, 8, 9):
                    j = (-int(b) - i) % 5
                    if j < 4:
                        h = building_height(i, index, n)
                        D.rect(s, tint(c, 0.34), (x + 26, Y - h + 16 + j * 11, 16, 3))
    D.rect(s, INK, (0, Y + 15, W, 170))
    for i in range(-12, 13):
        x = (i - b % 1) * 80
        D.line(s, tint(c, 0.22), (W // 2 + x, Y + 16), (W // 2 + 2 * x, H))
    for j in (20, 31, 49, 78, 120):
        D.line(s, tint(c, 0.21), (0, Y + j), (W, Y + j))
    D.line(s, c, (0, Y + 15), (W, Y + 15), 3)


def avatar(s, x, y, c, angle=0, form="runner", mini=False):
    a = p.Surface(point((36, 36)), p.SRCALPHA)
    if form in ("rocket", "glider"):
        D.polygon(a, c, [(0, 1), (35, 18), (0, 35), (9, 18)])
    elif form == "sphere":
        D.circle(a, c, (18, 18), 16)
        D.circle(a, WHITE, (18, 18), 16, 2)
    else:
        D.rect(a, c, (2, 2, 32, 32), border_radius=6)
        D.rect(a, WHITE, (2, 2, 32, 32), 2, border_radius=6)
    D.rect(a, INK, (10, 10, 16, 16), border_radius=4)
    D.rect(a, WHITE, (17, 13, 6, 6))
    img = p.transform.rotozoom(a, angle, 0.6 if mini else 1)
    s.blit(img, img.get_rect(center=point((x, y))))


def object_art(s, o, x, w, b, fx=True, base=Y):
    k = o.kind
    y = base - o.height(b)
    sign = -1 if o.h == 285 else 1
    foot = y + 15 * sign
    if k == "pit":
        D.rect(s, INK, (x - w / 2, foot - 2, w, 175))
        for dx in (-w / 2, w / 2):
            D.line(s, RED, (x + dx, foot), (x + dx, foot + 80), 3)
    elif k in ("platform", "break", "moving"):
        c = GOLD if k == "break" else CYAN
        D.rect(s, INK, (x - w / 2, foot, w, 20), 5)
        D.rect(s, c, (x - w / 2, foot, w, 20), 2, 5)
        for i in range(int(w / 24)):
            D.line(
                s,
                c,
                (x - w / 2 + i * 24 + 5, foot + 15),
                (x - w / 2 + i * 24 + 14, foot + 5),
                2,
            )
    elif k in ("spike", "tall"):
        pts = [
            (x - 18, foot),
            (x + 18, foot),
            (x, foot - sign * (64 if k == "tall" else 38)),
        ]
        if fx:
            glow(s, RED, x, y, 60)
        D.polygon(s, RED, pts)
        D.polygon(s, WHITE, pts, 2)
    elif k == "shield":
        if fx:
            glow(s, CYAN, x, y, 70)
        points = [
            (x - 18, y - 16),
            (x, y - 22),
            (x + 18, y - 16),
            (x + 15, y + 9),
            (x, y + 23),
            (x - 15, y + 9),
        ]
        D.polygon(s, INK, points)
        D.polygon(s, CYAN, points, 4)
        D.line(s, WHITE, (x, y - 10), (x, y + 10), 3)
    elif k == "fence":
        for dx in (-7, 7):
            D.line(s, RED, (x + dx, base - 300), (x + dx, base + 15), 3)
        D.lines(
            s,
            WHITE,
            False,
            [(x + 6 * sin(i * 13.8 + b * 24), base - 300 + i * 9) for i in range(36)],
            2,
        )
    elif k == "dive":
        if fx:
            glow(s, VIOLET, x, y, 66)
        D.circle(s, VIOLET, (x, y), 25, 5)
        for dy in (-9, 1):
            D.lines(
                s,
                WHITE,
                False,
                [(x - 10, y + dy), (x, y + dy + 9), (x + 10, y + dy)],
                3,
            )
    elif k == "gate":
        for top, bottom in ((base - 300, y - 49), (y + 49, base + 15)):
            if bottom > top:
                D.rect(s, RED, (x - 7, top, 14, bottom - top))
                D.line(s, WHITE, (x, top), (x, bottom), 2)
        D.lines(s, CYAN, False, [(x - 6, y - 9), (x + 5, y), (x - 6, y + 9)], 4)
    elif k == "laser":
        D.line(
            s,
            RED if b % 2 > 0.3 else MUTED,
            (x, foot),
            (x, foot - 85),
            8 if b % 2 > 0.3 else 1,
        )
    elif k == "saw":
        pts = [
            (
                x + cos(i * pi / 8 + b * 5) * r,
                y - sign * 6 + sin(i * pi / 8 + b * 5) * r,
            )
            for i in range(16)
            for r in [15 if i % 2 else 24]
        ]
        D.polygon(s, RED, pts)
        D.circle(s, INK, (x, y - sign * 6), 8)
    elif k == "pad":
        D.rect(s, CYAN, (x - 24, foot - 12, 48, 12), border_radius=5)
        text(s, "^^", x, y - 8, 20, CYAN, "centerx")
    elif k in ("crystal", "orb"):
        if fx:
            glow(s, GOLD, x, y, 60)
        if k == "orb":
            D.circle(s, GOLD, (x, y), 24, 4)
            D.circle(s, WHITE, (x, y), 9)
        else:
            D.polygon(s, GOLD, [(x - 11, y), (x, y - 16), (x + 11, y), (x, y + 16)])
    elif k in PORTALS:
        D.ellipse(s, VIOLET, (x - 17, base - 304, 34, 320), 4)
        text(s, k.upper(), x, base - 327, 15, WHITE, "centerx")


def world(g, s):
    r = g.run
    lv = r.lv
    b = r.b
    fx = g.settings["Motion"]
    local = r.nearby()
    c = g.accent
    if int(b // 32) % 2:
        c = VIOLET
    scenery(s, b, c, TRACK_IDS[lv.index] % 10, fx)
    if fx:
        for i, v in enumerate(g.audio.spectrum(lv.seconds(b))):
            for side in (-1, 1):
                D.rect(
                    s,
                    tint(c, 0.35),
                    (W // 2 - 6 + side * i * 36, 194 - v, 13, v),
                    border_radius=4,
                )
    zoom = g.zoom if fx else 1
    D.line(s, c, (0, Y - 300), (W, Y - 300), 2)
    for i in range(int(b) - 1, int(b) + 7):
        x = X + zoom * lv.span(b, i)
        D.line(s, c, (x, Y + 17), (x, Y + 33), 2)
    for a, end in lv.rushes:
        if a > b + 6 or end < b - 2:
            continue
        x1 = max(0, X + zoom * lv.span(b, a))
        x2 = min(W, X + zoom * lv.span(b, end))
        if x2 > x1:
            D.rect(s, (95, 55, 36), (x1, Y + 17, x2 - x1, 33))
            D.line(s, GOLD, (x1, Y + 15), (x2, Y + 15), 4)
    # Keep drawing past the input window. Clip the triangle at the canvas
    # edge using its actual position, including speed changes and zoom.
    for target in r.targets:
        if b - 2 <= target <= b + 6:
            tx = X + zoom * lv.span(b, target)
            if -7 <= tx <= W + 7:
                D.polygon(s, GOLD, [(tx - 7, Y + 44), (tx, Y + 35), (tx + 7, Y + 44)])
    for o in local:
        if (
            o in r.used
            and o.kind in ("orb", "crystal", "shield", "fence", "dive")
            or b >= r.broken.get(o, 1e9)
        ):
            continue
        x = X + zoom * lv.span(b, o.t)
        width = zoom * lv.span(o.t - o.w / 2, o.t + o.w / 2)
        object_art(s, o, x, width, b, fx)
    x = X + zoom * lv.span(b, lv.length)
    if x < W:
        D.line(s, GOLD, (x, Y - 300), (x, Y + 15), 6)
    y = Y - r.y
    if fx:
        for i, (px, py, life, col) in enumerate(g.trail):
            D.circle(s, tint(col, life), (px, py), int(life * 10))
        if b - g.landed < 0.42:
            radius = round(120 * (b - g.landed))
            D.ellipse(
                s,
                CYAN,
                (X - radius, y + 10 - radius / 5, radius * 2, radius * 0.4),
                2,
            )
        glow(s, CYAN, X, y, 95 if r.combo >= 5 else 60)
        if r.combo >= 30:
            glow(s, GOLD, X, y, 180)
        for x, py, vx, vy, t in g.dust:
            col = CYAN if not r.dead else RED
            D.circle(s, col, (x, py), max(1, int(t * 10)))
    if r.shield:
        D.circle(s, CYAN, (X, y), 32, 3)
    if not r.dead:
        avatar(
            s,
            X,
            y,
            CYAN,
            (
                max(-40, min(40, r.v / 6))
                if r.form in ("rocket", "glider")
                else 0 if r.grounded else -r.v * 0.6 - 180
            ),
            r.form,
            r.mini,
        )
    if b - r.popup < 0.85:
        text(s, r.label, X, y - 52, 19, GOLD, "centerx")
    if fx:
        dx, dy = point((g.shake, g.pan))
        if dx or dy:
            s.scroll(dx, dy)
        # Repaint the exposed edges when the camera moves.
        if dy < 0:
            s.fill(INK, (0, s.get_height() + dy, s.get_width(), -dy))
        if dx > 0:
            s.fill(INK, (0, 0, dx, s.get_height()))
    if g.page != "Playing":
        return
    D.rect(s, INK, (0, 0, W, 100))
    text(s, lv.name.upper(), 30, 29, 23, c)
    text(s, f"{g.mode}   /   Attempt {g.attempt}", 30, 66, 16, MUTED)
    text(s, f"{r.score:07}   •   {r.gems} gems", W - 30, 30, 22, WHITE, "right")
    text(
        s,
        f"{r.accuracy}%    /    {r.combo}x "
        + ("OVERDRIVE" if r.combo >= 30 else "combo"),
        W - 30,
        65,
        17,
        GOLD,
        "right",
    )
    D.rect(s, (37, 39, 69), (W // 2 - 205, 29, 410, 7), border_radius=4)
    D.rect(s, c, (W // 2 - 205, 29, 410 * g.percent / 100, 7), border_radius=4)
    text(s, f"{g.percent}%", W // 2 + 221, 31, 16)
    D.rect(s, (44, 41, 71), (W - 250, 83, 220, 4))
    D.rect(s, GOLD, (W - 250, 83, min(1, r.combo / 30) * 220, 4))
    if g.settings["Metronome"]:
        for i in range(4):
            D.circle(
                s,
                c if int(b) % 4 == i else MUTED,
                (W // 2 - 45 + i * 30, 65),
                8 if int(b) % 4 == i else 4,
            )
    tip = next(
        (TIPS[o.kind] for o in local if o.kind in TIPS and -1 < o.t - b < 3), None
    )
    if r.form in TIPS and r.form != "runner":
        tip = TIPS[r.form]
    if r.rush:
        tip = "RUSH    /    Short hops   •   Tap each gold marker"
    elif any(0 < a - b < 2.5 for a, _ in lv.rushes):
        tip = "Short hops ahead   •   Follow the gold rail"
    if b < 7:
        tip = "Tap SPACE when a gold marker reaches you   •   Jump for crystals"
    if b < r.lead_in_end:
        tip = f"Get ready    •    {2 if r.lead_in_end-b>1 else 1}"
    elif g.checkpoint and 0 <= b - g.saved_at < 1:
        tip = f"Checkpoint saved    •    Beat {g.checkpoint.beat}"
    text(
        s,
        tip
        or "SPACE   Jump      /      R   Restart      /      ESC   Pause",
        W // 2,
        589,
        18,
        WHITE,
        "centerx",
    )
    text(
        s,
        g.audio.error or f"{SONGS[lv.index].title}    /    {lv.bpm} BPM",
        W // 2,
        620,
        16,
        MUTED,
        "centerx",
    )


def clear_banner(s, stars, elapsed, motion):
    text(s, "CLEARED", 76, 146, 58, GOLD, hero=True)
    for i in range(3):
        age = elapsed - i * .12 if motion else 1
        earned = i < stars and age >= 0
        radius = 23
        if earned and age < .24:
            radius += 7 * sin(pi * age / .24)
        points = []
        for j in range(10):
            angle = j * pi / 5
            r = radius if j % 2 == 0 else radius * .46
            points.append((401 + 59 * i + r * sin(angle), 145 - r * cos(angle)))
        D.polygon(s, GOLD if earned else INK, points)
        if not earned:
            D.polygon(s, MUTED, points, 2)


def victory_screen(s, elapsed, motion, cleared, stars, tracks):
    cx = W // 2
    t = elapsed if motion else 0
    s.fill(INK)
    glow(s, VIOLET, cx, 150, 440)
    # Stagger the fireworks down both sides, leaving the title clear.
    for i, color in enumerate((GOLD, CYAN, RED, VIOLET, CYAN, GOLD)):
        x = (182, 970, 95, 1060, 205, 948)[i]
        y = (145, 130, 340, 325, 505, 485)[i]
        age = (t + .45 - i * .4) % 2.4 if motion else .55
        if age >= 1.4:
            continue
        for j in range(24):
            a = j * pi / 12 + i
            r = (90 + 45 * (j % 2)) * (1 - (1 - age / 1.4) ** 3)
            dx, dy = cos(a), sin(a)
            end = (x + dx * r, y + dy * r + 52 * age ** 2)
            tail = 18 * (1 - age / 1.4)
            D.line(s, tint(color, 1 - age / 1.4),
                   (end[0] - dx * tail, end[1] - dy * tail), end, 3)

    # Gold cup with a star cut into the bowl.
    glow(s, GOLD, cx, 142, 165)
    for side in (-1, 1):
        D.circle(s, GOLD, (cx + side * 52, 124), 33, 9)
    D.rect(s, GOLD, (cx - 9, 164, 18, 40))
    D.rect(s, GOLD, (cx - 45, 196, 90, 12), border_radius=5)
    D.circle(s, GOLD, (cx, 124), 56)
    D.rect(s, GOLD, (cx - 56, 68, 112, 58))
    D.rect(s, WHITE, (cx - 61, 64, 122, 8), border_radius=4)
    star = []
    for j in range(10):
        radius = (27 + 2 * sin(t * 5)) * (1 if j % 2 == 0 else .46)
        star.append((cx + radius * sin(j * pi / 5), 128 - radius * cos(j * pi / 5)))
    D.polygon(s, INK, star)

    text(s, "CONGRATULATIONS!", cx, 259, 28, CYAN, "centerx", hero=True)
    text(s, "CAMPAIGN COMPLETE", cx, 330, 66, GOLD, "centerx", hero=True)
    text(s, "You beat Beat Runner!", cx, 398, 32, WHITE, "centerx")
    text(s, f"{cleared} tracks cleared     •     {stars} / {tracks * 3} stars",
         cx, 452, 22, MUTED, "centerx")
    button = p.Rect(cx - 160, 516, 320, 58)
    D.rect(s, CYAN, button, border_radius=12)
    text(s, "Return to main menu", cx, button.centery, 22, INK, "centerx")
    return pixel_rect(button)

"""Campaign charts. Normal and Rush arcs use different lead times."""

from dataclasses import dataclass, field
from math import sin, pi
from pathlib import Path
from .score import RUSH, TAKEOFFS, cues

# IDs stay fixed when the campaign order changes (saves, music, scenery).
TRACK_IDS = [3, 10, 11, 4, 12, 13, 5, 14, 6, 7, 15, 16, 17, 18, 8, 19, 20, 21, 22, 9]
TRACKS = [
    ("Voltage", 130, "Power station", "e0ff50", "DIET IZ TIUZ GI FT UZIT XV"),
    ("Prism Run", 132, "Crystal tunnels", "8dffdf", "D1IT GH T1WU GI Z1 U1TX FV"),
    ("Crosswind", 133, "Sky docks", "ffba6b", "FT2G I2 UWT2 HG QZ T2XU YV"),
    ("Inversion", 135, "Digital dimension", "ba93ff", "CJIT JU WJXT ZJ FU XJUZ YV"),
    ("Backscatter", 137, "Signal vault", "ef96ff", "C3JT IG WT3U QJ 3Z UXY3 VV"),
    ("Slipstream", 138, "Maglev line", "70e3ff", "K12E UI XTK2 H1 ZF UY21 XV"),
    ("Afterburn", 140, "Industrial furnace", "ff875b", "FKTE UX VKYX KI ZU YKXV UV"),
    ("Night Shift", 142, "Rail depot", "ffca81", "H3QX 1T YG31 2I TU X2Y3 VV"),
    ("Submerged", 144, "Underwater lab", "55ffec", "GLMI TW ULMX LQ ZI WMUX YV"),
    ("Frequency", 145, "Audio spectrum", "ff90dc", "TNOX PU VOTY PN ZW XVPU YV"),
    ("Resonance", 147, "Echo chamber", "b2ff68", "WZ1M 2U XZV2 LO 1Q UY3T XV"),
    ("Polarity", 149, "Magnet array", "ff90ae", "TJP3 V1 Y3XO JK U2 XVJ1 YV"),
    ("Undertow", 151, "Tidal turbines", "50ead9", "LU2N Z3 X2YU PO W1 V3LX YV"),
    ("Flashpoint", 153, "Plasma mills", "ff936e", "X1RS 3Y VT1X QR 2Z UY3V XV"),
    ("Meltdown", 155, "Reactor", "ffad79", "UQXR YZ VQXY RQ IV YRXV XV"),
    ("Airlock", 157, "Orbital port", "afeaff", "UO3X NY X1VP 2Z WI YV3X VV"),
    ("Redshift", 159, "Solar sail", "ff686d", "Y2TK XV U13V KP YZ VX2Y VV"),
    ("Fault Line", 161, "Seismic core", "ffbf60", "VQ3T Y2 X1VY GS X3 YV2X VV"),
    ("Last Light", 163, "Stellar nursery", "c8a4ff", "X1YZ V3 YXVP 2J UV V13Y XV"),
    ("Singularity", 165, "Cosmic vortex", "b9a5ff", "TXIZ VY XNWP JO SV YXQZ VV"),
]
PORTALS = "flip fast low normal mini rocket glider sphere hopper runner dash".split()


@dataclass(order=True, frozen=True)
class Item:
    t: float
    kind: str
    h: int = 0
    w: float = 0

    def height(self, b):
        return self.h + (18 * sin(b * pi) if self.kind == "moving" else 0)


@dataclass
class Level:
    name: str
    bpm: int
    theme: str
    color: str
    length: int
    items: list = field(default_factory=list)
    index: int = 0
    music: str = ""
    guides: list = field(default_factory=list)
    rushes: list = field(default_factory=list)

    def seconds(self, b):
        return b * 60 / self.bpm

    def span(self, a, b):
        # Integrate speed changes so objects never teleport through a portal.
        if a > b:
            return -self.span(b, a)
        speed = 1
        dist = 0
        for t, v in self.speeds:
            if t > b:
                break
            if t > a:
                dist += (t - a) * speed
                a = t
            speed = v
        return 175 * (dist + (b - a) * speed)

    def prepare(self):
        self.items.sort()
        self.speeds = [
            (o.t, dict(fast=1.35, normal=1)[o.kind])
            for o in self.items
            if o.kind in ("fast", "normal")
        ]
        return self


def phrase(letter):
    def obj(t, k, h=0, w=0):
        return Item(t, k, h, w)

    if letter in "GHQ":
        return [
            obj(1.5, dict(G="platform", H="break", Q="moving")[letter], 70, 1.5),
            obj(2, "pit", 0, 1.8),
            obj(4.75, "spike"),
            obj(6.75, "saw"),
        ]
    if letter in "NOP":
        return [
            obj(0, dict(N="rocket", O="glider", P="sphere")[letter]),
            obj(2.75, "tall"),
            obj(4.5, "saw", 285),
            obj(6.75, "tall"),
            obj(7, "runner"),
        ]
    return {
        "I": [
            obj(0.75, "spike"),
            obj(1, "orb", 104),
            obj(1.85, "pit", 0, 1.4),
        ],
        "M": [
            obj(0, "mini"),
            obj(2.75, "saw"),
            obj(4, "dash"),
            obj(5, "pit", 0, 1.2),
            obj(6, "normal"),
        ],
        "S": [obj(0, "hopper"), obj(2.75, "tall"), obj(4.75, "tall"), obj(6, "runner")],
    }[letter]


def scored_phrase(k, index):
    taps = TAKEOFFS[k]
    if k == "1":
        # Jump through a shield pickup, then break a full-height electric fence.
        return [
            Item(0.75, "shield", 110),
            Item(1.6, "fence"),
            Item(2.75, "tall"),
            Item(4.75, "shield", 110),
            Item(5.6, "fence"),
            Item(6.75, "saw"),
        ]
    if k == "2":
        # Dive early to pass beneath a suspended saw before the next jump.
        return [
            Item(t + o.t, o.kind, o.h)
            for t in (0, 4)
            for o in (
                Item(0.45, "spike"),
                Item(0.75, "dive", 110),
                Item(1.13, "saw", 88),
                Item(2.25, "tall"),
            )
        ]
    if k == "3":
        # A low tunnel alternates with high openings on the rhythm.
        return [
            Item(0.75, "gate", 110),
            Item(1.95, "gate", 0),
            Item(3.25, "gate", 110),
            Item(4.75, "gate", 110),
            Item(5.8, "gate", 0),
            Item(6.75, "gate", 110),
        ]
    if k in RUSH:
        return [
            Item(0.45 + t, "tall" if j % 3 == 1 else "saw" if j % 2 else "spike")
            for j, t in enumerate(taps)
        ]
    if k in "ABCDFKJR":
        result = []
        if k == "J":
            result = [Item(0, "flip"), Item(6, "flip")]
        if k == "K":
            result = [Item(0, "fast"), Item(6, "normal")]
        for j, t in enumerate(taps):
            h = 285 if k == "J" else 0
            kind = "laser" if k == "R" else ("tall", "saw", "spike")[(j + index) % 3]
            if j % 2 or index >= 3:
                result.extend([Item(t + 0.47, "spike", h), Item(t + 1.03, "spike", h)])
            result.append(Item(t + 0.75, kind, h))
        return result
    if k == "E":
        return [
            Item(0.75, "tall"),
            Item(2, "pad"),
            Item(3, "pit", 0, 1.4),
            Item(4.75, "saw"),
            Item(6.75, "tall"),
        ]
    if k == "I":
        return [Item(t + o.t, o.kind, o.h, o.w) for t in (0, 4) for o in phrase("I")]
    if k == "Z":
        return [
            Item(0.75, "tall"),
            Item(1, "orb", 104),
            Item(2.25, "orb", 160),
            Item(2.55, "pit", 0, 2.95),
            Item(5.25, "tall"),
            Item(7, "saw"),
        ]
    if k == "L":
        return [
            Item(-0.25, "low"),
            Item(1, "pit", 0, 1.4),
            Item(3.75, "pit", 0, 1.35),
            Item(6.25, "pit", 0, 1.4),
            Item(7.7, "normal"),
        ]
    extra = {
        "M": [Item(0.75, "saw"), Item(6.75, "tall")],
        "G": [Item(0.98, "spike")],
        "H": [Item(0.98, "saw")],
        "Q": [Item(0.98, "tall")],
        "N": [Item(3.2, "spike"), Item(5, "saw", 285)],
        "O": [Item(3, "spike"), Item(5, "saw", 285)],
        "P": [Item(3, "spike"), Item(5, "saw", 285)],
    }
    return phrase(k) + extra.get(k, [])


def music_path(i):
    return (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "beat_runner"
        / f"{TRACK_IDS[i]+1:02}.ogg"
    )


def campaign(i):
    name, bpm, theme, color, seq = TRACKS[i]
    lv = Level(name, bpm, theme, color, 176, index=i)
    seq = seq.replace(" ", "")
    lv.music = str(music_path(i))
    lv.guides = cues(seq)
    lv.rushes = [(7.72 + 8 * n, 15.72 + 8 * n) for n, k in enumerate(seq) if k in RUSH]
    for n, c in enumerate(seq):
        start = 8 + 8 * n
        lv.items.extend(
            Item(start + o.t, o.kind, o.h, o.w) for o in scored_phrase(c, TRACK_IDS[i])
        )
    lv.items.append(
        Item(
            8 + TAKEOFFS[seq[0]][0] + (0.45 if seq[0] in RUSH else 0.75),
            "crystal",
            154 if seq[0] == "L" else 108,
        )
    )
    lv.items.extend([Item(4.75, "crystal", 112), Item(170.75, "crystal", 112)])
    return lv.prepare()

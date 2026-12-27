"""Campaign score in beats. Music and play cues share these phrase boundaries."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Song:
    title: str
    genre: str
    tonic: int
    chords: str  # scale degrees, one per bar: verse, lift, chorus, bridge
    verse: str
    hook: str
    bridge: str
    rhythm: str


SYN = "Synthwave"
ROCK = "Hard rock"
PUNK = "Punk rock"
SONGS = [
    Song(
        title="Fuse Garden",
        genre="Hard rock",
        tonic=42,
        chords="1416 6725 4711 6557",
        verse="1.11-31- 4-46.54- 3-1-1.3. 6.54-2.1",
        hook="4..56.58 7-5-7.9. 8.5.3-58 a.987..5",
        bridge="6...4.6. 5.7-5-2- 5-232.5. 7..98...",
        rhythm="x-xx--xx-x-x--xx",
    ),
    Song(
        title="Luminous Dust",
        genre="Synthwave",
        tonic=43,
        chords="1463 6275 4176 3274",
        verse="1.3.85.. 4.35.681 6..54.32 3.1..5..",
        hook="4.68.9.8 1.358..a 7..9.578 6..531..",
        bridge="3..7..95 2.4..2.1 7...95.. 4.6.4.3.",
        rhythm="x-x--xx-x--x--x-",
    ),
    Song(
        title="Crash Landing",
        genre="Punk rock",
        tonic=43,
        chords="1465 2475 6415 3614",
        verse="1-3353.1 4-6.46.5 6-865..3 5.2-5..-",
        hook="6-8689.a 4.64.8.9 8..55-31 2-457..5",
        bridge="3.5-3-12 6..8-54- 1.3.5.8. 4-654..3",
        rhythm="xxx-x-x-xxx-xx-x",
    ),
    Song(
        title="Mirror Weather",
        genre="Synthwave",
        tonic=48,
        chords="1524 6437 6745 2375",
        verse="5..-2.35 7..5.-32 4.2..41. 3..21...",
        hook="6.8..a.9 7...95.7 4.5.8..7 9.75.2..",
        bridge="2..3..4. 5..7..8. 7..9..a. 9.57....",
        rhythm="x--x-x-x--x--xx-",
    ),
    Song(
        title="Static Orchard",
        genre="Hard rock",
        tonic=39,
        chords="1167 2745 5316 7425",
        verse="15-1-3.1 1-15-4.3 6.8-653- 7.57-9.5",
        hook="5.758a.9 3.578.5. 8.53-58. 6.864.3.",
        bridge="7-79-5.3 4-6-4-31 2.42-54- 5-72.57-",
        rhythm="xx--x-xxx-x-xx--",
    ),
    Song(
        title="Sodium Lamps",
        genre="Synthwave",
        tonic=46,
        chords="6174 5317 4615 3245",
        verse="6.38..53 1..521.5 7.9.57.. 4.32..1.",
        hook="4..681.. 6.89a..8 5.3.8.57 9..75...",
        bridge="3...57.. 2.42..1. 4..68.9. 5.27....",
        rhythm="x--xx-x--x-x-x-x",
    ),
    Song(
        title="Ash on Chrome",
        genre="Hard rock",
        tonic=38,
        chords="1713 5547 1467 4125",
        verse="11-1.51- 7-17-1.2 1-3-1-45 3..321--",
        hook="8-8-5.31 4.6.8-9- a..865.3 7-7-9...",
        bridge="4.1-4.1- 3.1-5.1- 2.1-4.1- 5...7...",
        rhythm="xxx-xx--x--xxx-x",
    ),
    Song(
        title="Closing Time",
        genre="Punk rock",
        tonic=44,
        chords="4615 2415 1564 6235",
        verse="4-46.54- 6-68.65- 113558.3 5.755-2-",
        hook="8.8-a987 5-7-9.75 6-86-8.5 4.654.3.",
        bridge="6.8.5.3. 2-4.21-- 3-535.7. 5..79..5",
        rhythm="x-xx-xxxx-x-x-xx",
    ),
    Song(
        title="Pressure Bloom",
        genre="Synthwave",
        tonic=41,
        chords="6425 3174 1643 7275",
        verse="6...8..5 4..156.. 2-4..5.7 5...3...",
        hook="1.358..9 a..865.. 4.68.9.8 7..53...",
        bridge="7.2...34 2..54... 7.9...a. 5.......",
        rhythm="x---x-x--x-x-x--",
    ),
    Song(
        title="Dead Air Club",
        genre="Punk rock",
        tonic=45,
        chords="3741 4475 6137 2517",
        verse="3-335-3. 2-575-2. 4-4-643- 1.1-3.5.",
        hook="6-86-8.9 8..53-1- a-9-8-57 9.757...",
        bridge="2-4-2-12 5-7-5-35 8..7-5-3 2..45...",
        rhythm="x-xx-xx-xxxx-x-x",
    ),
    Song(
        title="Second Sun",
        genre="Hard rock",
        tonic=41,
        chords="1517 4275 6147 3675",
        verse="1.1-315- 5-25.75- 1-35.851 7-5-7.9.",
        hook="6.68-9a8 1-35.8.. 4..68.64 7.9-75.3",
        bridge="3.5.75.3 6.4-68.. 7.5.95.7 5...75..",
        rhythm="x-xx-x-xx--xx-x-",
    ),
    Song(
        title="Northbound",
        genre="Synthwave",
        tonic=40,
        chords="1643 2754 7136 5412",
        verse="1..35.8. 6.43.5.. 4..6.843 3.5..751",
        hook="7.57.9.8 8.53.1.. 3.579.a. 8..64.3.",
        bridge="5...72.5 4.31..6. 1.58.9.. 2...4.5.",
        rhythm="x-x--x-xx-x--x-x",
    ),
    Song(
        title="Rip Current",
        genre="Synthwave",
        tonic=47,
        chords="2736 4215 1637 6542",
        verse="2..4.72. 7..952.. 3.57..35 6.4.8..6",
        hook="8.5..358 a.86.4.6 3.579.75 7.95.2..",
        bridge="6...48.. 5.7.2.5. 4.68.643 2...4..1",
        rhythm="x---xx-x-x--xx-x",
    ),
    Song(
        title="Scorched Earth",
        genre="Hard rock",
        tonic=38,
        chords="1614 3475 7164 6245",
        verse="1-11.513 6-46.8-6 1-31-5.1 4-64.3.1",
        hook="7.9.75-7 8.35.8.a 6.86.4-3 4..645..",
        bridge="6.468.3- 2-424-12 4.68-4.6 5..275..",
        rhythm="xx-x-xxxx--x-x-x",
    ),
    Song(
        title="Exit Wounds",
        genre="Punk rock",
        tonic=42,
        chords="1176 2345 3471 6745",
        verse="1-1-1134 5-353.1. 7-7-975- 6-865..-",
        hook="3.58a-98 4-6-4.5. 7-9-7579 8..53.1-",
        bridge="6..6-4-6 7..7-5-7 8-8-9-a- 9.7.5...",
        rhythm="xxx-x-xx-xx-xxxx",
    ),
    Song(
        title="Cabin Fever",
        genre="Punk rock",
        tonic=46,
        chords="1574 4625 3165 2475",
        verse="1-135.3- 5-757.52 7.975-7- 4-646.3.",
        hook="3-578.53 1-31.58. 6.868.a9 5-75-2..",
        bridge="2-4-245- 4.648-6- 7..95.7. 5-272..5",
        rhythm="xxx-xx-x-x-xxx-x",
    ),
    Song(
        title="Burn Rate",
        genre="Hard rock",
        tonic=43,
        chords="1317 6425 4761 3152",
        verse="115-135- 3.575-3- 1-135.31 7-579..7",
        hook="4.68.4.3 7-9-75.. 6.8a9.64 8..53.1.",
        bridge="3.575.3- 1-5.3.15 5-7-2.57 2..4.5..",
        rhythm="xx-xx--xxx-x-xx-",
    ),
    Song(
        title="Aftershock",
        genre="Punk rock",
        tonic=41,
        chords="1645 3265 4175 6375",
        verse="1-3-1.35 6-86865- 4.646-34 5-257.52",
        hook="4-68.98. 1.358a.8 7-95-7.5 5.752.1.",
        bridge="6.86.4.5 3.5753.1 7-575-97 5-2.57..",
        rhythm="x-xxxx-x-xxx-xx-",
    ),
    Song(
        title="White Dwarf",
        genre="Synthwave",
        tonic=44,
        chords="6173 2457 4167 3527",
        verse="6..83.5. 1.5.8..3 7.2.9.75 3..57.1.",
        hook="4.681.46 8...35.8 a.98.64. 7..952..",
        bridge="3.75..31 5...72.5 2.4.72.1 7.5..9..",
        rhythm="x-x-x--xxx--x-xx",
    ),
    Song(
        title="Event Horizon",
        genre="Hard rock",
        tonic=40,
        chords="1564 2745 1765 3267",
        verse="1-15-312 5-25-572 6-36-831 4.532..-",
        hook="8..35-8a 9.757-5- 6.8a9.86 5..23.5.",
        bridge="3-58-53- 2-47-42- 6.8.9.a. 7.9.b...",
        rhythm="xx--xxx-xx-x-xxx",
    ),
]

# Each cell below is an eight-beat drum / obstacle phrase.
# Rush passages use short, one-beat hops. Other takeoffs use the long arc.
RUSH = {
    "T": (0, 1, 2, 4, 5, 6),
    "U": (0, 1.5, 2.5, 4, 5, 6.5),
    "V": (0, 1, 2, 3, 4, 5, 6, 7),
    "W": (0.5, 1.5, 3, 4, 5.5, 6.5),
    "X": (0, 1, 2.5, 3.5, 4.5, 6, 7),
    "Y": (0, 1, 2, 3.5, 5, 6, 7),
}
TAKEOFFS = {
    "A": (0, 3, 6),
    "B": (0, 2, 4.5, 6.5),
    "C": (0.5, 2.5, 4, 6),
    "D": (0, 2, 4, 6),
    "E": (0, 4, 6),
    "F": (0, 1.75, 3.5, 5.5),
    "G": (0.5, 2, 4, 6),
    "H": (0.5, 2, 4, 6),
    "Q": (0.5, 2, 4, 6),
    "I": (0, 1, 4, 5),
    "J": (2, 4, 5.75),
    "K": (0, 2, 4, 6),
    "L": (0, 2.75, 5.25),
    "M": (0, 2, 6),
    "N": (1.9, 5.9),
    "O": (2, 6),
    "P": (2, 3, 6),
    "R": (0, 2, 4, 6),
    "S": (2, 4),
    "Z": (0, 1, 2.25, 4.5, 6.25),
    "1": (0, 2, 4, 6),
    "2": (0, 0.75, 1.5, 4, 4.75, 5.5),
    "3": (0, 2.5, 4, 6),
    **RUSH,
}


def cues(sequence):
    return (
        [4]
        + [
            8 + 8 * n + t
            for n, k in enumerate(sequence.replace(" ", ""))
            for t in TAKEOFFS[k]
        ]
        + [170]
    )

"""Offline soundtrack build. Run python -m beat_runner_game.produce with scipy and soundfile."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf
from .levels import campaign, TRACK_IDS
from .score import SONGS, SYN, ROCK, PUNK

SR = 44100
TAU = 2 * np.pi


def time(d):
    return np.arange(round(d * SR)) / SR


def band(a, lo, hi):
    return signal.sosfilt(
        signal.butter(2, [lo, hi], fs=SR, btype="bandpass", output="sos"), a
    )


def fade(t, attack, release):
    return np.minimum(1, t / attack) * np.minimum(1, (t[-1] - t) / release)


def kit(rng):
    t = time(1.7)
    noise = rng.standard_normal(len(t))
    metal = band(noise, 6300, 15800)
    kick = np.sin(TAU * (50 * t + 3.1 * (1 - np.exp(-53 * t)))) * np.exp(
        -11 * t
    ) + 0.18 * noise * np.exp(-290 * t)
    snare = (
        0.72 * np.sin(TAU * (184 * t + 0.95 * (1 - np.exp(-80 * t)))) * np.exp(-23 * t)
        + band(noise, 1200, 10200) * np.exp(-14 * t)
        + 0.38 * band(noise, 3800, 8800) * np.exp(-6 * t)
    )
    sounds = {
        "kick": kick[:18500],
        "snare": snare[:24000],
        "hat": (metal * np.exp(-56 * t))[:5500],
        "open": (metal * np.exp(-9 * t))[:23800],
        "crash": band(noise, 3800, 15100) * np.exp(-2.8 * t),
        "swell": band(noise, 1150, 6600) * np.exp(-3.3 * t[::-1]),
    }
    for i, f in enumerate((154, 117, 86)):
        sounds[str(i)] = (
            (
                np.sin(TAU * (t * f + 1.6 * (1 - np.exp(-29 * t))))
                + 0.3 * noise * np.exp(-47 * t)
            )
            * np.exp(-10 * t)
        )[:21000]
    return sounds


def produce(index):
    lv = campaign(index)
    song = SONGS[index]
    index = TRACK_IDS[index]
    rng = np.random.default_rng(116 + index)
    synth = song.genre == SYN
    punk = song.genre == PUNK
    beat = 60 / lv.bpm
    size = round(lv.length * beat * SR)
    mix = np.zeros((size, 2), np.float32)
    wet = np.zeros_like(mix)
    drums = kit(rng)
    degrees = (0, 2, 3, 5, 7, 8, 10)
    if punk:
        degrees = (0, 2, 4, 5, 7, 9, 11)

    def note(n):
        return song.tonic + degrees[(n - 1) % 7] + 12 * ((n - 1) // 7)

    def put(at, a, gain, pan=0, send=0):
        i = round(at * beat * SR)
        count = min(len(a), size - i)
        if count <= 0:
            return
        for ch, p in enumerate((1 - pan, 1 + pan)):
            wave = a[:count] * (gain * np.sqrt(p))
            mix[i : i + count, ch] += wave
            if send:
                wet[i : i + count, ch] += wave * send

    @lru_cache(None)
    def voice(kind, midi, duration, side=0):
        t = time(duration * beat)
        f = 440 * 2 ** ((midi - 69 + side * 0.065) / 12)
        phase = TAU * f * t
        env = fade(t, 0.004, 0.03)
        if kind == "bass":
            a = np.sin(phase) + 0.35 * np.sin(phase * 2) + 0.18 * np.sin(phase * 3)
            return np.tanh(a * 1.6) * env * np.exp(-t * (2.2 if synth else 1))
        if kind in ("guitar", "mute"):
            # Two courses, slight tuning difference, picked harmonics into a saturated amp.
            p = phase + 0.45 * (1 - np.exp(-90 * t))
            a = np.zeros_like(p)
            for ratio in (1, 1.498, 2.003):
                for h in range(1, 11):
                    a += (
                        np.sin(p * ratio * h + side * h * 0.32)
                        * np.exp(-t * h * 1.6)
                        / h**0.72
                    )
            a += 0.55 * rng.standard_normal(len(t)) * np.exp(-124 * t)
            if kind == "mute":
                a *= np.exp(-17 * t)
            a = band(np.tanh(a * 2.7), 105, 5100 if punk else 3850)
            return band(np.tanh(1.7 * a), 92, 6200) * env
        if kind == "pad":
            a = sum(
                np.sin(phase * r * h) / h for r in (0.995, 1.004) for h in range(1, 6)
            )
            return a * fade(t, 0.18, 0.35) * 0.45
        if kind == "pluck":
            return (
                np.sin(phase + 2.2 * np.sin(phase * 2) * np.exp(-t * 23))
                * env
                * np.exp(-t * 10)
            )
        p = phase + TAU * f * (
            0.0007 * np.sin(TAU * 5.7 * t) * np.minimum(1, t * 3)
            - 0.0018 * (1 - np.exp(-43 * t))
        )
        if synth:
            a = sum(
                np.sin(p * r * h) / (h**1.25)
                for h in range(1, 9)
                for r in (0.996, 1.004)
            )
            return band(a, 170, 4900) * env * 0.44
        a = np.sin(p) + 0.36 * np.sin(2 * p) + 0.19 * np.sin(3 * p)
        return band(np.tanh(a * 2.4), 240, 3800) * env * np.exp(-t * 0.55)

    def play(at, kind, midi, dur, vol, pan=0, send=0, side=0):
        put(at, voice(kind, midi, round(dur, 3), side), vol, pan, send)

    # Verse, lift, refrain, middle eight, reprise and resolving two-bar tag.
    verse, lift, chorus, bridge = song.chords.split()
    # Ten four-bar sections framed by two-bar intros and tags. A solo
    # reharmonizes the bridge. D is a stripped-down drum/bass breakdown.
    forms = (
        "VVLCCDBCCL",
        "VLVCCBSLCC",
        "CVVLCDBLCC",
        "VBLCCDSCCL",
        "VDVLCBCSCC",
        "VCVLCCDSLC",
        "DBVLCCBLSC",
        "CVLCCDVLSC",
        "VCLVCDLSCC",
        "BVLCSDCLSC",
        "VLCVBDLSCC",
        "CVVLCSDVCC",
        "BVLSCCDVLC",
        "VVCBDCLSCC",
        "CLVCCDSBLC",
        "VLSCDVBCLC",
        "DBVCLSVLCC",
        "VLCBDSCLCC",
        "VCVLDSLBCC",
        "CVLDSCVLCC",
        "VBCSLVDLCC",
        "CLVCDVBSLC",
        "VDLCBVSCLC",
    )
    form = forms[index]
    progressions = dict(V=verse, L=lift, C=chorus, B=bridge, S=bridge[::-1], D=verse)
    harmony = "11" + "".join(progressions[part] for part in form) + "11"
    assert len(harmony) == 44
    solos = (
        "1358a987",
        "18531-35",
        "345-8765",
        "5789a987",
        "135a8975",
        "11587853",
        "468a9864",
        "35358797",
        "87859a98",
        "13579b97",
        "568a9865",
        "13568985",
        "87535897",
        "13689573",
        "358a8975",
        "46898753",
        "579ba975",
        "24897542",
        "17538987",
        "357a9753",
        "13567985",
        "538a9864",
        "468a9785",
    )
    for bar, degree in enumerate(harmony):
        b = 4 * bar
        root = int(degree)
        chord = note(root)
        part = "intro" if bar < 2 else "tag" if bar >= 42 else form[(bar - 2) // 4]
        peak = part in ("C", "S")
        quiet = part in ("intro", "D", "B")
        ending = part == "tag"
        boundary = (bar - 2) % 4 == 0
        if boundary and part != "D":
            put(b, drums["crash"], 0.18, 0.27, 0.25)
        if (
            not ending
            and (bar - 2) % 4 == 3
            and form[1 + (bar - 2) // 4 :][:1] in ("C", "S")
        ):
            put(b + 4 - 1.69 / beat, drums["swell"], 0.18, -0.34)
        if (synth or quiet or ending) and part != "D":
            for j, n in enumerate((root, root + 2, root + 4, root + 8)):
                play(
                    b,
                    "pad",
                    note(n),
                    4.25,
                    0.076 if synth else 0.047,
                    (-1) ** j * 0.67,
                    0.37,
                )
        if ending:
            if bar == 42:
                if punk:
                    for tick in (0, 1, 2):
                        play(b + tick, "guitar", song.tonic, 0.8, 0.18, -0.43, 0.32)
                        put(b + tick, drums["snare"], 0.42, 0.16, 0.22)
                if synth:
                    for j, n in enumerate((8, 5, 3, 1, 5, 3, 1)):
                        play(
                            b + j * 0.5,
                            "pluck",
                            note(n) + 12,
                            0.68,
                            0.19,
                            (-1) ** j * 0.48,
                            0.6,
                        )
                put(b, drums["kick"], 0.78)
                play(b, "bass", song.tonic - 12, 5, 0.25)
                play(b, "lead", song.tonic + 24, 4, 0.17, 0, 0.7)
                if not synth:
                    play(b, "guitar", song.tonic, 5, 0.22)
            continue
        fill = (bar - 2) % 4 == 3 and (part != "V" or index % 2 == 0)
        if fill:
            for j in range(6):
                put(
                    b + 2.5 + j * 0.25,
                    drums[("snare", "snare", "0", "1", "1", "2")[j]],
                    0.33 + 0.045 * j,
                    (j - 3) * 0.17,
                    0.23,
                )
        for j in range(16):
            at = b + j / 4
            if fill and j >= 10:
                continue
            if synth:
                kicks = (0, 4, 8, 12) if peak else (0, 6, 8, 14)
            elif punk:
                kicks = (0, 3, 6, 8, 11, 14) if peak else (0, 6, 8, 10)
            else:
                kicks = (0, 2, 7, 8, 10, 14) if peak else (0, 3, 8, 11)
            if j in kicks and (not quiet or j == 0):
                put(at, drums["kick"], 0.82)
            if j in ((8,) if quiet else (4, 12)):
                put(
                    at,
                    drums["snare"],
                    0.55 if not quiet else 0.28,
                    0.03,
                    0.35 if synth else 0.19,
                )
            if not j % 2 and (not quiet or j % 4 == 0):
                put(
                    at,
                    drums["open" if peak and j % 4 == 2 else "hat"],
                    (0.095 if j % 4 else 0.145) * rng.uniform(0.8, 1.1),
                    -0.29,
                )
            if j % 4 == 3 and peak and not punk:
                put(at, drums["hat"], 0.05, 0.34)
            hit = song.rhythm[j] == "x"
            if (not j % 2 and not quiet) or (quiet and j in (0, 8)):
                bass = chord - 12
                if bass < 28:
                    bass += 12
                if j == 14 and bar % 2:
                    bass = note(int(harmony[bar + 1])) - 11
                elif j in (6, 10) and synth:
                    bass += 12
                play(at, "bass", bass, 1.75 if quiet else 0.47, 0.27 if hit else 0.195)
            if synth or quiet:
                if part != "D" and (hit or peak) and (not quiet or not j % 2):
                    deg = root + (0, 4, 7, 2, 4, 9, 7, 4)[(j + bar % 2 * 3) % 8]
                    play(
                        at,
                        "pluck",
                        note(deg) + 12,
                        0.48,
                        0.12 if hit else 0.075,
                        0.55 if j % 3 else -0.55,
                        0.42,
                    )
            elif hit or (punk and peak and j % 2 == 0):
                long = j in (0, 8) and peak
                length = 0.82 if long else 0.235
                if peak and j in (1, 2, 9, 10):
                    continue
                for side in (-1, 1):
                    play(
                        at + (0.012 if side == 1 else 0),
                        "guitar" if long or punk else "mute",
                        chord if chord < 50 else chord - 12,
                        length,
                        0.205 if long else 0.166,
                        side * 0.78,
                        0.09,
                        side,
                    )
        melody = (
            song.hook if peak else song.bridge if part in ("B", "L") else song.verse
        )
        line = melody.split()[(bar - 2) % 4]
        if bar < 2:
            line = (song.hook if index % 2 == 0 else song.bridge).split()[bar]
        if part == "D":
            line = "--------" if bar % 2 == 0 else song.bridge.split()[(bar - 2) % 4]
        if part == "L" and fill:
            line = solos[index][:5] + "---"
        if part == "S":
            # A different four-bar solo per track, with octave answers and rests.
            line = "--------"
            riff = solos[index]
            for j in range(16):
                if (j + bar) % 7 == 0 or (fill and j > 9):
                    continue
                degree = riff[(j if bar % 2 == 0 else 7 - j) % 8]
                if degree != "-":
                    play(
                        b + j * 0.25,
                        "lead",
                        note(int(degree, 16))
                        + 12
                        + (12 if j >= 8 and index % 2 else 0),
                        0.24,
                        0.185,
                        0.16,
                        0.28,
                    )
        for j, char in enumerate(line):
            if char in ".-":
                continue
            deg = int(char, 16)
            if bar in (8, 9, 20, 21, 28, 29, 36, 37) and j >= 4:
                deg += 2
            duration = 0.5
            for nxt in line[j + 1 :]:
                if nxt != ".":
                    break
                duration += 0.5
            kind = "pluck" if quiet else "lead"
            play(
                b + j * 0.5,
                kind,
                note(deg) + 12,
                duration * 0.93,
                0.198 if peak else 0.155,
                -0.06,
                0.37,
            )
            if bar >= 30 and j % 2 == 0:
                play(
                    b + j * 0.5,
                    "lead",
                    note(deg + 2) + 12,
                    duration * 0.85,
                    0.082,
                    0.48,
                    0.32,
                )
        if part == "L" and not fill:
            for j in range(4 + 4 * ((bar - 2) % 4 == 2)):
                put(b + j * 0.5, drums["snare"], 0.11 + 0.034 * j, -0.23, 0.25)
    for t in lv.guides:
        # Accents articulate every takeoff, including syncopated subdivisions.
        root = int(harmony[int(t // 4)])
        put(t, drums["kick"], 0.31)
        put(t, drums["open"], 0.105, 0.29)
        play(t, "pluck", note(root + 4) + 12, 0.36, 0.175, 0.1, 0.18)
    for side in (0, 1):
        for j in range(1, 5):
            n = int(SR * beat * 0.75 * j)
            mix[n:, side] += wet[:-n, (side + j) % 2] * 0.74**j
        t = time(1.2)
        ir = rng.standard_normal(len(t)) * np.exp(-t * 6.7)
        ir[:950] = 0
        ir = band(ir, 220, 8100)
        ir /= np.linalg.norm(ir)
        mix[:, side] += 0.65 * signal.fftconvolve(wet[:, side], ir, mode="full")[:size]
    mix = signal.sosfilt(
        signal.butter(2, 32, fs=SR, btype="highpass", output="sos"), mix, axis=0
    )
    mix *= 0.215 / np.sqrt(np.mean(mix**2))
    mix[-SR:] *= np.linspace(1, 0, SR)[:, None]
    with sf.SoundFile(lv.music, "w", SR, 2, subtype="VORBIS") as out:
        for start in range(0, size, 4096):
            out.write(0.9 * np.tanh(mix[start : start + 4096] * 1.2))
    print(song.title, round(size / SR, 2), Path(lv.music).stat().st_size, flush=True)


if __name__ == "__main__":
    for i in range(len(SONGS)):
        produce(i)

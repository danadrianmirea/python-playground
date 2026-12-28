"""Campaign soundtrack playback and effects."""

import pygame as pg
from array import array
from math import cos, exp, sin, tau
import random
import logging

SR = 44100
CHECKPOINT_COUNTDOWN = 1.0
PAUSE_COUNTDOWN = 1.5
COUNTDOWN_BEATS = 3


class Sound:
    def __init__(self):
        self.preview_channel = None
        self.key = None
        self.channels = []
        self.data = []
        self.effects = {}
        self.error = ""
        if not pg.mixer.get_init():
            self.error = "Audio unavailable"
            return
        # Music and previews use 0 and 1. Keep crashes independent of both
        # soundtrack changes and the automatic effect channel pool.
        pg.mixer.set_reserved(3)
        self.crash_channel = pg.mixer.Channel(2)
        self.channels_per_frame = pg.mixer.get_init()[2]
        self.effects["clear"] = self.make_clear()
        self.effects["victory"] = self.make_clear(victory=True)
        self.effects["death"] = self.make_crash()
        for name,f in [("jump",480),("gem",940)]:
            count=int(SR*.11)
            volume=6500 if name=="jump" else 12500
            pcm=array("h")
            for i in range(count):
                t=i/SR
                v=int(sin(tau*f*t*(1+t*4))*exp(-14*t)*volume)
                pcm.extend([v]*self.channels_per_frame)
            self.effects[name]=pg.mixer.Sound(buffer=pcm.tobytes())

        self.effects["countdown"] = self.make_countdown(CHECKPOINT_COUNTDOWN)
        self.effects["resume"] = self.make_countdown(PAUSE_COUNTDOWN)

    def make_clear(self, victory=False):
        rate = pg.mixer.get_init()[0]
        # Three rising bell strikes and a sustained octave to finish.
        strikes = zip((0, .12, .24, .40), (523.25, 659.25, 784, 1046.5))
        if victory:
            strikes = [(0, 392), (.14, 523.25), (.28, 659.25), (.48, 880), (.72, 784),
                       (1, 261.63), (1, 659.25), (1, 1046.5), (1.22, 1568)]
        mix = [0.0] * round(rate * (2.8 if victory else 1.15))
        for start, freq in strikes:
            offset = round(rate * start)
            for i in range(min(len(mix) - offset, round(rate * 1.6))):
                t = i / rate
                angle = tau * freq * t
                bell = sin(angle) + .22 * sin(2 * angle) * exp(-12 * t)
                mix[offset + i] += bell * min(1, t * 250) * exp(-6 * t)
        pcm = array("h")
        for i, value in enumerate(mix):
            fade = min(1, (len(mix) - i) / (.05 * rate))
            pcm.extend([int((7600 if victory else 11800) * value * fade)] * self.channels_per_frame)
        return pg.mixer.Sound(buffer=pcm.tobytes())

    def continue_track(self, settings):
        # Let the current slice finish, then loop the full song even after
        # a checkpoint start. The gameplay percussion ends at the finish.
        if len(self.channels) > 1:
            self.channels.pop().stop()
        if self.data and self.channels and not self.channels[0].get_busy():
            channel = self.channels[0]
            channel.set_volume(settings["Music"] / 10)
            channel.play(pg.mixer.Sound(buffer=self.data[0].cast("B")), loops=-1)

    def make_crash(self):
        # Keep the impact audible on speakers that roll off bass below 100 Hz.
        rate = pg.mixer.get_init()[0]
        frames = round(rate * 0.38)
        rng = random.Random(42)
        pcm = array("h")
        for i in range(frames):
            t = i / rate
            phase = tau * (330 * t - 250 * t * t)
            impact = 0.46 * sin(phase) + 0.23 * sin(phase * 2.7)
            grit = 0.3 * rng.uniform(-1, 1) * exp(-7 * t)
            envelope = exp(-3 * t) * min(1, (frames - i) / (rate * 0.05))
            sample = int(32767 * envelope * (impact + grit))
            pcm.extend([sample] * self.channels_per_frame)
        return pg.mixer.Sound(buffer=pcm.tobytes())

    def make_countdown(self, duration):
        # One buffer keeps all three beeps in time. Leave a gap after
        # each short beep, then sustain the last beep until gameplay starts.
        rate = pg.mixer.get_init()[0]
        frames = round(rate * duration)
        pcm = array("h", [0]) * (frames * self.channels_per_frame)
        for beat in range(COUNTDOWN_BEATS):
            start = frames * beat // COUNTDOWN_BEATS
            length = frames - start if beat == COUNTDOWN_BEATS - 1 else round(rate * 0.20)
            for i in range(length):
                envelope = min(1, i / 180, (length - i) / (length * 0.45))
                angle = tau * 440 * i / rate
                sample = envelope * (0.18 * sin(angle) + 0.035 * sin(2 * angle))
                offset = (start + i) * self.channels_per_frame
                for channel in range(self.channels_per_frame):
                    pcm[offset + channel] = int(sample * 32767)
        return pg.mixer.Sound(buffer=pcm.tobytes())

    def stop_countdown(self):
        for name in ("countdown", "resume"):
            if name in self.effects:
                self.effects[name].stop()

    def spectrum(self,seconds):
        # A small Goertzel filter bank avoids a binary FFT dependency on WASM.
        if not self.data: return ()
        data=self.data[0]
        i=int(seconds*SR)%len(data)
        window=data[i:i+256].cast("B").cast("h").tolist()[::self.channels_per_frame]
        bands=[]
        for k in (1,2,3,4,5,6,8,10,14,18,24,32,48,70,100):
            coeff=2*cos(tau*k/256)
            prev=last=0.
            for sample in window:
                prev,last=last,sample+coeff*last-prev
            power=max(0,last*last+prev*prev-coeff*prev*last)
            bands.append(min(62,int(power**.25*.09)))
        return bands

    def preview(self, level, settings):
        self.end_preview()
        if not self.effects:
            return False
        try:
            song = pg.mixer.Sound(level.music)
        except (OSError, pg.error):
            logging.exception("Track preview unavailable")
            return False
        if self.channels:
            self.channels[0].pause()
        self.preview_channel = pg.mixer.Channel(1)
        self.preview_channel.set_volume(settings["Music"] / 10)
        self.preview_channel.play(song)
        return True

    def end_preview(self):
        if self.preview_channel is not None:
            self.preview_channel.stop()
            self.preview_channel = None
            if self.channels:
                self.channels[0].unpause()

    def stop(self):
        self.end_preview()
        for cue in ("clear", "victory"):
            if cue in self.effects:
                self.effects[cue].stop()
        for c in self.channels:
            c.stop()
        self.channels = []

    def play(self, lv, beat, settings, *, menu=False):
        self.stop()
        if not self.effects:
            return
        key = lv.music
        if menu or key != self.key or not self.data:
            try:
                song = pg.mixer.Sound(lv.music)
            except (OSError, pg.error):
                self.error = "Track unavailable"
                self.data = []
                self.key = None
                logging.exception(self.error)
                return
            self.error = ""
            if menu:
                # The menu needs only the decoded song, not gameplay stems.
                self.key = key
                self.data = []
                channel = pg.mixer.Channel(0)
                channel.set_volume(settings["Music"] / 10)
                channel.play(song, loops=-1)
                self.channels.append(channel)
                return
            raw = song.get_raw()
            del song
            samples = memoryview(raw).cast("h", (len(raw) // (2 * self.channels_per_frame), self.channels_per_frame))
            self.data = [samples]
            # Extra percussion follows the takeoffs and stays silent until Overdrive.
            stem=bytearray(len(raw))
            rng=random.Random(lv.index)
            hit=array("h")
            previous=rng.gauss(0,1)
            for i in range(4096):
                value=rng.gauss(0,1)
                v=int(6200*(value-previous)*exp(-45*i/SR))
                hit.extend([max(-32768,min(32767,v))]*self.channels_per_frame)
                previous=value
            block=hit.tobytes()
            for cue in lv.guides:
                start=round(lv.seconds(cue+.25)*SR)*2*self.channels_per_frame
                if start+len(block)<=len(stem):
                    stem[start:start+len(block)]=block
            self.data.append(memoryview(stem).cast("h",samples.shape))
            self.key = key
        first = round(SR * (lv.seconds(beat) + settings["Sync ms"] / 1000))
        for i, a in enumerate(self.data):
            sample=a[max(first,0):].cast("B")
            if first<0:
                sample=bytes(-first*2*self.channels_per_frame)+sample
            if not len(sample):
                continue
            c = pg.mixer.Channel(i)
            c.set_volume(0 if i else settings["Music"] / 10)
            c.play(pg.mixer.Sound(buffer=sample))
            self.channels.append(c)

    def effect(self, k, settings):
        if k in self.effects:
            s = self.effects[k]
            s.set_volume(settings["Effects"] / 10)
            if k == "death":
                self.crash_channel.play(s)
            else:
                s.play()

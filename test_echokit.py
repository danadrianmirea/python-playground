from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import echokit as kit


class EchoKitTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.save = Path(folder.name) / "player" / "best"
        self.enterContext(patch.object(kit, "SAVE", self.save))
        self.run = kit.Run()
        self.run.start()

    def test_growth_and_playback(self):
        r = self.run
        for n in range(1, 15):
            pattern = r.pattern.copy()
            self.assertEqual(len(pattern), n)
            for pad, gap in pattern:
                self.assertEqual(r.update(r.delay), pad)
            r.update(r.delay)
            self.assertEqual(r.state, "play")
            now = 0
            for pad, gap in pattern:
                now += gap
                r.hit(pad, now)
            self.assertEqual(r.state, "clear")
            r.update(r.delay)
            self.assertEqual(r.pattern[:-1], pattern)
        self.assertEqual(r.score, sum(15*n-5 for n in range(1, 15)))
        self.assertEqual(kit.Run().best, r.score)

    def test_pause_mistake_and_restart(self):
        r = self.run
        r.pause()
        r.update(5000)
        self.assertEqual(r.index, 0)
        r.pause()
        pad = r.update(750)
        r.update(550)
        r.hit(pad, 1000)
        r.update(950)
        r.update(750)
        r.update(600)
        r.update(550)
        r.hit(pad, 3200)
        r.hit(pad, 3800)
        self.assertEqual(r.state, "over")
        r.start()
        self.assertEqual((r.score, r.best), (0, 20))

    def test_damaged_record(self):
        self.save.parent.mkdir()
        self.save.write_text("invalid")
        self.assertEqual(kit.Run().best, 0)

    def test_kit(self):
        for name in kit.NAMES:
            with wave.open(str(kit.ASSETS / (name.lower()+".wav"))) as sample:
                self.assertEqual(sample.getframerate(), 48000)
                self.assertGreater(sample.getnframes(), 8000)

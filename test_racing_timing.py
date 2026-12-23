"""Run with python3 -m unittest test_racing_timing."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import racing_game as game


class RaceTimingTests(unittest.TestCase):
    def setUp(self):
        self.menu = game.RaceMenu(game.SINGLE)
        self.menu.values[2] = 3

    def race(self):
        with patch.object(game.random, "uniform", side_effect=lambda a, b: (a + b) / 2):
            race = game.Game(self.menu)
        race.last_frame_ms = 0
        race.held_keys[1] = game.pygame.K_UP
        return race

    def test_render_rates(self):
        reference = None
        for fps in (60, 15, 30, 75, 120, 144, 240):
            with self.subTest(fps=fps):
                race = self.race()
                for frame in range(1, 6 * fps + 1):
                    race.advance(frame * 1000 // fps)
                    if frame == 3 * fps:
                        self.assertEqual((race.countdown, race.race_steps), (0, 0))
                state = [(c.x, c.y, c.angle, c.speed, c.race_time) for c in race.cars]
                self.assertTrue(all(c.race_time == 3000 for c in race.cars))
                if reference is None:
                    reference = state
                self.assertEqual(state, reference)

    def test_pause_suspension_and_restart(self):
        race = self.race()
        for ms in range(100, 4100, 100):
            race.advance(ms)
        self.assertEqual(race.player.race_time, 1000)
        race.advance(24000)  # Browser stopped delivering frames.
        race.advance(24100, suspended=True)
        self.assertEqual(race.player.race_time, 1000)
        escape = game.pygame.event.Event(game.pygame.KEYDOWN, key=game.pygame.K_ESCAPE)
        race.handle_event(escape)
        race.advance(24200)
        with patch.object(game.pygame.time, "get_ticks", return_value=30000):
            race.handle_event(escape)
        race.advance(30100)
        self.assertEqual(race.player.race_time, 1100)
        race.handle_event(escape)
        race._select_pause_option(1)
        self.assertEqual((race.countdown, race.step_remainder, race.player.race_time),
                         (3 * game.FPS, 0, 0))

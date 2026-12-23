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

    def test_results_wait_for_last_driver(self):
        for mode in (game.SINGLE, game.RANDOM, game.CUP, game.RANDOM_CUP, game.TRIAL):
            menu = game.RandomMenu() if mode == game.RANDOM else game.RaceMenu(mode)
            menu.values[2] = 3
            for place in ([0] if mode == game.TRIAL else [0, 1, 3]):
                with self.subTest(mode=mode, place=place):
                    race = game.Game(menu)
                    race.countdown = 0
                    order = race.cars[1:]
                    order.insert(place, race.player)
                    times = []
                    for index, car in enumerate(order):
                        # Cross the finish line one driver per simulation step.
                        car.net_crossings = car.laps_completed = car.total_laps - 1
                        car.x, car.y = game.FINISH
                        car.x -= 1
                        car.angle = 0
                        car.speed = 4
                        race.update()
                        times.append(car.race_time)
                        self.assertEqual(race.finished_positions, order[:index + 1])
                        self.assertEqual(race.won or race.game_over, index == len(order) - 1)
                        if race.cup and index < len(order) - 1:
                            self.assertFalse(race.cup.results)
                    race.update()
                    self.assertEqual([car.race_time for car in order], times)
                    self.assertEqual(race.won, place == 0)
                    if race.cup:
                        self.assertEqual(race.cup.results, {c.name: [i] for i, c in enumerate(order)})

    def test_cup_results_before_standings(self):
        def key(code):
            return game.pygame.event.Event(game.pygame.KEYDOWN, key=code)

        def click(rect):
            return game.pygame.event.Event(game.pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)

        for mode in (game.CUP, game.RANDOM_CUP):
            with self.subTest(mode=mode):
                menu = game.RaceMenu(mode)
                menu.tracks = menu.tracks[:2]
                race = game.Game(menu)
                for index in range(2):
                    race.countdown = 0
                    for car in race.cars:
                        car.finished = True
                    race.update()
                    self.assertFalse(race.showing_standings)
                    buttons = race._overlay_buttons()
                    self.assertEqual([name for name, _ in buttons], ["CONTINUE"])
                    self.assertFalse(race.handle_event(key(game.pygame.K_ESCAPE)))
                    self.assertFalse(race.showing_standings)
                    event = click(buttons[0][1]) if index == 0 else key(game.pygame.K_RETURN)
                    self.assertFalse(race.handle_event(event))
                    self.assertTrue(race.showing_standings)
                    self.assertEqual(menu.values[0], index)
                    self.assertEqual(len(race.cup.results[race.player.name]), index + 1)
                    event = key(game.pygame.K_SPACE) if index == 0 else click(game.CONTINUE)
                    self.assertEqual(race.handle_event(event), index == 1)
                    if index == 0:
                        self.assertEqual(menu.values[0], 1)
                        self.assertEqual(race.countdown, 3 * game.FPS)

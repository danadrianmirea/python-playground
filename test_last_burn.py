import unittest

import pygame as pg

from last_burn import Flight, Game, V, GATE, OUT, SUN, SYSTEM_RADIUS, advance, forecast


class FlightTests(unittest.TestCase):
    def test_plan_and_fire(self):
        f = Flight()
        v = f.v.copy()
        f.burn(V(10, 0))
        f.burn(V(0, -20))
        f.tick()
        self.assertEqual(f.v, v)
        self.assertEqual(f.fuel, 95)
        f.toggle()
        self.assertEqual(f.v, v + V(10, -20))
        f.burn(V(200, 0))
        self.assertEqual(f.fuel, 0)
        self.assertEqual(f.v, v + V(105, -20))
        f.burn(V(10, 0))
        self.assertEqual(f.v, v + V(105, -20))

    def test_missed_exit_and_restart(self):
        game = Game(pg.Surface((1200, 760)))
        f = game.f
        f.p = SUN + V(SYSTEM_RADIUS - 2, 0)
        f.v = V(100, 0)
        path, outcome = forecast(f.p, f.v)
        self.assertEqual(outcome, 'Missed exit')
        f.toggle()
        game.update(.1)
        self.assertEqual(f.result, outcome)
        self.assertEqual(f.p, path[-1])
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_r))
        self.assertIsNone(game.f.result)
        self.assertTrue(game.f.paused)
        self.assertEqual(game.f.p, V())

    def test_direction(self):
        self.assertIsNone(advance(GATE, -OUT * 100)[2])
        self.assertEqual(advance(GATE, OUT * 100)[2], 'Escaped')

    def test_mouse_to_exit(self):
        game = Game(pg.Surface((1200, 760)))
        f = game.f
        self.assertNotEqual(forecast(f.p, f.v)[1], 'Escaped')
        start = game.controls()[2][0]
        for kind, pos in [(pg.MOUSEBUTTONDOWN, start), (pg.MOUSEMOTION, start-V(0,52)),
                          (pg.MOUSEBUTTONUP, start-V(0,52))]:
            game.event(pg.event.Event(kind, pos=pos, button=1))
        game.update(0)
        self.assertEqual(game.outcome, 'Escaped')
        f.toggle()
        for _ in range(24 * 120):
            f.tick()
        self.assertEqual(f.result, 'Escaped')
        self.assertEqual(f.p, game.path[-1])

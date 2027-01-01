import unittest

import pygame as pg

from last_burn import Flight, Game, V, GATE, OUT, SUN, SYSTEM_RADIUS, advance, forecast


class FlightTests(unittest.TestCase):
    def test_double_speed_preserves_trajectory(self):
        game = Game(pg.Surface((800, 540)))
        reference = Flight()
        for _ in range(60):
            game.update(1 / 60)
        for _ in range(240):
            reference.tick()
        self.assertEqual(game.f.p, reference.p)
        self.assertEqual(game.f.v, reference.v)

    def test_real_time_controls(self):
        for keys, delta in [((pg.K_s, pg.K_DOWN), (5,0)), ((pg.K_w, pg.K_UP), (-5,0)),
                            ((pg.K_a, pg.K_LEFT), (0,-5)), ((pg.K_d, pg.K_RIGHT), (0,5))]:
            for key in keys:
                game = Game(pg.Surface((800,540)))
                game.event(pg.event.Event(pg.KEYDOWN, key=key))
                self.assertEqual(game.f.v, V(95,0) + delta)
                game.update(.05)
                self.assertGreater(game.f.p.x, 0)
                self.assertEqual(game.f.fuel, 120)

    def test_brake_stops_without_reversing(self):
        game = Game(pg.Surface((800,540)))
        game.f.v = V(0,3)
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_w))
        self.assertEqual(game.f.v, V())
        self.assertEqual(game.f.fuel, 122)

    def test_fuel_limit(self):
        f = Flight()
        v = f.v.copy()
        f.burn(V(10, 0))
        f.burn(V(0, -20))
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
        game.update(.1)
        self.assertEqual(f.result, outcome)
        self.assertEqual(f.p, path[-1])
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_r))
        self.assertIsNone(game.f.result)
        self.assertEqual(game.f.p, V())
        game.update(.02)
        self.assertGreater(game.f.elapsed, 0)

    def test_direction(self):
        self.assertIsNone(advance(GATE, -OUT * 100)[2])
        self.assertEqual(advance(GATE, OUT * 100)[2], 'Escaped')

    def test_mouse_to_exit(self):
        game = Game(pg.Surface((1200, 760)))
        f = game.f
        self.assertNotEqual(forecast(f.p, f.v)[1], 'Escaped')
        start = game.controls()[1][0]
        for kind, pos in [(pg.MOUSEBUTTONDOWN, start), (pg.MOUSEMOTION, start-V(0,52)),
                          (pg.MOUSEBUTTONUP, start-V(0,52))]:
            game.event(pg.event.Event(kind, pos=pos, button=1))
        for _ in range(24):
            game.update(1/120)
        self.assertEqual(game.outcome, 'Escaped')
        for _ in range(24 * 120):
            f.tick()
        self.assertEqual(f.result, 'Escaped')
        self.assertEqual(f.p, game.path[-1])

    def test_campaign_routes(self):
        # Signed lateral taps in six-second intervals, including at launch.
        routes = [
            [-2], [-7,-3,0,3,2], [4,2,4,-4,-1,3], [-3,-2,-4,-4,-4],
            [8,-2,0,2,4], [-2,4,-2,-4,-3,1,1,-4], [-6,0,-2,3,2,2,-3],
            [-8,4,2,1,0,2,0,-1,-2], [0,-1,1,2,3,1,0,0,1,1,2,8],
            [4,-1,-2,-3,-1,-4,1,3,0,-1],
        ]
        game = Game(pg.Surface((1200,760)))
        for level, route in enumerate(routes):
            with self.subTest(level=level+1):
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_0+(level+1)%10))
                self.assertEqual(game.level, level)
                for tick in range(120*90):
                    if tick % 720 == 0 and tick//720 < len(route):
                        taps = route[tick//720]
                        for _ in range(abs(taps)):
                            game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_a if taps<0 else pg.K_d))
                    game.f.tick()
                    if game.f.result:
                        break
                self.assertEqual(game.f.result, 'Escaped')
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
                self.assertEqual(game.level, (level+1)%10)

    def test_thrust_repeat(self):
        for key in (pg.K_s, pg.K_LEFT):
            game = Game(pg.Surface((800, 540)))
            game.event(pg.event.Event(pg.KEYDOWN, key=key))
            game.update(.1)
            game.update(.1)
            self.assertEqual(game.f.fuel, 120)
            game.update(.05)
            game.update(.1)
            self.assertEqual(game.f.fuel, 110)
            game.event(pg.event.Event(pg.KEYUP, key=key))
            game.update(.1)
            self.assertEqual(game.f.fuel, 110)

    def test_pause_discards_thrust(self):
        game = Game(pg.Surface((800, 540)))
        def press(key):
            game.event(pg.event.Event(pg.KEYDOWN, key=key))

        press(pg.K_s)
        start = game.controls()[0][0]
        down = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=start)
        game.event(down)
        press(pg.K_SPACE)
        self.assertIsNone(game.drag)
        press(pg.K_LEFT)
        game.event(down)
        press(pg.K_m)
        game.update(.1)
        self.assertFalse(game.follow)
        self.assertEqual(game.f.elapsed, 0)
        self.assertEqual(game.f.fuel, 120)
        press(pg.K_SPACE)
        game.event(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=start-V(0,100)))
        for _ in range(4):
            game.update(.1)
        self.assertGreater(game.f.elapsed, 0)
        self.assertEqual(game.f.fuel, 120)

    def test_map_toggle(self):
        game = Game(pg.Surface((800, 540)))
        toggle = pg.event.Event(pg.KEYDOWN, key=pg.K_m)
        zoom = game.zoom
        game.event(toggle)
        game.update(.1)
        game.event(toggle)
        self.assertTrue(game.follow)
        self.assertEqual(game.zoom, zoom)
        self.assertEqual(game.cam, game.render_position() + V(168/zoom, 0))
        game.follow = False
        game.cam = V(16, 42)
        game.event(toggle)
        game.cam += V(5, 6)
        game.event(toggle)
        self.assertFalse(game.follow)
        self.assertEqual(game.cam, V(16, 42))

    def test_resume_refocuses_ship(self):
        game = Game(pg.Surface((800, 540)))
        space = pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE)
        for use_map in (False, True):
            game.event(space)
            if use_map:
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_m))
            game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=3, pos=(100,100)))
            game.event(pg.event.Event(pg.MOUSEMOTION, pos=(500,300)))
            self.assertFalse(game.follow)
            game.event(space)
            self.assertTrue(game.follow)
            self.assertIsNone(game.saved_view)
            self.assertIsNone(game.pan)
            self.assertEqual(game.zoom, .6)
            self.assertEqual(game.project(game.render_position()), V(232,270))

    def test_held_right_across_level_switch(self):
        from collections import defaultdict
        game = Game(pg.Surface((800, 540)))
        for key in (pg.K_RIGHT, pg.K_d):
            pressed = defaultdict(bool, {key: True})
            game.event(pg.event.Event(pg.KEYDOWN, key=key))
            for level in range(10):
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_0+level))
                game.sync_thrust(pressed)
                self.assertEqual(game.f.v, V(95, 5))
                for _ in range(3):
                    game.sync_thrust(pressed)
                    game.update(.1)
                self.assertEqual(game.f.fuel, game.system.fuel-10)
            # Even without a release event, repeats stop.
            game.sync_thrust(defaultdict(bool))
            self.assertFalse(game.held_keys)

    def test_keyboard_poll_does_not_queue_paused_keys(self):
        from collections import defaultdict
        game = Game(pg.Surface((800, 540)))
        space = pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE)
        pressed = defaultdict(bool, {pg.K_RIGHT: True})
        game.sync_thrust(pressed)
        game.event(space)
        pressed[pg.K_d] = True
        game.sync_thrust(pressed)
        game.event(space)
        game.sync_thrust(pressed)
        self.assertEqual(game.f.v, V(95, 5))
        game.sync_thrust(defaultdict(bool))
        game.sync_thrust(pressed)
        self.assertGreater(game.f.v.y, 5)

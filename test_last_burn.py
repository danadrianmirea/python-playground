import unittest

import pygame as pg

from last_burn import Flight, Game, V, GATE, OUT, SUN, SYSTEM_RADIUS, advance, forecast


def tutorial(screen):
    game = Game(screen)
    game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
    return game


class FlightTests(unittest.TestCase):
    def test_double_speed_preserves_trajectory(self):
        game = tutorial(pg.Surface((800, 540)))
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
                game = tutorial(pg.Surface((800,540)))
                game.event(pg.event.Event(pg.KEYDOWN, key=key))
                self.assertEqual(game.f.v, V(95,0))
                game.update(.05)
                reference = Flight()
                for _ in range(12):
                    reference.tick()
                self.assertLess((game.f.v-reference.v-V(delta)*.4).length(), .02)
                self.assertAlmostEqual(game.f.fuel, 124.4)

    def test_brake_stops_without_reversing(self):
        game = tutorial(pg.Surface((800,540)))
        game.f.v = V(0,.04)
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_w))
        game.apply_controls()
        self.assertEqual(game.f.v, V())
        self.assertAlmostEqual(game.f.fuel, 125-.012)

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
        game = tutorial(pg.Surface((1200, 760)))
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
        game = tutorial(pg.Surface((1200, 760)))
        f = game.f
        self.assertNotEqual(forecast(f.p, f.v)[1], 'Escaped')
        # Ship points right. Fire its starboard nozzle for a quarter second.
        start = game.project(f.p)+V(0,60)
        game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, pos=start, button=1))
        for _ in range(30):
            game.update(1/120)
        game.event(pg.event.Event(pg.MOUSEBUTTONUP, pos=start, button=1))
        self.assertAlmostEqual(f.fuel, 122)
        for _ in range(24):
            game.update(1/120)
        self.assertEqual(game.outcome, 'Escaped')
        for _ in range(24 * 120):
            f.tick()
        self.assertEqual(f.result, 'Escaped')
        self.assertEqual(f.p, game.path[-1])

    def test_campaign_routes(self):
        # Signed lateral hold durations in physics ticks (240 per real second), every 3 real seconds.
        routes = [
            [-60,0,-60,-60], [-215,-120,-60,60,30], [30,-30,-60,0,-90,-120],
            [-228,30,120,-120,0,60], [30,120,-90,-120,60,-30], [-90,120,0,-30,-60,90,90,-120],
        ]
        game = tutorial(pg.Surface((1200,760)))
        for level, route in enumerate(routes):
            with self.subTest(level=level+1):
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_0+(level+1)%10))
                self.assertEqual(game.level, level)
                for tick in range(120*90):
                    if tick//720 < len(route):
                        hold = route[tick//720]
                        key = pg.K_a if hold < 0 else pg.K_d
                        if tick % 720 == 0 and hold:
                            game.event(pg.event.Event(pg.KEYDOWN, key=key))
                        if tick % 720 == abs(hold):
                            game.event(pg.event.Event(pg.KEYUP, key=key))
                    game.apply_controls()
                    game.f.tick()
                    if game.f.result:
                        break
                self.assertEqual(game.f.result, 'Escaped')
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN))
                if level == 5:
                    self.assertTrue(game.in_menu)
                else:
                    self.assertEqual(game.level, level+1)

    def test_continuous_thrust(self):
        velocities = []
        for fps in (30,60,120,144,165,240):
            game = tutorial(pg.Surface((800,540)))
            for key in (pg.K_s, pg.K_DOWN):
                game.event(pg.event.Event(pg.KEYDOWN, key=key))
            for frame in range(fps):
                game.update(1/fps)
                self.assertEqual(game.f.elapsed, 240*(frame+1)//fps)
                self.assertAlmostEqual(game.f.fuel, 125-.05*game.f.elapsed)
            velocities.append(game.f.v.copy())
            for key in (pg.K_s, pg.K_DOWN):
                game.event(pg.event.Event(pg.KEYUP, key=key))
            game.update(.1)
            self.assertAlmostEqual(game.f.fuel, 113)
        self.assertEqual(velocities, [velocities[0]]*len(velocities))

    def test_pause_discards_thrust(self):
        game = tutorial(pg.Surface((800, 540)))
        def press(key):
            game.event(pg.event.Event(pg.KEYDOWN, key=key))

        press(pg.K_s)
        start = game.project(game.f.p)-V(60,0)
        down = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=start)
        game.event(down)
        press(pg.K_SPACE)
        self.assertIsNone(game.mouse_nozzle)
        press(pg.K_LEFT)
        game.event(down)
        press(pg.K_m)
        game.update(.1)
        self.assertFalse(game.follow)
        self.assertEqual(game.f.elapsed, 0)
        self.assertEqual(game.f.fuel, 125)
        press(pg.K_SPACE)
        game.event(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=start-V(0,100)))
        for _ in range(4):
            game.update(.1)
        self.assertGreater(game.f.elapsed, 0)
        self.assertEqual(game.f.fuel, 125)

    def test_map_toggle(self):
        game = tutorial(pg.Surface((800, 540)))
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
        game = tutorial(pg.Surface((800, 540)))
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
        game = tutorial(pg.Surface((800, 540)))
        for key in (pg.K_RIGHT, pg.K_d):
            pressed = defaultdict(bool, {key: True})
            game.event(pg.event.Event(pg.KEYDOWN, key=key))
            for level in range(1,7):
                game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_0+level))
                game.sync_thrust(pressed)
                self.assertEqual(game.f.v, V(95, 0))
                for _ in range(3):
                    game.sync_thrust(pressed)
                    game.update(.1)
                self.assertAlmostEqual(game.f.fuel, game.system.fuel-3.6)
                self.assertGreater(game.f.v.y, 0)
            # Even without a release event, thrust stops.
            game.sync_thrust(defaultdict(bool))
            self.assertFalse(game.held_keys)

    def test_keyboard_poll_does_not_queue_paused_keys(self):
        from collections import defaultdict
        game = tutorial(pg.Surface((800, 540)))
        space = pg.event.Event(pg.KEYDOWN, key=pg.K_SPACE)
        pressed = defaultdict(bool, {pg.K_RIGHT: True})
        game.sync_thrust(pressed)
        game.event(space)
        pressed[pg.K_d] = True
        game.sync_thrust(pressed)
        game.event(space)
        game.sync_thrust(pressed)
        self.assertEqual(game.f.v, V(95, 0))
        game.sync_thrust(defaultdict(bool))
        game.sync_thrust(pressed)
        game.update(.05)
        self.assertGreater(game.f.v.y, 0)

    def test_tutorial_only_menu(self):
        game = Game(pg.Surface((1200, 760)))
        game.update(.1)
        self.assertTrue(game.in_menu)
        self.assertEqual(game.f.elapsed, 0)
        game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=game.tutorial_button().center))
        self.assertFalse(game.in_menu)
        for key in (pg.K_7, pg.K_8, pg.K_9, pg.K_0):
            game.event(pg.event.Event(pg.KEYDOWN, key=key))
            self.assertEqual(game.level, 0)
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE))
        self.assertTrue(game.in_menu)

    def test_burn_warning_and_empty_tank(self):
        game = tutorial(pg.Surface((800, 540)))
        cues = []
        game.cue = lambda name, *args: cues.append(name)
        game.f.fuel = game.system.fuel * .2 + 5
        game.burn(V(5,0))
        game.burn(V(0, 100))
        game.burn(V(5,0))
        self.assertEqual(cues, ['warning'])

    def test_end_cues_once(self):
        for p, v, expected in [(SUN,V(), 'impact'), (GATE,OUT, 'escape'),
                               (SUN+V(SYSTEM_RADIUS+1,0),V(), 'miss')]:
            game = tutorial(pg.Surface((800,540)))
            cues = []
            game.cue = cues.append
            game.f.p, game.f.v = p, v
            for _ in range(5):
                game.update(.05)
            self.assertEqual(cues, [expected])

    def test_quick_tap_and_opposing_keys(self):
        game = tutorial(pg.Surface((800, 540)))
        for kind in (pg.KEYDOWN, pg.KEYUP):
            game.event(pg.event.Event(kind, key=pg.K_s))
        game.update(.05)
        self.assertAlmostEqual(game.f.fuel, 124.95)
        for key in (pg.K_a, pg.K_RIGHT):
            game.event(pg.event.Event(pg.KEYDOWN, key=key))
        game.update(.1)
        self.assertAlmostEqual(game.f.fuel, 124.95)

    def test_continuous_low_fuel(self):
        game = tutorial(pg.Surface((800, 540)))
        game.f.fuel = 28
        cues = []
        game.cue = cues.append
        game.event(pg.event.Event(pg.KEYDOWN, key=pg.K_s))
        for _ in range(120):
            game.apply_controls()
        self.assertEqual(cues, ['warning'])
        self.assertAlmostEqual(game.f.fuel, 22)

    def test_irregular_frames_match_fixed_steps(self):
        for intervals in ([1/60]*60, [1/144]*144, [.25,.1,.04,.11]*2):
            game = tutorial(pg.Surface((800,540)))
            game.reset(5)
            reference = Flight(game.system)
            for _ in range(240):
                reference.tick()
            for dt in intervals:
                game.update(dt)
            self.assertEqual(game.f.elapsed, 240)
            self.assertEqual(game.f.p, reference.p)
            self.assertEqual(game.f.v, reference.v)

    def test_refresh_rate_change(self):
        from unittest.mock import patch
        from last_burn import FramePacer
        with patch('last_burn.monitor_hz', side_effect=[60,144]), \
             patch('last_burn.time.perf_counter', side_effect=[0, 1/60, 1.1, 1.1+1/144]):
            pacer = FramePacer(None)
            pacer.wait()
            self.assertAlmostEqual(pacer.deadline, 1/60)
            pacer.wait()
            self.assertEqual(pacer.hz, 144)
            pacer.wait()
            self.assertAlmostEqual(pacer.deadline, 1.1+1/144)

    def test_mouse_selects_exhaust_side_relative_to_heading(self):
        for heading in (0, 37, 90, 182, -65):
            for angle in (0, 90, 180, -90):
                game = tutorial(pg.Surface((800,540)))
                game.f.v = V(95,0).rotate(heading)
                start = game.f.v.copy()
                nozzle = V(1,0).rotate(heading+angle)
                point = game.project(game.f.p) + nozzle.rotate(35)*65
                game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=point))
                self.assertEqual(game.mouse_nozzle, angle)
                game.apply_controls()
                self.assertEqual((game.f.v-start).normalize(), -nozzle)
                game.event(pg.event.Event(pg.MOUSEMOTION, pos=(5,5)))
                self.assertEqual(game.mouse_nozzle, angle)
                self.assertTrue(game.follow)
                game.event(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=(5,5)))
                self.assertFalse(game.apply_controls())

    def test_mouse_outside_ship_pans_and_focus_loss_stops_thrust(self):
        game = tutorial(pg.Surface((800,540)))
        point = game.project(game.f.p)
        game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=point+V(140,0)))
        game.event(pg.event.Event(pg.MOUSEMOTION, pos=point+V(160,0)))
        self.assertFalse(game.follow)
        self.assertFalse(game.apply_controls())
        game.event(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=point))
        game.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=point-V(60,0)))
        self.assertTrue(game.apply_controls())
        game.event(pg.event.Event(pg.WINDOWFOCUSLOST))
        self.assertFalse(game.apply_controls())

    def test_click_to_retry(self):
        game = tutorial(pg.Surface((800, 540)))
        game.reset(3)
        click = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(290,270))
        for result in ('Impact', 'Missed exit'):
            game.f.result = result
            game.event(click)
            self.assertEqual(game.level, 3)
            self.assertIsNone(game.f.result)
            self.assertIsNone(game.mouse_nozzle)
            self.assertIsNone(game.pan)
        game.f.result = 'Escaped'
        game.event(click)
        self.assertEqual(game.f.result, 'Escaped')

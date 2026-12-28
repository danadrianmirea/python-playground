"""Regression routes for the campaign, plus headless menu and storage checks."""

import os
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from beat_runner_game.levels import TRACKS, campaign, Item
from beat_runner_game.gameplay import Run, PracticePoint
from beat_runner_game.score import TAKEOFFS


class CampaignTest(unittest.TestCase):
    def test_campaign_order(self):
        names = [track[0] for track in TRACKS]
        tempos = [track[1] for track in TRACKS]
        self.assertEqual(len(set(names)), 20)
        self.assertEqual((names[0], names[-1]), ("Voltage", "Singularity"))
        self.assertEqual((tempos[0], tempos[-1]), (130, 165))
        self.assertTrue(all(1 <= b - a <= 2 for a, b in zip(tempos, tempos[1:])))
        self.assertEqual(len({campaign(i).music for i in range(20)}), 20)

    def test_routes(self):
        self.check_routes(retry=False)

    def test_checkpoint_routes(self):
        self.check_routes(retry=True)

    def check_routes(self, retry):
        for i in range(len(TRACKS)):
            lv = campaign(i)
            r = Run(lv)
            schedule = [(4, 0.02), (170, 0.02)]
            for n, c in enumerate(TRACKS[i][-1].replace(" ", "")):
                start = 8 + 8 * n
                taps = (1.8, 3.8) if c == "S" else TAKEOFFS[c]
                for a in taps:
                    schedule.append(
                        (start + a, dict(N=0.79, O=0.65, S=0.199).get(c, 0.02))
                    )
            schedule.sort(reverse=True)
            boundary = 8
            while r.b < lv.length:
                if retry and r.b >= boundary - 0.001 and boundary < lv.length:
                    point = PracticePoint.capture(r, boundary)
                    r = point.resume(lv)
                    self.assertTrue(r.grounded)
                    self.assertEqual((r.y, r.v, r.form, r.gravity), (0, 0, "runner", 1))
                    self.assertEqual(r.b, boundary - 2)
                    self.assertFalse(r.held)
                    self.assertGreaterEqual(min(r.targets), boundary)
                    # No input at all during the two-beat runway.
                    while r.b < boundary - 0.001:
                        r.step()
                        self.assertFalse(r.dead, (lv.name, boundary))
                    boundary += 8
                while schedule and r.b >= sum(schedule[-1]) - 0.001:
                    schedule.pop()
                r.action(bool(schedule and r.b >= schedule[-1][0] - 0.001))
                r.step()
                if r.dead:
                    self.fail((lv.name, r.b))
            self.assertEqual((r.gems, r.accuracy), (3, 100), lv.name)

    def test_crash_survives_music_restart_and_pause(self):
        import pygame as p
        from beat_runner_game.audio import Sound, SR

        with patch.dict(os.environ, SDL_AUDIODRIVER="dummy"):
            p.mixer.init(SR, -16, 2)
            try:
                player = Sound()
                settings = {"Music": 7, "Effects": 8, "Sync ms": 0}
                level = campaign(0)
                player.play(level, 0, settings)
                for _ in range(p.mixer.get_num_channels()):
                    player.effects["jump"].play(loops=-1)
                player.stop()
                player.effect("death", settings)
                player.play(level, 0, settings)
                player.stop()
                crash = player.effects["death"]
                self.assertEqual(crash.get_num_channels(), 1)
                # Check the final third still has energy above the bass range.
                import numpy as np
                samples = p.sndarray.array(crash)[:, 0].astype(float)
                tail = samples[len(samples) * 2 // 3:]
                spectrum = np.fft.rfft(tail)
                spectrum[np.fft.rfftfreq(len(tail), 1 / SR) < 300] = 0
                self.assertGreater(np.std(np.fft.irfft(spectrum)), 500)
                p.time.wait(300)
                self.assertEqual(crash.get_num_channels(), 1)
                p.time.wait(150)
                self.assertEqual(crash.get_num_channels(), 0)
            finally:
                p.mixer.quit()

    def test_music(self):
        from unittest.mock import patch
        import pygame as p
        import numpy as np
        from beat_runner_game.audio import Sound, SR

        with patch.dict(os.environ, SDL_AUDIODRIVER="dummy"):
            p.mixer.init(SR, -16, 2)
            try:
                player = Sound()
                player.play(campaign(0), 0, {"Music": 7}, menu=True)
                self.assertFalse(player.data)
                self.assertTrue(player.channels[0].get_busy())
                for i in range(len(TRACKS)):
                    lv = campaign(i)
                    self.assertTrue(Path(lv.music).is_file())
                    self.assertGreaterEqual(len(lv.guides), 85)
                    player.play(lv, 0, {"Music": 7, "Sync ms": 0})
                    self.assertFalse(player.error)
                    data = np.asarray(player.data[0])
                    self.assertEqual(data.shape, (round(lv.seconds(lv.length) * SR), 2))
                    self.assertGreater(np.std(data[::80, 0]), 3000)
                    self.assertGreater(np.std(data[::80, 0] - data[::80, 1]), 200)
                    player.play(lv, 80, {"Music": 7, "Sync ms": -50})
                    length = player.channels[0].get_sound().get_length()
                    self.assertAlmostEqual(
                        length, lv.seconds(lv.length) - lv.seconds(80) + 0.05, places=3
                    )
            finally:
                p.mixer.quit()

    def test_missed_jump(self):
        r = Run(campaign(0))
        while r.b < 10 and not r.dead:
            r.step()
        self.assertTrue(r.dead)

    def test_menu_preload(self):
        import asyncio
        from contextlib import asynccontextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock
        from beat_runner_game import game

        async def check(root):
            calls = []
            paths = [root / f"{i}.ogg" for i in range(len(TRACKS))]

            @asynccontextmanager
            async def fetch(name, mode):
                calls.append(name)
                await asyncio.sleep(0)
                if len(calls) == 1:
                    raise OSError("offline")
                with open(campaign(0).music, mode) as stream:
                    yield stream

            g = game.Game.__new__(game.Game)
            g.audio = Mock()
            g.downloads = {}
            g.loading = None
            with patch.object(game, "WEB", True), patch.object(
                game, "platform", SimpleNamespace(fopen=fetch), create=True
            ), patch.object(game, "music_path", side_effect=paths.__getitem__):
                # A legacy profile must never suppress either preload path.
                g.settings = {"Low power": 1, "Motion": 1}
                g.menu("Main menu")
                await g.downloads[paths[1]]
                self.assertEqual(list(g.downloads), [paths[2]])
                g.mode = "Campaign"
                g.menu("Tracks")
                await g.downloads[paths[2]]
                await g.downloads[paths[1]]  # retry the earlier failure
                g.mode = "Practice"
                g.menu("Tracks")
                await g.downloads[paths[3]]
                g.menu("Settings")
                await g.downloads[paths[4]]
                g.menu("Playing")
                await g.downloads[paths[5]]
                self.assertFalse(g.downloads)
                g.prefetch_next(7)
                await g.downloads[paths[8]]
                self.assertFalse(g.downloads)
                g.menu("Paused")
                g.menu("Settings")
                self.assertEqual(list(g.downloads), [paths[6]])
                g.menu("Paused")
                await g.downloads[paths[6]]
                self.assertFalse(g.downloads)
                g.menu("Results")
                self.assertFalse(g.downloads)
                g.menu("Main menu")
                while g.downloads:
                    self.assertEqual(len(g.downloads), 1)
                    await next(iter(g.downloads.values()))
                expected = [1, 2, 1, 3, 4, 5, 8, 6, 7, *range(9, len(TRACKS))]
                self.assertEqual(calls, [paths[i].name for i in expected])
                g.menu("Main menu")
                self.assertFalse(g.downloads)

        with TemporaryDirectory() as d:
            asyncio.run(check(Path(d)))

    def test_web_track_cache(self):
        import asyncio
        from contextlib import asynccontextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock
        from beat_runner_game import game

        async def check():
            with TemporaryDirectory() as d:
                path = Path(d) / "11.ogg"
                track = campaign(1)
                following = campaign(2)
                following.music = str(Path(d) / "12.ogg")
                source = Path(track.music)
                track.music = str(path)
                calls = []

                @asynccontextmanager
                async def fetch(name, mode):
                    calls.append(name)
                    if len(calls) == 1:
                        raise OSError("offline")
                    with source.open(mode) as stream:
                        yield stream

                g = game.Game.__new__(game.Game)
                g.audio = Mock()
                g.settings = {}
                g.mode = "Practice"
                g.page = "Tracks"
                g.menu_tracks = iter(())  # isolate foreground requests
                g.launch = Mock()
                g.downloads = {}
                g.loading = None
                browser = SimpleNamespace(fopen=fetch)
                with patch.object(game, "WEB", True), patch.object(
                    game, "platform", browser, create=True
                ), patch.object(game, "campaign", side_effect={1: track, 2: following}.__getitem__), patch.object(
                    game, "music_path", return_value=Path(following.music)
                ):
                    g.request_track(1)
                    await g.loading
                    self.assertTrue(g.load_error)
                    self.assertFalse(path.exists())
                    g.request_track(1, preview=True)
                    await g.loading
                    self.assertEqual(g.preview, 1)
                    g.request_track(1)
                    g.launch.assert_called_once_with("Practice", track)
                    self.assertEqual(calls, [path.name, path.name])
                    self.assertIsNone(g.loading)
                    pending = g.downloads[Path(following.music)]
                    g.request_track(2, preview=True)
                    self.assertIs(g.loading, pending)
                    await pending
                    self.assertEqual(g.preview, 2)
                    self.assertEqual(calls.count("12.ogg"), 1)
                    self.assertFalse(g.downloads)
                    g.prefetch_next(len(TRACKS) - 1)
                    self.assertFalse(g.downloads)

        asyncio.run(check())

    def test_frame_rates(self):
        with patch.dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"), TemporaryDirectory() as d:
            import pygame as p
            from beat_runner_game.game import Game

            g = Game(Path(d))
            try:
                for hz in (30, 60, 144, 240):
                    g.launch("Campaign", campaign(0))
                    origin = g.anchor
                    with patch("beat_runner_game.game.perf_counter") as clock:
                        for frame in range(1, hz + 1):
                            clock.return_value = origin + frame / hz
                            g.update(1 / hz)
                    self.assertAlmostEqual(g.run.b, g.level.bpm / 60, delta=0.005)
            finally:
                p.quit()

    def test_fullscreen_reuses_window(self):
        from unittest.mock import Mock
        import pygame as p
        from beat_runner_game.game import Game

        g = Game.__new__(Game)
        g.settings = {"Fullscreen": 0}
        g.save = Mock()
        g.loading = None
        g.desktop_window = window = Mock()
        with patch.object(p.display, "set_mode") as create, patch.object(
            p.display, "get_desktop_sizes", return_value=[(1920, 1080)]
        ):
            for _ in range(10):
                g.event(p.event.Event(p.KEYDOWN, key=p.K_F11))
                g.adjust("Fullscreen", 1)
            create.assert_not_called()
            self.assertIs(g.desktop_window, window)
            self.assertEqual(window.set_fullscreen.call_count, 10)
            self.assertEqual(window.set_windowed.call_count, 10)

    def test_voltage_scrolling_pit(self):
        from types import SimpleNamespace
        from beat_runner_game import rendering

        rendering.p.font.init()
        self.addCleanup(rendering.p.font.quit)
        run = Run(campaign(0))
        game = SimpleNamespace(
            run=run, settings={"Motion": False}, accent=rendering.CYAN, page="Paused"
        )
        self.addCleanup(rendering.set_resolution, rendering.CANVAS)
        for size in (rendering.CANVAS, (960, 540)):
            rendering.set_resolution(size)
            surface = rendering.p.Surface(size)
            # Voltage's first orb pit ends at beat 18.55. The rail and
            # jump marker must reappear immediately behind its moving edge.
            for frame in range(120):
                run.b = 18.8 + frame / 80
                rendering.world(game, surface)
                edge = rendering.X + run.lv.span(run.b, 18.55)
                rail = rendering.point((max(5, edge + 6), rendering.Y + 15))
                self.assertEqual(surface.get_at(rail)[:3], rendering.CYAN, (size, run.b))
                if edge > 10:
                    gap = rendering.point((edge - 6, rendering.Y + 15))
                    self.assertEqual(surface.get_at(gap)[:3], rendering.INK)
                marker = rendering.point((rendering.X + run.lv.span(run.b, 20), rendering.Y + 42))
                self.assertEqual(surface.get_at(marker)[:3], rendering.GOLD)

    def test_scrolling_marker(self):
        from types import SimpleNamespace
        from beat_runner_game import rendering

        level = campaign(0)
        level.items = []
        level.speeds = []
        run = Run(level)
        run.targets = {10}
        game = SimpleNamespace(run=run, settings={"Motion": False},
                               accent=rendering.CYAN, page="Paused")
        self.addCleanup(rendering.set_resolution, rendering.CANVAS)
        for size in (rendering.CANVAS, (960, 540)):
            rendering.set_resolution(size)
            surface = rendering.p.Surface(size)
            for x in (100, 4, -2, -10):
                run.b = 10 + (rendering.X - x) / 175
                rendering.world(game, surface)
                point = rendering.point((max(0, x), rendering.Y + 42))
                self.assertEqual(surface.get_at(point)[:3] == rendering.GOLD, x > -7)

    def test_ui(self):
        from unittest.mock import patch

        with patch.dict(
            os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"
        ), TemporaryDirectory() as d:
            import pygame as p
            from beat_runner_game.game import Game

            g = Game(Path(d))

            def button_position(index):
                viewport = g.viewport()
                x, y = g.buttons[index].center
                return (
                    viewport.x + round(x * viewport.w / 1920),
                    viewport.y + round(y * viewport.h / 1080),
                )

            def key(k):
                g.event(p.event.Event(p.KEYDOWN, key=k))
                g.draw()

            try:
                self.assertEqual(g.s.get_size(), (1920, 1080))
                self.assertEqual(Game.window_size((2560, 1440)), (1920, 1080))
                for desktop in ((1920, 1080), (1366, 768), (1280, 720), (1024, 768)):
                    w, h = Game.window_size(desktop)
                    self.assertLessEqual(w, desktop[0])
                    self.assertLess(h, desktop[1])
                    self.assertEqual(w * 9, h * 16)
                for size in (
                    (1920, 1080),
                    (1920, 1011),
                    (1280, 720),
                    (1024, 768),
                    (1440, 720),
                    (960, 540),
                ):
                    g.window = p.display.set_mode(size, p.RESIZABLE)
                    g.draw()
                    g.present()
                    rect = g.viewport()
                    self.assertEqual(rect.center, g.window.get_rect().center)
                    if size[0] * 9 == size[1] * 16:
                        self.assertEqual(rect.size, size)
                    for i in [3, 1, 0]:
                        g.event(p.event.Event(p.MOUSEMOTION, pos=button_position(i)))
                        self.assertEqual(g.choice, i)
                self.assertEqual(g.audio.key, campaign(0).music)
                self.assertTrue(g.audio.channels[0].get_busy())
                channel = g.audio.channels[0]
                song = channel.get_sound()
                key(p.K_DOWN)
                key(p.K_RETURN)
                self.assertEqual(g.mode, "Practice")
                self.assertIs(channel.get_sound(), song)
                key(p.K_ESCAPE)
                key(p.K_RETURN)
                self.assertIs(channel.get_sound(), song)
                key(p.K_RIGHT)
                self.assertEqual((g.choice, g.page_start), (10, 10))
                g.event(p.event.Event(p.MOUSEMOTION, pos=button_position(-1)))
                self.assertEqual(g.choice, 19)
                key(p.K_DOWN)
                self.assertEqual(g.page_start, 0)
                key(p.K_p)
                self.assertEqual(g.preview, 0)
                key(p.K_DOWN)
                g.update(0.01)
                self.assertIsNone(g.preview)
                self.assertIs(channel.get_sound(), song)
                self.assertTrue(channel.get_busy())
                key(p.K_RETURN)
                self.assertEqual(g.page, "Tracks")
                key(p.K_UP)
                key(p.K_RETURN)
                self.assertEqual(g.page, "Playing")
                self.assertIsNot(channel.get_sound(), song)
                key(p.K_ESCAPE)
                self.assertEqual(g.page, "Paused")
                with patch.object(g.audio, "effect", wraps=g.audio.effect) as effect:
                    key(p.K_RETURN)
                    effect.assert_called_once_with("resume", g.settings)
                self.assertAlmostEqual(g.audio.effects["resume"].get_length(), 1.5)
                g.update(1.0)
                self.assertEqual(g.page, "Countdown")
                g.update(0.5)
                self.assertEqual(g.page, "Playing")
                key(p.K_r)
                self.assertEqual(g.attempt, 2)
                for beat in (8, 16):
                    g.run.b = beat
                    g.anchor -= 0.01
                    g.update(0.01)
                self.assertEqual(g.checkpoint.beat, 16)
                key(p.K_ESCAPE)
                self.assertEqual(g.choices()[1], "Retry checkpoint")
                key(p.K_DOWN)
                key(p.K_RETURN)
                self.assertEqual(g.page, "Countdown")
                g.update(1.0)
                g.run.dead = True
                g.finish()
                self.assertEqual(g.choices()[0], "Retry checkpoint")
                key(p.K_SPACE)
                self.assertEqual((g.page, g.run.b), ("Countdown", 14))
                g.update(1.0)
                self.assertEqual(g.mode, "Campaign")
                song = g.audio.channels[0].get_sound()
                g.run.b = 176
                with patch.object(g.audio, "effect", wraps=g.audio.effect) as effect:
                    g.update(0.01)
                    effect.assert_any_call("clear", g.settings)
                self.assertEqual(len(g.audio.channels), 1)
                self.assertIs(g.audio.channels[0].get_sound(), song)
                g.audio.channels[0].stop()  # Simulate reaching the end of the song.
                g.update(0.01)
                self.assertTrue(g.audio.channels[0].get_busy())
                self.assertEqual(len(g.audio.channels[0].get_sound().get_raw()),
                                 g.audio.data[0].nbytes)
                g.draw()
                self.assertEqual(g.cleared, 1)
                self.assertEqual(g.choices()[g.choice], "Next track")
                key(p.K_SPACE)
                self.assertEqual((g.mode, g.level.index), ("Campaign", 1))
                self.assertIsNone(g.checkpoint)
                g = Game(Path(d))
                self.assertEqual(g.cleared, 1)
                self.assertTrue(g.record("3")["clear"])
                g.profile["records"]["0"] = {"clear": True}
                self.assertEqual(g.cleared, 1)
                g.mode = "Practice"
                g.menu("Tracks", 19)
                g.draw()
                g.event(
                    p.event.Event(p.MOUSEBUTTONDOWN, button=1, pos=button_position(-1))
                )
                self.assertEqual(g.level.name, "Singularity")
                self.assertEqual(g.key, "Practice-9")
                g.run.b = g.level.length
                g.finish()
                self.assertNotIn("Next track", g.choices())
                self.assertIn("Restart level", g.choices())
                g.launch("Campaign", campaign(len(TRACKS) - 1))
                g.run.b = 16
                g.advance_section()
                g.run.b = g.level.length
                with patch.object(g.audio, "effect") as effect:
                    g.finish()
                    effect.assert_called_once_with("victory", g.settings)
                self.assertTrue(g.record(g.key)["clear"])
                self.assertEqual(g.choices(), ["Main menu"])
                key(p.K_r)
                self.assertEqual(g.page, "Victory")
                g.draw()
                self.assertEqual(len(g.buttons), 1)
                g.event(p.event.Event(p.MOUSEBUTTONDOWN, button=1, pos=button_position(0)))
                self.assertEqual(g.page, "Main menu")
                g = Game(Path(d))
                self.assertEqual(g.cleared, 2)
                g.launch("Practice", campaign(1))
                g.run.b = 16
                g.advance_section()
                g.run.b = g.level.length
                g.finish()
                self.assertEqual(g.choices()[:2], ["Next track", "Retry checkpoint"])
                key(p.K_SPACE)
                self.assertEqual((g.mode, g.level.index), ("Practice", 2))
                self.assertIsNone(g.checkpoint)
                self.assertEqual(g.cleared, 2)
                g.launch("Practice", campaign(0))
                g.run.b = 8
                g.advance_section()
                self.assertIsNone(g.checkpoint)
                g.run.b = 16
                g.advance_section()
                g.run.action(True)
                g.run.step()
                self.assertFalse(g.run.grounded)
                key(p.K_ESCAPE)
                key(p.K_DOWN)
                with patch.object(g.audio, "effect", wraps=g.audio.effect) as effect:
                    key(p.K_RETURN)
                    self.assertEqual(g.page, "Countdown")
                    for frame in range(99):
                        self.assertEqual(g.ready_count(g.timer), 3 - frame * 3 // 100)
                        if frame in (0, 34, 67):
                            g.draw()
                        g.update(0.01)
                    effect.assert_called_once_with("countdown", g.settings)
                    sound = g.audio.effects["countdown"]
                    self.assertAlmostEqual(sound.get_length(), 1.0, places=4)
                    samples = memoryview(sound.get_raw()).cast("h")
                    rate, _, channels = p.mixer.get_init()
                    samples = samples[::channels]
                    for beat in range(3):
                        start = rate * beat // 3
                        self.assertTrue(any(samples[start : start + rate // 100]))
                        if beat < 2:
                            end = rate * (beat + 1) // 3
                            self.assertFalse(any(samples[start + rate // 5 : end]))
                    self.assertTrue(any(samples[-rate // 100:]))
                key(p.K_SPACE)
                self.assertEqual(g.run.b, 14)
                self.assertTrue(g.run.grounded)
                self.assertFalse(g.audio.channels)
                g.update(0.01)
                self.assertEqual(g.page, "Playing")
                self.assertFalse(g.run.grounded)
                self.assertTrue(g.audio.channels)
                g.run.dead = True
                g.finish()
                self.assertNotIn("Next track", g.choices())
                g.settings["Auto retry"] = 1
                g.update(0.9)
                self.assertEqual(g.page, "Countdown")
                self.assertEqual(g.run.b, 14)
                self.assertFalse(g.ready_input)
                g.event(p.event.Event(p.WINDOWFOCUSLOST))
                self.assertEqual(g.page, "Paused")
                # Even a fall immediately before the boundary must not be
                # restored. Retrying twice cannot accumulate score or drift.
                g.restart()
                g.run.b = 15.65
                g.run.score = 500
                g.run.y = 75
                g.run.v = -200
                g.run.grounded = False
                g.advance_section()
                g.run.b = 16
                g.run.score = 1500
                g.advance_section()
                for _ in range(2):
                    g.restart(True)
                    self.assertEqual(g.run.b, 14)
                    self.assertTrue(g.run.grounded)
                    self.assertEqual(g.run.score, 500)
                    self.assertFalse(g.run.used)
                g.menu("Main menu")
                self.assertEqual(
                    g.choices(), ["Campaign", "Practice", "Settings", "Quit"]
                )
                key(p.K_DOWN)
                key(p.K_DOWN)
                key(p.K_RETURN)
                self.assertEqual(g.page, "Settings")
                song = g.audio.channels[0].get_sound()
                key(p.K_LEFT)
                self.assertAlmostEqual(
                    g.audio.channels[0].get_volume(),
                    g.settings["Music"] / 10,
                    delta=0.01,
                )
                key(p.K_ESCAPE)
                self.assertIs(g.audio.channels[0].get_sound(), song)
                self.assertEqual(g.page, "Main menu")
                self.assertEqual(g.audio.key, campaign(0).music)
                self.assertTrue(g.audio.channels[0].get_busy())
            finally:
                p.quit()

    def test_timing_and_speed(self):
        lv = campaign(0)
        self.assertAlmostEqual(lv.seconds(20), 20 * 60 / lv.bpm)
        lv.items = [Item(4, "fast"), Item(10, "normal")]
        lv.prepare()
        self.assertAlmostEqual(lv.span(3, 12), 175 * (3 + 6 * 1.35))
        self.assertAlmostEqual(lv.span(12, 3), -lv.span(3, 12))
        normal = Run(lv)
        normal.b = 0.09 * lv.bpm / 60
        normal.action(True)
        self.assertEqual(normal.label, "GOOD")

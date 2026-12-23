"""Cup track preview and regeneration tests."""
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import racing_game as game


def click(rect):
    return game.pygame.event.Event(game.pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)


def key(code):
    return game.pygame.event.Event(game.pygame.KEYDOWN, key=code)


class CupMenuTests(unittest.TestCase):
    def test_preview_bounds_and_start(self):
        for mode in game.CUP_MODES:
            with self.subTest(mode=mode):
                menu = game.RaceMenu(mode)
                for step in (1, -1):
                    for i in range(1, 12):
                        self.assertFalse(menu.handle_event(click(menu.preview_arrows[step])))
                        expected = min(i, 9) if step == 1 else max(9 - i, 0)
                        self.assertEqual(menu.preview_index, expected)
                menu.handle_event(key(game.pygame.K_RIGHT))
                self.assertEqual(menu.preview_index, 1)
                self.assertTrue(menu.handle_event(click(menu.start)))
                self.assertIs(game.Game(menu).track, menu.tracks[0])

    def test_regeneration_and_race_order(self):
        menu = game.RaceMenu(game.RANDOM_CUP)
        menu.values[1:] = [7, 2]
        original = menu.tracks.copy()
        for _ in range(4):
            menu.handle_event(click(menu.preview_arrows[1]))
        single, all_tracks = menu.regenerate_buttons.values()
        self.assertFalse(menu.handle_event(click(single)))
        changed = [i for i, track in enumerate(menu.tracks) if track is not original[i]]
        self.assertEqual(changed, [4])
        self.assertNotEqual(menu.tracks[4].route, original[4].route)
        previous = {track.route for track in menu.tracks}
        self.assertEqual(len(previous), 10)
        self.assertFalse(menu.handle_event(click(all_tracks)))
        routes = {track.route for track in menu.tracks}
        self.assertEqual(len(routes), 10)
        self.assertTrue(previous.isdisjoint(routes))
        self.assertEqual([t.difficulty for t in original], [t.difficulty for t in menu.tracks])
        self.assertEqual(menu.preview_index, 4)
        self.assertEqual(menu.values, [0, 7, 2])
        race = game.Game(menu)
        for track in menu.tracks:
            self.assertIs(race.track, track)
            race.countdown = 0
            for car in race.cars:
                car.finished = True
            race.update()
            race.handle_event(key(game.pygame.K_RETURN))
            race.handle_event(key(game.pygame.K_RETURN))

    def test_share_regenerated_cup(self):
        menu = game.RaceMenu(game.RANDOM_CUP)
        for index in (0, 5, 9):
            menu.preview_index = index
            menu.regenerate("REGENERATE THIS TRACK")
        code = game.cup_code(menu.tracks)
        other = game.RaceMenu(game.RANDOM_CUP)
        other.values[1:] = [7, 1]
        other.load_cup(code.lower() + "\n")
        self.assertEqual(other.values, [0, 7, 1])
        self.assertEqual(game.cup_code(other.tracks), code)
        for a, b in zip(menu.tracks, other.tracks):
            self.assertEqual((a.difficulty, a.width, a.path), (b.difficulty, b.width, b.path))
        loaded = other.tracks
        for invalid in ("", "E12345678", code[:-1], code.replace("CUP1", "CUP2")):
            other.load_cup(invalid)
            self.assertIs(other.tracks, loaded)

    def test_individual_seed_exchange(self):
        cup = game.RaceMenu(game.RANDOM_CUP)
        single = game.RandomMenu()
        cup.preview_index = 4
        original = cup.tracks.copy()
        self.assertTrue(single.load_code(game.track_code(original[4])))
        self.assertEqual(single.tracks[0].path, original[4].path)
        for index, code in ((0, "E0"), (7, "H123456789"), (4, "M42")):
            cup.preview_index = index
            before = cup.tracks.copy()
            self.assertTrue(single.load_code(code))
            cup.load_code(single.code)
            self.assertEqual(cup.preview_index, index)
            self.assertEqual(cup.tracks[index].path, single.tracks[0].path)
            self.assertEqual([i for i in range(10) if before[i] is not cup.tracks[i]], [index])
            saved = game.cup_code(cup.tracks)
            self.assertEqual(game.cup_code(game.decode_cup(saved)), saved)
            cup.load_cup(saved)
            self.assertEqual(game.cup_code(cup.tracks), saved)
        self.assertTrue(game.cup_code(original).startswith("CUP1-"))

    def test_track_seed_must_match_slot(self):
        cup = game.RaceMenu(game.RANDOM_CUP)
        for index, required in enumerate(game.CUP_LEVELS):
            cup.preview_index = index
            for level in game.COMPLEXITIES:
                with self.subTest(index=index, level=level):
                    before = cup.tracks.copy()
                    cup.load_code(level[0] + "12345678")
                    if level == required:
                        self.assertEqual(cup.tracks[index].seed, 12345678)
                    else:
                        self.assertEqual(cup.tracks, before)
                        self.assertIn(required, cup.seed_status)
                        self.assertIn(level, cup.seed_status)
                    self.assertEqual(cup.preview_index, index)
        before = cup.tracks.copy()
        cup.load_code("12345678")
        self.assertEqual(cup.tracks, before)
        wrong = before.copy()
        wrong[4] = game.generate_track(42, "Easy")
        cup.load_cup(game.cup_code(wrong))
        self.assertEqual(cup.tracks, before)
        self.assertIn("Race 5 needs Medium", cup.seed_status)

    def test_initial_focus_and_navigation(self):
        for mode, field in ((game.TRIAL, 0), (game.SINGLE, 0), (game.CUP, 1),
                            (game.RANDOM_CUP, 1), (game.RANDOM, 3)):
            with self.subTest(mode=mode):
                menu = game.RandomMenu() if mode == game.RANDOM else game.RaceMenu(mode)
                self.assertEqual(menu.selected, field)
                menu.handle_event(key(game.pygame.K_DOWN))
                self.assertEqual(menu.selected, menu.fields[1])
                if mode in game.CUP_MODES:
                    menu.handle_event(key(game.pygame.K_DOWN))
                    self.assertEqual(menu.selected, "start")

import unittest
from unittest.mock import Mock, patch

import emberhold as game


class CampaignTests(unittest.TestCase):
    def test_fixed_lands(self):
        lands = game.LANDS
        self.assertEqual([land.difficulty for land in lands],
                         ["Easy"] * 4 + ["Medium"] * 3 + ["Hard"] * 3)
        self.assertEqual(len({land.paths for land in lands}), 10)
        for previous, current in zip(lands, lands[1:]):
            self.assertLess(previous.start_rate, current.start_rate)
            self.assertLess(previous.end_rate, current.end_rate)
        for land in lands:
            with self.subTest(land=land.name):
                self.assertGreaterEqual(len({p[0] for p in land.paths}), 2)
                self.assertEqual(len({p[-1] for p in land.paths}), 1)
                self.assertIn(land.paths[0][-1][0], (0, game.COLS - 1))
                for path in land.paths:
                    tiles = game.build_path_tiles(path)
                    for x, y in tiles:
                        self.assertTrue(0 <= x < game.COLS and 0 <= y < game.ROWS)
                    route = list(map(game.tile_center, path))
                    self.assertEqual(game.route_length(route), (len(tiles)-1)*game.TILE)

    def setUp(self):
        self.player = game.Game.__new__(game.Game)
        self.player.art = Mock()
        self.player.sounds = {}
        self.player.play = Mock()
        self.profile = self.enterContext(patch.object(game, "load_profile"))
        self.write = self.enterContext(patch.object(game, "write_profile"))

    def start(self, index, cleared):
        self.profile.return_value = (100, dict.fromkeys(game.TRAINING, 0), cleared)
        self.player.reset(index)
        self.player.spawn = 999
        self.player.next_blessing = 999

    def test_tower_clicks(self):
        self.start(0, 0)
        player = self.player
        player.buttons = []
        player.action_box = game.pygame.Rect(976, 628, 288, 54)
        tower = game.Tower("turret", (3, 3), player.buffs["turret"])
        player.towers[tower.tile] = tower
        gold, cost = player.gold, tower.upgrade_cost

        def click(button):
            pos = tuple(tower.pos + (8, 4))
            player.handle_event(game.pygame.event.Event(game.pygame.MOUSEBUTTONDOWN, button=button, pos=pos))

        click(1)
        self.assertEqual(player.pending, ("upgrade", tower.tile))
        click(3)
        self.assertIsNone(player.pending)
        player.travel(5)
        self.assertEqual(player.wisp, tower.pos)
        self.assertEqual((tower.level, player.gold), (1, gold))
        click(1)
        player.travel(.01)
        self.assertEqual((tower.level, player.gold), (2, gold - cost))

    def test_right_click_cancels_placement_without_moving(self):
        self.start(0, 0)
        player = self.player
        player.buttons = [Mock() for _ in game.TOWER_TYPES]
        player.arriving = False
        player.goal = player.wisp.copy()
        goal = player.goal.copy()
        for pos in [(100, 100), (game.GRID_W + 10, 300)]:
            player.handle_event(game.pygame.event.Event(game.pygame.KEYDOWN, key=game.pygame.K_1))
            self.assertEqual(player.build, "turret")
            player.handle_event(game.pygame.event.Event(game.pygame.MOUSEBUTTONDOWN, button=3, pos=pos))
            self.assertIsNone(player.build)
            self.assertIsNone(player.pending)
            self.assertEqual(player.goal, goal)
            self.assertEqual(player.state, "playing")

    def test_tower_shortcuts(self):
        self.start(0, 0)
        player = self.player
        player.buttons = [Mock() for _ in game.TOWER_TYPES]

        def press(number, repeat=False):
            player.handle_event(game.pygame.event.Event(
                game.pygame.KEYDOWN, key=game.pygame.K_1 + number - 1, repeat=repeat))

        player.gold = 100
        tile = next((x, 0) for x in range(game.COLS) if (x, 0) not in player.path)
        player.mouse_pos = tuple(map(int, game.tile_center(tile)))
        for number, kind in enumerate(game.TOWER_TYPES, 1):
            press(number)
            press(number, repeat=True)
            self.assertEqual(player.build, kind)
            press(number)
            self.assertIsNone(player.build)
            self.assertEqual(player.pending, (kind, tile))
            player.pending = None

        press(1)
        player.mouse_pos = (game.GRID_W, 10)
        press(1)
        self.assertEqual(player.build, "turret")
        escape = game.pygame.event.Event(game.pygame.KEYDOWN, key=game.pygame.K_ESCAPE)
        player.handle_event(escape)
        self.assertIsNone(player.build)
        self.assertEqual(player.state, "playing")
        player.handle_event(escape)
        self.assertEqual(player.state, "paused")
        player.handle_event(escape)

        press(1)
        press(2)
        self.assertEqual(player.build, "cannon")
        self.assertEqual(player.gold, 100)
        player.gold = 99
        press(1)
        self.assertEqual(player.build, "turret")
        press(2)
        self.assertIsNone(player.build)
        self.assertIsNone(player.pending)
        self.assertEqual(player.gold, 99)

    def test_menu_shortcuts(self):
        self.start(0, 0)
        player = self.player
        player.open_menu()
        event = Mock(type=game.pygame.KEYDOWN, repeat=False)
        for key, choice in [(game.pygame.K_d, 1), (game.pygame.K_w, 0)]:
            player.menu_input(event, key, False)
            self.assertEqual(player.choice, choice)

        player.open_menu("training")
        for index, key in enumerate((game.pygame.K_d, game.pygame.K_RIGHT)):
            player.menu_input(event, key, False)
            self.assertEqual(player.training[list(game.TRAINING)[index]], 1)
            player.menu_input(event, game.pygame.K_s, False)
        player.choice = len(game.TRAINING)
        player.menu_input(event, game.pygame.K_d, False)
        self.assertEqual(player.state, "training")

    def test_finale_thins_regular_spawns_before_boss(self):
        for index in (8, 9):
            self.start(index, index)
            player = self.player
            for seconds_before in (21, 20, 0):
                player.elapsed = game.BOSS_TIME - seconds_before
                player.spawn = 0
                player.summon()
                scale = 1.5 if index == 9 and seconds_before <= 20 else 1
                self.assertAlmostEqual(player.spawn, scale / player.spawn_rate)

    def test_unlocks_and_final_boss(self):
        p = self.player
        for index in range(10):
            self.start(index, index)
            p.elapsed = game.BOSS_TIME - .01
            p.update(.02)
            self.assertEqual(p.boss is not None, index == 9)
            if p.boss:
                p.boss.hp = 0
            p.elapsed = game.DURATION - .01
            p.update(.02)
            self.assertEqual(p.state, "won")
            self.assertEqual(self.write.call_args.args[2], index+1)

    def test_locked_loss_and_replay(self):
        with self.assertRaises(ValueError):
            self.start(1, 0)
        self.start(0, 0)
        p = self.player
        p.lives = 0
        p.earned = 1
        p.update(.02)
        self.assertEqual(p.state, "falling")
        p.update(game.FALL_DURATION)
        self.assertEqual(p.state, "lost")
        self.assertEqual(self.write.call_args.args[2], 0)
        self.start(0, 6)
        p.elapsed = game.DURATION - .01
        p.update(.02)
        self.assertEqual(self.write.call_args.args[2], 6)

    def test_surviving_without_killing_boss_is_not_a_win(self):
        self.start(9, 9)
        p = self.player
        p.elapsed = game.BOSS_TIME - .01
        p.update(.02)
        p.elapsed = game.DURATION - .01
        p.update(.02)
        self.assertNotEqual(p.state, "won")
        self.write.assert_not_called()

    def test_cleanup_keeps_combat_but_stops_spawning(self):
        self.start(0, 0)
        p = self.player
        p.summon()
        p.spawn = 0
        p.elapsed = 299.99
        p.update(.02)
        self.assertEqual(p.state, "playing")
        self.assertEqual(p.spawn_count, 1)
        self.assertEqual(p.cleared, 0)
        p.enemies.sprites()[0].hp = 0
        p.update(.02)
        self.assertEqual(p.state, "won")
        self.assertEqual(p.earned, 2)
        self.assertEqual(p.cleared, 1)

    def test_last_escape_can_lose_and_replay_same_land(self):
        self.start(2, 5)
        p = self.player
        p.lives = 1
        p.summon()
        p.enemies.sprites()[0].escaped = True
        p.elapsed = game.DURATION
        p.update(.02)
        self.assertEqual(p.state, "falling")
        p.update(game.FALL_DURATION)
        self.assertEqual(p.state, "lost")
        p.open_menu("training", outcome=p.state)
        self.assertEqual(p.training_action, "replay")
        p.choice = len(game.TRAINING) + 1
        p.menu_input(Mock(repeat=False), game.pygame.K_RETURN, False)
        self.assertEqual((p.state, p.stage, p.elapsed, p.cleared), ("playing", 2, 0, 5))


if __name__ == "__main__":
    unittest.main()

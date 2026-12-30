import unittest
from unittest.mock import Mock, patch

import tower_defense as game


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
        self.player.play = Mock()
        self.profile = self.enterContext(patch.object(game, "load_profile"))
        self.write = self.enterContext(patch.object(game, "write_profile"))

    def start(self, index, cleared):
        self.profile.return_value = (100, dict.fromkeys(game.TRAINING, 0), cleared)
        self.player.reset(index)
        self.player.spawn = 999
        self.player.next_blessing = 999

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
        self.assertEqual(p.state, "lost")
        p.open_menu("training", outcome=p.state)
        self.assertEqual(p.training_action, "replay")
        p.choice = len(game.TRAINING) + 1
        p.menu_input(Mock(repeat=False), game.pygame.K_RETURN, False)
        self.assertEqual((p.state, p.stage, p.elapsed, p.cleared), ("playing", 2, 0, 5))


if __name__ == "__main__":
    unittest.main()

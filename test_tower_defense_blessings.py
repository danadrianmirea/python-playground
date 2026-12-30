import random
import unittest
from unittest.mock import Mock, patch

import tower_defense as game


class BlessingTests(unittest.TestCase):
    def test_siege_cadence(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(42)
        player = game.Game.__new__(game.Game)
        player.art = Mock()
        with patch.object(game, "load_profile", return_value=(0, dict.fromkeys(game.TRAINING, 0), 0)):
            player.reset()
        # Isolate the siege clock from combat and disk writes.
        player.play = player.save = player.fire = player.attack_powers = lambda *args: None
        player.spawn = game.DURATION + 1
        player.boss = None
        player.state = "paused"
        player.update(60)
        self.assertEqual(player.elapsed, 0)
        player.state = "playing"
        times = []
        for second in range(1, game.DURATION + 1):
            player.update(1)
            if player.state != "blessing":
                continue
            times.append(second)
            player.update(10)
            self.assertEqual(player.elapsed, second)
            self.assertEqual(len(set(player.options)), 3)
            if player.level:
                self.assertTrue(any(kind == "wisp" for kind, stat in player.options))
            else:
                self.assertTrue(all(stat == "power" for kind, stat in player.options))
            player.choose(0)
        self.assertTrue(9 <= len(times) <= 16)
        gaps = [b - a for a, b in zip([0] + times, times)]
        self.assertTrue(all(18 <= gap <= 30 for gap in gaps))
        self.assertGreater(len(set(gaps)), 1)
        self.assertEqual(player.next_blessing, game.DURATION)


if __name__ == "__main__":
    unittest.main()

"""Profile tests use temporary directories and an in-memory browser store."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import emberhold as game


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.object(game, "__file__", str(self.home / "emberhold.py")))
        self.enterContext(patch.object(game, "PROFILE", self.home / "data" / "profile.json"))

    def test_platform_paths(self):
        with patch.dict(os.environ, XDG_DATA_HOME="", LOCALAPPDATA=str(self.home)):
            with patch.object(game.sys, "platform", "win32"):
                self.assertEqual(game.profile_path(), self.home / "Emberhold/profile.json")
            with patch.object(game.sys, "platform", "linux"):
                self.assertEqual(game.profile_path(), self.home / ".local/share/emberhold/profile.json")
                os.environ["XDG_DATA_HOME"] = str(self.home)
                self.assertEqual(game.profile_path(), self.home / "emberhold/profile.json")

    def test_run_and_purchase(self):
        player = game.Game.__new__(game.Game)
        player.legacy, player.training, player.cleared = game.load_profile()
        self.assertEqual(player.legacy, 0)
        player.training_error = False
        player.earned = 125
        player.play = lambda sound: None
        player.save()
        player.purchase("damage")
        player.save()
        player.legacy, player.training, player.cleared = game.load_profile()
        player.earned = 0
        self.assertEqual(player.available, 75)
        self.assertEqual(player.training["damage"], 1)

    def test_refund_and_reallocate(self):
        player = game.Game.__new__(game.Game)
        player.legacy = 150
        player.earned = 0
        player.cleared = 2
        player.training = dict.fromkeys(game.TRAINING, 0)
        player.training_error = False
        player.play = lambda sound: None
        player.open_menu("training")
        stat, other = list(game.TRAINING)[:2]
        player.purchase(stat)
        player.purchase(stat)
        event = SimpleNamespace(type=game.pygame.KEYDOWN, repeat=False)
        player.menu_input(event, game.pygame.K_LEFT, False)
        self.assertEqual(player.available, 100)
        with patch.object(game, "write_profile", side_effect=OSError):
            player.menu_input(event, game.pygame.K_a, False)
        self.assertEqual(player.available, 100)
        player.menu_input(event, game.pygame.K_a, False)
        player.refund(stat)
        self.assertEqual(player.available, 150)
        player.purchase(other)
        total, levels, cleared = game.load_profile()
        self.assertEqual((total, levels[stat], levels[other], cleared), (150, 0, 1, 2))
        event.type = game.pygame.MOUSEBUTTONDOWN
        event.pos = player.refund_box(player.menu_boxes[1]).center
        player.menu_input(event, None, True)
        self.assertEqual(player.available, 150)

    def test_source_migration_only_once(self):
        xp = self.home / "emberhold_xp.txt"
        xp.write_text("200")
        (self.home / "emberhold_training.json").write_text('{"range": 2}')
        total, levels, cleared = game.load_profile()
        self.assertEqual((total, levels["range"]), (200, 2))
        xp.write_text("0")
        self.assertEqual(game.load_profile(), (total, levels, 0))

    def test_previous_desktop_release(self):
        old = self.home / ".emberhold"
        old.mkdir()
        (old / "emberhold_xp.txt").write_text("90")
        with patch.object(game.sys, "frozen", True, create=True):
            self.assertEqual(game.load_profile()[0], 90)

    def test_browser_migration(self):
        store = {"emberhold_xp.txt": "500", "emberhold_training.json": '{"slow": 3}'}
        window = SimpleNamespace(localStorage=SimpleNamespace(
            getItem=store.get, setItem=store.__setitem__))
        with patch("platform.window", window, create=True), patch.object(game, "WEB", True):
            with patch.object(game, "PROFILE", game.profile_path()):
                total, levels, cleared = game.load_profile()
                self.assertEqual((total, levels["slow"]), (500, 3))
                game.write_profile(600, levels, 4)
                self.assertEqual(game.load_profile(), (600, levels, 4))
                self.assertEqual(json.loads(store["emberhold.profile.v1"])["xp"], 600)
        self.assertFalse(game.PROFILE.exists())

    def test_invalid_profile_is_preserved(self):
        game.write_save(game.PROFILE, "broken")
        with self.assertRaises(ValueError):
            game.load_profile()
        self.assertEqual(game.PROFILE.read_text(), "broken")


if __name__ == "__main__":
    unittest.main()

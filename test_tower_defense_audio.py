import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame

import release_tower_defense as release
import tower_defense as game


class AudioTests(unittest.TestCase):
    def test_release_audio(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, SDL_AUDIODRIVER="dummy"):
            root = Path(folder)
            release.stage_game(root)
            if not pygame.mixer.get_init():
                pygame.mixer.init()
                self.addCleanup(pygame.mixer.quit)
            with patch.object(game, "__file__", str(root / "tower_defense.py")):
                sounds = game.sound_effects()
            self.assertEqual(set(sounds), set(game.SOUND_MIX))
            for key, (_, clip) in sounds.items():
                self.assertGreater(clip.get_length(), .05, key)
            player = game.Game.__new__(game.Game)
            player.muted = False
            player.sounds = sounds
            player.sound_ready = {}
            player.state = "playing"
            with patch.object(pygame.time, "get_ticks", return_value=1000):
                for key in ("fire", "turret", "cannon", "frost", "blast", "death", "hurt"):
                    player.play(key)
                    self.assertTrue(sounds[key][0].get_busy())
                player.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m))
                player.play("boss")
                self.assertFalse(pygame.mixer.get_busy())

    def test_no_audio_device(self):
        with patch.object(pygame.mixer, "get_init", return_value=None):
            self.assertEqual(game.sound_effects(), {})

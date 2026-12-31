import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pygame

import release_emberhold as release
import emberhold as game


class AudioTests(unittest.TestCase):
    def test_release_audio(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, SDL_AUDIODRIVER="dummy"):
            root = Path(folder)
            release.stage_game(root)
            if not pygame.mixer.get_init():
                pygame.mixer.init()
                self.addCleanup(pygame.mixer.quit)
            with patch.object(game, "__file__", str(root / "emberhold.py")):
                sounds = game.sound_effects()
                score = game.Soundtrack()
                try:
                    for state in ("title", "playing"):
                        score.update(state, False, 1)
                        self.assertTrue(pygame.mixer.music.get_busy())
                finally:
                    pygame.mixer.music.unload()
            self.assertEqual(set(sounds), set(game.SOUND_MIX))
            for key, (_, clips) in sounds.items():
                count = 3 if key in ("fire", "death") else 1
                variants = [next(clips) for _ in range(count)]
                self.assertEqual(len(set(variants)), count)
                self.assertIs(next(clips), variants[0])
                for clip in variants:
                    self.assertGreater(clip.get_length(), .05, key)
                    if key == "lost":
                        self.assertAlmostEqual(clip.get_length(), game.FALL_DURATION, delta=.5)
            player = game.Game.__new__(game.Game)
            player.music_muted = False
            player.sounds = sounds
            player.sound_ready = {}
            player.state = "playing"
            with patch.object(pygame.time, "get_ticks", return_value=1000):
                for key in ("fire", "turret", "cannon", "frost", "blast", "death", "hurt"):
                    player.play(key)
                    self.assertTrue(sounds[key][0].get_busy())
                toggle = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m)
                player.handle_event(toggle)
                self.assertTrue(player.music_muted)
                self.assertTrue(sounds["hurt"][0].get_busy())
                player.play("boss")
                self.assertTrue(sounds["boss"][0].get_busy())
                player.handle_event(toggle)
                self.assertFalse(player.music_muted)

    def test_no_audio_device(self):
        with patch.object(pygame.mixer, "get_init", return_value=None):
            self.assertEqual(game.sound_effects(), {})

    def test_music_transitions_and_mute(self):
        with patch.object(pygame.mixer, "get_init", return_value=(44100, -16, 2)), \
                patch.object(pygame.mixer, "music") as music:
            score = game.Soundtrack()
            for state in ("title", "campaign", "playing", "paused", "blessing",
                          "won", "retired", "training", "confirm_reset", "confirm_quit", "confirm_retire"):
                with self.subTest(state=state):
                    score.update(state, False, 1)
                    music.set_volume.assert_called_with(.60)
            score.update("paused", True, .01)
            music.set_volume.assert_called_with(0)
            score.update("playing", False, .5)
            self.assertGreater(score.volume, 0)
            score.update("training", False, 1)
            self.assertEqual(score.volume, .60)
            music.load.assert_called_once()
            self.assertEqual(Path(music.load.call_args.args[0]).name, "menu.ogg")
            music.play.assert_called_once_with(loops=-1)

    def test_music_returns_on_defeat_menu_unless_muted(self):
        with patch.object(pygame.mixer, "get_init", return_value=(44100, -16, 2)), \
                patch.object(pygame.mixer, "music") as music:
            score = game.Soundtrack()
            score.update("playing", False, 1)
            score.update("falling", False, .01)
            music.set_volume.assert_called_with(0)
            score.update("lost", False, .1)
            self.assertGreater(score.volume, 0)
            self.assertLess(score.volume, .60)
            score.update("lost", False, 1)
            music.set_volume.assert_called_with(.60)
            score.update("falling", True, .01)
            score.update("lost", True, 1)
            music.set_volume.assert_called_with(0)
            music.play.assert_called_once_with(loops=-1)

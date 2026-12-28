"""Neon Tap web song queue regression tests."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import neon_tap as game


class MenuCacheTest(IsolatedAsyncioTestCase):
    async def test_preload_selection_and_resume(self):
        with TemporaryDirectory() as folder, patch.object(game, "ASSETS", Path(folder)), \
                patch.object(game.pygame.mixer, "get_init", return_value=None):
            menu = game.LevelMenu.__new__(game.LevelMenu)
            menu.downloads = {}
            menu.pending_play = menu.streaming = False
            menu.failed_track = None
            menu.song_index = menu.difficulty = 0
            menu.plays = 1
            g = game.Game.__new__(game.Game)
            g.menu, g.level_menu = Mock(), menu
            g.menus = {game.TITLE: g.menu, game.LEVEL_SELECT: menu}
            fetched = []

            async def fetch(path):
                fetched.append(path.name)
                path.touch()
                menu.downloads.pop(path)

            menu.fetch_track = fetch
            g.show_title()
            g.preload_menu_track()
            g.preload_menu_track()
            self.assertEqual(len(menu.downloads), 1)
            g.select_level()
            menu.cache_track(game.SONGS[10])
            menu.cache_track(game.SONGS[10])
            self.assertEqual(len(menu.downloads), 2)
            await asyncio.gather(*menu.downloads.values())
            self.assertEqual(fetched, [game.SONGS[i].filename for i in (1, 10)])
            g.preload_menu_track()
            self.assertEqual(len(menu.downloads), 1)
            g.state = game.PLAYING
            await asyncio.gather(*menu.downloads.values())
            for g.state in (game.PLAYING, game.PAUSED, game.RESULTS):
                g.preload_menu_track()
                self.assertFalse(menu.downloads)
            g.select_level()
            for _ in game.SONGS:
                g.preload_menu_track()
                await asyncio.gather(*menu.downloads.values())
            self.assertCountEqual(fetched, [song.filename for song in game.SONGS[1:]])

"""Beat Runner • launch with python3 beat_runner.py. See beat_runner_game/ for the implementation."""

import asyncio
from beat_runner_game.game import Game

if __name__ == "__main__":
    asyncio.run(Game().loop())

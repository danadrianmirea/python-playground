# Beat Runner

Run `python3 beat_runner.py` from the repository root with Pygame installed.
The campaign plays twenty original stereo tracks from `assets/beat_runner`. Press P on the track list to hear a song, even before unlocking its level.

The menus and HUD use bundled Lato Bold and Bold Italic fonts. Their license is included in `assets/beat_runner/fonts/Lato-LICENSE.txt`.

## Source layout

`beat_runner.py` launches the game. The implementation lives in `beat_runner_game/`.

| Module | Responsibility |
| --- | --- |
| `game.py` | Main loop, menus, input, saves, progression and web downloads |
| `gameplay.py` | Movement, collisions, scoring and checkpoints |
| `rendering.py` | Scenery, obstacles, player and HUD |
| `levels.py` | Campaign order, layouts and obstacle placement |
| `audio.py` | Playback, sound effects and spectrum analysis |
| `score.py` | Song arrangements and beat cues |
| `produce.py` | Offline soundtrack generation |

Run the regression tests with `python3 -m unittest test_beat_runner`.

## Soundtrack and chart timing

Gold rails mark **Rush** sections. Your jumps become shorter, so you can tap on consecutive beats. Watch for offbeat gold triangles, closely spaced spike groups and chains of rings over pits. In a ring chain, tap again at each ring. The track tells you when to act through kick, cymbal and plucked accents.

Use Left / Right or the mouse wheel to switch between pages of ten tracks. Practice offers all 20 levels immediately. Returning tracks keep their old save identifiers, so legacy clears and best scores stay with their tracks.

- **Shield fences** appear in Prism Run. Jump into the cyan shield to break the next fence for 500 points.
- **Dive rings** appear in Crosswind. Tap the violet ring mid-jump to dive under the suspended saw, then jump again.
- **Gates** appear in Backscatter. Aim for the cyan chevrons. Jump for high gaps and stay on the ground for low ones.

| # | Level | BPM | Song | Genre |
|---|---|---|---|---|
| 1 | Voltage | 130 | Fuse Garden | Hard rock |
| 2 | Prism Run | 132 | Luminous Dust | Synthwave |
| 3 | Crosswind | 133 | Crash Landing | Punk rock |
| 4 | Inversion | 135 | Mirror Weather | Synthwave |
| 5 | Backscatter | 137 | Static Orchard | Hard rock |
| 6 | Slipstream | 138 | Sodium Lamps | Synthwave |
| 7 | Afterburn | 140 | Ash on Chrome | Hard rock |
| 8 | Night Shift | 142 | Closing Time | Punk rock |
| 9 | Submerged | 144 | Pressure Bloom | Synthwave |
| 10 | Frequency | 145 | Dead Air Club | Punk rock |
| 11 | Resonance | 147 | Second Sun | Hard rock |
| 12 | Polarity | 149 | Northbound | Synthwave |
| 13 | Undertow | 151 | Rip Current | Synthwave |
| 14 | Flashpoint | 153 | Scorched Earth | Hard rock |
| 15 | Meltdown | 155 | Exit Wounds | Punk rock |
| 16 | Airlock | 157 | Cabin Fever | Punk rock |
| 17 | Redshift | 159 | Burn Rate | Hard rock |
| 18 | Fault Line | 161 | Aftershock | Punk rock |
| 19 | Last Light | 163 | White Dwarf | Synthwave |
| 20 | Singularity | 165 | Event Horizon | Hard rock |

The song scores and cue patterns live in `beat_runner_game/score.py`. Each campaign sequence in `beat_runner_game/levels.py` drives both the accent track and the obstacles. To rebuild all twenty recordings after editing the score, install SciPy and SoundFile in a development environment and run `python3 -m beat_runner_game.produce`. Running from source only needs Pygame.

## Controls

| Action | Input |
|---|---|
| Browse and choose | Up / Down and Enter, or click |
| Jump or activate an orb | Space, W, Up or left click |
| Pause and resume | Esc or P to pause, Esc or Resume to continue |
| Full restart | R |
| Retry after death | Space |
| Toggle fullscreen | F11 |
| Show FPS and frame pacing | F3 |
| Adjust a setting | Left / Right |

A gold triangle below the rail marks a takeoff. Press when it passes underneath the player. Jump **before** a spike reaches you. Gold diamonds are crystals. Tap a second time inside a gold ring to jump in mid-air. Cyan pads launch automatically. Jump onto striped platforms and jump again before their edge. Yellow platforms crumble.

A flip portal reverses gravity. Hold to ascend as the rocket or glider, tap to switch rails as the sphere, and hold then release the hopper to charge a jump. Normal runner controls return after the section. In Settings, positive sync values advance the audio. Disable Motion to reduce visual effects.

## Progression

Campaign clears unlock the next track. Earn a star for finishing, another for collecting three crystals in one clear, and another for reaching 95% timing accuracy on a clear. Stars earned on different clears accumulate. Your records and settings are stored in `beat_runner_save.json` beside the source launcher. Packaged desktop builds save under `~/.beat-runner/`. The web build uses browser local storage where available.

Timing windows for Perfect, Great and Good are 35, 70 and 110 ms. On rhythm, build a combo to boost scoring at 10 and activate Overdrive at 30.

Practice allows all tracks without unlocking campaign progress. In both modes, checkpoints save automatically every 16 beats. Retrying restores the score and crystals from that section start. After a one-second 3–2–1 countdown you get two clear beats on solid ground before the section begins. Watch the gold markers for your first action. Space or Enter activates the highlighted result. After a crash, checkpoint retry is selected by default when available. R always starts over. Losing window focus pauses play.

## Verification

Run `python3 -m unittest -v test_beat_runner`. Tests use simulated controls, temporary saves and dummy SDL video and audio devices.

## Build and publish

Use Python 3.12. On a configured Linux laptop, run `python3 release_beat_runner.py` from the repository root with the system interpreter. The shared tool directory is `.venv/game-release/`. It holds Python packages in `linux/`, Windows Python in `windows/`, and the optional publishing utility in `butler/`. Only tools belong here. Beat Runner keeps its web template cache in `build/beat-runner/web-cache/` and its releases in `dist/beat-runner/`.

For a fresh Linux installation with system Wine, install the host tools with

```sh
python3 -m pip install --target .venv/game-release/linux pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3
```

On an older desktop with a separate tool directory, copy its `linux/`, `python/`, and `butler/` tool directories into `.venv/game-release/` if present. For a bundled Wine installation, keep `usr/`, `tools/`, and `prefix/` together there as well. Leave existing game installations in place. The shared directory is ignored by Git and must be configured on each machine.

Alternatively, activate a Python virtual environment and run

```sh
python3 -m pip install pygame-ce==2.5.8 pyinstaller==6.16.0 pygbag==0.9.3
python3 release_beat_runner.py
```

Linux builds Web, Windows and Linux. For Windows cross-builds install Wine and Windows Python 3.12 x64 with pygame-ce and PyInstaller, then put the Windows Python installation in `.venv/game-release/windows/` or set `WINE_PYTHON` to its python.exe. Windows hosts build Web and Windows. Select a subset with `python3 release_beat_runner.py Web Linux`.

The ZIPs and extracted builds live in `dist/beat-runner/`. To rebuild just the web version and preview it locally, run

```bash
python3 serve_beat_runner.py --build
```

Open `http://127.0.0.1:8000/` and press Ctrl+C in the terminal to stop the server. Omit `--build` to serve an existing release or add `--port 8080` to change ports. The server only listens on localhost. The browser needs internet access to download pygbag's hosted runtime. The web build starts at 960 × 540. **Settings → Low power** keeps that resolution, reduces motion effects and loads songs on demand. The browser still scales the picture to fill the available 16:9 area. This mode defaults to on when the browser reports at most four logical processors or at most 4 GB of device memory, or after an automatic startup retry. A saved preference takes priority. Turning Low power off restores adaptive resolution and the previous Motion setting.

In normal mode the menu opens with the first song and fonts and downloads remaining songs in order, one at a time, while the main menu is open. Leaving it lets the current transfer finish and stops the queue. Starting a level preloads only the following song. Returning to the main menu resumes with the earliest missing song. Previews only fetch the selected song. Downloads are shared and cached until the page reloads. Esc cancels the selection while the download finishes in the background.

```sh
python3 publish_beat_runner.py --dry-run
python3 publish_beat_runner.py --project username/beat-runner --version 1.0.0
```

Dry-run checks the local archives without logging in or uploading. The second command pushes existing builds through Butler to the windows, linux and html5 channels. Replace the example project with your own existing itch.io project. Omit `--project` to enter and save the URL on first use, or set `BEAT_RUNNER_ITCH_PROJECT`. Use `--login` to authorize Butler separately and `--rebuild` for a fresh build before upload. For the first release configure the project for HTML and mark the html5 upload playable in the browser. Set the itch.io viewport to **960 × 540** and enable the fullscreen button. The web canvas follows the viewport from 960 × 540 to 1920 × 1080 at 16:9. The browser schedules frames. Desktop builds request VSync and fall back to timed frames when unavailable. On Windows and Linux the default window is 1920 × 1080 or smaller to fit the desktop. F11 toggles fullscreen.

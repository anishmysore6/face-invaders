# Face Invaders 👾

ENGR-126 · Vibe Coding with AI · Project 9 — Playing a Game with Funny Faces

A hands-free arcade shooter. MediaPipe watches your face through the laptop webcam and Pygame runs the game.

| You do this | The game does this |
|---|---|
| Push your mouth toward **your** left | Ship moves left |
| Push your mouth toward **your** right | Ship moves right |
| Raise your eyebrows | Exactly **one** shot |
| Keep your eyebrows raised | Nothing more happens |
| Lower your eyebrows | Ready for the next shot |

Everything runs on your own laptop. No internet is used while the game runs.

## Files

```
face_invaders/
├── face_invaders.py     the whole game
├── requirements.txt     the four packages, with pinned versions
├── README.md            this file
└── captures/            created automatically at your first game over
    └── game_over_YYYYMMDD_HHMMSS.png
```

## Setup in PyCharm (Windows)

**Use Python 3.11** (3.9 to 3.12 also work). Do not use Python 3.13 or newer: the pinned MediaPipe version has no installer for it, and newer MediaPipe versions removed the `mp.solutions` face tracker this game uses.

1. **Create the project.** PyCharm → *File → New Project*. Name it `face_invaders`. Under *Interpreter type* choose *Project venv* and pick **Python 3.11** as the base Python. Click *Create*.
2. **Add the files.** Copy `face_invaders.py`, `requirements.txt` and `README.md` into the project folder (drag them into the Project panel on the left).
3. **Check the interpreter.** Bottom-right corner of PyCharm should say `Python 3.11 (face_invaders)`. If it shows another version, click it → *Add New Interpreter → Add Local Interpreter* → *Virtualenv* → base interpreter Python 3.11.
4. **Install the packages.** Open the *Terminal* tab at the bottom of PyCharm and run:

   ```
   python --version
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   The first line should print `Python 3.11.x`. The install takes a few minutes.
5. **Run.** Right-click `face_invaders.py` → *Run 'face_invaders'*. (Or type `python face_invaders.py` in the Terminal.)

Windows may ask whether Python can use the camera. Say yes.

## How to play

1. **Calibration.** Sit about an arm's length from the laptop with light on your face. Look at the camera with a relaxed face and hold still for 3 seconds. The countdown only runs while your face is detected.
2. **Start screen.** The ship is already live, so test it: mouth left, mouth right. If the ship goes the wrong way, press **F**. When you are ready, **raise your eyebrows** to start.
3. **Play.** Steer with your mouth, shoot with your eyebrows. Clear the fleet to reach the next level. You have 3 lives.
4. **Game over.** Your face at that moment is saved into `captures/` and shown on screen. Press **R** to restart (you calibrate again, so a classmate can take over) or **ESC** to quit.

Tip: move the *mouth*, not the head. Slide your lips sideways as if you were moving a toothpick to the corner of your mouth.

### Keys

| Key | What it does |
|---|---|
| ESC | Quit and release the webcam |
| R | Restart after game over |
| P | Pause / continue |
| C | Recalibrate (starts a new game) |
| F | Flip left/right if the controls are reversed |
| ← → and SPACE | Debug only: steer and fire from the keyboard |
| K | On the calibration screen: skip it, for keyboard-only testing |

### The panel on the right

It shows the webcam picture with four green dots (mouth, nose base, two eyebrows), the status lines (`FACE`, `MOUTH`, `EYEBROWS`), a `SHOTS FIRED` counter, and two gauges. On each gauge the green dot is your face right now and the yellow lines are the thresholds. Watching the gauges is the fastest way to tune the settings.

## Tuning

All settings are at the top of `face_invaders.py`. The face numbers are fractions of the distance between your eyes, so they mean the same thing for every face and every camera distance.

| Setting | Default | Change it when |
|---|---|---|
| `MOUTH_LEFT_THRESHOLD` / `MOUTH_RIGHT_THRESHOLD` | -0.035 / 0.035 | Ship drifts by itself → make bigger (±0.05). Hard to steer → make smaller (±0.025). |
| `EYEBROW_RAISE_THRESHOLD` | 0.030 | Shots fire by accident → 0.04. Raise is not noticed → 0.02. |
| `EYEBROW_RESET_THRESHOLD` | 0.015 | Keep it at about half of the raise threshold. |
| `SMOOTHING` | 0.4 | Ship jitters → 0.6. Feels laggy → 0.2. |
| `PLAYER_SPEED` | 330 | Ship too fast or too slow. |
| `CALIBRATION_SECONDS` | 3.0 | Want a longer or shorter setup. |
| `SWAP_LEFT_RIGHT` | False | Left/right are reversed every time (same as pressing F). |

## Your photo and your privacy

- The game-over photo is written to the `captures` folder inside the project, and nowhere else.
- The program contains no networking code. Nothing is uploaded and no face recognition is done; MediaPipe only finds the positions of points on the face.
- To delete your photos, delete the files in `captures` (or the whole folder; it is recreated when needed).
- If classmates play on your laptop, their photos land in the same folder. Delete them or ask before keeping them.

## Testing checklist

Setup
- [ ] `python --version` in the PyCharm terminal prints 3.11 (or 3.9–3.12).
- [ ] `pip install -r requirements.txt` finishes without red errors.
- [ ] Pygame window opens (920 × 640).
- [ ] Webcam light turns on and the picture appears in the right panel.
- [ ] Four green dots sit on your mouth, under your nose, and on both eyebrows.

Calibration
- [ ] Calibration screen appears before the game.
- [ ] Covering the camera shows "Face not detected" and the countdown stops.
- [ ] Holding a neutral face for 3 seconds shows CALIBRATION COMPLETE.

Mouth control
- [ ] Mouth toward your physical LEFT → `MOUTH: LEFT` and the ship moves LEFT.
- [ ] Mouth toward your physical RIGHT → `MOUTH: RIGHT` and the ship moves RIGHT.
- [ ] Neutral mouth → `MOUTH: NEUTRAL` and the ship stays still.
- [ ] Talking quietly, smiling a little, blinking → ship does not move.
- [ ] You can switch from left to right quickly, with no noticeable delay.
- [ ] Ship stops at both edges of the play area.

Eyebrow control
- [ ] Eyebrow raise shows `EYEBROWS: RAISED` and a brief `FIRE! SHOT FIRED`.
- [ ] One raise makes exactly one bullet (`SHOTS FIRED` goes up by 1).
- [ ] Holding the raise for 3 seconds makes no more bullets and `FIRE!` disappears.
- [ ] Lowering the eyebrows shows `EYEBROWS: READY`.
- [ ] Raising again makes exactly one new bullet.
- [ ] Blinking and opening your eyes wide do not fire.

Tracking loss
- [ ] Covering the camera during play shows FACE NOT DETECTED; ship stops; no shots.
- [ ] Uncovering the camera does not fire a shot by itself.

Game
- [ ] Aliens move sideways, step down at the wall, and reverse.
- [ ] Bullets destroy aliens with a small explosion; score increases.
- [ ] Aliens shoot back; being hit costs one life and the ship blinks briefly.
- [ ] Clearing the fleet shows LEVEL 2 with more, faster aliens.
- [ ] Losing all lives shows GAME OVER with final score and level.
- [ ] P pauses and continues.

Game over and exit
- [ ] Your face photo is shown on the game-over screen.
- [ ] A `game_over_....png` file exists in `captures/` and opens normally.
- [ ] Turning Wi-Fi off changes nothing (nothing is uploaded).
- [ ] R restarts through calibration with score 0 and 3 lives.
- [ ] ESC closes the window, the webcam light turns off, and PyCharm shows "Process finished with exit code 0".

## Classroom demo (about 3 minutes, seated at a desk)

Before class: run it once in the room, because lighting changes the tracking. Close Zoom/Teams so the webcam is free.

1. Run `face_invaders.py`. Say: "It will not start until it has learned my face."
2. Hold a neutral face through the 3-second calibration. Point at the green dots in the preview.
3. On the start screen, push your mouth to your LEFT. The ship goes left and the panel says `MOUTH: LEFT`.
4. Push your mouth to your RIGHT. The ship goes right.
5. Return to neutral. The ship stops. Mention the dead zone on the gauge.
6. Raise your eyebrows to start the game. Lower them.
7. Raise your eyebrows once. One bullet. Point at `SHOTS FIRED: 1`.
8. Raise again and **hold** for three seconds. The counter says 2 and stays at 2.
9. Lower, raise again. The counter says 3.
10. Cover the camera with your hand: FACE NOT DETECTED, nothing moves, nothing fires. Uncover.
11. Play normally and destroy several aliens. The score climbs.
12. Stop moving and let the aliens win. GAME OVER appears with your photo.
13. Open the `captures` folder in PyCharm and show the saved PNG. Say: "This file exists only on this laptop. The program has no network code, and I can delete it like any other file."
14. Press R to show the restart, then ESC to exit cleanly.

## Troubleshooting

| Problem | Fix |
|---|---|
| **MediaPipe will not install** ("No matching distribution found") | Your interpreter is too new or 32-bit. Install 64-bit Python 3.11 from python.org and select it as the project interpreter, then install again. |
| **`module 'mediapipe' has no attribute 'solutions'`** | A newer MediaPipe got installed. Run `pip install mediapipe==0.10.21`. Also make sure no file of yours is named `mediapipe.py`. |
| **Pygame will not install** | Run `python -m pip install --upgrade pip`, then `pip install pygame==2.6.1`. Check you are on Python 3.9–3.12. |
| **NumPy errors when importing** ("compiled using NumPy 1.x") | Run `pip install numpy==1.26.4`. |
| **`ModuleNotFoundError`** when running | PyCharm is running a different interpreter than the one you installed into. Check the bottom-right corner, then install again in the PyCharm Terminal. |
| **Webcam not opening** ("CAMERA PROBLEM") | Close Zoom, Teams, the Camera app and browser tabs using the camera. Check *Windows Settings → Privacy & security → Camera → Let desktop apps access your camera*. Check the laptop's camera shutter or F-key. If you have two cameras, set `CAMERA_INDEX = 1`. |
| **Face not detected** | Add light in front of you (not a bright window behind you). Sit 40–70 cm away, facing the camera. Take off a cap; push hair off your eyebrows. Lower `MIN_DETECTION_CONFIDENCE` to 0.5. |
| **Calibration never completes** | The countdown only runs while `FACE: DETECTED` is showing. Fix detection first (row above). |
| **Left/right reversed** | Press **F**. To make it permanent set `SWAP_LEFT_RIGHT = True`. |
| **Mouth too sensitive / ship drifts** | Make the thresholds bigger (`-0.05` and `0.05`). Press **C** to recalibrate with a truly relaxed face. |
| **Mouth not sensitive enough** | Make the thresholds smaller (`-0.025` and `0.025`). Watch the mouth gauge to see how far your dot really travels. |
| **Ship shakes while neutral** | Raise `SMOOTHING` to 0.6 and widen the dead zone. Improve the lighting; dim light makes landmarks jitter. |
| **Ship moves when I turn my head** | Turning the head shifts the mouth in the picture a little. Keep facing the screen and move only your lips, or widen the dead zone. |
| **Eyebrow raise not detected** | Lower `EYEBROW_RAISE_THRESHOLD` to 0.02 and `EYEBROW_RESET_THRESHOLD` to 0.01. Make sure hair or glasses frames do not hide your eyebrows. Recalibrate with relaxed eyebrows. |
| **One raise fires several shots** | Tracking noise is crossing the thresholds. Widen the gap: `EYEBROW_RAISE_THRESHOLD = 0.04`, `EYEBROW_RESET_THRESHOLD = 0.015`, and raise `SMOOTHING` to 0.5. |
| **Fires continuously / without raising** | You probably calibrated with lowered or frowning eyebrows, so "relaxed" now counts as raised. Press **C** and recalibrate. |
| **Cannot fire: stuck on `EYEBROWS: RAISED`** | You calibrated with raised eyebrows. Press **C** and recalibrate with a relaxed face. |
| **Tracking lost during play** | The game freezes the ship and blocks firing until your face returns; just look back at the camera. If it happens often, improve lighting and stay in frame. |
| **Game runs slowly** | Plug in the charger, close other programs, and set `CAMERA_WIDTH, CAMERA_HEIGHT = 320, 240`. |
| **Pygame window freezes / "Not responding"** | Usually the camera driver stalling at start-up; wait a few seconds. Do not drag the window while playing. If it stays frozen, stop it with the red square in PyCharm and run again. |
| **Game-over photo not saved** | The red message on the game-over screen gives the reason. See the next two rows. |
| **`captures` folder not created** | The game creates it next to `face_invaders.py` at the first game over. If your project is inside a protected or synced folder, move the project to something like `C:\Users\you\PycharmProjects\face_invaders`. |
| **Permission error saving the photo** | Same fix: move the project out of OneDrive/Desktop/Program Files. Windows "Controlled folder access" can also block Python; allow it or use another folder. |
| **Game does not restart** | Click the game window once so it has keyboard focus, then press R. R only works on the game-over screen. |
| **Webcam light stays on after quitting** | Quit with ESC or the window's X, not by closing PyCharm. If it is stuck, press the red stop square in PyCharm's Run panel. |
| **No sound** | Sound is optional. Check the laptop volume, or set `ENABLE_SOUND = False` to rule it out. |

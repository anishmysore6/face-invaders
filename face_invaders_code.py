"""
FACE INVADERS  -  ENGR-126 Project 9 (Playing a Game with Funny Faces)
======================================================================

A hands-free arcade space shooter. You fly the ship with your FACE:

    push your mouth toward YOUR left   ->  ship moves left
    push your mouth toward YOUR right  ->  ship moves right
    raise your eyebrows                ->  exactly ONE shot

How the program is organised (read it top to bottom):

    1. SETTINGS          every number you might want to tune
    2. FACE MEASUREMENT  turns MediaPipe landmarks into two simple numbers
    3. CameraWorker      reads the webcam + runs MediaPipe in the background
    4. FaceController    calibration, dead zone, eyebrow state machine
    5. GAME OBJECTS      Player, Alien, bullets, explosions (all drawn in code)
    6. Game              game states, rules, drawing, game-over photo
    7. main()            starts everything and always cleans up

Everything runs locally. The only thing ever written to disk is the game-over
photo, saved in the "captures" folder next to this file. Nothing is uploaded.
"""

import array
import math
import os
import random
import sys
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp
import pygame

# =============================================================================
# 1. SETTINGS  -  change these numbers to tune the game
# =============================================================================

# --- Window ------------------------------------------------------------------
SCREEN_WIDTH = 920          # whole window, in pixels
SCREEN_HEIGHT = 640
PANEL_WIDTH = 260           # right-hand panel: webcam preview + face status
FIELD_WIDTH = SCREEN_WIDTH - PANEL_WIDTH   # the area the game is played in
FPS = 60

# --- Webcam ------------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = built-in webcam. Try 1 if you have two cameras.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MIRROR_CAMERA = True        # True = flip the picture so it works like a mirror
SWAP_LEFT_RIGHT = False     # set True ONLY if left/right are reversed for you
                            # (you can also press F while the game is running)

# --- MediaPipe ---------------------------------------------------------------
MIN_DETECTION_CONFIDENCE = 0.6   # how sure MediaPipe must be to say "a face"
MIN_TRACKING_CONFIDENCE = 0.6    # how sure it must be to keep following it

# --- Calibration -------------------------------------------------------------
CALIBRATION_SECONDS = 3.0        # how long you hold a neutral face
MIN_CALIBRATION_SAMPLES = 20     # we need at least this many good frames

# --- Mouth control (units: fraction of the distance between your eyes) -------
# Anything between the two thresholds is the DEAD ZONE (ship does not move).
MOUTH_LEFT_THRESHOLD = -0.035    # more negative = you must push further left
MOUTH_RIGHT_THRESHOLD = 0.035    # larger = you must push further right

# --- Eyebrow control (same units) --------------------------------------------
EYEBROW_RAISE_THRESHOLD = 0.030  # eyebrows this far above neutral = FIRE
EYEBROW_RESET_THRESHOLD = 0.015  # must drop below this before the next shot
                                 # (keep RESET smaller than RAISE: hysteresis)

# --- Filtering ---------------------------------------------------------------
SMOOTHING = 0.4            # 0 = no smoothing (fastest), 0.8 = very smooth (laggy)
FACE_LOST_SECONDS = 0.5    # no new camera frame for this long = face lost

# --- Gameplay ----------------------------------------------------------------
PLAYER_SPEED = 330         # pixels per second
BULLET_SPEED = 620
STARTING_LIVES = 3
ALIEN_BASE_SPEED = 28      # level 1 sideways speed (pixels per second)
ALIEN_SPEED_PER_LEVEL = 10
ALIEN_DROP = 20            # how far the fleet steps down at each wall
ALIEN_FIRE_SECONDS = 1.6   # level 1: seconds between enemy shots
ALIEN_SHOT_SPEED = 170     # level 1 speed of enemy shots
HIT_PROTECTION_SECONDS = 1.5   # you blink and cannot be hit right after a hit

# --- Sound and files ---------------------------------------------------------
ENABLE_SOUND = True
CAPTURE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")

# --- Colours (R, G, B) -------------------------------------------------------
BLACK = (8, 10, 24)
WHITE = (240, 240, 250)
GREY = (120, 125, 150)
GREEN = (90, 230, 140)
RED = (240, 90, 90)
YELLOW = (250, 220, 90)
CYAN = (90, 220, 250)
PURPLE = (180, 120, 250)
ORANGE = (250, 160, 70)
PANEL_COLOUR = (20, 24, 48)

# --- Names for the states (plain strings keep things readable) ---------------
CALIBRATION = "CALIBRATION"
START_SCREEN = "START_SCREEN"
PLAYING = "PLAYING"
PAUSED = "PAUSED"
GAME_OVER = "GAME_OVER"

EYEBROWS_NEUTRAL = "EYEBROWS_NEUTRAL"
EYEBROWS_RAISED = "EYEBROWS_RAISED"


# =============================================================================
# 2. FACE MEASUREMENT
# =============================================================================
# MediaPipe Face Mesh gives 468 numbered points on the face. We only need a few.
# "A" is the eye that appears on the LEFT side of the picture, "B" the right.

EYE_A_OUTER, EYE_A_INNER = 33, 133
EYE_B_INNER, EYE_B_OUTER = 362, 263
BROW_A_POINTS = [63, 105, 66]          # middle of one eyebrow
BROW_B_POINTS = [296, 334, 293]        # middle of the other eyebrow
MOUTH_POINTS = [61, 291, 0, 17, 13, 14]  # both corners + lip centres
NOSE_BASE_POINTS = [2, 98, 327]        # under the nose: barely moves when the mouth does


class FaceMeasurement:
    """The few numbers we keep from one camera frame."""

    def __init__(self, mouth_x, brow_height, face_scale, debug_points):
        self.mouth_x = mouth_x            # sideways mouth position (see below)
        self.brow_height = brow_height    # how high the eyebrows sit above the eyes
        self.face_scale = face_scale      # eye-to-eye distance in pixels
        self.debug_points = debug_points  # dots to draw on the webcam preview


def measure_face(landmarks, image_width, image_height):
    """Turn MediaPipe landmarks into a FaceMeasurement.

    Everything is NORMALISED: we divide by the distance between the outer eye
    corners. That distance does not change when you pull faces, but it does
    get bigger/smaller as you move toward/away from the camera - so dividing
    by it cancels out camera distance and face size.
    """

    def point(index):
        # MediaPipe gives x and y from 0 to 1. Convert to real pixels so that
        # horizontal and vertical distances are in the same units.
        lm = landmarks[index]
        return (lm.x * image_width, lm.y * image_height)

    def average_point(indexes):
        points = [point(i) for i in indexes]
        return (sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points))

    # --- The face's own "sideways" and "up" directions ------------------------
    # Using the line between the eyes (instead of the picture's x axis) means a
    # slightly tilted head does not look like a mouth movement.
    eye_a = point(EYE_A_OUTER)
    eye_b = point(EYE_B_OUTER)
    face_scale = math.hypot(eye_b[0] - eye_a[0], eye_b[1] - eye_a[1])
    if face_scale < 1:
        return None                                   # nonsense data, skip frame
    sideways = ((eye_b[0] - eye_a[0]) / face_scale,   # points toward picture-right
                (eye_b[1] - eye_a[1]) / face_scale)
    up = (sideways[1], -sideways[0])                  # points toward the forehead

    # --- Mouth: how far has it slid sideways from under the nose? -------------
    mouth = average_point(MOUTH_POINTS)
    nose = average_point(NOSE_BASE_POINTS)
    mouth_x = ((mouth[0] - nose[0]) * sideways[0] +
               (mouth[1] - nose[1]) * sideways[1]) / face_scale

    # --- Eyebrows: how far above the eye corners are they? --------------------
    # We measure from the eye CORNERS (not the eyelids) because corners stay
    # put when you blink or open your eyes wide.
    eye_centre_a = average_point([EYE_A_OUTER, EYE_A_INNER])
    eye_centre_b = average_point([EYE_B_INNER, EYE_B_OUTER])
    brow_a = average_point(BROW_A_POINTS)
    brow_b = average_point(BROW_B_POINTS)
    height_a = ((brow_a[0] - eye_centre_a[0]) * up[0] +
                (brow_a[1] - eye_centre_a[1]) * up[1]) / face_scale
    height_b = ((brow_b[0] - eye_centre_b[0]) * up[0] +
                (brow_b[1] - eye_centre_b[1]) * up[1]) / face_scale
    brow_height = (height_a + height_b) / 2

    # Dots for the preview, stored as 0..1 so they fit any preview size.
    debug_points = [(p[0] / image_width, p[1] / image_height)
                    for p in (mouth, nose, brow_a, brow_b)]
    return FaceMeasurement(mouth_x, brow_height, face_scale, debug_points)


# =============================================================================
# 3. CAMERA WORKER  -  webcam + MediaPipe in a background thread
# =============================================================================
# Why a thread? Reading a webcam frame can take 30-70 ms (longer in a dark
# room). If the game waited for that, it would stutter. So the camera works in
# the background and the game simply asks "what is the newest result?".

class CameraWorker(threading.Thread):

    def __init__(self):
        super().__init__(daemon=True)   # daemon = never keeps Python alive on exit
        self.lock = threading.Lock()    # protects the three "latest" values below
        self.running = True
        self.status = "starting"        # "starting", "ok" or "error"
        self.error_message = ""
        self.frame_id = 0               # goes up by 1 for every new camera frame
        self.frame = None               # newest picture (BGR, already mirrored)
        self.measurement = None         # newest FaceMeasurement, or None = no face

    def open_camera(self):
        """Open the webcam. Returns None if it cannot be opened."""
        if sys.platform == "win32":
            # DirectShow opens much faster than the Windows default.
            camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            camera = cv2.VideoCapture(CAMERA_INDEX)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)     # second try, default driver
        if not camera.isOpened():
            camera.release()
            return None
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        return camera

    def run(self):
        """This function IS the background thread."""
        camera = self.open_camera()
        if camera is None:
            self.error_message = "Could not open the webcam."
            self.status = "error"
            return
        try:
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=MIN_TRACKING_CONFIDENCE)
        except Exception as error:      # e.g. a MediaPipe version without "solutions"
            self.error_message = "MediaPipe problem: " + str(error)
            self.status = "error"
            camera.release()
            return

        self.status = "ok"
        try:
            while self.running:
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.05)    # camera hiccup: wait and try again
                    continue
                if MIRROR_CAMERA:
                    frame = cv2.flip(frame, 1)          # 1 = flip left <-> right
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe wants RGB
                results = face_mesh.process(rgb)

                measurement = None                      # None means "no face"
                if results.multi_face_landmarks:
                    height, width = frame.shape[:2]
                    measurement = measure_face(
                        results.multi_face_landmarks[0].landmark, width, height)

                with self.lock:
                    self.frame = frame
                    self.measurement = measurement
                    self.frame_id += 1
        finally:
            # Always runs, even after an error: let go of the webcam.
            face_mesh.close()
            camera.release()

    def get_latest(self):
        """Return (frame_id, picture, measurement) for the newest frame."""
        with self.lock:
            return self.frame_id, self.frame, self.measurement

    def stop(self):
        """Ask the thread to finish and wait (briefly) until the webcam is free."""
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)


# =============================================================================
# 4. FACE CONTROLLER  -  calibration + turning measurements into commands
# =============================================================================

class FaceController:

    def __init__(self):
        self.swap_left_right = SWAP_LEFT_RIGHT
        self.last_frame_id = 0
        self.last_frame_time = time.time()
        self.start_calibration()

    # ---- Calibration --------------------------------------------------------
    def start_calibration(self):
        """Forget the old neutral face and start collecting a new one."""
        self.calibrating = True
        self.calibrated = False
        self.samples = []
        self.neutral_mouth_x = 0.0
        self.neutral_brow_height = 0.0
        self.face_scale = 0.0
        self.reset_live_values()

    def finish_calibration(self):
        """Average all the samples to get this player's neutral face."""
        count = len(self.samples)
        self.neutral_mouth_x = sum(s.mouth_x for s in self.samples) / count
        self.neutral_brow_height = sum(s.brow_height for s in self.samples) / count
        self.face_scale = sum(s.face_scale for s in self.samples) / count
        self.calibrating = False
        self.calibrated = True
        self.reset_live_values()

    def reset_live_values(self):
        """Go back to 'no input'. Used at start-up and whenever the face is lost."""
        self.face_detected = False
        self.mouth_direction = "NEUTRAL"     # "LEFT", "RIGHT" or "NEUTRAL"
        self.mouth_offset = 0.0              # + = toward the player's right
        self.brow_raise = 0.0                # + = eyebrows above neutral
        self.smooth_mouth = None             # None = restart the smoothing
        self.smooth_brow = None
        # IMPORTANT: we pretend the eyebrows are already RAISED. That way the
        # controller must first SEE neutral eyebrows before it can fire. This
        # is what stops an accidental shot when tracking comes back.
        self.eyebrow_state = EYEBROWS_RAISED

    # ---- Called once per game frame -----------------------------------------
    def update(self, frame_id, measurement):
        """Feed in the newest camera result. Returns True when ONE shot should fire."""
        now = time.time()

        # Same camera frame as last time? Nothing new to learn, and we must not
        # fire twice from one picture. If frames stop arriving, drop all input.
        if frame_id == self.last_frame_id:
            if now - self.last_frame_time > FACE_LOST_SECONDS:
                self.reset_live_values()
            return False
        self.last_frame_id = frame_id
        self.last_frame_time = now

        # No face in this frame: no movement, no shot, nothing guessed.
        if measurement is None:
            self.reset_live_values()
            return False
        self.face_detected = True

        # During calibration we only collect samples.
        if self.calibrating:
            self.samples.append(measurement)
            return False
        if not self.calibrated:
            return False

        # ---- MOUTH: left / right ---------------------------------------------
        # measurement.mouth_x grows toward the RIGHT SIDE OF THE PICTURE.
        #  * Mirrored picture (MIRROR_CAMERA = True): the picture works like a
        #    mirror, so picture-right IS the player's right. Use it as is.
        #  * Raw webcam picture: the camera looks back at you, so picture-right
        #    is the player's LEFT. Flip the sign.
        raw_offset = measurement.mouth_x - self.neutral_mouth_x
        if not MIRROR_CAMERA:
            raw_offset = -raw_offset
        if self.swap_left_right:            # manual override (F key / setting)
            raw_offset = -raw_offset
        # From here on:  negative = player's LEFT,  positive = player's RIGHT.

        raw_brow = measurement.brow_height - self.neutral_brow_height

        # Light smoothing: blend a little of the previous value into the new one.
        if self.smooth_mouth is None:
            self.smooth_mouth = raw_offset
            self.smooth_brow = raw_brow
        else:
            self.smooth_mouth = SMOOTHING * self.smooth_mouth + (1 - SMOOTHING) * raw_offset
            self.smooth_brow = SMOOTHING * self.smooth_brow + (1 - SMOOTHING) * raw_brow
        self.mouth_offset = self.smooth_mouth
        self.brow_raise = self.smooth_brow

        if self.mouth_offset < MOUTH_LEFT_THRESHOLD:
            self.mouth_direction = "LEFT"
        elif self.mouth_offset > MOUTH_RIGHT_THRESHOLD:
            self.mouth_direction = "RIGHT"
        else:
            self.mouth_direction = "NEUTRAL"        # inside the dead zone

        # ---- EYEBROWS: the two-state machine ---------------------------------
        #   NEUTRAL --(rise above RAISE threshold)--> RAISED   + fire ONE shot
        #   RAISED  --(drop below RESET threshold)--> NEUTRAL  (ready again)
        # While the state is RAISED nothing can fire, however long you hold it.
        fire = False
        if self.eyebrow_state == EYEBROWS_NEUTRAL:
            if self.brow_raise > EYEBROW_RAISE_THRESHOLD:
                self.eyebrow_state = EYEBROWS_RAISED
                fire = True
        else:
            if self.brow_raise < EYEBROW_RESET_THRESHOLD:
                self.eyebrow_state = EYEBROWS_NEUTRAL
        return fire


# =============================================================================
# 5. GAME OBJECTS  -  every picture is drawn with Pygame shapes (original art)
# =============================================================================

class Player:
    WIDTH = 56
    HEIGHT = 34

    def __init__(self):
        self.x = (FIELD_WIDTH - self.WIDTH) / 2      # x = LEFT edge of the ship
        self.y = SCREEN_HEIGHT - 70

    def move(self, direction, dt):
        """direction is "LEFT", "RIGHT" or "NEUTRAL"; dt is seconds since last frame."""
        if direction == "LEFT":
            self.x -= PLAYER_SPEED * dt
        elif direction == "RIGHT":
            self.x += PLAYER_SPEED * dt
        # Clamp:  0 <= x <= field width - ship width
        self.x = max(0, min(self.x, FIELD_WIDTH - self.WIDTH))

    def rect(self):
        return pygame.Rect(int(self.x) + 6, int(self.y) + 6, self.WIDTH - 12, self.HEIGHT - 6)

    def draw(self, surface, game_time):
        x, y, w, h = self.x, self.y, self.WIDTH, self.HEIGHT
        cx = x + w / 2
        # Flickering engine flame
        flame = 8 + 5 * math.sin(game_time * 30)
        pygame.draw.polygon(surface, ORANGE, [(cx - 7, y + h - 4), (cx + 7, y + h - 4), (cx, y + h + flame)])
        # Swept wings
        pygame.draw.polygon(surface, CYAN, [(cx, y + 8), (x, y + h), (x + 12, y + h - 12),
                                            (x + w - 12, y + h - 12), (x + w, y + h)])
        # Body and cockpit
        pygame.draw.polygon(surface, WHITE, [(cx, y), (cx - 11, y + h - 4), (cx + 11, y + h - 4)])
        pygame.draw.circle(surface, PURPLE, (int(cx), int(y + 16)), 5)
        # Wing-tip lights
        pygame.draw.circle(surface, YELLOW, (int(x + 3), int(y + h - 2)), 3)
        pygame.draw.circle(surface, YELLOW, (int(x + w - 3), int(y + h - 2)), 3)


class Alien:
    WIDTH = 40
    HEIGHT = 30
    POINTS = [30, 20, 10]          # points for kind 0, 1, 2
    COLOURS = [PURPLE, GREEN, ORANGE]

    def __init__(self, x, y, kind):
        self.x = x                 # x, y = top-left corner
        self.y = y
        self.kind = kind           # 0 = jelly, 1 = box-bot, 2 = prism

    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.WIDTH, self.HEIGHT)

    def draw(self, surface, game_time):
        cx = int(self.x + self.WIDTH / 2)
        cy = int(self.y + self.HEIGHT / 2)
        colour = self.COLOURS[self.kind]
        wiggle = math.sin(game_time * 6 + self.x * 0.05)     # -1 .. 1, per alien

        if self.kind == 0:
            # "Jelly": a dome with one big eye and three wavy tentacles.
            pygame.draw.ellipse(surface, colour, (cx - 18, cy - 14, 36, 24))
            for i in (-1, 0, 1):
                tx = cx + i * 11
                pygame.draw.line(surface, colour, (tx, cy + 6),
                                 (tx + int(4 * wiggle * (1 if i else -1)), cy + 15), 3)
            pygame.draw.circle(surface, WHITE, (cx, cy - 3), 7)
            pygame.draw.circle(surface, BLACK, (cx + int(2 * wiggle), cy - 3), 3)
        elif self.kind == 1:
            # "Box-bot": a square robot with an antenna and stomping feet.
            pygame.draw.rect(surface, colour, (cx - 15, cy - 9, 30, 20), border_radius=5)
            pygame.draw.line(surface, colour, (cx, cy - 9), (cx + int(3 * wiggle), cy - 15), 2)
            pygame.draw.circle(surface, YELLOW, (cx + int(3 * wiggle), cy - 15), 3)
            pygame.draw.rect(surface, BLACK, (cx - 10, cy - 4, 6, 6))
            pygame.draw.rect(surface, BLACK, (cx + 4, cy - 4, 6, 6))
            pygame.draw.rect(surface, BLACK, (cx - 6, cy + 5, 12, 2))
            step = 2 if wiggle > 0 else 0
            pygame.draw.rect(surface, colour, (cx - 13, cy + 11, 8, 4 - step))
            pygame.draw.rect(surface, colour, (cx + 5, cy + 11, 8, 2 + step))
        else:
            # "Prism": a diamond with flapping fins and a glowing core.
            flap = int(5 * wiggle)
            pygame.draw.polygon(surface, colour, [(cx - 10, cy), (cx - 20, cy - 6 + flap), (cx - 20, cy + 6 + flap)])
            pygame.draw.polygon(surface, colour, [(cx + 10, cy), (cx + 20, cy - 6 + flap), (cx + 20, cy + 6 + flap)])
            pygame.draw.polygon(surface, colour, [(cx, cy - 15), (cx + 13, cy), (cx, cy + 15), (cx - 13, cy)])
            pygame.draw.circle(surface, YELLOW, (cx, cy), 5)
            pygame.draw.circle(surface, BLACK, (cx, cy), 2)


class Bullet:
    """One player shot. Travels straight up."""

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def rect(self):
        return pygame.Rect(int(self.x) - 3, int(self.y) - 9, 6, 18)

    def draw(self, surface):
        pygame.draw.rect(surface, YELLOW, self.rect(), border_radius=3)
        pygame.draw.rect(surface, WHITE, (int(self.x) - 1, int(self.y) - 7, 2, 10))


class AlienShot:
    """One enemy 'goo drop'. Falls straight down while wobbling."""

    def __init__(self, x, y, speed):
        self.x = x
        self.y = y
        self.speed = speed

    def rect(self):
        return pygame.Rect(int(self.x) - 5, int(self.y) - 7, 10, 14)

    def draw(self, surface, game_time):
        wobble = int(2 * math.sin(game_time * 14 + self.y * 0.1))
        pygame.draw.circle(surface, RED, (int(self.x) + wobble, int(self.y)), 6)
        pygame.draw.circle(surface, ORANGE, (int(self.x) + wobble, int(self.y) - 7), 3)


class Particle:
    """One spark of an explosion."""

    def __init__(self, x, y, colour):
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(40, 190)
        self.x = x
        self.y = y
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.life = random.uniform(0.25, 0.6)     # seconds left to live
        self.colour = colour


# =============================================================================
# SOUND  -  tiny beeps made from maths, so there are no sound files to download
# =============================================================================

def make_tone(start_hz, end_hz, seconds, volume=0.25, noise=False):
    """Build a short sound that slides from one pitch to another and fades out."""
    sample_rate = 22050
    count = int(sample_rate * seconds)
    samples = array.array("h")              # "h" = 16-bit numbers
    phase = 0.0
    for i in range(count):
        progress = i / count
        phase += 2 * math.pi * (start_hz + (end_hz - start_hz) * progress) / sample_rate
        wave = random.uniform(-1, 1) if noise else math.sin(phase)
        samples.append(int(32767 * volume * (1 - progress) * wave))
    return pygame.mixer.Sound(buffer=samples.tobytes())


def make_sounds():
    """Returns a dictionary of sounds, or an empty one if sound is unavailable."""
    if not ENABLE_SOUND:
        return {}
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init(22050, -16, 1, 512)
        return {
            "shoot": make_tone(900, 300, 0.12),
            "boom": make_tone(0, 0, 0.18, 0.22, noise=True),
            "hit": make_tone(300, 60, 0.45, 0.3),
            "level": make_tone(400, 1000, 0.35),
        }
    except Exception:
        return {}        # no speakers / no audio device: play silently


# =============================================================================
# 6. THE GAME
# =============================================================================

class Game:

    def __init__(self, camera=None):
        pygame.mixer.pre_init(22050, -16, 1, 512)
        pygame.init()
        pygame.display.set_caption("Face Invaders - ENGR-126 Project 9")
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()

        font_names = "consolas,couriernew,dejavusansmono,monospace"
        self.font_small = pygame.font.SysFont(font_names, 15)
        self.font = pygame.font.SysFont(font_names, 20, bold=True)
        self.font_big = pygame.font.SysFont(font_names, 34, bold=True)
        self.font_huge = pygame.font.SysFont(font_names, 58, bold=True)

        self.sounds = make_sounds()

        # Start the webcam + MediaPipe in the background.
        self.camera = camera if camera is not None else CameraWorker()
        self.camera.start()
        self.face = FaceController()

        self.running = True
        self.game_time = 0.0
        self.latest_frame = None
        self.latest_measurement = None
        self.preview_surface = None
        self.preview_frame_id = -1
        self.stars = [[random.uniform(0, FIELD_WIDTH), random.uniform(0, SCREEN_HEIGHT),
                       random.uniform(15, 70)] for _ in range(70)]

        self.reset_game()
        self.begin_calibration()

    # ---- Starting / resetting -----------------------------------------------
    def reset_game(self):
        """Put every game value back to a fresh game."""
        self.player = Player()
        self.score = 0
        self.lives = STARTING_LIVES
        self.level = 1
        self.shots_fired = 0          # shown on screen: proves one shot per raise
        self.bullets = []
        self.alien_shots = []
        self.particles = []
        self.protect_timer = 0.0      # > 0 while the ship is blinking after a hit
        self.shot_message_timer = 0.0
        self.banner_text = ""
        self.banner_timer = 0.0
        self.keyboard_fire = False
        self.capture_surface = None
        self.capture_path = ""
        self.capture_error = ""
        self.start_level()

    def begin_calibration(self):
        self.face.start_calibration()
        self.calibration_elapsed = 0.0
        self.state = CALIBRATION
        self.state_time = 0.0

    def set_state(self, new_state):
        self.state = new_state
        self.state_time = 0.0

    def start_level(self):
        """Build the fleet for the current level. Higher level = harder."""
        rows = min(2 + self.level // 2, 4)        # level 1: 2 rows ... max 4
        columns = 6 if self.level < 3 else 7
        spacing_x, spacing_y = 70, 48
        left = (FIELD_WIDTH - (columns - 1) * spacing_x - Alien.WIDTH) / 2
        self.aliens = []
        for row in range(rows):
            for column in range(columns):
                self.aliens.append(Alien(left + column * spacing_x, 70 + row * spacing_y, row % 3))
        self.aliens_at_start = len(self.aliens)
        self.alien_direction = 1                  # 1 = moving right, -1 = moving left
        self.alien_fire_timer = 2.0               # a calm moment before the first enemy shot
        self.alien_shots = []

    # ---- Small helpers --------------------------------------------------------
    def play(self, name):
        if name in self.sounds:
            self.sounds[name].play()

    def explode(self, x, y, colour, amount=14):
        for _ in range(amount):
            self.particles.append(Particle(x, y, colour))

    def fire_bullet(self):
        """Create exactly one bullet at the ship's nose."""
        self.bullets.append(Bullet(self.player.x + Player.WIDTH / 2, self.player.y))
        self.shots_fired += 1
        self.shot_message_timer = 0.5
        self.play("shoot")

    # ---- Input ----------------------------------------------------------------
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pygame.K_ESCAPE:
                    self.running = False
                elif key == pygame.K_f:
                    self.face.swap_left_right = not self.face.swap_left_right
                elif key == pygame.K_c and self.state != GAME_OVER:
                    self.reset_game()               # C = recalibrate (new game)
                    self.begin_calibration()
                elif self.state == CALIBRATION and key == pygame.K_k:
                    self.set_state(START_SCREEN)    # K = skip, keyboard-only test
                elif self.state == START_SCREEN and key == pygame.K_SPACE:
                    self.set_state(PLAYING)
                elif self.state == PLAYING and key == pygame.K_SPACE:
                    self.keyboard_fire = True       # debug: one shot per key PRESS
                elif self.state == PLAYING and key == pygame.K_p:
                    self.set_state(PAUSED)
                elif self.state == PAUSED and key == pygame.K_p:
                    # Forget whatever the face did during the pause, so that
                    # un-pausing can never fire a surprise shot.
                    self.face.reset_live_values()
                    self.set_state(PLAYING)
                elif self.state == GAME_OVER and key == pygame.K_r:
                    self.reset_game()               # R = restart, calibrate again
                    self.begin_calibration()        # (the next player may be different)

    def steering(self):
        """Face direction, unless a debug arrow key is held down."""
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            return "LEFT"
        if keys[pygame.K_RIGHT]:
            return "RIGHT"
        return self.face.mouth_direction

    # ---- Update: runs once per frame -----------------------------------------
    def update(self, dt):
        self.game_time += dt
        self.state_time += dt

        # Ask the camera thread for its newest result.
        frame_id, self.latest_frame, self.latest_measurement = self.camera.get_latest()
        self.latest_frame_id = frame_id

        for star in self.stars:                    # scrolling star background
            star[1] += star[2] * dt
            if star[1] > SCREEN_HEIGHT:
                star[0], star[1] = random.uniform(0, FIELD_WIDTH), 0

        if self.state == GAME_OVER or self.state == PAUSED:
            return                                 # face controls are switched off

        fire = self.face.update(frame_id, self.latest_measurement)

        if self.state == CALIBRATION:
            self.update_calibration(dt)
        elif self.state == START_SCREEN:
            # The ship is "live" here so you can TEST left/right before playing.
            self.player.move(self.steering(), dt)
            # Raising your eyebrows starts the game (after a short safety pause).
            if fire and self.state_time > 1.5:
                self.set_state(PLAYING)
        elif self.state == PLAYING:
            self.update_playing(dt, fire)

    def update_calibration(self, dt):
        # The countdown only runs while a face is visible.
        if self.face.face_detected:
            self.calibration_elapsed += dt
        enough_time = self.calibration_elapsed >= CALIBRATION_SECONDS
        enough_samples = len(self.face.samples) >= MIN_CALIBRATION_SAMPLES
        if enough_time and enough_samples:
            self.face.finish_calibration()
            self.set_state(START_SCREEN)

    def update_playing(self, dt, fire):
        # ---- Player ----
        self.player.move(self.steering(), dt)
        if fire or self.keyboard_fire:
            self.fire_bullet()
        self.keyboard_fire = False
        self.protect_timer = max(0.0, self.protect_timer - dt)
        self.shot_message_timer = max(0.0, self.shot_message_timer - dt)
        self.banner_timer = max(0.0, self.banner_timer - dt)

        # ---- Player bullets ----
        for bullet in self.bullets:
            bullet.y -= BULLET_SPEED * dt
        self.bullets = [b for b in self.bullets if b.y > 30]

        # ---- Alien fleet: slide sideways, step down at the walls ----
        # The fleet speeds up with each level AND as its numbers shrink.
        alive_fraction = len(self.aliens) / max(1, self.aliens_at_start)
        speed = (ALIEN_BASE_SPEED + ALIEN_SPEED_PER_LEVEL * (self.level - 1)) * (2.2 - 1.2 * alive_fraction)
        step = speed * self.alien_direction * dt
        hit_wall = any(a.x + step < 4 or a.x + step + Alien.WIDTH > FIELD_WIDTH - 4 for a in self.aliens)
        if hit_wall:
            self.alien_direction = -self.alien_direction
            for alien in self.aliens:
                alien.y += ALIEN_DROP
        else:
            for alien in self.aliens:
                alien.x += step

        # ---- Alien shots ----
        self.alien_fire_timer -= dt
        max_shots = 2 + self.level
        if self.alien_fire_timer <= 0 and self.aliens and len(self.alien_shots) < max_shots:
            shooter = random.choice(self.aliens)
            # use the lowest alien in that column so shots never pass through friends
            column = [a for a in self.aliens if abs(a.x - shooter.x) < 5]
            shooter = max(column, key=lambda a: a.y)
            shot_speed = min(320, ALIEN_SHOT_SPEED + 20 * (self.level - 1))
            self.alien_shots.append(AlienShot(shooter.x + Alien.WIDTH / 2, shooter.y + Alien.HEIGHT, shot_speed))
            self.alien_fire_timer = max(0.6, ALIEN_FIRE_SECONDS - 0.2 * (self.level - 1)) * random.uniform(0.7, 1.3)
        for shot in self.alien_shots:
            shot.y += shot.speed * dt
        self.alien_shots = [s for s in self.alien_shots if s.y < SCREEN_HEIGHT + 20]

        # ---- Collisions: player bullets vs aliens ----
        for bullet in self.bullets[:]:
            for alien in self.aliens[:]:
                if bullet.rect().colliderect(alien.rect()):
                    self.aliens.remove(alien)
                    self.bullets.remove(bullet)
                    self.score += Alien.POINTS[alien.kind]
                    self.explode(alien.x + Alien.WIDTH / 2, alien.y + Alien.HEIGHT / 2, Alien.COLOURS[alien.kind])
                    self.play("boom")
                    break                           # this bullet is used up

        # ---- Collisions: alien shots vs player ----
        if self.protect_timer <= 0:
            for shot in self.alien_shots:
                if shot.rect().colliderect(self.player.rect()):
                    self.lose_life()
                    break

        # ---- Fleet reached the player's row: lose a life, fleet goes back up ----
        if self.aliens and max(a.y for a in self.aliens) + Alien.HEIGHT >= self.player.y:
            top = min(a.y for a in self.aliens)
            for alien in self.aliens:
                alien.y -= top - 70
            self.lose_life()

        # ---- Explosion sparks ----
        for particle in self.particles:
            particle.x += particle.vx * dt
            particle.y += particle.vy * dt
            particle.life -= dt
        self.particles = [p for p in self.particles if p.life > 0]

        # ---- Level cleared ----
        if not self.aliens and self.state == PLAYING:
            self.score += 50 * self.level           # clear bonus
            self.level += 1
            self.banner_text = "LEVEL " + str(self.level)
            self.banner_timer = 1.8
            self.play("level")
            self.start_level()

    def lose_life(self):
        self.lives -= 1
        self.alien_shots = []
        self.protect_timer = HIT_PROTECTION_SECONDS
        self.explode(self.player.x + Player.WIDTH / 2, self.player.y + 15, CYAN, 26)
        self.play("hit")
        if self.lives <= 0:
            self.game_over()

    # ---- Game over + face photo -----------------------------------------------
    def game_over(self):
        self.capture_game_over_face()
        self.set_state(GAME_OVER)

    def capture_game_over_face(self):
        """Save the current webcam picture into the local captures folder.

        The picture is only ever written to this computer. Nothing here talks
        to the internet. To delete your photos, just delete the captures folder.
        """
        self.capture_surface = None
        self.capture_path = ""
        self.capture_error = ""
        frame = self.latest_frame
        if frame is None:
            self.capture_error = "No webcam picture was available."
            return
        try:
            os.makedirs(CAPTURE_FOLDER, exist_ok=True)       # create folder if missing
            file_name = datetime.now().strftime("game_over_%Y%m%d_%H%M%S.png")
            path = os.path.join(CAPTURE_FOLDER, file_name)
            # Encode to PNG in memory, then write it with normal Python. (This
            # also works when the folder path contains accented letters, which
            # cv2.imwrite cannot handle on Windows.)
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise OSError("could not encode the picture")
            with open(path, "wb") as file:
                file.write(png.tobytes())
            self.capture_path = path
        except OSError as error:
            self.capture_error = "Could not save photo: " + str(error)
        # Show the photo on the game-over screen even if saving failed.
        self.capture_surface = self.frame_to_surface(frame, 360, 270)

    def frame_to_surface(self, frame, width, height):
        """Convert an OpenCV picture (BGR) into a Pygame picture (RGB)."""
        small = cv2.resize(frame, (width, height))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        return pygame.image.frombuffer(rgb.tobytes(), (width, height), "RGB")

    # ---- Drawing ---------------------------------------------------------------
    def text(self, message, font, colour, x, y, centre=False):
        image = font.render(message, True, colour)
        if centre:
            x = x - image.get_width() // 2
        self.screen.blit(image, (x, y))

    def draw(self):
        self.screen.fill(BLACK)
        for star in self.stars:
            size = 2 if star[2] > 45 else 1
            pygame.draw.rect(self.screen, GREY, (int(star[0]), int(star[1]), size, size))

        if self.state == GAME_OVER:
            self.draw_game_over()
            return

        middle = FIELD_WIDTH // 2
        if self.state == CALIBRATION:
            self.draw_calibration(middle)
        elif self.state == START_SCREEN:
            self.draw_start_screen(middle)
        else:
            self.draw_playfield(middle)
        self.draw_panel()

    def draw_calibration(self, middle):
        self.text("FACE INVADERS", self.font_huge, CYAN, middle, 110, centre=True)
        if self.camera.status == "starting":
            self.text("Starting the webcam...", self.font_big, WHITE, middle, 250, centre=True)
        elif self.camera.status == "error":
            self.text("CAMERA PROBLEM", self.font_big, RED, middle, 230, centre=True)
            self.text(self.camera.error_message[:60], self.font_small, WHITE, middle, 285, centre=True)
            self.text("Close Zoom/Teams/Camera, then restart the game.", self.font_small, WHITE, middle, 310, centre=True)
            self.text("K = try the game with the keyboard     ESC = quit", self.font_small, GREY, middle, 350, centre=True)
        else:
            self.text("CALIBRATING...", self.font_big, YELLOW, middle, 210, centre=True)
            if self.face.face_detected:
                remaining = max(0.0, CALIBRATION_SECONDS - self.calibration_elapsed)
                self.text("Keep a relaxed, neutral face.", self.font, WHITE, middle, 280, centre=True)
                self.text("Look at the camera and hold still.", self.font, WHITE, middle, 310, centre=True)
                self.text("Calibration: %.1f seconds" % remaining, self.font_big, GREEN, middle, 370, centre=True)
            else:
                self.text("Face not detected.", self.font, RED, middle, 280, centre=True)
                self.text("Please look at the camera.", self.font, RED, middle, 310, centre=True)
            # progress bar
            fraction = min(1.0, self.calibration_elapsed / CALIBRATION_SECONDS)
            pygame.draw.rect(self.screen, GREY, (middle - 150, 430, 300, 14), 2)
            pygame.draw.rect(self.screen, GREEN, (middle - 148, 432, int(296 * fraction), 10))

    def draw_start_screen(self, middle):
        self.text("FACE INVADERS", self.font_huge, CYAN, middle, 60, centre=True)
        if self.face.calibrated:
            self.text("CALIBRATION COMPLETE", self.font_big, GREEN, middle, 140, centre=True)
            start_line = "RAISE YOUR EYEBROWS TO START"
        else:
            self.text("CALIBRATION REQUIRED  (press C)", self.font, RED, middle, 148, centre=True)
            start_line = "KEYBOARD TEST: PRESS SPACE TO START"
        lines = [
            "Test your controls now - the ship below is live:",
            "",
            "Push your mouth toward YOUR left   ->  ship goes LEFT",
            "Push your mouth toward YOUR right  ->  ship goes RIGHT",
            "Raise your eyebrows                ->  ONE shot",
            "",
            "Ship going the wrong way?  Press F to flip left/right.",
        ]
        for i, line in enumerate(lines):
            self.text(line, self.font_small, WHITE, middle, 215 + i * 24, centre=True)
        if int(self.game_time * 2) % 2 == 0:
            self.text(start_line, self.font, YELLOW, middle, 420, centre=True)
        self.player.draw(self.screen, self.game_time)

    def draw_playfield(self, middle):
        for alien in self.aliens:
            alien.draw(self.screen, self.game_time)
        for bullet in self.bullets:
            bullet.draw(self.screen)
        for shot in self.alien_shots:
            shot.draw(self.screen, self.game_time)
        for particle in self.particles:
            pygame.draw.circle(self.screen, particle.colour, (int(particle.x), int(particle.y)), 2)

        # After a hit the ship blinks while it is protected.
        if self.protect_timer <= 0 or int(self.game_time * 12) % 2 == 0:
            self.player.draw(self.screen, self.game_time)

        # Score bar
        pygame.draw.rect(self.screen, PANEL_COLOUR, (0, 0, FIELD_WIDTH, 36))
        self.text("SCORE: %d" % self.score, self.font, WHITE, 14, 8)
        self.text("LIVES: %d" % self.lives, self.font, RED if self.lives == 1 else WHITE, middle, 8, centre=True)
        self.text("LEVEL: %d" % self.level, self.font, WHITE, FIELD_WIDTH - 130, 8)

        if self.banner_timer > 0:
            self.text(self.banner_text, self.font_huge, YELLOW, middle, 250, centre=True)
        if self.state == PLAYING and not self.face.face_detected and self.face.calibrated:
            self.text("FACE NOT DETECTED", self.font_big, RED, middle, 330, centre=True)
        if self.state == PAUSED:
            self.text("PAUSED", self.font_huge, WHITE, middle, 250, centre=True)
            self.text("Press P to continue", self.font, WHITE, middle, 330, centre=True)

    def draw_panel(self):
        """Right-hand side: webcam preview and live face-control read-out."""
        left = FIELD_WIDTH
        pygame.draw.rect(self.screen, PANEL_COLOUR, (left, 0, PANEL_WIDTH, SCREEN_HEIGHT))
        pygame.draw.line(self.screen, GREY, (left, 0), (left, SCREEN_HEIGHT), 2)
        x = left + 10
        face = self.face

        # ---- Webcam preview (only rebuilt when a new frame has arrived) ----
        if self.latest_frame is not None and self.latest_frame_id != self.preview_frame_id:
            self.preview_surface = self.frame_to_surface(self.latest_frame, 240, 180)
            self.preview_frame_id = self.latest_frame_id
            if self.latest_measurement is not None:      # dots: mouth, nose, eyebrows
                for px, py in self.latest_measurement.debug_points:
                    pygame.draw.circle(self.preview_surface, GREEN, (int(px * 240), int(py * 180)), 3)
        if self.preview_surface is not None:
            self.screen.blit(self.preview_surface, (x, 10))
        else:
            pygame.draw.rect(self.screen, BLACK, (x, 10, 240, 180))
            self.text("no camera picture", self.font_small, GREY, x + 50, 90)
        pygame.draw.rect(self.screen, GREY, (x, 10, 240, 180), 1)

        # ---- Status lines ----
        y = 204
        if face.face_detected:
            self.text("FACE: DETECTED", self.font, GREEN, x, y)
        else:
            self.text("FACE: NOT DETECTED", self.font, RED, x, y)
        y += 28
        if not face.calibrated:
            self.text("CALIBRATION REQUIRED", self.font, YELLOW, x, y)
        elif not face.face_detected:
            self.text("MOUTH: --", self.font, GREY, x, y)
            self.text("EYEBROWS: --", self.font, GREY, x, y + 28)
        else:
            colour = WHITE if face.mouth_direction == "NEUTRAL" else CYAN
            self.text("MOUTH: " + face.mouth_direction, self.font, colour, x, y)
            if face.eyebrow_state == EYEBROWS_RAISED:
                self.text("EYEBROWS: RAISED", self.font, ORANGE, x, y + 28)
            else:
                self.text("EYEBROWS: READY", self.font, WHITE, x, y + 28)
        y += 56
        # "FIRE!" flashes briefly after each shot - never continuously.
        if self.shot_message_timer > 0:
            self.text("FIRE!  SHOT FIRED", self.font, YELLOW, x, y)
        y += 28
        self.text("SHOTS FIRED: %d" % self.shots_fired, self.font, WHITE, x, y)

        # ---- Tuning gauges: where your face is compared with the thresholds ----
        y += 44
        self.text("mouth offset: %+.3f" % face.mouth_offset, self.font_small, GREY, x, y)
        self.draw_gauge(x, y + 20, face.mouth_offset, -0.12, 0.12,
                        [MOUTH_LEFT_THRESHOLD, MOUTH_RIGHT_THRESHOLD])
        y += 50
        self.text("eyebrow raise: %+.3f" % face.brow_raise, self.font_small, GREY, x, y)
        self.draw_gauge(x, y + 20, face.brow_raise, -0.03, 0.09,
                        [EYEBROW_RESET_THRESHOLD, EYEBROW_RAISE_THRESHOLD])

        # ---- Key help ----
        y = SCREEN_HEIGHT - 122
        flip = "ON" if face.swap_left_right else "off"
        for line in ["ESC quit      P pause", "C recalibrate",
                     "F flip left/right: " + flip, "",
                     "Debug keys: arrows move,", "SPACE fires"]:
            self.text(line, self.font_small, GREY, x, y)
            y += 19

    def draw_gauge(self, x, y, value, low, high, marks):
        """A bar with threshold marks (yellow) and a dot for the live value."""
        width = 240
        pygame.draw.rect(self.screen, BLACK, (x, y, width, 12))
        pygame.draw.rect(self.screen, GREY, (x, y, width, 12), 1)
        for mark in marks:
            mark_x = x + int((mark - low) / (high - low) * width)
            pygame.draw.line(self.screen, YELLOW, (mark_x, y - 2), (mark_x, y + 13), 2)
        value = max(low, min(high, value))
        dot_x = x + int((value - low) / (high - low) * width)
        pygame.draw.circle(self.screen, GREEN, (dot_x, y + 6), 5)

    def draw_game_over(self):
        middle = SCREEN_WIDTH // 2
        self.text("GAME OVER", self.font_huge, RED, middle, 30, centre=True)
        self.text("FINAL SCORE: %d" % self.score, self.font_big, WHITE, middle, 105, centre=True)
        self.text("LEVEL: %d" % self.level, self.font, WHITE, middle, 150, centre=True)

        if self.capture_surface is not None:
            x, y = middle - 180, 190
            self.screen.blit(self.capture_surface, (x, y))
            pygame.draw.rect(self.screen, YELLOW, (x - 3, y - 3, 366, 276), 3)
        else:
            self.text("(no photo)", self.font, GREY, middle, 310, centre=True)

        if self.capture_path:
            self.text("Saved on this computer only:", self.font_small, GREY, middle, 478, centre=True)
            self.text("captures/" + os.path.basename(self.capture_path), self.font_small, GREEN, middle, 498, centre=True)
        if self.capture_error:
            self.text(self.capture_error[:90], self.font_small, RED, middle, 498, centre=True)

        self.text("Press R to restart", self.font, YELLOW, middle, 545, centre=True)
        self.text("Press ESC to quit", self.font, WHITE, middle, 575, centre=True)

    # ---- Main loop + cleanup ---------------------------------------------------
    def run(self):
        try:
            while self.running:
                # dt = seconds since the last frame (capped so a hiccup cannot
                # teleport things across the screen).
                dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
                self.handle_events()
                self.update(dt)
                self.draw()
                pygame.display.flip()
        finally:
            self.cleanup()          # runs on ESC, window close, AND on errors

    def cleanup(self):
        """Stop the camera thread, release the webcam, close every window."""
        self.camera.stop()
        cv2.destroyAllWindows()
        pygame.quit()


# =============================================================================
# 7. START HERE
# =============================================================================

def main():
    # Friendly message if the installed MediaPipe is too new for this program.
    if not hasattr(mp, "solutions"):
        print("This MediaPipe version has no 'solutions' module.")
        print("Fix:  pip install mediapipe==0.10.21   (with Python 3.9 - 3.12)")
        return
    Game().run()


if __name__ == "__main__":
    main()
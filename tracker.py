# Webcam head tracking for Blender — capture + pose estimation thread.
# Uses MediaPipe Face Landmarker (478 points) + OpenCV solvePnP for 6-DoF pose.
# Runs entirely off the main Blender thread; the UI reads the latest pose safely.

import math
import os
import threading
import time

import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# MediaPipe FaceMesh landmark indices we need for pose solving
LM_NOSE = 1
LM_CHIN = 152
LM_EYE_A = 33    # outer eye corner (one side)
LM_EYE_B = 263   # outer eye corner (other side)
LM_MOUTH_A = 61
LM_MOUTH_B = 291

# Nose-bridge position in the canonical model (mm). Using this landmark's
# *actual* image position for translation tracking makes position
# independent of head yaw/pitch: the bridge sits on the head's centreline,
# unlike the nose tip, which swings sideways in 3D when the head turns and
# couples rotation into the left/right channel.
BRIDGE_3D = np.array([0.0, -10.0, -12.0], dtype=np.float64)

# Canonical 3D head model (millimetres), consistent with image conventions:
# +x image-right, +y image-down, +z into the head (away from the nose).
# A head facing the camera then maps to R ~ identity, tvec.z ~ distance.
MODEL_3D = np.array([
    [0.0,    0.0,   0.0],     # nose tip
    [0.0,  105.0,  25.0],     # chin (below nose, slightly behind)
    [-32.0, -25.0,  60.0],    # eye A (image-left)
    [32.0,  -25.0,  60.0],    # eye B (image-right)
    [-25.0,  45.0,  55.0],    # mouth A
    [25.0,   45.0,  55.0],    # mouth B
], dtype=np.float64)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "face_landmarker.task")
HAND_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models", "hand_landmarker.task")

# MediaPipe HandMesh landmark indices used for gesture detection
HAND_WRIST = 0
HAND_THUMB_MCP = 2
HAND_INDEX_MCP = 5
HAND_INDEX_TIP = 8
HAND_MIDDLE_MCP = 9
HAND_MIDDLE_TIP = 12
HAND_RING_MCP = 13
HAND_RING_TIP = 16
HAND_PINKY_MCP = 17
HAND_PINKY_TIP = 20

# Tracked-plane vertices: the three knuckles (MCP joints). Knuckles sit on
# the palm side and barely move while fingers open/close, so the plane
# stays stable through the activation motion; the distal-tip averages
# tried before jittered with finger curl and produced edge-case flips
# (user report 2026-12-22).
KNUCKLE_IDX = (HAND_THUMB_MCP, HAND_INDEX_MCP, HAND_PINKY_MCP)

# Picture-in-picture preview size. The addon reads this constant, so the
# overlay and the capture-thread resize share one source of truth.
# Enlarged ~25% on 2026-12-22 (more overlay elements to read).
PREVIEW_SIZE = (300, 225)


class HeadTracker:
    """Grabs webcam frames in a background thread and estimates head pose.

    Exposed pose (all angles in degrees, distances in metres):
        yaw    head turn left/right   (+ = head turns to subject's right)
        pitch  head nod up/down       (+ = looking down)
        roll   head tilt              (+ = tilt to subject's right)
        x, y   head position          (+ right, + up), relative to optical axis
        z      forward distance from camera (nose)
        detected, last_seen, fps
    Neutral (re-centre) offset is tracked separately; call set_neutral().
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._cap = None
        self._lm = None
        self._hand_lm = None          # HandLandmarker (gesture control)
        self._hands = None            # latest per-hand gesture data
        self.running = False

        self._raw = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                     "x": 0.0, "y": 0.0, "z": 0.5,
                     "detected": False, "last_seen": 0.0}
        self._neutral = None          # dict with same keys, set on calibrate
        self.fps = 0.0
        self.device_index = 0
        self.hfov = 60.0
        # Live preview for the UI overlay (updated every captured frame).
        self.preview_size = PREVIEW_SIZE
        # Work flags set by the addon each tick: hand inference only runs
        # while gestures are enabled, and preview-side work (frame resize,
        # face box, nose anchor) only while the preview is shown — both
        # were unconditional before the 2026-12-22 perf pass.
        self.hand_gestures_enabled = True
        self.preview_enabled = True
        # Parallel hand inference: the capture loop publishes the latest
        # frame here and a dedicated thread runs the HandLandmarker off
        # the capture path (2026-12-22 perf pass). Frames published while
        # that thread is busy are overwritten, so hand inference
        # self-throttles to its own speed (~20 Hz) with one inference of
        # gesture latency.
        self._hand_thread = None
        self._hand_img_lock = threading.Lock()
        self._hand_img_slot = None
        self._preview = None          # latest downscaled RGB frame (numpy)
        self._face_box = None         # normalised (x0, y0, x1, y1) or None
        self._nose2d = None           # normalised face-centre anchor for the
                                      # orientation triad overlay, or None

    # ------------------------------------------------------------------ life

    def start(self, device_index=0, width=640, height=480, hfov=60.0):
        if self.running and self._thread is not None and self._thread.is_alive():
            return True, "Already running"
        if self.running:
            # stale flag with a dead thread — clean up and restart
            self.running = False
            self._cleanup_media()
        if not os.path.isfile(MODEL_PATH):
            return False, "Model file missing: %s" % MODEL_PATH

        base = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        try:
            self._lm = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            return False, "MediaPipe init failed: %s" % exc

        # Hand landmarker for gesture control. Optional: if the model is
        # missing or fails to load, head tracking still works normally.
        self._hand_lm = None
        if os.path.isfile(HAND_MODEL_PATH):
            try:
                hand_opts = vision.HandLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(
                        model_asset_path=HAND_MODEL_PATH),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    # 0.5 -> 0.7: face/beard textures fired hand detections
                    # at low confidence (user report 2026-12-22); real
                    # hands at gesturing distance score well above this.
                    min_hand_detection_confidence=0.7,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._hand_lm = vision.HandLandmarker.create_from_options(
                    hand_opts)
            except Exception:
                self._hand_lm = None

        self.device_index = device_index
        self.hfov = hfov
        ok = self._open_capture(device_index, width, height)
        if not ok:
            self._cleanup_media()
            return False, ("Could not open webcam at index %d. "
                           "Try another device index." % device_index)

        self._neutral = None
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="HeadTracker")
        self._thread.start()
        # Spawned only once running=True: _hand_loop's while-condition
        # reads it, so spawning earlier would exit the thread instantly.
        if self._hand_lm is not None and (
                self._hand_thread is None
                or not self._hand_thread.is_alive()):
            self._hand_thread = threading.Thread(target=self._hand_loop,
                                                 daemon=True,
                                                 name="HandTracker")
            self._hand_thread.start()
        return True, "Tracking started"

    def stop(self):
        self.running = False
        # Wait for REAL death before closing the models: a timed join that
        # expires would leave a thread inside detect_for_video / cap.read
        # while _cleanup_media closes the C++ objects underneath it (a
        # use-after-free crash, not a Python exception). The 5 s cap keeps
        # a wedged driver from hanging stop forever; both threads are
        # daemons and re-check `running` every iteration.
        for th in (self._thread, self._hand_thread):
            if th is not None:
                deadline = time.time() + 5.0
                while th.is_alive() and time.time() < deadline:
                    th.join(0.1)
        self._thread = None
        self._hand_thread = None
        self._cleanup_media()

    def _cleanup_media(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._lm is not None:
            try:
                self._lm.close()
            except Exception:
                pass
            self._lm = None
        if self._hand_lm is not None:
            try:
                self._hand_lm.close()
            except Exception:
                pass
            self._hand_lm = None

    def _open_capture(self, device_index, width, height):
        self._cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(device_index)  # fallback backend
        if not self._cap.isOpened():
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        return True

    # ------------------------------------------------------------------ loop

    def _loop(self):
        ts_ms = 0
        frames = 0
        fps_t = time.time()
        while self.running:
            cap = self._cap
            if cap is None:
                break  # stop() released the capture underneath us
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.03)
                continue

            try:
                rgb = self._prepare(frame)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms += 33
                result = self._lm.detect_for_video(mp_img, ts_ms)
            except Exception:
                time.sleep(0.03)
                continue

            # --- hand landmarks: publish the frame for the parallel hand
            # thread (inference runs off the capture path; see _hand_loop)
            if self._hand_lm is not None and self.hand_gestures_enabled:
                with self._hand_img_lock:
                    self._hand_img_slot = (mp_img, ts_ms)

            # --- live preview for the UI overlay (only while shown) ---
            prev = None
            if self.preview_enabled:
                try:
                    pw, ph = self.preview_size
                    prev = cv2.resize(rgb, (pw, ph),
                                      interpolation=cv2.INTER_AREA)
                except Exception:
                    prev = None
            box = None
            nose2d = None
            # The face box is computed EVERY frame: the hand thread uses it
            # to reject beard/face false-positive hand detections (a
            # detection whose palm lands inside the face box). The nose
            # anchor still feeds only the preview overlay.
            if result.face_landmarks:
                try:
                    lms = result.face_landmarks[0]
                    box = (min(p.x for p in lms), min(p.y for p in lms),
                           max(p.x for p in lms), max(p.y for p in lms))
                    if self.preview_enabled:
                        n = len(lms)
                        # face centre = anchor for the orientation triad
                        nose2d = (sum(p.x for p in lms) / n,
                                  sum(p.y for p in lms) / n)
                except Exception:
                    box = None
            with self._lock:
                self._preview = prev
                self._face_box = box
                self._nose2d = nose2d

            if result.face_landmarks:
                try:
                    pose = self._solve_pose(result.face_landmarks[0],
                                            frame.shape[1], frame.shape[0])
                except Exception:
                    pose = None  # never let one bad frame kill the thread
                if pose is not None:
                    with self._lock:
                        self._raw.update(pose)
                        self._raw["detected"] = True
                        self._raw["last_seen"] = time.time()

            frames += 1
            now = time.time()
            if now - fps_t >= 1.0:
                self.fps = frames / (now - fps_t)
                frames = 0
                fps_t = now

    # ------------------------------------------------------------- hand thread

    def _hand_loop(self):
        """Parallel hand-inference thread (see _hand_img_slot): consumes
        the latest published frame and runs the HandLandmarker off the
        capture thread, overlapping face inference instead of adding to
        it. Frames published while it is busy are overwritten, so this
        self-throttles to the inference speed (~20 Hz) with one inference
        of gesture latency."""
        while self.running:
            with self._hand_img_lock:
                item = self._hand_img_slot
                self._hand_img_slot = None
            if item is None:
                time.sleep(0.01)
                continue
            mp_img, ts_ms = item
            try:
                hres = self._hand_lm.detect_for_video(mp_img, ts_ms)
                self._process_hands(hres)
            except Exception:
                pass

    # ------------------------------------------------------------- prepare

    def _prepare(self, frame):
        """BGR -> RGB, with a gamma boost when the scene is very dark
        (webcams in dim rooms otherwise lose face detection)."""
        # Darkness probe on a sparse sample (every 8th pixel): the full
        # grey conversion cost ~1-2 ms/frame at 640x480 to answer a yes/no
        # question (2026-12-22 perf pass).
        gray = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        if mean < 60.0:
            # Only for genuinely dark scenes: gentle gamma lift, never
            # applied when the room is lit (mean >= 60 -> no change).
            gamma = max(0.5, min(1.0, mean / 160.0))
            lut = (np.arange(256) / 255.0) ** gamma * 255.0
            frame = cv2.LUT(frame, lut.astype(np.uint8))
        return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # ----------------------------------------------------------------- solve

    def _solve_pose(self, landmarks, w, h):
        def pt(i):
            lm = landmarks[i]
            return (lm.x * w, lm.y * h)

        image_pts = np.array([
            pt(LM_NOSE), pt(LM_CHIN),
            pt(LM_EYE_A), pt(LM_EYE_B),
            pt(LM_MOUTH_A), pt(LM_MOUTH_B),
        ], dtype=np.float64)

        focal = 0.5 * w / math.tan(math.radians(self.hfov * 0.5))
        camera_matrix = np.array([[focal, 0.0, w / 2.0],
                                  [0.0, focal, h / 2.0],
                                  [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(MODEL_3D, image_pts, camera_matrix,
                                      dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None
        try:
            rvec, tvec = cv2.solvePnPRefineLM(MODEL_3D, image_pts,
                                              camera_matrix, dist,
                                              rvec, tvec)
        except Exception:
            pass
        R, _ = cv2.Rodrigues(rvec)

        # Head nose / up axes in camera coordinates
        # (camera: x right, y down, z away from camera).
        fwd = R @ np.array([0.0, 0.0, -1.0])  # nose direction
        up = R @ np.array([0.0, -1.0, 0.0])   # top of head

        # Facing the camera => fwd points back toward it => fwd.z < 0.
        # yaw: + when head turns to the subject's right (image left).
        yaw = math.degrees(math.atan2(-fwd[0], -fwd[2]))
        # pitch: + when looking down (nose tips toward image-down = +y).
        pitch = math.degrees(math.atan2(fwd[1],
                                        math.hypot(fwd[0], fwd[2])))
        # roll: + when the head tilts toward the subject's right.
        roll = math.degrees(math.atan2(-np.dot(up, (1.0, 0.0, 0.0)),
                                       np.dot(up, (0.0, -1.0, 0.0))))

        # Head position projected onto the head's OWN axes (columns of R),
        # so a tilted webcam (e.g. mounted below the monitor looking up)
        # cannot couple depth movement into the vertical channel.
        # clamp to a plausible seated head range: kills solve outliers
        # (face half out of frame etc.) before they reach the camera
        def cl(v):
            return max(-0.6, min(0.6, v))

        # --- translation: track the nose BRIDGE, not the solved origin ---
        # Project the canonical bridge point into the camera with the
        # solved pose. Because the bridge is on the head's centreline,
        # yaw/pitch leave it almost fixed, so head rotation no longer
        # fakes sideways/vertical translation.
        tv = np.ravel(tvec)               # solvePnP returns (3, 1)
        bridge_cam = (R @ BRIDGE_3D + tv) / 1000.0  # metres, camera frame
        # Camera-frame values kept for traces/diagnostics only. The
        # authoritative position channels are computed in get_pose(), by
        # projecting the bridge delta onto the NEUTRAL head axes (see
        # there) — body-aligned, immune to the webcam's tilt.
        return {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll),
                "x": cl(float(bridge_cam[0])),   # + = image-right
                "y": cl(float(bridge_cam[1])),   # + = image-down
                "z": cl(float(bridge_cam[2])),   # + = away from camera
                "_bridge": bridge_cam, "_R": R}

    # ------------------------------------------------------------- accessors

    def get_pose(self):
        """Return a copy of the latest raw pose plus neutral offset applied.

        Values are neutral-relative: 0.0 at the calibrated centre.
        """
        with self._lock:
            raw = dict(self._raw)
            neutral = dict(self._neutral) if self._neutral else None
        # `detected` is latched on in _loop and never unset there; derive
        # it with a recency check so a lost face (or a restart with nobody
        # in frame) reads as not detected instead of staying sticky.
        raw["detected"] = (raw["detected"]
                           and (time.time() - raw["last_seen"]) < 0.6)
        if neutral is None:
            return raw
        # Position: project the bridge-point delta onto the NEUTRAL head
        # axes. The neutral axes are body-aligned (captured when the user
        # faced the camera at calibration), so the webcam's physical tilt
        # cannot couple forward/back into up/down etc., and using the
        # NEUTRAL axes (not the current ones) means head rotation cannot
        # fake translation.
        def cl(v):
            return max(-0.6, min(0.6, v))

        b = raw.get("_bridge")
        bn = neutral.get("_bridge")
        Rn = neutral.get("_R")
        if b is not None and bn is not None and Rn is not None:
            d = b - bn
            # Model +x points image-right, which (user facing camera) is
            # the head's LEFT — negate so x is + = head's right.
            x = cl(float(-np.dot(d, Rn[:, 0])))  # + = head's right
            y = cl(float(np.dot(d, Rn[:, 1])))   # + = head's down
            z = cl(float(np.dot(d, Rn[:, 2])))   # + = away from face
        else:
            x = raw["x"] - neutral["x"]
            y = raw["y"] - neutral["y"]
            z = raw["z"] - neutral["z"]
        out = {
            "yaw": raw["yaw"] - neutral["yaw"],
            "pitch": raw["pitch"] - neutral["pitch"],
            "roll": raw["roll"] - neutral["roll"],
            "x": x, "y": y, "z": z,
            "detected": raw["detected"],
            "last_seen": raw["last_seen"],
        }
        return out

    def set_neutral(self):
        """Calibrate: current head pose becomes the zero point."""
        with self._lock:
            if self._raw.get("detected"):
                self._neutral = {k: self._raw.get(k) for k in
                                 ("yaw", "pitch", "roll", "x", "y", "z",
                                  "_bridge", "_R")}
                return True
        return False

    def has_neutral(self):
        return self._neutral is not None

    def reset_neutral(self):
        """Forget the calibration so the next frame re-calibrates."""
        with self._lock:
            self._neutral = None

    def get_preview(self):
        """Return (rgb_frame_or_None, face_box_or_None) for the UI overlay.

        rgb_frame is a small HxWx3 uint8 array (top-to-bottom, like the
        camera); face_box is a normalised (x0, y0, x1, y1) bounding box of
        the detected face, or None when no face is tracked.
        """
        with self._lock:
            return self._preview, self._face_box

    def get_orient(self):
        """Head orientation for the preview overlay.

        Returns None, or a dict with:
          anchor : (u, v) normalised face-centre point (0..1, y down)
          right  : 2D camera-space (x, y) of the head's right axis
          up     : 2D camera-space (x, y) of the head's up axis
          fwd    : 2D camera-space (x, y) of the nose direction
        The 2D pairs are the camera-space x/y components of each 3D axis
        (camera: x right, y down, z away), i.e. a weak-perspective
        projection good enough for short overlay lines.
        """
        with self._lock:
            R = self._raw.get("_R")
            detected = self._raw.get("detected", False)
            nose2d = self._nose2d
        if R is None or nose2d is None or not detected:
            return None
        return {
            "anchor": nose2d,
            # Columns of R are the head axes in camera space (x right,
            # y down, z away): col0 = model +x, col1 = model +y (down),
            # col2 = model +z (into head). The model's +x is the head's
            # LEFT (it is negated for the position channels too), so the
            # head-right / up / nose axes are -col0 / -col1 / -col2.
            "right": (float(-R[0, 0]), float(-R[1, 0])),
            "up":    (float(-R[0, 1]), float(-R[1, 1])),
            "fwd":   (float(-R[0, 2]), float(-R[1, 2])),
        }

    # ------------------------------------------------------------- hand data

    @staticmethod
    def _palm_center(pts):
        """Normalised 3D centre of the palm (wrist + four knuckles)."""
        idx = (HAND_WRIST, HAND_INDEX_MCP, HAND_MIDDLE_MCP,
               HAND_RING_MCP, HAND_PINKY_MCP)
        n = float(len(idx))
        return (sum(pts[i][0] for i in idx) / n,
                sum(pts[i][1] for i in idx) / n,
                sum(pts[i][2] for i in idx) / n)

    @staticmethod
    def _hand_plane(pts):
        """The tracked hand plane: a triangle of the three knuckles —
        thumb, index, pinky (MCP joints). Knuckles sit on the palm side
        and barely move while the fingers open or close, so the plane is
        stable through the activation motion; clipped hands are kept out
        of the gestures by the visibility gate in _process_hands
        (2026-12-22, after the distal-tip average jittered with finger
        curl and flipped the view near the frame edge).

        Returns (centroid, normal, u_axis, tri_pts): the mean of the
        three triangle vertices, the unit plane normal, the unit in-plane
        axis (thumb->index vertex direction), and the three vertex tuples
        for the preview overlay — or None when the triangle is too
        degenerate to read. The winding is consistent for a given hand
        across frames (it may mirror between the two hands, which is fine
        — only one hand's axes are ever used as the rotation reference).
        The overlay draws exactly this triangle; its centroid anchors
        pan/zoom/dolly and its axes drive the rotation frame, so the
        drawn plane IS the tracked plane.
        """
        try:
            a = np.asarray(pts[KNUCKLE_IDX[0]], dtype=np.float64)
            b = np.asarray(pts[KNUCKLE_IDX[1]], dtype=np.float64)
            c = np.asarray(pts[KNUCKLE_IDX[2]], dtype=np.float64)
        except (IndexError, TypeError, ValueError):
            return None
        u = b - a
        n = np.cross(u, c - a)
        lu = float(np.linalg.norm(u))
        ln = float(np.linalg.norm(n))
        if lu < 1e-9 or ln < 1e-9:
            return None
        cen = (a + b + c) / 3.0

        def f(v):
            return (float(v[0]), float(v[1]), float(v[2]))
        return (f(cen), f(n / ln), f(u / lu), (f(a), f(b), f(c)))

    @staticmethod
    def _hand_is_open(pts, spread_thresh=0.6):
        """True if the hand is OPEN (fingers extended) — open hands
        activate the gestures. (Inverted 2026-12-20 at the user's request:
        open hands activate, closing releases.)

        A finger counts as extended when its fingertip sits at least
        ``spread_thresh`` * hand-size from the palm centre; the hand counts
        as open when at least three of the four fingers are extended.

        The threshold is deliberately forgiving (lowered 1.0 -> 0.6 on
        2026-12-20): half-open / relaxed hands count as open, so the
        gesture lock doesn't drop while the hands move. A closed fist
        (fingertips curled into the palm, ~0.2-0.4 hand-size) still fails
        and releases the gesture.
        """
        try:
            wrist = np.array(pts[HAND_WRIST])
            palm = np.array(HeadTracker._palm_center(pts))
            hand_size = float(np.linalg.norm(
                np.array(pts[HAND_MIDDLE_MCP]) - wrist)) + 1e-9
            extended = 0
            for tip in (HAND_INDEX_TIP, HAND_MIDDLE_TIP,
                        HAND_RING_TIP, HAND_PINKY_TIP):
                if float(np.linalg.norm(np.array(pts[tip]) - palm)) \
                        >= spread_thresh * hand_size:
                    extended += 1
            return extended >= 3
        except Exception:
            return False

    @staticmethod
    def _hand_fully_visible(pts, margin=0.01):
        """True when every landmark sits inside the frame. A hand clipped
        at the edge produces extrapolated landmarks and degenerate planes
        — the source of the 90-180 degree view flips near edges (user
        report 2026-12-22). The small margin absorbs landmark noise on
        hands that are fully visible but touching the frame boundary."""
        try:
            for x, y, _z in pts:
                if not (-margin <= x <= 1.0 + margin
                        and -margin <= y <= 1.0 + margin):
                    return False
            return True
        except Exception:
            return False

    def _process_hands(self, hres):
        """Turn a HandLandmarker result into gesture-ready hand data."""
        hands = []
        try:
            lms_list = hres.hand_landmarks or []
            handed_list = hres.handedness or []
            with self._lock:
                face_box = self._face_box
            for i, lms in enumerate(lms_list):
                pts = [(lm.x, lm.y, lm.z) for lm in lms]
                handed = "Unknown"
                if i < len(handed_list) and handed_list[i]:
                    try:
                        handed = handed_list[i][0].category_name
                    except Exception:
                        pass
                palm = self._palm_center(pts)
                # Face/beard false-positive rejection: a detection whose
                # palm lands inside the face box is the beard, not a hand
                # (user report 2026-12-22). Real gesturing hands stay
                # outside the face box.
                if (face_box is not None
                        and face_box[0] <= palm[0] <= face_box[2]
                        and face_box[1] <= palm[1] <= face_box[3]):
                    continue
                open_ok = self._hand_is_open(pts)
                hands.append({
                    "landmarks": pts,
                    "handedness": handed,
                    "palm": palm,
                    "plane": self._hand_plane(pts),
                    "open": open_ok,
                    # Whole-hand activation gate: a hand joins the
                    # gestures only while open AND fully inside the frame
                    # (clipped hands produced the edge-case flips).
                    "valid": open_ok and self._hand_fully_visible(pts),
                })
        except Exception:
            hands = []
        with self._lock:
            self._hands = hands

    def clear_hands(self):
        """Drop stale hand data (gestures switched off: the capture loop
        stops inferring hands, so the last frame must not linger)."""
        with self._lock:
            self._hands = []

    def get_hands(self):
        """Latest per-hand gesture data (list of dicts), or [] if none.

        Each dict: {"landmarks": [(x, y, z)] * 21, "handedness": str,
        "palm": (x, y, z), "open": bool, "valid": bool}. Coordinates are
        normalised (0..1, y down); z is MediaPipe's relative depth.
        "valid" = open and fully inside the frame (the gesture gate).
        """
        with self._lock:
            return list(self._hands) if self._hands else []
# -*- coding: utf-8 -*-
"""
Webcam Head Nav — AR-style viewport navigation driven by your head.

Tracks head position (left/right, up/down, in/out) from a webcam using
MediaPipe Face Landmarker + OpenCV and slides the 3D viewport so the
screen behaves like a window into the scene (head-coupled parallax).
Head position is measured on the head's own calibrated axes, so the
webcam's physical tilt cannot couple axes. Optionally also applies head
rotation (full 6-DoF passthrough). Mouse navigation stays usable: any
manual view change is adopted as the new reference. Two-hand gestures
(open hands: spread = zoom, move = pan, twist = rotate) can drive the
viewport independently of head tracking.

Requirements: opencv-python and mediapipe installed into Blender's Python
(see README / install notes). Model file ships with the addon.
"""

bl_info = {
    "name": "Webcam Head Nav",
    "author": "refract3d-cmd",
    "version": (1, 0, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar (N) > Head Nav",
    "description": "AR-style viewport navigation from a webcam (Logitech C920 tested)",
    "category": "3D View",
}

import math
import time

import numpy as np

import bpy
import gpu
from gpu_extras import presets as _gpup
from mathutils import Matrix, Quaternion, Vector

from . import tracker as _tracker_mod

# ---------------------------------------------------------------------------
# Module state (never touched from the tracker thread; only main thread)
# ---------------------------------------------------------------------------

_tracker = None          # HeadTracker instance
_state = None            # runtime state dict
_LAST_ERROR = [None]     # last update-loop exception, for debugging


def _fresh_state():
    return {
        "active": False,
        "stopping": False,
        "area": None,            # VIEW_3D area captured at start
        "start_mat": None,       # Matrix — view at calibration
        "start_dist": 10.0,
        "smoothed": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                     "x": 0.0, "y": 0.0, "z": 0.0},
        "returning": False,
        "ret_from": None,
        "ret_t0": 0.0,
        "last_tick": 0.0,
        "paused": False,
        "applied_mat": None,
        # Head contribution applied on the previous tick, so a mouse-driven
        # view change can be decomposed: reference = live view MINUS the head
        # offset (which is then re-applied on top, exactly once).
        "last_off_vec": None,   # Vector — camera-local offset applied
        "last_Rd": None,        # 3x3 — head-rotation applied (identity if off)
        # hand-gesture state (two open hands → zoom / pan / rotate)
        "gesture_active": False,
        "g_prev_dist": None,
        "g_scale_ref": None,
        "g_prev_sig": None,
        "g_prev_mid": None,
        "g_X_sm": None,
        "g_Y_sm": None,
        "g_prev_X": None,
        "g_prev_Y": None,
    }


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

class HEADNAV_PG_settings(bpy.types.PropertyGroup):
    device_index: bpy.props.IntProperty(
        name="Camera", default=0, min=0, max=9,
        description="Webcam device index (0 = first camera)")
    hfov: bpy.props.FloatProperty(
        name="Lens H-FOV", default=math.radians(60.0),
        min=math.radians(30.0), max=math.radians(120.0), subtype='ANGLE',
        description="Approximate horizontal field of view of the webcam")
    head_rotation: bpy.props.BoolProperty(
        name="Apply head rotation", default=False,
        description="Off (recommended): head rotation does not turn the "
                    "view — only head position moves the camera, like a "
                    "real window. On: yaw/pitch/roll also rotate the "
                    "camera (full 6-DoF passthrough)")
    springback: bpy.props.BoolProperty(
        name="Spring back", default=True,
        description="Smoothly return the view when tracking is lost or "
                    "when navigation is stopped")
    show_preview: bpy.props.BoolProperty(
        name="Show camera preview", default=True,
        description="Show a live picture-in-picture of the webcam in the "
                    "3D viewport corner, with a centre guide and face box, "
                    "so you can check you are framed and centred")
    sens_rot: bpy.props.FloatProperty(
        name="Rotation sens.", default=1.0, min=0.1, max=4.0)
    sens_trans: bpy.props.FloatProperty(
        name="Move sens (depth)", default=1.0, min=0.1, max=6.0,
        description="Scale for head in/out movement")
    sens_side: bpy.props.FloatProperty(
        name="Move sens (side)", default=2.5, min=0.1, max=6.0,
        description="Scale for head left/right movement. A real window at "
                    "arm's length gives far more angular parallax than a "
                    "1:1 slide in a scene viewed from metres away; this "
                    "compensates")
    sens_vert: bpy.props.FloatProperty(
        name="Move sens (vert)", default=1.5, min=0.1, max=6.0,
        description="Scale for head up/down movement")
    smoothing: bpy.props.FloatProperty(
        name="Smoothing", default=0.7, min=0.0, max=0.95,
        description="Higher = smoother but laggier")
    dead_rot: bpy.props.FloatProperty(
        name="Deadzone (rot)", default=math.radians(1.5),
        min=0.0, max=math.radians(10.0), subtype='ANGLE',
        description="Ignore small head-rotation jitter")
    dead_trans: bpy.props.FloatProperty(
        name="Deadzone (move)", default=0.005, min=0.0, max=0.05,
        subtype='DISTANCE', description="Ignore small head-position jitter")
    # --- input sources: head tracking and hand gestures are independent --
    head_tracking: bpy.props.BoolProperty(
        name="Head tracking", default=True,
        description="Move the camera with your head (position, plus rotation "
                    "if 'Apply head rotation' is on). Turn off to navigate "
                    "with hand gestures and mouse only")
    # --- hand gesture control ("Iron Man" style) ---
    hand_gestures: bpy.props.BoolProperty(
        name="Hand gestures", default=True,
        description="Open both hands to activate, then spread to zoom, "
                    "move to pan, twist/tilt/roll to rotate")
    gesture_zoom_sens: bpy.props.FloatProperty(
        name="Gesture zoom", default=3.0, min=0.1, max=30.0,
        description="Speed of spread / pinch to zoom (also scales the "
                    "depth push/pull dolly)")
    gesture_pan_sens: bpy.props.FloatProperty(
        name="Gesture pan", default=1.5, min=0.1, max=30.0,
        description="Speed of two-hand move to pan")
    gesture_depth_invert: bpy.props.BoolProperty(
        name="Invert depth push/pull", default=False,
        description="Flip which way the hand pair moves the object in "
                    "depth. The webcam's depth channel is pose-sensitive: "
                    "if pulling your hands toward your chest pushes the "
                    "object away instead of pulling it closer, check "
                    "this")
    gesture_twist_sens: bpy.props.FloatProperty(
        name="Gesture twist", default=1.0, min=0.0, max=5.0,
        description="Strength of the in-plane twist (raise one hand, "
                    "lower the other) — spins the view in the screen plane")
    gesture_tilt_sens: bpy.props.FloatProperty(
        name="Gesture tilt", default=2.0, min=0.0, max=5.0,
        description="Strength of the depth tilt (one hand toward / away "
                    "from the camera). Read from the hand-size asymmetry "
                    "(which hand is nearer), not the frame axes — much "
                    "more stable")
    gesture_roll_sens: bpy.props.FloatProperty(
        name="Gesture roll", default=1.0, min=0.0, max=5.0,
        description="Strength of the screwdriver roll around the palm "
                    "axis (direction flipped 2026-12-22 to match the "
                    "hand motion)")
    # --- UI: collapsible panel sections (persist per scene) ---
    ui_open_inputs: bpy.props.BoolProperty(
        name="Inputs section", default=True,
        description="Show or collapse the Inputs section")
    ui_open_tracking: bpy.props.BoolProperty(
        name="Tracking section", default=True,
        description="Show or collapse the Tracking section")
    ui_open_global: bpy.props.BoolProperty(
        name="Global section", default=True,
        description="Show or collapse the Global section")
    ui_open_head: bpy.props.BoolProperty(
        name="Head tracking section", default=True,
        description="Show or collapse the Head tracking section")
    ui_open_gestures: bpy.props.BoolProperty(
        name="Hand gestures section", default=True,
        description="Show or collapse the Hand gestures section")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_view3d_area(context):
    window = context.window
    if window is None:
        return None
    for area in window.screen.areas:
        if area.type == 'VIEW_3D':
            return area
    return None


def _get_region3d(state):
    """Resolve the live 3D-viewport region, re-finding it if the cached
    area reference went stale (screen layout changes orphan areas)."""
    def _live(a):
        for w in bpy.context.window_manager.windows:
            for ar in w.screen.areas:
                if ar is a:
                    return True
        return False

    area = state.get("area")
    if area is not None and _live(area):
        try:
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    return space.region_3d
        except (ReferenceError, RuntimeError):
            pass
    state["area"] = None
    for w in bpy.context.window_manager.windows:
        for ar in w.screen.areas:
            if ar.type == 'VIEW_3D':
                state["area"] = ar
                try:
                    for space in ar.spaces:
                        if space.type == 'VIEW_3D':
                            return space.region_3d
                except (ReferenceError, RuntimeError):
                    pass
    return None


def _deadzone(v, d):
    a = abs(v)
    if a <= d:
        return 0.0
    return math.copysign(a - d, v)


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _read_view(r3d):
    """Reconstruct the viewport camera matrix from the derived view
    properties (the only reliable read/write path in Blender 5.3)."""
    rot = r3d.view_rotation.to_matrix()
    dist = r3d.view_distance
    m = rot.to_4x4()
    m.translation = r3d.view_location + (rot @ Vector((0.0, 0.0, dist)))
    return m


def _set_view(state, matrix, dist=None):
    # Blender 5.3 silently ignores direct view_matrix writes from timers,
    # but the derived view properties land reliably. Viewport camera pose
    # is: view_location + view_rotation @ (0, 0, view_distance).
    r3d = _get_region3d(state)
    if r3d is None:
        return
    if dist is None:
        dist = r3d.view_distance
    quat = matrix.to_quaternion()
    r3d.view_rotation = quat
    r3d.view_distance = dist
    r3d.view_location = matrix.translation - (
        quat.to_matrix() @ Vector((0.0, 0.0, dist)))
    state["applied_mat"] = matrix.copy()


def _lerp_matrices(m_from, m_to, t):
    t = _smoothstep(t)
    pos = m_from.translation.lerp(m_to.translation, t)
    quat = m_from.to_quaternion().slerp(m_to.to_quaternion(), t)
    return Matrix.LocRotScale(pos, quat, None)


# ---------------------------------------------------------------------------
# Hand gestures — open both hands, then spread / move / twist
# ---------------------------------------------------------------------------

def _pick_two_hands(active):
    """Pick the pair of open hands to drive the gestures: prefer one
    Left + one Right so the palm-to-palm axis is well defined."""
    if len(active) < 2:
        return None
    for a in active:
        for b in active:
            if a is not b and a.get("handedness") != b.get("handedness"):
                return a, b
    return active[0], active[1]


# Image -> camera-local reflection: image x right = cam +X, image y down =
# cam -Y. For a rotation matrix R in image space, S @ R @ S is the
# equivalent rotation in camera space (S is its own inverse). Verified by
# the in-plane twist matching the hand direction on screen (2026-12-21).
# Note: an earlier comment here claimed MediaPipe hand z increases toward
# the viewer; the dolly direction proved the opposite (2026-12-22: moving
# the hands toward the camera DEcreases z). This conjugation is kept as
# is — its screen-matched rotation feel is user-verified with this exact
# matrix — but do not use S's z sign for translations.
_IMG2CAM = Matrix.Diagonal((1.0, -1.0, 1.0))


def _smooth_frame(state, axis_n, frame):
    """EMA-smooth the two-hand object frame and store it in state.

    axis_n: unit palm axis (image space), or None.
    frame:  (in-plane axis, plane normal) of the reference hand plane
            (HeadTracker._hand_plane), or None.

    Returns (X_sm, Y_sm): the smoothed frame axes (image space), or
    (None, None) when the frame cannot be built this frame. Y is the
    reference plane's in-plane axis orthogonalized against X, falling
    back to the plane normal when that axis points along the palm axis.
    """
    if axis_n is None:
        state["g_X_sm"] = None
        state["g_Y_sm"] = None
        return None, None
    xs = state.get("g_X_sm")
    xs = axis_n.copy() if xs is None else xs.lerp(axis_n, 0.5).normalized()
    state["g_X_sm"] = xs
    if frame is None:
        state["g_Y_sm"] = None
        return xs, None
    y_raw = frame[0]
    orth = y_raw - xs * y_raw.dot(xs)
    if orth.length < 0.25:          # in-plane axis along the palm axis
        y_raw = frame[1]            # fall back to the plane normal
        orth = y_raw - xs * y_raw.dot(xs)
    if orth.length < 1e-6:
        state["g_Y_sm"] = None
        return xs, None
    ys = state.get("g_Y_sm")
    ys = y_raw.copy() if ys is None else ys.lerp(y_raw, 0.5).normalized()
    state["g_Y_sm"] = ys
    orth = ys - xs * ys.dot(xs)
    if orth.length < 1e-6:
        state["g_Y_sm"] = None
        return xs, None
    return xs, orth.normalized()


def _apply_hand_gestures(state, r3d, props):
    """Two-hand gestures (open hands activate). Mutates state['start_mat']
    (and the view distance for zoom) in place; the caller then applies the
    head offset on top, exactly like mouse navigation.

        spread apart / push together  -> zoom (dolly toward the pivot;
                                        separation of the two plane
                                        centroids)
        move both hands together      -> pan (content follows the hands;
                                        centroid midpoint, x corrected
                                        for the unmirrored webcam feed)
        move hands toward / away      -> push / pull (dolly along the view)
        twist / tilt / roll the hand planes -> rotate, view-relative and
            screen-matched, one sensitivity slider per axis. Each hand is
            tracked as a knuckle-triangle plane (HeadTracker._hand_plane):
            its centroid anchors position, its axes drive rotation.
    """
    if not props.hand_gestures or _tracker is None:
        state["gesture_active"] = False
        return
    # Whole-hand activation gate: a hand joins the gestures only while it
    # is open AND fully inside the frame (clipped hands produced the
    # edge-case view flips; 2026-12-22).
    active = [h for h in _tracker.get_hands()
              if h.get("open") and h.get("valid")]
    pair = _pick_two_hands(active)
    if pair is None:
        state["gesture_active"] = False
        return

    # Identify the pair by handedness so the palm axis keeps a stable sign
    # across frames (MediaPipe detection order can swap between frames,
    # which would otherwise flip the frame and spike the rotation).
    hL = hR = None
    for h in pair:
        if h.get("handedness") == "Left":
            hL = h
        elif h.get("handedness") == "Right":
            hR = h
    if hL is None or hR is None:
        hL, hR = pair
    # The tracked plane (thumb/index/pinky-knuckle triangle, computed once
    # per hand on the capture thread) drives position AND orientation: its
    # centroid anchors pan/zoom/dolly, its axes drive the rotation frame —
    # the plane drawn in the preview IS the plane being tracked. Fall back
    # to the 5-point palm centre when a plane is unreadable.
    plL = hL.get("plane")
    plR = hR.get("plane")
    p1 = Vector(plL[0]) if plL else Vector(hL["palm"])
    p2 = Vector(plR[0]) if plR else Vector(hR["palm"])
    mid = (p1 + p2) * 0.5
    axis = p2 - p1
    dist = axis.length
    # Apparent hand size (wrist -> middle knuckle, normalised). Like the
    # hand-pair separation it scales with proximity, so the ratio
    # separation / size is depth-invariant: size and separation growing
    # together = moving closer/further; size steady while separation
    # changes = a real spread change (user's depth model, 2026-12-22).
    def _hand_scale(hnd):
        lms = hnd.get("landmarks") or []
        try:
            p = (lms[2], lms[5], lms[17])   # knuckle-triangle baseline
            d = 0.0
            for i in range(3):
                for j in range(i + 1, 3):
                    dx = p[i][0] - p[j][0]
                    dy = p[i][1] - p[j][1]
                    d += math.sqrt(dx * dx + dy * dy)
        except (IndexError, TypeError):
            return 0.0
        return d / 3.0
    sL = _hand_scale(hL)
    sR = _hand_scale(hR)
    _sc = [s for s in (sL, sR) if s > 1e-6]
    scale = (sum(_sc) / len(_sc)) if _sc else None
    # Depth asymmetry: which hand is nearer the camera, from the ratio of
    # the two apparent hand sizes. Tilt is read from this instead of the
    # frame decomposition — a direct, stable depth cue (user report
    # 2026-12-22: tilt was notoriously badly tracked off the axes).
    sig = ((sR - sL) / (sR + sL)
           if (sL > 1e-6 and sR > 1e-6) else None)
    # Orientation reference: the right hand's plane when readable, else the
    # left hand's (mirroring between hands doesn't matter — only one hand's
    # axes are ever used as the rotation reference). Plane data arrives as
    # float tuples from the tracker; convert to Vectors for the frame math.
    ref = plR or plL
    frame = (Vector(ref[2]), Vector(ref[1])) if ref else None

    if not state.get("gesture_active"):
        # Just activated: latch reference values, apply nothing this frame.
        state["gesture_active"] = True
        state["g_prev_dist"] = dist
        state["g_scale_ref"] = scale
        state["g_prev_sig"] = sig
        state["g_prev_mid"] = mid
        axis_n0 = axis.normalized() if dist > 1e-6 else None
        X0, Y0 = _smooth_frame(state, axis_n0, frame)
        state["g_prev_X"] = X0
        state["g_prev_Y"] = Y0
        return

    base = state["start_mat"]
    if base is None:
        return

    # --- rotate: view-relative (screen-matched), per-axis ------------------
    # The centroid axis and the reference plane's axes form the object
    # frame X (palm axis), Y (in-plane axis, orthogonalized), Z = X x Y.
    # The per-frame change of that frame is a full 3-DoF image-space
    # rotation; it is decomposed into rotations about the object's OWN
    # axes and each component gets its own sensitivity slider:
    #   about X (palm axis)     -> roll  (screwdriver)  [direction
    #        inverted 2026-12-22 to match the hand motion the user wants]
    #   about Y (in-plane axis) -> tilt  (depth tip, about the view axes)
    #   about Z (plane normal)  -> twist (screen-plane spin)
    # The scaled components are mapped back to camera space (conjugated by
    # _IMG2CAM) and post-multiplied onto the reference orientation, so the
    # on-screen effect always matches the apparent axis of the hand motion
    # from any view direction (the "grab the object" feel).
    # (History: world-space composition turned every twist into a world-Z
    # spin regardless of view and once snapped the view to -Z; the old
    # single-axis model could not see roll at all. 2026-12-21.)
    X_sm, Y_sm = _smooth_frame(
        state, axis.normalized() if dist > 1e-6 else None, frame)
    prev_X = state.get("g_prev_X")
    prev_Y = state.get("g_prev_Y")
    if (X_sm is not None and Y_sm is not None
            and prev_X is not None and prev_Y is not None):
        Z_p = prev_X.cross(prev_Y)
        Z_c = X_sm.cross(Y_sm)
        M_prev = Matrix(((prev_X.x, prev_Y.x, Z_p.x),
                         (prev_X.y, prev_Y.y, Z_p.y),
                         (prev_X.z, prev_Y.z, Z_p.z)))
        M_now = Matrix(((X_sm.x, Y_sm.x, Z_c.x),
                        (X_sm.y, Y_sm.y, Z_c.y),
                        (X_sm.z, Y_sm.z, Z_c.z)))
        # Rotation expressed in the object's own frame, split into its
        # three axis components via the rotation vector (axis * angle).
        R_loc = M_prev.transposed() @ M_now
        q = R_loc.to_quaternion()
        if q.w < 0.0:
            q = Quaternion((-q.w, -q.x, -q.y, -q.z))   # shortest arc
        vlen = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
        ang = 2.0 * math.atan2(vlen, q.w) if vlen > 1e-12 else 0.0
        # Tilt component comes from the hand-size asymmetry (sig), not the
        # frame decomposition: wy = d(sig) * K * sens. K maps a full swap
        # of which hand is nearer to ~0.5 rad/frame before sensitivity;
        # the deadzone suppresses landmark noise without eating slow tilts.
        TILT_K = 0.5
        wy = 0.0
        prev_sig = state.get("g_prev_sig")
        if sig is not None and prev_sig is not None:
            wy = (sig - prev_sig) * TILT_K * props.gesture_tilt_sens
            if abs(wy) < math.radians(0.5):
                wy = 0.0
        if ang > math.radians(0.3):
            s = ang / vlen
            wx = -q.x * s * props.gesture_roll_sens    # roll inverted
            wz = q.z * s * props.gesture_twist_sens
        else:
            wx = 0.0
            wz = 0.0
        wl = math.sqrt(wx * wx + wy * wy + wz * wz)
        if wl > 1e-12:
                qc = Quaternion(Vector((wx, wy, wz)) / wl, wl)
                R_img = M_prev @ qc.to_matrix() @ M_prev.transposed()
                R_cam = _IMG2CAM @ R_img @ _IMG2CAM
                pivot = Vector(r3d.view_location)
                R0r = base.to_3x3()
                # Local-frame composition: rotate about the view's own axes.
                R_new = R0r @ R_cam
                # Orbit the eye about the pivot by the world-space delta.
                R_world = R_new @ R0r.transposed()
                nb = R_new.to_4x4()
                nb.translation = pivot + R_world @ (base.translation - pivot)
                base = nb
                state["start_mat"] = base

    R0 = base.to_3x3()
    right_w = R0.col[0].normalized()
    up_w = R0.col[1].normalized()
    view_dir = -(R0.col[2].normalized())   # camera forward, toward pivot

    # --- zoom: change in hand separation (apart = zoom in) ----------------
    # Depth-corrected: perspective grows BOTH the separation and each
    # hand's apparent size as the hands move toward the camera, so raw
    # separation zoomed in on pure depth motion (user report 2026-12-22).
    # Dividing by the latched size reference cancels the depth component;
    # zoom responds only to a real spread change and depth motion is left
    # entirely to the dolly below.
    prev_dist = state.get("g_prev_dist")
    sref = state.get("g_scale_ref")
    dcorr = dist
    if sref and scale and scale > 1e-6:
        dcorr = dist * (sref / scale)
    if prev_dist is not None:
        zoom = (dcorr - prev_dist) * props.gesture_zoom_sens
        if abs(zoom) > 1e-7:
            base.translation = base.translation + view_dir * zoom
            r3d.view_distance = max(0.2, min(500.0,
                                             r3d.view_distance - zoom))

    # --- pan + depth push/pull --------------------------------------------
    prev_mid = state.get("g_prev_mid")
    if prev_mid is not None:
        d = mid - prev_mid
        # PAN: content follows the hands on screen. The x term is POSITIVE
        # d.x because the webcam feed is not mirrored: when the user moves
        # their hand toward their own right, image x DEcreases, so moving
        # the eye by +right_w * d.x carries the content the same way the
        # hand goes. (The old -d.x inverted this — user report 2026-12-21.
        # Mirroring does not affect y, so the vertical term was already
        # correct.)
        pan = (right_w * d.x + up_w * d.y) * props.gesture_pan_sens
        if pan.length > 1e-7:
            base.translation = base.translation + pan
        # DOLLY: change in the hand-pair depth. Sign verified by DIRECT
        # observation of the running build (user report 2026-12-22):
        # moving the hands toward the chest INcreases the midpoint z, and
        # the desired feel is chest -> object closer. The push is
        # therefore negated: chest (d.z > 0) gives push < 0, moving the
        # eye toward the pivot and shrinking view_distance. (Earlier
        # sign inferences for this channel were wrong — it is
        # pose-sensitive. If the depth direction ever inverts again with
        # a different hand pose, THIS is the one line to flip.)
        # The "Invert depth push/pull" checkbox flips the sign for hand
        # holds where the channel reads backwards, without a code change.
        dsign = -1.0 if props.gesture_depth_invert else 1.0
        push = dsign * (-d.z) * props.gesture_zoom_sens * 0.5
        if abs(push) > 1e-7:
            base.translation = base.translation - view_dir * push
            r3d.view_distance = max(0.2, min(500.0,
                                             r3d.view_distance + push))

    # --- latch this frame's values ----------------------------------------
    state["g_prev_dist"] = dcorr
    state["g_prev_sig"] = sig
    state["g_prev_mid"] = mid
    state["g_prev_X"] = X_sm
    state["g_prev_Y"] = Y_sm


# ---------------------------------------------------------------------------
# Main update loop (runs on Blender's main thread via timer)
# ---------------------------------------------------------------------------

def _head_nav_tick():
    """Defensive wrapper: an unexpected error must not silently kill the
    update loop and leave the addon in a stranded state."""
    try:
        return _head_nav_tick_inner()
    except Exception:
        import os
        import sys
        import traceback
        tb = traceback.format_exc()
        _LAST_ERROR[0] = tb
        sys.stderr.write("Webcam Head Nav: update loop error\n" + tb)
        try:
            log = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "error_log.txt")
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + tb + "\n")
        except Exception:
            pass
        _finish_stop()
        return None


def _head_nav_tick_inner():
    state = _state
    if state is None or not state["active"]:
        return None

    props = bpy.context.scene.head_nav
    trk = _tracker
    if trk is None or not trk.running or (
            trk._thread is not None and not trk._thread.is_alive()):
        # dead thread or stopped: shut down cleanly so the UI never
        # claims to be tracking when it isn't
        _finish_stop()
        return None

    # Perf gates (2026-12-22): the capture thread skips hand inference
    # and preview-side work the user has switched off.
    trk.hand_gestures_enabled = props.hand_gestures
    trk.preview_enabled = props.show_preview
    if not props.hand_gestures:
        # Gestures off: drop stale hand data so nothing keeps drawing the
        # last detected frame's hands (inference is skipped when off).
        trk.clear_hands()

    now = time.time()
    state["last_tick"] = now   # diagnostic timestamp only

    pose = trk.get_pose()
    detected = pose["detected"]
    head_on = props.head_tracking

    # --- head-tracking toggle edge: re-level when re-enabled --------------
    # While the toggle is off, head motion accumulates without being
    # applied; re-enabling would snap the view by that amount. Instead,
    # make the CURRENT head pose the new neutral (the view stays put).
    if head_on != state.get("head_on_prev", True):
        state["head_on_prev"] = head_on
        if head_on and detected:
            trk.set_neutral()
            for k in state["smoothed"]:
                state["smoothed"][k] = 0.0
            state["applied_mat"] = None
            state["last_off_vec"] = None
            state["last_Rd"] = None

    # --- spring-back / stop animation (runs even while face is visible) --
    if state["returning"]:
        t = (now - state["ret_t0"]) / 0.4
        if state["start_mat"] is not None:
            if t >= 1.0:
                _set_view(state, state["start_mat"],
                          dist=state["start_dist"])
                if state["stopping"]:
                    _finish_stop()
                    return None
                state["returning"] = False
            else:
                _set_view(state, _lerp_matrices(state["ret_from"],
                                                state["start_mat"], t),
                          dist=state["start_dist"])
                return 1.0 / 60.0
        else:
            state["returning"] = False

    # --- face lost: pause control, hand the viewport back to Blender -----
    # (head-tracking mode only: in gestures-only mode a lost face must not
    # interrupt the hand gestures)
    lost = (not detected) or (now - pose["last_seen"] > 0.6)
    if lost and head_on:
        if not state.get("paused"):
            state["paused"] = True
            if (props.springback and not state["stopping"]
                    and state["start_mat"] is not None):
                state["returning"] = True
                state["ret_from"] = _current_view_matrix(state)
                state["ret_t0"] = now
        return 1.0 / 60.0

    if state.get("paused"):
        # Face is back — rebase so navigation continues seamlessly from
        # wherever the view happens to be (standard Blender behaviour was
        # in charge while tracking was lost).
        trk.set_neutral()
        r3d = _get_region3d(state)
        if r3d is not None:
            state["start_mat"] = _read_view(r3d)
            state["start_dist"] = r3d.view_distance
        for k in state["smoothed"]:
            state["smoothed"][k] = 0.0
        # Clear the previous head contribution + written view so the next
        # tick can't falsely "rebase" against a stale comparison.
        state["applied_mat"] = None
        state["last_off_vec"] = None
        state["last_Rd"] = None
        # Gesture latches are stale across the pause (the hands may have
        # moved while the view was handed back to Blender): drop them so
        # the next open-hands frame re-latches instead of applying a jump.
        state["gesture_active"] = False
        state["g_prev_dist"] = None
        state["g_scale_ref"] = None
        state["g_prev_sig"] = None
        state["g_prev_mid"] = None
        state["g_prev_X"] = None
        state["g_prev_Y"] = None
        state["g_X_sm"] = None
        state["g_Y_sm"] = None
        state["paused"] = False
        state["returning"] = False
        return 1.0 / 60.0

    if not head_on and state["start_mat"] is None:
        # Gestures-only mode still needs a reference view to modify, even
        # when no face is visible.
        r3d = _get_region3d(state)
        if r3d is not None:
            state["start_mat"] = _read_view(r3d)
            state["start_dist"] = r3d.view_distance
        return 1.0 / 60.0

    # --- auto-calibrate on first detection --------------------------------
    if detected and (not trk.has_neutral() or state["start_mat"] is None):
        trk.set_neutral()
        r3d = _get_region3d(state)
        if r3d is not None:
            state["start_mat"] = _read_view(r3d)
            state["start_dist"] = r3d.view_distance
        for k in state["smoothed"]:
            state["smoothed"][k] = 0.0
        state["applied_mat"] = None
        state["last_off_vec"] = None
        state["last_Rd"] = None
        _show_status("Head pose calibrated — move your head to navigate")
        return 1.0 / 60.0

    if (head_on and not detected) or state["start_mat"] is None:
        return 1.0 / 60.0

    r3d = _get_region3d(state)
    if r3d is None:
        return 1.0 / 60.0

    # --- mouse navigation is respected -------------------------------------
    # If the view differs from what we wrote last tick, the user navigated
    # with the mouse: adopt the new view as the reference and keep the head
    # offset on top of it. (Safe now that view reads/writes go through the
    # derived view properties, which round-trip exactly — the old
    # view_matrix-based detector was what caused the runaway spin.)
    applied = state.get("applied_mat")
    live = _read_view(r3d)
    if applied is not None:
        ang = live.to_quaternion().rotation_difference(
            applied.to_quaternion()).angle
        if ((live.translation - applied.translation).length > 0.01
                or ang > math.radians(0.2)):
            # The user navigated with the mouse. Adopt that change into the
            # reference, but STRIP the head offset we applied last tick so it
            # is not baked into the reference. (Baking it in double-counts the
            # offset on the next write, which is what pushed the camera away
            # from the subject when zooming/panning with the head off-centre.)
            # The head offset itself is kept — NOT reset — and re-applied on
            # top of the new reference, exactly once.
            off_vec = state.get("last_off_vec")
            if off_vec is None:
                off_vec = Vector((0.0, 0.0, 0.0))
            last_Rd = state.get("last_Rd")
            if last_Rd is None:
                last_Rd = Matrix.Identity(3)
            R0_new = last_Rd.transposed() @ live.to_3x3()
            new_base = R0_new.to_4x4()
            new_base.translation = live.translation - (R0_new @ off_vec)
            state["start_mat"] = new_base
            state["start_dist"] = r3d.view_distance

    # --- hand gestures (two open hands: zoom / pan / rotate) --------------
    _apply_hand_gestures(state, r3d, props)

    # --- smoothing (EMA) ---------------------------------------------------
    alpha = 1.0 - props.smoothing
    sm = state["smoothed"]
    for key, src in (("yaw", "yaw"), ("pitch", "pitch"), ("roll", "roll"),
                     ("x", "x"), ("y", "y"), ("z", "z")):
        target = pose[src]
        sm[key] += alpha * (target - sm[key])

    # --- deadzone + sensitivity -------------------------------------------
    yaw = _deadzone(sm["yaw"], math.degrees(props.dead_rot)) * props.sens_rot
    pitch = _deadzone(sm["pitch"], math.degrees(props.dead_rot)) * props.sens_rot
    roll = _deadzone(sm["roll"], math.degrees(props.dead_rot)) * props.sens_rot
    tx = _deadzone(sm["x"], props.dead_trans) * props.sens_side
    ty = _deadzone(sm["y"], props.dead_trans) * props.sens_vert
    tz = _deadzone(sm["z"], props.dead_trans * 2.0) * props.sens_trans

    base = state["start_mat"]
    R0 = base.to_3x3()
    right_w = R0.col[0].normalized()
    up_w = R0.col[1].normalized()
    fwd_w = R0.col[2].normalized()

    # --- AR window — position-only head tracking --------------------------
    # The screen acts as a window pane: translate the camera by the head
    # delta in camera-local space and keep its orientation fixed, so
    # parallax reveals the sides of objects as your head moves. (Head-
    # coupled parallax-window technique; rotation coupling is opt-in
    # because it breaks the window illusion.)
    if head_on and props.head_rotation:
        # Tracker pitch is + = looking DOWN. A +rotation about the camera's
        # right axis tips the view UP, so pitch is negated here: look down ->
        # camera looks down (verified by matrix test 2026-12-19).
        Rd = (Matrix.Rotation(math.radians(-yaw), 4, Vector((0, 0, 1)))
              @ Matrix.Rotation(math.radians(-pitch), 4, right_w)
              @ Matrix.Rotation(math.radians(roll), 4, fwd_w))
        R = Rd.to_3x3() @ R0
        last_Rd = Rd.to_3x3()
    else:
        R = R0
        last_Rd = Matrix.Identity(3)
    # Tracker channels are body-aligned (neutral head axes from
    # calibration): x = +head-right, y = +head-down, z = +away-from-face.
    # Blender cameras look down their local -Z, so the camera-local
    # offset is: head-right => +right axis, head-up (y<0) => +up axis,
    # lean forward (z<0) => towards the view direction (-Z local).
    off_vec = (Vector((tx, -ty, tz)) if head_on
               else Vector((0.0, 0.0, 0.0)))
    cam = base.translation + R0 @ off_vec
    _set_view(state, Matrix.Translation(cam) @ R.to_4x4())
    # Remember the head contribution so a subsequent mouse-driven view change
    # can be decomposed (reference = live MINUS this offset).
    state["last_off_vec"] = off_vec
    state["last_Rd"] = last_Rd

    return 1.0 / 60.0


def _current_view_matrix(state):
    r3d = _get_region3d(state)
    if r3d is not None:
        return _read_view(r3d)
    return state.get("start_mat") or Matrix.Identity(4)


def _show_status(msg):
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    region = next((r for r in area.regions
                                   if r.type == 'WINDOW'), None)
                    if region is not None:
                        with bpy.context.temp_override(window=window,
                                                       area=area,
                                                       region=region):
                            bpy.ops.info.report({'INFO'}, MESSAGE=msg)
                    break
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Live camera preview — picture-in-picture overlay in the 3D viewport
# ---------------------------------------------------------------------------

# Single source of truth for the PiP size is the tracker module (the
# capture thread resizes frames to match). Enlarged ~25% 2026-12-22.
_PREVIEW_W, _PREVIEW_H = _tracker_mod.PREVIEW_SIZE
_pv = {
    "img": None,          # feed image (camera frame)
    "guide": None,        # overlay image (border + crosshair + face box)
    "static": None,       # pre-rendered border + crosshair layer
    "feed_tex": None,
    "guide_tex": None,
    "tex_version": -1,    # version the GPU textures were last built for
    "version": 0,         # incremented on every image update
    "timer_on": False,
    "handles": [],        # draw-handler handles (kept here so they are never lost)
}


def _ensure_preview_images():
    if _pv["img"] is None:
        _pv["img"] = bpy.data.images.new("WebcamHeadNav_Feed",
                                         _PREVIEW_W, _PREVIEW_H, alpha=False)
    if _pv["guide"] is None:
        _pv["guide"] = bpy.data.images.new("WebcamHeadNav_Guide",
                                           _PREVIEW_W, _PREVIEW_H, alpha=True)


def _build_guide(box, orient=None, hands=None,
                 show_head=True, show_hands=True):
    """Draw border + centre crosshair + face box + head-orientation triad
    + the tracked hand-plane triangles into the guide image (numpy,
    top-to-bottom like the camera), then store it flipped to match
    Blender's bottom-to-top pixel order (same flip as the feed)."""
    w, h = _PREVIEW_W, _PREVIEW_H
    # The border + crosshair never change: render them once into a static
    # layer and copy it per update instead of redrawing ~1500 pixels in
    # Python loops on every feed tick (2026-12-22 perf pass).
    if _pv["static"] is None:
        st = np.zeros((h, w, 4), dtype=np.float32)
        sw = (1.0, 1.0, 1.0, 1.0)
        for t in range(2):
            for x in range(w):
                st[t, x] = sw
                st[h - 1 - t, x] = sw
            for y in range(h):
                st[y, t] = sw
                st[y, w - 1 - t] = sw
        cx, cy = w // 2, h // 2
        for t in range(2):
            for d in range(-14, 15):
                st[cy + t, cx + d] = sw
                st[cy + d, cx + t] = sw
        _pv["static"] = st
    g = _pv["static"].copy()

    def px(x, y, rgba):
        if 0 <= x < w and 0 <= y < h:
            g[y, x] = rgba

    def line(x0, y0, x1, y1, rgba, thick=2):
        # Bresenham line
        x0 = int(round(x0)); y0 = int(round(y0))
        x1 = int(round(x1)); y1 = int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            for t in range(thick):
                px(x0 + t, y0, rgba)
                px(x0, y0 + t, rgba)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def fill_poly(pts, rgba):
        """Fill a convex polygon (pixel coords, any winding) — used for
        the translucent hand-plane triangles."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(min(xs)))
        x1 = min(w - 1, int(max(xs)) + 1)
        y0 = max(0, int(min(ys)))
        y1 = min(h - 1, int(max(ys)) + 1)
        if x1 < x0 or y1 < y0:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32),
                             np.arange(y0, y1 + 1, dtype=np.float32))
        crs = []
        n = len(pts)
        for i in range(n):
            ax_, ay_ = pts[i]
            bx_, by_ = pts[(i + 1) % n]
            crs.append((bx_ - ax_) * (gy - ay_) - (by_ - ay_) * (gx - ax_))
        pos = crs[0] >= 0
        neg = crs[0] <= 0
        for cr in crs[1:]:
            pos &= (cr >= 0)
            neg &= (cr <= 0)
        g[y0:y1 + 1, x0:x1 + 1][pos | neg] = rgba

    white = (1.0, 1.0, 1.0, 1.0)   # triad anchor dot
    # face box (yellow, 2 px) — box is normalised, y-down (camera space).
    # Hidden together with the triad when head tracking is switched off:
    # the Inputs toggles also gate their overlay elements (2026-12-22).
    if box is not None and show_head:
        yellow = (1.0, 0.85, 0.1, 1.0)
        x0 = max(0, min(w - 1, int(box[0] * w)))
        x1 = max(0, min(w - 1, int(box[2] * w)))
        y0 = max(0, min(h - 1, int(box[1] * h)))
        y1 = max(0, min(h - 1, int(box[3] * h)))
        for t in range(2):
            for x in range(x0, x1 + 1):
                px(x, y0 + t, yellow)
                px(x, y1 - t, yellow)
            for y in range(y0, y1 + 1):
                px(x0 + t, y, yellow)
                px(x1 - t, y, yellow)

    # head-orientation triad — weak-perspective 2D projection of the solved
    # head axes, anchored on the face. red = head-right, green = head-up,
    # blue = nose direction. Axes pointing at/away from the camera are very
    # short (correct foreshortening); those nearly edge-on are skipped.
    if orient is not None and show_head:
        ax = orient["anchor"][0] * w
        ay = orient["anchor"][1] * h
        scale = 38.0
        for key, col in (
                ("right", (1.00, 0.30, 0.30, 1.0)),
                ("up",    (0.30, 1.00, 0.30, 1.0)),
                ("fwd",   (0.40, 0.60, 1.00, 1.0))):
            dx, dy = orient[key]
            if math.hypot(dx, dy) < 0.15:
                continue
            line(ax, ay, ax + scale * dx, ay + scale * dy, col, thick=2)
        for ddx in range(-1, 2):      # anchor dot
            for ddy in range(-1, 2):
                px(int(ax) + ddx, int(ay) + ddy, white)

    # hand landmarks + the tracked plane triangle (gesture feedback: the
    # SAME thumb/index/pinky-knuckle triangle the gestures track). Hidden
    # when hand gestures are switched off (the Inputs toggles also gate
    # their overlay elements, 2026-12-22).
    if hands and show_hands:
        hcol = {"Left": (0.2, 0.9, 1.0, 1.0),
                "Right": (1.0, 0.5, 0.9, 1.0)}
        for hnd in hands:
            col = hcol.get(hnd.get("handedness"), (1.0, 1.0, 1.0, 1.0))
            lms = hnd["landmarks"]
            for (lx, ly, _lz) in lms:
                hx, hy = int(lx * w), int(ly * h)
                for ddx in range(-1, 2):
                    for ddy in range(-1, 2):
                        px(hx + ddx, hy + ddy, col)
            # the tracked plane triangle (drawn = tracked): the vertices
            # are the thumb/index/pinky knuckles from the plane data.
            pl = hnd.get("plane")
            if pl is not None and len(pl) > 3:
                tri = ((pl[3][0][0] * w, pl[3][0][1] * h),
                       (pl[3][1][0] * w, pl[3][1][1] * h),
                       (pl[3][2][0] * w, pl[3][2][1] * h))
            else:
                try:
                    tri = ((lms[2][0] * w, lms[2][1] * h),
                           (lms[5][0] * w, lms[5][1] * h),
                           (lms[17][0] * w, lms[17][1] * h))
                except (IndexError, TypeError):
                    tri = None
            if tri is not None:
                fill_poly(tri, (col[0], col[1], col[2], 0.20))
                for i in range(3):
                    (x0_, y0_), (x1_, y1_) = tri[i], tri[(i + 1) % 3]
                    line(x0_, y0_, x1_, y1_, col, thick=1)
                # plane-normal tick: depth cue; foreshortens to nothing
                # when the palm faces the camera (same convention as the
                # head triad).
                if pl is not None:
                    nx, ny = pl[1][0], pl[1][1]
                    nl = math.hypot(nx, ny)
                    if nl > 0.05:
                        side = max(
                            math.hypot(tri[1][0] - tri[0][0],
                                       tri[1][1] - tri[0][1]),
                            math.hypot(tri[2][0] - tri[0][0],
                                       tri[2][1] - tri[0][1]),
                            math.hypot(tri[2][0] - tri[1][0],
                                       tri[2][1] - tri[1][1]))
                        L = side * 0.55
                        cx0, cy0 = pl[0][0] * w, pl[0][1] * h
                        line(cx0, cy0, cx0 + L * nx / nl,
                             cy0 + L * ny / nl, (1.0, 1.0, 1.0, 0.9),
                             thick=1)
        active = [hnd for hnd in hands if hnd.get("open")]
        if len(active) >= 2:
            # palm axis line between the two tracked-plane centroids
            pa = active[0].get("plane")
            pb = active[1].get("plane")
            a = pa[0] if pa else active[0]["palm"]
            b = pb[0] if pb else active[1]["palm"]
            line(a[0] * w, a[1] * h, b[0] * w, b[1] * h,
                 (1.0, 1.0, 1.0, 0.85), thick=1)

    _pv["guide"].pixels.foreach_set(np.ascontiguousarray(g[::-1]).ravel())
    _pv["guide"].update()


def _feed_update():
    """Main-thread timer (~12 fps): upload the latest camera frame and
    rebuild the guide overlay. 12 Hz is visually indistinguishable from
    15 for a preview and leaves main-thread headroom for the UI."""
    try:
        props = bpy.context.scene.head_nav
        if props.show_preview and _tracker is not None and _tracker.running:
            prev, box = _tracker.get_preview()
            try:
                orient = _tracker.get_orient()
            except Exception:
                orient = None
            try:
                hands = _tracker.get_hands()
            except Exception:
                hands = []
            if prev is not None:
                _ensure_preview_images()
                h, w = prev.shape[:2]
                rgba = np.empty((h, w, 4), dtype=np.float32)
                rgba[:, :, :3] = prev.astype(np.float32) * (1.0 / 255.0)
                rgba[:, :, 3] = 1.0
                # Blender stores pixels bottom-to-top; camera frames are
                # top-to-bottom, so flip vertically.
                _pv["img"].pixels.foreach_set(
                    np.ascontiguousarray(rgba[::-1]).ravel())
                _pv["img"].update()
                _build_guide(box, orient, hands,
                             show_head=props.head_tracking,
                             show_hands=props.hand_gestures)
                _pv["version"] += 1
    except Exception:
        pass
    return 1.0 / 12.0


def _draw_pip():
    """Viewport draw handler: render the camera preview + guides in the
    top-right corner. POST_PIXEL space: origin bottom-left, y up."""
    try:
        props = bpy.context.scene.head_nav
        if not props.show_preview or _pv["img"] is None:
            return
        vp = gpu.state.viewport_get()
        if vp is None:
            return
        vw, vh = float(vp[2]), float(vp[3])   # (xmin, ymin, xmax, ymax)
        w = float(_PREVIEW_W)
        h = float(_PREVIEW_H)
        m = 16.0
        # Bottom-left corner (POST_PIXEL origin is bottom-left, y up).
        x = m
        y = m

        # Rebuild GPU textures only when the images actually changed.
        if _pv["tex_version"] != _pv["version"]:
            _pv["feed_tex"] = gpu.texture.from_image(_pv["img"])
            if _pv["guide"] is not None:
                _pv["guide_tex"] = gpu.texture.from_image(_pv["guide"])
            _pv["tex_version"] = _pv["version"]

        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        try:
            if _pv["feed_tex"] is not None:
                _gpup.draw_texture_2d(_pv["feed_tex"], (x, y), w, h)
            if _pv["guide_tex"] is not None:
                _gpup.draw_texture_2d(_pv["guide_tex"], (x, y), w, h)
        finally:
            gpu.state.blend_set('NONE')
            gpu.state.depth_test_set('LESS_EQUAL')
    except Exception:
        pass


def _register_draw_handlers():
    _remove_draw_handlers()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            for space in area.spaces:
                if space.type != 'VIEW_3D':
                    continue
                try:
                    handle = bpy.types.SpaceView3D.draw_handler_add(
                        _draw_pip, (), 'WINDOW', 'POST_PIXEL')
                    _pv["handles"].append(handle)
                except Exception:
                    pass


def _remove_draw_handlers():
    for handle in _pv["handles"]:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        except Exception:
            pass
    _pv["handles"] = []


def _start_preview():
    _ensure_preview_images()
    if not _pv["timer_on"]:
        bpy.app.timers.register(_feed_update, first_interval=0.1)
        _pv["timer_on"] = True
    _register_draw_handlers()


def _stop_preview():
    _remove_draw_handlers()
    if _pv["timer_on"]:
        try:
            bpy.app.timers.unregister(_feed_update)
        except Exception:
            pass
        _pv["timer_on"] = False
    for key in ("img", "guide"):
        img = _pv[key]
        if img is not None:
            try:
                bpy.data.images.remove(img)
            except Exception:
                pass
        _pv[key] = None
    _pv["feed_tex"] = None
    _pv["guide_tex"] = None
    _pv["tex_version"] = -1
    _pv["static"] = None


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class WEBCAMHEADNAV_OT_start(bpy.types.Operator):
    bl_idname = "webcam_head_nav.start"
    bl_label = "Start Head Tracking"
    bl_options = {'REGISTER'}

    def execute(self, context):
        global _tracker, _state
        props = context.scene.head_nav

        if _tracker is None:
            _tracker = _tracker_mod.HeadTracker()
        if _tracker.running:
            self.report({'WARNING'}, "Tracking already running")
            return {'CANCELLED'}

        # props.hfov is stored in radians (ANGLE subtype); the tracker
        # wants degrees.
        ok, msg = _tracker.start(device_index=props.device_index,
                                 hfov=math.degrees(props.hfov))
        if ok:
            # Re-calibrate against the current view on every activation.
            _tracker.reset_neutral()
        if not ok:
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        area = _find_view3d_area(context)
        if area is None:
            _tracker.stop()
            self.report({'ERROR'}, "No 3D Viewport found")
            return {'CANCELLED'}

        _state = _fresh_state()
        _state["active"] = True
        _state["area"] = area
        _state["last_tick"] = time.time()
        try:
            bpy.app.timers.register(_head_nav_tick,
                                    first_interval=1.0 / 60.0)
        except Exception as exc:
            _tracker.stop()
            _state["active"] = False
            self.report({'ERROR'}, "Could not start update loop: %s" % exc)
            return {'CANCELLED'}
        # Always initialise the preview machinery; the show_preview flag is
        # checked inside the draw/upload functions, so toggling it mid-track
        # works in both directions.
        try:
            _start_preview()
        except Exception:
            pass
        _show_status("Head tracking started — hold still to calibrate")
        return {'FINISHED'}


class WEBCAMHEADNAV_OT_stop(bpy.types.Operator):
    bl_idname = "webcam_head_nav.stop"
    bl_label = "Stop Head Tracking"
    bl_options = {'REGISTER'}

    def execute(self, context):
        if _tracker is None or not _tracker.running:
            return {'CANCELLED'}
        timer_alive = bpy.app.timers.is_registered(_head_nav_tick)
        if (context.scene.head_nav.springback and timer_alive
                and _state is not None):
            _state["stopping"] = True
            if _state["start_mat"] is not None and not _state["returning"]:
                _state["returning"] = True
                _state["ret_from"] = _current_view_matrix(_state)
                _state["ret_t0"] = time.time()
            _show_status("Springing back to original view…")
        else:
            # No animation loop to drive a spring-back (or none requested):
            # shut down immediately so the button always works.
            _finish_stop()
        return {'FINISHED'}


def _finish_stop():
    if _state is not None:
        _state["active"] = False
        _state["stopping"] = False
        _state["returning"] = False
    if bpy.app.timers.is_registered(_head_nav_tick):
        bpy.app.timers.unregister(_head_nav_tick)
    _stop_preview()
    if _tracker is not None and _tracker.running:
        try:
            _tracker.stop()
        except Exception:
            pass


class WEBCAMHEADNAV_OT_recenter(bpy.types.Operator):
    bl_idname = "webcam_head_nav.recenter"
    bl_label = "Re-align Z"
    bl_options = {'REGISTER'}

    def execute(self, context):
        if _tracker is None or not _tracker.running:
            self.report({'WARNING'}, "Tracking is not running")
            return {'CANCELLED'}
        state = _state
        r3d = _get_region3d(state) if state is not None else None
        if r3d is None:
            self.report({'WARNING'}, "No 3D viewport found")
            return {'CANCELLED'}

        # --- level the view -------------------------------------------------
        # Keep the look direction and the eye position exactly where they
        # are, but roll the camera about the view axis so that world +Z
        # becomes screen-up. This undoes the tilt/drift that accumulated
        # while tracking. (Looking nearly straight down/up makes roll
        # undefined — the orientation is then left as-is.)
        R = r3d.view_rotation.to_matrix()
        dist = r3d.view_distance
        back = R.col[2]                    # camera local +Z, scene->camera
        z_up = Vector((0.0, 0.0, 1.0))
        u = z_up - back * z_up.dot(back)   # world Z projected onto view plane
        levelled = u.length > 1e-6
        if levelled:
            u = u.normalized()
            right = u.cross(back)          # right-handed: X = Y x Z
            m = Matrix((right, u, back)).transposed().to_4x4()
            m.translation = r3d.view_location + R @ Vector((0.0, 0.0, dist))
            _set_view(state, m, dist=dist)

        # --- re-align the head to its current (vertical) pose --------------
        relevelled = _tracker.set_neutral()

        # --- adopt the (levelled) view as the new reference ----------------
        # Required so the next tick doesn't write the old orientation back
        # over the levelled one. Transient state is cleared so this is a
        # stop/restart-equivalent re-level — with the camera and tracker
        # keeping running (no shutdown needed).
        state["start_mat"] = _read_view(r3d)
        state["start_dist"] = r3d.view_distance
        for k in state["smoothed"]:
            state["smoothed"][k] = 0.0
        state["applied_mat"] = None
        state["last_off_vec"] = None
        state["last_Rd"] = None
        state["gesture_active"] = False
        state["g_prev_dist"] = None
        state["g_scale_ref"] = None
        state["g_prev_sig"] = None
        state["g_prev_mid"] = None
        state["g_prev_X"] = None
        state["g_prev_Y"] = None
        state["g_X_sm"] = None
        state["g_Y_sm"] = None
        state["paused"] = False
        state["returning"] = False

        if levelled and relevelled:
            _show_status("View levelled (Z-up) — head re-aligned")
        elif levelled:
            _show_status("View levelled (Z-up) — no face visible, "
                         "head not re-aligned")
        else:
            _show_status("View near-vertical — head re-aligned only")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI panel
# ---------------------------------------------------------------------------

class VIEW3D_PT_webcam_head_nav(bpy.types.Panel):
    bl_label = "Webcam Head Nav"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Head Nav"

    def draw(self, context):
        layout = self.layout
        props = context.scene.head_nav
        running = _tracker is not None and _tracker.running

        row = layout.row(align=True)
        if running:
            row.operator("webcam_head_nav.stop", icon='PAUSE',
                         text="Stop Tracking")
        else:
            row.operator("webcam_head_nav.start", icon='PLAY',
                         text="Start Tracking")
        row.operator("webcam_head_nav.recenter", icon='LOOP_BACK',
                     text="Re-align Z")

        def section(attr, label, icon):
            """Collapsible section: returns the box to draw into, or None
            when the section is collapsed."""
            box = layout.box()
            head = box.row()
            is_open = getattr(props, attr)
            head.prop(props, attr, text=label, emboss=False, toggle=True,
                      icon='TRIA_DOWN' if is_open else 'TRIA_RIGHT')
            return box if is_open else None

        box = section("ui_open_inputs", "Inputs", 'CHECKMARK')
        if box is not None:
            row = box.row()
            row.prop(props, "head_tracking", text="Head tracking")
            row.prop(props, "hand_gestures", text="Hand gestures")

        if running:
            box = layout.box()
            trk = _tracker
            detected = trk.get_pose()["detected"]
            row = box.row(align=True)
            row.label(text="FPS: %.0f" % trk.fps,
                      icon='MODIFIER' if detected else 'ERROR')
            row.label(text="Face: %s" % ("tracked" if detected else "LOST"),
                      icon='CHECKMARK' if detected else ('ERROR'))

        box = section("ui_open_tracking", "Tracking", 'GROUP')
        if box is not None:
            box.prop(props, "device_index")
            box.prop(props, "hfov")
            box.prop(props, "show_preview")

        # Global: view-response shaping that applies regardless of which
        # input moves the camera (2026-12-22 UI split).
        box = section("ui_open_global", "Global", 'URL')
        if box is not None:
            box.prop(props, "smoothing", slider=True)
            box.prop(props, "dead_rot")
            box.prop(props, "dead_trans")

        # Head tracking: mode toggles + scales for the head-driven motion;
        # hidden while head tracking is switched off (like the Hand
        # gestures section). head_rotation / springback moved here from the
        # old AR window panel (2026-12-22: they only apply to head anyway).
        if props.head_tracking:
            box = section("ui_open_head", "Head tracking",
                          'OUTLINER_OB_CAMERA')
            if box is not None:
                box.prop(props, "head_rotation")
                box.prop(props, "springback")
                box.prop(props, "sens_rot", slider=True)
                box.prop(props, "sens_side", slider=True)
                box.prop(props, "sens_vert", slider=True)
                box.prop(props, "sens_trans", slider=True)

        if props.hand_gestures:
            box = section("ui_open_gestures", "Hand gestures",
                          'TOOL_SETTINGS')
            if box is not None:
                box.prop(props, "gesture_zoom_sens", slider=True)
                box.prop(props, "gesture_depth_invert")
                box.prop(props, "gesture_pan_sens", slider=True)
                box.prop(props, "gesture_twist_sens", slider=True)
                box.prop(props, "gesture_tilt_sens", slider=True)
                box.prop(props, "gesture_roll_sens", slider=True)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_classes = (
    HEADNAV_PG_settings,
    WEBCAMHEADNAV_OT_start,
    WEBCAMHEADNAV_OT_stop,
    WEBCAMHEADNAV_OT_recenter,
    VIEW3D_PT_webcam_head_nav,
)


def register():
    global _state
    _state = _fresh_state()
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.head_nav = bpy.props.PointerProperty(
        type=HEADNAV_PG_settings)


def unregister():
    _finish_stop()
    if _state is not None:
        _state["active"] = False
    try:
        del bpy.types.Scene.head_nav
    except Exception:
        pass  # property already gone (double-unregister edge case)
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
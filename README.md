# Webcam Head Nav

Webcam-driven viewport navigation for Blender 5.3 with **two
independent input sources** you can mix freely:

- **Head tracking** — an AR-style "parallax window": the viewport camera
  slides with your head, so the screen behaves like a window into the
  scene.
- **Hand gestures** — two-hand "Iron Man" control: grab the view and
  push, pull, pan and turn it in the air.

Each source has its own toggle under "Inputs" in the panel, and mouse
navigation stays usable at all times: any manual orbit/pan/zoom is
adopted as the new reference and tracking keeps adding parallax on top
of it. Both run off the main Blender thread — face landmarks plus an
OpenCV solvePnP drive the head, while a parallel thread runs hand
inference so gestures never block capture. The MediaPipe models ship
with the addon.

## Head tracking (AR window)

- Position-only by default: the viewport camera translates with your
  head while its orientation stays fixed, so parallax reveals the sides
  of objects as you move. Head rotation does *not* turn the view by
  default (it breaks the window illusion); enable "Apply head rotation"
  in the Head tracking panel for full 6-DoF passthrough instead.
- Head position is measured on your head's own axes captured at
  calibration (nose-bridge tracking), so the webcam's physical tilt
  (e.g. mounted below the monitor looking up) cannot couple left/right
  into forward/back, and head rotation cannot fake translation.
- "Spring back" smoothly returns the view when tracking is lost or
  navigation is stopped.
- When your face is not visible (you look away, get up, etc.) the addon
  pauses and the viewport behaves like normal Blender; when your face
  returns, tracking re-bases seamlessly from wherever the view is.

## Hand gestures (Iron Man style)

- Open BOTH hands, fully inside the frame, to activate the gesture lock
  (a relaxed, half-open hand counts; a closed fist or a hand clipped at
  the frame edge releases it — clipped hands produced edge-case view
  flips). Hand detections that land on your face/beard are ignored.
- Each hand is tracked as a plane through its three knuckles (thumb,
  index, pinky). Knuckles barely move while fingers open/close, so the
  plane is stable through the activation motion. The translucent
  triangle drawn in the camera preview IS the tracked plane: its
  centroid anchors pan/zoom/dolly, its axes drive rotation, and a small
  white tick shows the plane normal (it foreshortens when the palm
  faces the camera).
- Spread apart / push together → zoom. The separation is depth-corrected
  by apparent hand size, so moving the pair toward or away from the
  camera does not zoom.
- Move both hands together → pan: the content follows your hands, like
  grabbing the object and dragging it.
- Move your hands toward / away from the camera → the object comes
  toward you / recedes, like pulling it off the screen or pushing it
  away. If this feels reversed for your hand hold, tick "Invert depth
  push/pull": the webcam's depth channel is pose-sensitive, so the
  checkbox is the one-click fix.
- Twist / roll / tilt the hand planes → rotate the view, matched to your
  hands on screen: a twist in the screen plane spins the view in that
  plane, rolling around the palm axis turns it like a screwdriver.
  Tilt (one hand toward / away) is read from the hand-size asymmetry —
  which hand is nearer the camera — which tracks far more stably than
  a frame-axis estimate.
- Every movement has its own strength slider under "Hand gestures" in
  the panel.

## Panel

N-panel sidebar, tab "Head Nav": Start/Stop/Re-align Z buttons on top,
then FPS and face status on one row, then collapsible sections:

- **Inputs** — the two source toggles, side by side. Switching one off
  also hides its overlay elements in the camera preview: head tracking
  off hides the face box and orientation triad; hand gestures off hides
  the hand dots and plane triangles and stops the hand model, so nothing
  stale lingers.
- **Tracking** — camera index, lens H-FOV, show camera preview.
- **Global** — smoothing and the two deadzones: view-response shaping
  that applies regardless of which input moves the camera.
- **Head tracking** — apply head rotation, spring back, and the four
  head-motion sensitivity sliders. Hidden while head tracking is off.
- **Hand gestures** — the gesture sliders plus the depth invert. Hidden
  while hand gestures is off.

Re-align Z levels the view (world +Z becomes screen-up), makes your
current head pose the neutral zero point, and adopts the levelled view
as the new reference. Starting tracking always re-calibrates to the view
you're looking at.

## Camera preview

A 300×225 picture-in-picture of the webcam with a centre guide, face
box, orientation triad and the tracked hand planes — the overlay draws
exactly what the gestures see.

## Installing on another machine

The folder is self-contained: code plus the MediaPipe models
(`models/face_landmarker.task`, `models/hand_landmarker.task`; Google
MediaPipe models, Apache 2.0). On the new machine:

1. Copy this folder into Blender's addons directory, e.g.
   `<user>\AppData\Roaming\Blender Foundation\Blender\<version>\scripts\addons\webcam_head_nav`
2. Enable "Webcam Head Nav" in Edit → Preferences → Add-ons.
3. Install the two Python packages into Blender's OWN bundled Python
   (not a system Python), e.g. on Windows:

       "<Blender install>\5.3\python\python.exe" -m pip install opencv-python mediapipe

   (On this machine that Python is
   `H:\Blender\blender-5.3.0-windows-x64\5.3\python`.)
4. Open the 3D viewport sidebar ("N"), pick the "Head Nav" tab, and
   press Start Tracking.

Tested on Blender 5.3 with a Logitech C920 mounted below the monitor;
any USB webcam should work. The webcam index defaults to 0. A
`__pycache__` folder may appear next to the code — it is regenerated
automatically and safe to delete or ignore.

## Tips

- Sit ~50–80 cm from the camera and light the room reasonably (the
  addon applies a gentle gamma lift only in very dark scenes).
- If FPS feels low, more light usually helps: the webcam's own frame
  rate (auto-exposure in dim rooms) is often the limit, not the addon.
  Hand inference runs on its own thread and never blocks capture.
- If the camera index is wrong (multiple webcams), change "Camera" in
  the Tracking section (0 = first).
- Adjust the sensitivity sliders and smoothing if it feels too jumpy or
  too laggy.
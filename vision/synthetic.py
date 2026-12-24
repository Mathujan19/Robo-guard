"""Day 11: a fake camera and a fake detector, so the whole dashboard runs without a webcam.
 
The "camera" draws a grey picture with one orange rectangle (a pretend person) that sways left
and right. The "detector" finds that rectangle from the PIXELS, so the tracker, the scene
analyser, the agent and the decision engine all do real work on real arrays.
 
This is a demo and test source. It is not YOLO and says nothing about real detection quality.
"""
 
import math
import time
 
import numpy as np
 
from vision.camera import CameraRead
 
FRAME_W, FRAME_H = 640, 480
PERSON_BGR = (40, 160, 255)  # orange in OpenCV's blue-green-red order
BACKGROUND_BGR = (70, 70, 70)
BOX_W, BOX_TOP, BOX_BOTTOM = 120, 110, 420
SWAY_PIXELS = 250
PERIOD_S = 14.0
 
 
def render_frame(frame_id: int, fps: float = 15.0) -> np.ndarray:
    """The picture for one frame number. The same number always gives the same picture."""
    seconds = frame_id / fps
    centre = int(FRAME_W / 2 + SWAY_PIXELS * math.sin(2 * math.pi * seconds / PERIOD_S))
    left = max(0, centre - BOX_W // 2)
    right = min(FRAME_W, centre + BOX_W // 2)
    frame = np.empty((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:] = BACKGROUND_BGR
    frame[BOX_TOP:BOX_BOTTOM, left:right] = PERSON_BGR
    return frame
 
 
def detect_synthetic(frame: np.ndarray, imgsz: int = 0) -> list:
    """Find the orange rectangle. imgsz is accepted (and ignored) so it matches the YOLO detector."""
    from vision.detection import Detection  # imported here so this file stays light
 
    mask = np.all(frame == PERSON_BGR, axis=2)
    if int(mask.sum()) < 100:
        return []
    ys, xs = np.nonzero(mask)
    return [Detection("person", 0.9, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))]
 
 
class SyntheticSource:
    """Looks like ThreadedCamera: read(), fps and release()."""
 
    def __init__(self, fps: float = 15.0, clock=time.monotonic) -> None:
        self._fps = fps
        self._clock = clock
        self._start = clock()
        self.released = False
        self._cached: CameraRead | None = None
 
    def read(self) -> CameraRead:
        frame_id = int((self._clock() - self._start) * self._fps) + 1
        if self._cached is None or self._cached.frame_id != frame_id:  # draw each picture only once
            self._cached = CameraRead(render_frame(frame_id, self._fps), frame_id, False)
        return self._cached
 
    @property
    def fps(self) -> float:
        return self._fps
 
    def release(self) -> None:
        self.released = True
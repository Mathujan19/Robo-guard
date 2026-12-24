"""Day 11: a webcam reader that never blocks the rest of the program.
 
Why: cv2.VideoCapture.read() waits for the next picture. If the program is busy running YOLO,
the camera's own buffer fills with old pictures and what you see is a second behind reality.
ThreadedCamera reads in a background thread and keeps ONLY THE NEWEST frame. The main loop asks
for it whenever it is ready and always gets the latest picture. Frames it was too slow to use
are simply dropped, and the numbering (frame_id) shows how many.
 
Frames are never changed after they are stored: each cap.read() gives a new array. A caller
that wants to draw on a frame should copy it first.
"""
 
import threading
import time
from typing import NamedTuple
 
import numpy as np
 
 
class CameraRead(NamedTuple):
    frame: np.ndarray | None  # None when the camera is failing
    frame_id: int  # 0 before the first frame, then 1, 2, 3 ... (one per camera frame)
    failed: bool  # True when the most recent read failed (unknown is not safe)
 
 
class ThreadedCamera:
    def __init__(self, index: int = 0, capture_factory=None) -> None:
        if capture_factory is None:
            import cv2
 
            capture_factory = cv2.VideoCapture
        self._capture = capture_factory(index)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"Could not open camera {index}.")
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._failed = False
        self._fps = 0.0
        self._stop = threading.Event()
        self._released = False
        self._thread = threading.Thread(target=self._loop, name="camera-reader", daemon=True)
        self._thread.start()
 
    def _loop(self) -> None:
        previous = time.perf_counter()
        while not self._stop.is_set():
            ok, frame = self._capture.read()
            now = time.perf_counter()
            with self._lock:
                if ok and frame is not None:
                    self._frame, self._frame_id, self._failed = frame, self._frame_id + 1, False
                    instant = 1.0 / max(now - previous, 1e-6)
                    self._fps = instant if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instant
                else:
                    self._frame, self._failed = None, True
            previous = now
            if not ok:
                time.sleep(0.01)  # do not spin while the camera is failing
 
    def read(self) -> CameraRead:
        with self._lock:
            return CameraRead(self._frame, self._frame_id, self._failed)
 
    @property
    def fps(self) -> float:
        """How fast the camera itself delivers frames (smoothed)."""
        with self._lock:
            return self._fps
 
    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._capture.release()
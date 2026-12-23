"""Day 9: the tunable numbers in one place.

Nothing here decides anything about safety. The safety limits (40 cm, 15 cm, 0.5 s) stay in
models/safety.py (SafetyLimits) so the safety controller does not depend on this file.

This file imports nothing from the project, so any module may import it.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    camera_index: int = 0
    imgsz: int = 320  # YOLO inference size in pixels; must be a multiple of 32
    max_camera_failures: int = 30  # this many failed reads in a row ends the run (every one gave STOP)
    scenario: str = "Empty arena"  # which simulated world to use (names live in dashboard/interface.py)
    log_enabled: bool = True
    log_dir: str = "logs"
    show_windows: bool = True

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be 0 or more")
        if self.imgsz <= 0 or self.imgsz % 32 != 0:
            raise ValueError("imgsz must be a positive multiple of 32")
        if self.max_camera_failures < 1:
            raise ValueError("max_camera_failures must be at least 1")
        if not self.scenario:
            raise ValueError("scenario must not be empty")
        if not self.log_dir:
            raise ValueError("log_dir must not be empty")


DEFAULT_SETTINGS = Settings()
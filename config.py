import os as _os

TARGET_URL: str = "https://praca.mcdonalds.pl/oferty-pracy/"
ALERT_SOUND_PATH: str = _os.path.join(_os.path.dirname(__file__), "beeping.mp3")
COOLDOWN_SECONDS: int = 5
DISTRACTION_THRESHOLD_SECONDS: float = 0.3
CAMERA_INDEX: int = 0
GAZE_RATIO_MIN: float = 0.35
GAZE_RATIO_MAX: float = 0.65
WINDOW_TITLE: str = "Attention Tracker"
FACE_LANDMARKER_MODEL: str = _os.path.join(
    _os.path.dirname(__file__), "face_landmarker.task"
)

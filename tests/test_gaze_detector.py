import numpy as np
from gaze_detector import GazeDetector

def _make_frame(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)

def test_analyze_returns_tuple():
    detector = GazeDetector()
    frame = _make_frame()
    result = detector.analyze(frame)
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_analyze_annotated_frame_same_shape():
    detector = GazeDetector()
    frame = _make_frame()
    _, annotated = detector.analyze(frame)
    assert annotated.shape == frame.shape

def test_analyze_returns_bool_for_is_looking():
    detector = GazeDetector()
    frame = _make_frame()
    is_looking, _ = detector.analyze(frame)
    assert isinstance(is_looking, bool)

def test_no_face_returns_not_looking():
    """Black frame has no face — should return is_looking=False."""
    detector = GazeDetector()
    frame = _make_frame()
    is_looking, _ = detector.analyze(frame)
    assert is_looking is False

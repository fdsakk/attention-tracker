import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import drawing_utils, FaceLandmarksConnections

import config

# MediaPipe FaceLandmarker landmark indices (same numbering as legacy FaceMesh)
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_LEFT_IRIS = 468
_RIGHT_EYE_OUTER = 362
_RIGHT_EYE_INNER = 263
_RIGHT_IRIS = 473

_DRAWING_SPEC = drawing_utils.DrawingSpec(
    thickness=1, circle_radius=1, color=(0, 255, 0)
)


class GazeDetector:
    def __init__(self) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.FACE_LANDMARKER_MODEL),
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        annotated = frame.copy()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        results = self._face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            return False, annotated

        landmarks = results.face_landmarks[0]
        h, w = frame.shape[:2]

        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=landmarks,
            connections=FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=_DRAWING_SPEC,
        )

        is_looking = self._is_looking_at_screen(landmarks, w)
        return is_looking, annotated

    def _is_looking_at_screen(self, landmarks, frame_width: int) -> bool:
        left_ratio = self._eye_ratio(
            landmarks, _LEFT_EYE_OUTER, _LEFT_EYE_INNER, _LEFT_IRIS, frame_width
        )
        right_ratio = self._eye_ratio(
            landmarks, _RIGHT_EYE_OUTER, _RIGHT_EYE_INNER, _RIGHT_IRIS, frame_width
        )

        if left_ratio is None or right_ratio is None:
            return False

        return (
            config.GAZE_RATIO_MIN <= left_ratio <= config.GAZE_RATIO_MAX
            and config.GAZE_RATIO_MIN <= right_ratio <= config.GAZE_RATIO_MAX
        )

    @staticmethod
    def _eye_ratio(
        landmarks, outer_idx: int, inner_idx: int, iris_idx: int, frame_width: int
    ) -> float | None:
        # Check that iris index is within range (iris landmarks only present when
        # the model returns >=478 landmarks; fallback gracefully)
        if iris_idx >= len(landmarks):
            return None

        outer_x = landmarks[outer_idx].x * frame_width
        inner_x = landmarks[inner_idx].x * frame_width
        iris_x = landmarks[iris_idx].x * frame_width

        eye_width = abs(outer_x - inner_x)
        if eye_width < 1e-6:
            return None

        left_x = min(outer_x, inner_x)
        return (iris_x - left_x) / eye_width

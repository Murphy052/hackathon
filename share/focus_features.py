# focus_features.py

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass

BLINK_THRESHOLD = 0.21  # tweak this if needed

mp_face_mesh = mp.solutions.face_mesh

# Indices for eye landmarks in MediaPipe FaceMesh (468 points)
# These are standard choices used in many EAR tutorials.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


@dataclass
class FrameMetrics:
    ear: float
    gaze_deviation: float
    face_present: bool
    blink: bool


class EyeTracker:
    def __init__(self, blink_threshold: float = BLINK_THRESHOLD):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.blink_threshold = blink_threshold
        self.prev_eye_closed = False

    @staticmethod
    def _lm_to_xy(landmarks, idx: int, image_w: int, image_h: int) -> np.ndarray:
        lm = landmarks[idx]
        return np.array([lm.x * image_w, lm.y * image_h], dtype=np.float32)

    def _eye_aspect_ratio(self, landmarks, indices, image_w: int, image_h: int) -> float:
        # 6 points: [0,1,2,3,4,5] = [p0, p1, p2, p3, p4, p5]
        pts = [self._lm_to_xy(landmarks, i, image_w, image_h) for i in indices]
        # vertical distances
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        # horizontal distance
        h = np.linalg.norm(pts[0] - pts[3])
        if h == 0:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    def process_frame(self, frame) -> FrameMetrics:
        """Process a single BGR frame and return metrics."""
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            # No face detected → treat as looking away.
            return FrameMetrics(
                ear=0.0,
                gaze_deviation=1.0,
                face_present=False,
                blink=False,
            )

        face_landmarks = results.multi_face_landmarks[0].landmark

        ear_left = self._eye_aspect_ratio(face_landmarks, LEFT_EYE, w, h)
        ear_right = self._eye_aspect_ratio(face_landmarks, RIGHT_EYE, w, h)
        ear = (ear_left + ear_right) / 2.0

        # Approximate gaze/head position: eyes center vs frame center
        left_eye_center = self._lm_to_xy(face_landmarks, 33, w, h)
        right_eye_center = self._lm_to_xy(face_landmarks, 263, w, h)
        eyes_center = (left_eye_center + right_eye_center) / 2.0
        frame_center = np.array([w / 2.0, h / 2.0], dtype=np.float32)

        offset = eyes_center - frame_center
        # Normalize by image size to get roughly [0,1] range
        norm_offset = np.linalg.norm(offset) / (np.linalg.norm(frame_center) + 1e-6)

        eye_closed = ear < self.blink_threshold
        blink = False
        # Detect blink as closed→open transition
        if self.prev_eye_closed and not eye_closed:
            blink = True
        self.prev_eye_closed = eye_closed

        return FrameMetrics(
            ear=float(ear),
            gaze_deviation=float(norm_offset),
            face_present=True,
            blink=blink,
        )


class WindowAggregator:
    """
    Aggregates frame-wise metrics into a window-level feature vector.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_ear = 0.0
        self.total_gaze_dev = 0.0
        self.face_present_frames = 0
        self.total_frames = 0
        self.blinks = 0
        self.looking_away_frames = 0

    def update(self, metrics: FrameMetrics, gaze_away_threshold: float = 0.25):
        self.total_ear += metrics.ear
        self.total_gaze_dev += metrics.gaze_deviation

        if metrics.face_present:
            self.face_present_frames += 1

        # Treat high deviation OR missing face as "looking away"
        if metrics.gaze_deviation > gaze_away_threshold or not metrics.face_present:
            self.looking_away_frames += 1

        if metrics.blink:
            self.blinks += 1

        self.total_frames += 1

    def compute_features(self, window_seconds: float, fps_estimate: float | None = None):
        if self.total_frames == 0 or window_seconds <= 0:
            return None

        avg_ear = self.total_ear / self.total_frames
        avg_gaze_dev = self.total_gaze_dev / self.total_frames
        face_present_ratio = self.face_present_frames / self.total_frames

        if fps_estimate is None:
            fps_estimate = self.total_frames / window_seconds

        looking_away_time = self.looking_away_frames / fps_estimate
        blink_rate_per_min = self.blinks / window_seconds * 60.0

        return {
            "blink_rate": blink_rate_per_min,
            "avg_eye_open_ratio": avg_ear,
            "avg_gaze_deviation": avg_gaze_dev,
            "face_present_ratio": face_present_ratio,
            "time_looking_away": looking_away_time,
        }

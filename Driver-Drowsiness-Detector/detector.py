import cv2
import mediapipe as mp
import numpy as np

class DrowsinessDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.MOUTH = [61, 81, 13, 311, 291, 402, 14, 178]
        
        self.EAR_THRESHOLD = 0.22
        self.MAR_THRESHOLD = 0.60

    def _calculate_ear(self, landmarks, eye_indices, w, h):
        coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
        v1 = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
        v2 = np.linalg.norm(np.array(coords[2]) - np.array(coords[4]))
        h_dist = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))
        ear = (v1 + v2) / (2.0 * h_dist) if h_dist > 0 else 0.0
        return ear, coords

    def _calculate_mar(self, landmarks, w, h):
        coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in self.MOUTH]
        v1 = np.linalg.norm(np.array(coords[1]) - np.array(coords[7]))
        v2 = np.linalg.norm(np.array(coords[2]) - np.array(coords[6]))
        v3 = np.linalg.norm(np.array(coords[3]) - np.array(coords[5]))
        h_dist = np.linalg.norm(np.array(coords[0]) - np.array(coords[4]))
        mar = (v1 + v2 + v3) / (2.0 * h_dist) if h_dist > 0 else 0.0
        return mar, coords

    def _check_head_turned(self, landmarks):
        nose_x = landmarks[1].x
        left_cheek_x = landmarks[234].x
        right_cheek_x = landmarks[454].x
        face_width = right_cheek_x - left_cheek_x
        if face_width <= 0:
            return False
        yaw_ratio = (nose_x - left_cheek_x) / face_width
        return yaw_ratio < 0.25 or yaw_ratio > 0.75

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        data = {
            "face_detected": False,
            "face_bbox": None,
            "left_eye_coords": [],
            "right_eye_coords": [],
            "mouth_coords": [],
            "eyes_closed": False,
            "yawning": False,
            "head_turned": False,
            "ear": 0.0,
            "mar": 0.0
        }

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            data["face_detected"] = True

            x_vals = [int(lm.x * w) for lm in landmarks]
            y_vals = [int(lm.y * h) for lm in landmarks]
            data["face_bbox"] = (min(x_vals), min(y_vals), max(x_vals), max(y_vals))

            left_ear, left_coords = self._calculate_ear(landmarks, self.LEFT_EYE, w, h)
            right_ear, right_coords = self._calculate_ear(landmarks, self.RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            mar, mouth_coords = self._calculate_mar(landmarks, w, h)

            data["left_eye_coords"] = left_coords
            data["right_eye_coords"] = right_coords
            data["mouth_coords"] = mouth_coords
            data["ear"] = avg_ear
            data["mar"] = mar
            data["eyes_closed"] = avg_ear < self.EAR_THRESHOLD
            data["yawning"] = mar > self.MAR_THRESHOLD
            data["head_turned"] = self._check_head_turned(landmarks)

        return data

import numpy as np
from collections import deque

class EyeTracker:
    """
    Computes Eye Aspect Ratio (EAR) and PERCLOS (Percentage of Eye Closure).
    Using standard MediaPipe FaceMesh indices:
    Left Eye:
      Horizontal: 33 (outer), 133 (inner)
      Vertical pairs: (160, 144), (158, 153), (159, 145)
    Right Eye:
      Horizontal: 362 (inner), 263 (outer)
      Vertical pairs: (385, 380), (387, 373), (386, 374)
    """
    def __init__(self, ear_threshold=0.20, window_size=30):
        self.ear_threshold = ear_threshold
        self.window_size = window_size
        self.ear_history = deque(maxlen=window_size)
        
        # Landmark indices mapping
        self.LEFT_EYE_HORIZ = (33, 133)
        self.LEFT_EYE_VERT = [(160, 144), (158, 153), (159, 145)]
        
        self.RIGHT_EYE_HORIZ = (362, 263)
        self.RIGHT_EYE_VERT = [(385, 380), (387, 373), (386, 374)]

    def _calculate_ear_for_eye(self, landmarks, horiz_idx, vert_pairs):
        # Extract 3D points
        p_horiz1 = np.array([landmarks[horiz_idx[0]].x, landmarks[horiz_idx[0]].y, landmarks[horiz_idx[0]].z])
        p_horiz2 = np.array([landmarks[horiz_idx[1]].x, landmarks[horiz_idx[1]].y, landmarks[horiz_idx[1]].z])
        
        # Compute horizontal distance
        d_horiz = np.linalg.norm(p_horiz1 - p_horiz2)
        if d_horiz < 1e-6:
            return 0.0
            
        # Sum vertical distances
        d_vert_sum = 0.0
        for idx1, idx2 in vert_pairs:
            p_v1 = np.array([landmarks[idx1].x, landmarks[idx1].y, landmarks[idx1].z])
            p_v2 = np.array([landmarks[idx2].x, landmarks[idx2].y, landmarks[idx2].z])
            d_vert_sum += np.linalg.norm(p_v1 - p_v2)
            
        # Calculate EAR
        ear = d_vert_sum / (2.0 * d_horiz)
        return ear

    def process_frame(self, landmarks):
        """
        Processes a single frame's face landmarks, calculates EAR and PERCLOS.
        landmarks: List of landmarks from MediaPipe Face Mesh.
        Returns: (left_ear, right_ear, avg_ear, perclos)
        """
        if not landmarks or len(landmarks) < 468:
            return 0.0, 0.0, 0.0, 0.0
            
        left_ear = self._calculate_ear_for_eye(landmarks, self.LEFT_EYE_HORIZ, self.LEFT_EYE_VERT)
        right_ear = self._calculate_ear_for_eye(landmarks, self.RIGHT_EYE_HORIZ, self.RIGHT_EYE_VERT)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Append to sliding history
        self.ear_history.append(avg_ear)
        
        # Calculate PERCLOS (percentage of frames with eyes closed in the window)
        closed_frames = sum(1 for e in self.ear_history if e < self.ear_threshold)
        perclos = closed_frames / len(self.ear_history) if len(self.ear_history) > 0 else 0.0
        
        return left_ear, right_ear, avg_ear, perclos

    def get_history(self):
        return list(self.ear_history)

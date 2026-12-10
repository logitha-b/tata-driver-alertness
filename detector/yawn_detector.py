import numpy as np

class YawnDetector:
    """
    Computes Mouth Aspect Ratio (MAR) and counts yawns.
    Using standard MediaPipe FaceMesh indices:
    Mouth Horizontal: 78, 308
    Mouth Vertical pairs: (13, 14), (82, 87), (312, 317)
    """
    def __init__(self, mar_threshold=0.60, consecutive_frames_req=30):
        self.mar_threshold = mar_threshold
        self.consecutive_frames_req = consecutive_frames_req
        
        # State tracking
        self.yawn_frame_counter = 0
        self.yawn_count = 0
        self.is_yawning = False
        
        # Landmarks mapping
        self.MOUTH_HORIZ = (78, 308)
        self.MOUTH_VERT = [(13, 14), (82, 87), (312, 317)]

    def process_frame(self, landmarks):
        """
        Processes a single frame's face landmarks, calculates MAR, and tracks yawns.
        landmarks: List of landmarks from MediaPipe Face Mesh.
        Returns: (mar, yawn_count, is_yawning)
        """
        if not landmarks or len(landmarks) < 468:
            return 0.0, self.yawn_count, False

        # Extract horizontal points
        p_horiz1 = np.array([landmarks[self.MOUTH_HORIZ[0]].x, landmarks[self.MOUTH_HORIZ[0]].y, landmarks[self.MOUTH_HORIZ[0]].z])
        p_horiz2 = np.array([landmarks[self.MOUTH_HORIZ[1]].x, landmarks[self.MOUTH_HORIZ[1]].y, landmarks[self.MOUTH_HORIZ[1]].z])
        
        d_horiz = np.linalg.norm(p_horiz1 - p_horiz2)
        if d_horiz < 1e-6:
            return 0.0, self.yawn_count, False

        # Sum vertical distances
        d_vert_sum = 0.0
        for idx1, idx2 in self.MOUTH_VERT:
            p_v1 = np.array([landmarks[idx1].x, landmarks[idx1].y, landmarks[idx1].z])
            p_v2 = np.array([landmarks[idx2].x, landmarks[idx2].y, landmarks[idx2].z])
            d_vert_sum += np.linalg.norm(p_v1 - p_v2)

        # Calculate MAR
        mar = d_vert_sum / (2.0 * d_horiz)

        # Yawn state logic
        if mar > self.mar_threshold:
            self.yawn_frame_counter += 1
            if self.yawn_frame_counter >= self.consecutive_frames_req:
                if not self.is_yawning:
                    self.yawn_count += 1
                    self.is_yawning = True
        else:
            self.yawn_frame_counter = 0
            self.is_yawning = False

        return mar, self.yawn_count, self.is_yawning

    def reset_counter(self):
        self.yawn_count = 0
        self.yawn_frame_counter = 0
        self.is_yawning = False

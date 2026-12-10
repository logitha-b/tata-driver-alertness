import cv2
import numpy as np

class HeadPoseEstimator:
    """
    Estimates Head Pose (Pitch, Yaw, Roll) using 2D MediaPipe landmarks and 3D facial model.
    Utilizes cv2.solvePnP.
    """
    def __init__(self):
        # 3D model points of standard facial landmarks
        # Nose tip, Chin, Left eye corner, Right eye corner, Left mouth corner, Right mouth corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip (landmark 1)
            (0.0, -330.0, -65.0),        # Chin (landmark 152)
            (-225.0, 170.0, -135.0),     # Left eye corner (landmark 33)
            (225.0, 170.0, -135.0),      # Right eye corner (landmark 263)
            (-150.0, -150.0, -125.0),    # Left mouth corner (landmark 61)
            (150.0, -150.0, -125.0)      # Right mouth corner (landmark 291)
        ], dtype=np.float32)

        # Corresponding MediaPipe FaceMesh landmark indices
        self.landmark_indices = [1, 152, 33, 263, 61, 291]
        
        # State tracking for head nod counting
        self.nod_count = 0
        self.nod_state = "neutral"  # "neutral", "down"
        self.nod_threshold = 20.0   # Degrees pitch (chin down)

    def process_frame(self, landmarks, frame_w, frame_h):
        """
        Processes facial landmarks to estimate head orientation.
        landmarks: List of landmarks from MediaPipe Face Mesh.
        frame_w, frame_h: Frame width and height.
        Returns: (pitch, yaw, roll) in degrees.
        """
        if not landmarks or len(landmarks) < 292:
            return 0.0, 0.0, 0.0

        # Extract 2D image coordinates of the landmark indices
        image_points = []
        for idx in self.landmark_indices:
            lm = landmarks[idx]
            image_points.append((lm.x * frame_w, lm.y * frame_h))
        
        image_points = np.array(image_points, dtype=np.float32)

        # Camera intrinsics approximation
        focal_length = frame_w
        center = (frame_w / 2, frame_h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)

        dist_coeffs = np.zeros((4, 1)) # Assuming no lens distortion

        # Solve for translation and rotation
        success, rvec, tvec = cv2.solvePnP(
            self.model_points, 
            image_points, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0

        # Convert rotation vector to rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)

        # Compute projection matrix
        proj_matrix = np.hstack((rmat, tvec))
        
        # Decompose projection matrix to Euler angles
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)

        # Extract pitch, yaw, roll in degrees
        pitch = float(euler_angles[0, 0])
        yaw = float(euler_angles[1, 0])
        roll = float(euler_angles[2, 0])

        # Standardizing Euler angles direction:
        # Pitch: + is down (nodding), - is up
        # Yaw: + is left (shaking), - is right
        # Roll: + is tilt right, - is tilt left
        pitch = self._normalize_angle(pitch)
        yaw = self._normalize_angle(yaw)
        roll = self._normalize_angle(roll)

        # Head nod detection (detecting when pitch exceeds +20 degrees)
        if pitch > self.nod_threshold:
            if self.nod_state == "neutral":
                self.nod_count += 1
                self.nod_state = "down"
        elif pitch < (self.nod_threshold - 5.0): # hysteresis
            self.nod_state = "neutral"

        return pitch, yaw, roll

    def _normalize_angle(self, angle):
        # Map angle to [-180, 180] range
        while angle > 180:
            angle -= 360
        while angle < -180:
            angle += 360
        return angle

    def get_nod_count(self):
        return self.nod_count

    def reset_counters(self):
        self.nod_count = 0
        self.nod_state = "neutral"

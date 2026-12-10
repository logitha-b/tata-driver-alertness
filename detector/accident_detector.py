import numpy as np
import time
import logging

logger = logging.getLogger("EdgeGuard.AccidentDetector")

class AccidentDetector:
    """
    Detects accidents/collisions based on sudden violent movement of facial landmarks.
    Tracks velocity and acceleration of the nose tip landmark.
    """
    def __init__(self, movement_threshold=0.15, accel_threshold=0.10):
        self.movement_threshold = movement_threshold
        self.accel_threshold = accel_threshold
        
        self.prev_nose_pos = None
        self.prev_velocity = 0.0
        self.last_update_time = None
        
        self.accident_detected = False
        self.manual_override = False

    def process_frame(self, landmarks):
        """
        Analyzes facial motion.
        landmarks: List of landmarks from MediaPipe Face Mesh.
        Returns: True if accident detected, else False.
        """
        if self.manual_override:
            return True

        if not landmarks or len(landmarks) < 2:
            self.prev_nose_pos = None
            self.prev_velocity = 0.0
            return self.accident_detected

        # Track nose tip (Landmark 1)
        nose = landmarks[1]
        curr_pos = np.array([nose.x, nose.y, nose.z])
        curr_time = time.time()

        if self.prev_nose_pos is not None and self.last_update_time is not None:
            dt = curr_time - self.last_update_time
            if dt > 0:
                # Displacement in normalized coordinates
                displacement = np.linalg.norm(curr_pos - self.prev_nose_pos)
                velocity = displacement / dt
                acceleration = abs(velocity - self.prev_velocity) / dt

                # Check if displacement/acceleration indicates a crash/sudden impact
                # In normalized coordinates, moving more than 15% of frame width in 1 frame is extremely violent
                if displacement > self.movement_threshold or (acceleration > 5.0 and displacement > 0.08):
                    logger.warning(f"SUDDEN IMPACT DETECTED! Disp: {displacement:.3f}, Acc: {acceleration:.3f}")
                    self.accident_detected = True

                self.prev_velocity = velocity
        
        self.prev_nose_pos = curr_pos
        self.last_update_time = curr_time

        return self.accident_detected

    def trigger_manual_accident(self):
        self.manual_override = True
        self.accident_detected = True
        logger.warning("Manual accident trigger activated.")

    def reset(self):
        self.accident_detected = False
        self.manual_override = False
        self.prev_nose_pos = None
        self.prev_velocity = 0.0
        self.last_update_time = None
        logger.info("Accident detector reset.")

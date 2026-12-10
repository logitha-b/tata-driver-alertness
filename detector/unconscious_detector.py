import time
import numpy as np
import logging

logger = logging.getLogger("EdgeGuard.UnconsciousDetector")

class UnconsciousDetector:
    """
    Detects if the driver is unconscious based on:
    1. Eyes closed (EAR < 0.23) for a long duration.
    2. Lack of facial/head movement (very low variance in coordinates/pose).
    Requires the condition to persist for 20+ seconds.
    """
    def __init__(self, ear_threshold=0.23, time_threshold=20.0, motion_threshold=0.015):
        self.ear_threshold = ear_threshold
        self.time_threshold = time_threshold
        self.motion_threshold = motion_threshold # Maximum movement allowed to be considered stationary
        
        # State tracking
        self.unconscious_timer_start = None
        self.unconscious_detected = False
        self.manual_override = False
        
        self.prev_nose_pos = None
        self.prev_pose = None # (pitch, yaw, roll)

    def process_frame(self, landmarks, avg_ear, pitch, yaw, roll):
        """
        Monitors driver activity over time.
        landmarks: List of landmarks from MediaPipe Face Mesh.
        avg_ear: Float, current average eye aspect ratio.
        pitch, yaw, roll: Floats, current head pose angles.
        Returns: True if unconscious driver detected, else False.
        """
        if self.manual_override:
            return True

        if not landmarks or len(landmarks) < 2:
            # If face is lost, we don't immediately assume unconsciousness, but we pause/reset timer
            # unless the user wants to count "no face" as unconscious. Let's reset the timer.
            self.unconscious_timer_start = None
            return self.unconscious_detected

        nose = landmarks[1]
        curr_pos = np.array([nose.x, nose.y, nose.z])
        curr_pose = np.array([pitch, yaw, roll])

        # Check if eyes are closed
        eyes_closed = avg_ear < self.ear_threshold

        # Check if stationary (very small movement compared to previous frame)
        is_stationary = False
        if self.prev_nose_pos is not None and self.prev_pose is not None:
            pos_diff = np.linalg.norm(curr_pos - self.prev_nose_pos)
            pose_diff = np.linalg.norm(curr_pose - self.prev_pose)
            
            # If movement is below thresholds, the driver is stationary
            if pos_diff < self.motion_threshold and pose_diff < 1.5:
                is_stationary = True
        else:
            # First frame with face, assume stationary to start timer if eyes are closed
            is_stationary = True

        self.prev_nose_pos = curr_pos
        self.prev_pose = curr_pose

        # If eyes are closed AND driver is stationary (unconscious criteria met)
        if eyes_closed and is_stationary:
            if self.unconscious_timer_start is None:
                self.unconscious_timer_start = time.time()
                logger.info("Driver appears inactive. Starting unconsciousness monitoring timer...")
            else:
                elapsed_time = time.time() - self.unconscious_timer_start
                if elapsed_time >= self.time_threshold:
                    if not self.unconscious_detected:
                        logger.warning(f"UNCONSCIOUS DRIVER DETECTED! No movement and eyes closed for {elapsed_time:.1f}s.")
                        self.unconscious_detected = True
        else:
            # Driver opened eyes or moved head -> reset timer
            if self.unconscious_timer_start is not None:
                logger.info("Driver activity detected. Resetting unconsciousness timer.")
            self.unconscious_timer_start = None
            self.unconscious_detected = False

        return self.unconscious_detected

    def trigger_manual_unconscious(self):
        self.manual_override = True
        self.unconscious_detected = True
        logger.warning("Manual unconscious trigger activated.")

    def reset(self):
        self.unconscious_detected = False
        self.manual_override = False
        self.unconscious_timer_start = None
        self.prev_nose_pos = None
        self.prev_pose = None
        logger.info("Unconscious detector reset.")

import time

class FatigueSensorFusion:
    """
    Combines PERCLOS, Yawn Detector, and Head Pose signals into a single
    fatigue score (0 to 100) and returns a risk level.
    """
    def __init__(self, perclos_threshold=0.15, max_yawns_window=5):
        self.perclos_threshold = perclos_threshold
        
        # State tracking
        self.fatigue_score = 0.0
        self.risk_level = "ALERT" # ALERT, CAUTION, DANGER
        
        # Keep track of yawns with timestamps to look at last 5 mins
        self.yawn_timestamps = []
        
    def update_yawns(self, current_yawn_count):
        # If a new yawn is recorded, track its timestamp
        now = time.time()
        if len(self.yawn_timestamps) < current_yawn_count:
            self.yawn_timestamps.append(now)
            
        # Filter yawns older than 5 minutes (300 seconds)
        self.yawn_timestamps = [t for t in self.yawn_timestamps if now - t <= 300]
        return len(self.yawn_timestamps)

    def process(self, perclos, is_yawning, yawn_count, pitch, roll):
        """
        Integrates signals and returns the fatigue score and risk level.
        perclos: Float 0.0 - 1.0
        is_yawning: Boolean
        yawn_count: Integer (total count)
        pitch: Float (head pitch angle)
        roll: Float (head roll angle)
        Returns: (fatigue_score, risk_level)
        """
        # 1. PERCLOS Base Contribution (0 to 65 points)
        # 0.15 is the critical threshold. If perclos >= 0.15, score starts at 50.
        if perclos < self.perclos_threshold:
            # Linear scale from 0 to 50
            perclos_contrib = (perclos / self.perclos_threshold) * 50.0
        else:
            # Linear scale from 50 to 75
            excess = (perclos - self.perclos_threshold) / (1.0 - self.perclos_threshold)
            perclos_contrib = 50.0 + (excess * 25.0)

        # 2. Yawn Contribution (0 to 20 points)
        active_yawns_5m = self.update_yawns(yawn_count)
        # 5 points per recent yawn, capped at 15 points
        yawn_contrib = min(15.0, active_yawns_5m * 5.0)
        # Add 5 points if actively yawning right now
        if is_yawning:
            yawn_contrib += 5.0

        # 3. Head Nod / Slump Contribution (0 to 20 points)
        # Nodding or extreme tilt indicates imminent danger/drowsiness
        head_contrib = 0.0
        if pitch > 20.0: # Chin down
            head_contrib += 15.0
        elif pitch < -25.0: # Head tilted way back
            head_contrib += 10.0
            
        if abs(roll) > 20.0: # Head tilted left or right
            head_contrib += 10.0
            
        head_contrib = min(20.0, head_contrib)

        # Combine contributions
        self.fatigue_score = min(100.0, perclos_contrib + yawn_contrib + head_contrib)
        
        # Classify risk level
        if self.fatigue_score >= 70.0:
            self.risk_level = "DANGER"
        elif self.fatigue_score >= 40.0:
            self.risk_level = "CAUTION"
        else:
            self.risk_level = "ALERT"
            
        return round(self.fatigue_score, 1), self.risk_level

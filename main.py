import cv2
import time
import argparse
import logging
import numpy as np
import mediapipe as mp
import sys

from detector.eye_tracker import EyeTracker
from detector.yawn_detector import YawnDetector
from detector.head_pose import HeadPoseEstimator
from detector.fusion import FatigueSensorFusion
from alerts.buzzer import BuzzerAlert
from alerts.haptic import HapticAlert
from alerts.tts_alert import TTSAlert
from cloud.greengrass_sync import GreengrassSyncManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("EdgeGuard.Main")

class EdgeGuardSystem:
    """
    Main runner for the EdgeGuard Driver Fatigue Detection system.
    Integrates detectors, alerts, local db storage, and telemetry.
    """
    def __init__(self, use_gui=False, mock_mode=False, camera_index=0):
        self.use_gui = use_gui
        self.mock_mode = mock_mode
        self.camera_index = camera_index
        
        # Initialize Detectors
        self.eye_tracker = EyeTracker(ear_threshold=0.20, window_size=30)
        self.yawn_detector = YawnDetector(mar_threshold=0.60, consecutive_frames_req=30)
        self.head_pose_estimator = HeadPoseEstimator()
        self.fusion = FatigueSensorFusion(perclos_threshold=0.15)
        
        # Initialize Alerts
        self.buzzer = BuzzerAlert(pin=18)
        self.haptic = HapticAlert(pin=13)
        self.tts = TTSAlert(repeat_cooldown=12.0)
        
        # Initialize Local Storage / Cloud Sync
        self.sync_manager = GreengrassSyncManager()
        
        # MediaPipe FaceMesh setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Stats variables
        self.prev_time = 0
        self.fps = 0.0

    def run(self):
        logger.info("Starting EdgeGuard Driver Fatigue Detection System...")
        
        if self.mock_mode:
            logger.info("Running in MOCK mode (simulating face landmarks)...")
            self._run_mock_loop()
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.error(f"Error: Could not open camera source {self.camera_index}.")
            logger.info("Falling back to MOCK mode since camera is unavailable.")
            self.mock_mode = True
            self._run_mock_loop()
            return
            
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # Set TTS startup voice greeting
        self.tts.speak("Edge Guard system initialized. Drive safely.")

        try:
            while cap.isOpened():
                start_frame_time = time.time()
                success, frame = cap.read()
                if not success:
                    logger.warning("Blank frame received from camera. Retrying...")
                    continue
                
                # Performance profiling
                self.fps = 1.0 / (start_frame_time - self.prev_time) if self.prev_time > 0 else 30.0
                self.prev_time = start_frame_time
                
                # Flip image horizontally for natural mirroring
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                
                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb_frame)
                
                # Default states
                left_ear, right_ear, avg_ear, perclos = 0.0, 0.0, 0.0, 0.0
                mar, yawn_count, is_yawning = 0.0, 0.0, False
                pitch, yaw, roll = 0.0, 0.0, 0.0
                fatigue_score, risk_level = 0.0, "ALERT"
                
                face_detected = False
                
                if results.multi_face_landmarks:
                    face_detected = True
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    # 1. Eye tracking
                    left_ear, right_ear, avg_ear, perclos = self.eye_tracker.process_frame(landmarks)
                    
                    # 2. Yawn detection
                    prev_yawn_count = self.yawn_detector.yawn_count
                    mar, yawn_count, is_yawning = self.yawn_detector.process_frame(landmarks)
                    if yawn_count > prev_yawn_count:
                        logger.info("YAWN DETECTED!")
                        self.sync_manager.log_event("YAWN_DETECTED", fatigue_score, risk_level)
                        self.tts.speak("Yawn detected. Stay alert.")
                    
                    # 3. Head pose estimation
                    prev_nod_count = self.head_pose_estimator.nod_count
                    pitch, yaw, roll = self.head_pose_estimator.process_frame(landmarks, w, h)
                    if self.head_pose_estimator.nod_count > prev_nod_count:
                        logger.info("HEAD NOD DETECTED!")
                        self.sync_manager.log_event("HEAD_NOD_DETECTED", fatigue_score, risk_level)
                        self.tts.speak("Keep your eyes on the road.")
                        
                    # 4. Sensor Fusion
                    fatigue_score, risk_level = self.fusion.process(perclos, is_yawning, yawn_count, pitch, roll)
                    
                    # Optional overlay drawing
                    if self.use_gui:
                        self._draw_overlays(frame, results.multi_face_landmarks[0], avg_ear, mar, pitch, yaw, roll, fatigue_score, risk_level)
                else:
                    # No face detected
                    if self.use_gui:
                        cv2.putText(frame, "FACE NOT DETECTED", (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                        
                # 5. Handle Alert State Machine
                self._handle_alerts(risk_level, fatigue_score)
                
                # Inference latency calculation
                latency_ms = (time.time() - start_frame_time) * 1000.0
                
                # Periodic console output
                if int(time.time()) % 3 == 0 and face_detected:
                    logger.info(f"FATIGUE SCORE: {fatigue_score} | LEVEL: {risk_level} | PERCLOS: {perclos:.2f} | MAR: {mar:.2f} | Latency: {latency_ms:.1f}ms | FPS: {self.fps:.1f}")

                if self.use_gui:
                    cv2.imshow("EdgeGuard Live Feed", frame)
                    # Break loop on 'q' press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                        
        except KeyboardInterrupt:
            logger.info("Interrupted by user. Exiting...")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.cleanup()

    def _handle_alerts(self, risk_level, fatigue_score):
        """
        Drives the hardware buzzer, haptics, and voice modules based on fusion output.
        """
        if risk_level == "DANGER":
            self.buzzer.start_danger_alert()
            self.haptic.start_danger_alert()
            self.tts.speak("Danger! Drowsiness detected. Pull over immediately!")
            # Log periodic danger states (throttle log creation rate)
            if int(time.time()) % 5 == 0:
                self.sync_manager.log_event("DANGER", fatigue_score, risk_level)
        elif risk_level == "CAUTION":
            self.buzzer.start_caution_alert()
            self.haptic.start_caution_alert()
            self.tts.speak("Warning. Signs of fatigue detected. Take a break.")
            if int(time.time()) % 10 == 0:
                self.sync_manager.log_event("CAUTION", fatigue_score, risk_level)
        else:
            # ALERT (Green zone) - Stop all active sirens
            self.buzzer.stop_alert()
            self.haptic.stop_alert()

    def _draw_overlays(self, frame, face_landmarks, ear, mar, pitch, yaw, roll, score, level):
        """
        Draws visual feedback (landmarks, stats, risk box) on the screen.
        """
        h, w, _ = frame.shape
        
        # Draw face mesh contours
        self.mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        
        # Color coding by risk level
        color = (0, 255, 0) # Green for ALERT
        if level == "CAUTION":
            color = (0, 255, 255) # Yellow
        elif level == "DANGER":
            color = (0, 0, 255) # Red
            
        # Draw status panel
        cv2.rectangle(frame, (10, 10), (320, 160), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (320, 160), color, 2)
        
        cv2.putText(frame, f"Risk: {level}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Fatigue Score: {score}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(frame, f"EAR: {ear:.2f} | MAR: {mar:.2f}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Pose: P:{pitch:.0f} Y:{yaw:.0f} R:{roll:.0f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    def _run_mock_loop(self):
        """
        Mock simulation loop when running on systems without a physical camera.
        Simulates standard cycle: 15s Alert -> 10s Caution (eyes closing) -> 10s Danger (slump) -> Alert.
        """
        self.tts.speak("Edge Guard running in mock simulation mode.")
        logger.info("Simulation starts. Press Ctrl+C to exit.")
        
        try:
            start_time = time.time()
            mock_yawn_count = 0
            
            while True:
                elapsed = (time.time() - start_time) % 45
                
                # Mock coordinates list
                mock_landmarks = [type('MockPoint', (object,), {'x': 0.5, 'y': 0.5, 'z': 0.0})() for _ in range(468)]
                
                # Simulating behaviors
                if elapsed < 15:
                    # Alert state
                    ear, perclos = 0.28, 0.02
                    mar = 0.15
                    pitch, yaw, roll = 2.0, 1.0, 0.5
                    is_yawning = False
                elif elapsed < 25:
                    # Caution state: sleepy eyes and yawn
                    ear, perclos = 0.18, 0.18
                    mar = 0.68
                    pitch, yaw, roll = 5.0, 2.0, -1.0
                    is_yawning = True
                    # Periodically increment yawn count
                    if int(elapsed) == 16:
                        mock_yawn_count += 1
                else:
                    # Danger state: eyes closed, head slumped
                    ear, perclos = 0.08, 0.60
                    mar = 0.12
                    pitch, yaw, roll = 25.0, 0.0, 15.0 # Slumped pitch + tilt
                    is_yawning = False
                
                # Process Fusion
                fatigue_score, risk_level = self.fusion.process(perclos, is_yawning, mock_yawn_count, pitch, roll)
                
                # Handle hardware alerts
                self._handle_alerts(risk_level, fatigue_score)
                
                logger.info(f"[SIMULATION] Score: {fatigue_score} | Level: {risk_level} | PERCLOS: {perclos:.2f} | MAR: {mar:.2f} | Pitch: {pitch:.1f} | Yawns: {mock_yawn_count}")
                time.sleep(1.0)
                
        except KeyboardInterrupt:
            logger.info("Mock simulation stopped.")
        finally:
            self.cleanup()

    def cleanup(self):
        logger.info("Shutting down EdgeGuard Alert units...")
        self.buzzer.cleanup()
        self.haptic.cleanup()
        self.tts.cleanup()
        self.sync_manager.cleanup()
        logger.info("Cleanup completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgeGuard Headless/GUI Fatigue Detection Runner")
    parser.add_argument("--gui", action="store_true", help="Display local camera stream with landmark overlays")
    parser.add_argument("--mock", action="store_true", help="Run in mock simulation mode without a camera")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    args = parser.parse_args()

    # Headless runs don't show cv2 window.
    # Note: On a Raspberry Pi running headless daemon, do not pass --gui.
    system = EdgeGuardSystem(use_gui=args.gui, mock_mode=args.mock, camera_index=args.camera)
    system.run()

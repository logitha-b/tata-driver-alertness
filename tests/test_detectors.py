import unittest
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detector.eye_tracker import EyeTracker
from detector.yawn_detector import YawnDetector
from detector.head_pose import HeadPoseEstimator
from detector.fusion import FatigueSensorFusion

class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z

class TestEdgeGuardDetectors(unittest.TestCase):

    def setUp(self):
        # Create a mock face mesh of 468 landmarks
        self.mock_landmarks = [MockLandmark(0.5, 0.5, 0.0) for _ in range(468)]
        
        # Configure simple eyes and mouth landmark patterns for testing
        # Left eye horizontal (33, 133)
        self.mock_landmarks[33] = MockLandmark(0.40, 0.50)
        self.mock_landmarks[133] = MockLandmark(0.44, 0.50) # width = 0.04
        # Left eye vertical pairs (160, 144), (158, 153), (159, 145)
        # We simulate open eyes (high height)
        self.mock_landmarks[160] = MockLandmark(0.41, 0.49)
        self.mock_landmarks[144] = MockLandmark(0.41, 0.51) # height 1 = 0.02
        self.mock_landmarks[158] = MockLandmark(0.43, 0.49)
        self.mock_landmarks[153] = MockLandmark(0.43, 0.51) # height 2 = 0.02
        self.mock_landmarks[159] = MockLandmark(0.42, 0.49)
        self.mock_landmarks[145] = MockLandmark(0.42, 0.51) # height 3 = 0.02

        # Right eye horizontal (362, 263)
        self.mock_landmarks[362] = MockLandmark(0.56, 0.50)
        self.mock_landmarks[263] = MockLandmark(0.60, 0.50) # width = 0.04
        # Right eye vertical
        self.mock_landmarks[385] = MockLandmark(0.57, 0.49)
        self.mock_landmarks[380] = MockLandmark(0.57, 0.51)
        self.mock_landmarks[387] = MockLandmark(0.59, 0.49)
        self.mock_landmarks[373] = MockLandmark(0.59, 0.51)
        self.mock_landmarks[386] = MockLandmark(0.58, 0.49)
        self.mock_landmarks[374] = MockLandmark(0.58, 0.51)

    def test_eye_tracker_ear(self):
        tracker = EyeTracker(ear_threshold=0.20, window_size=5)
        left_ear, right_ear, avg_ear, perclos = tracker.process_frame(self.mock_landmarks)
        
        # Horizontal width = 0.04, Verticals = 0.02, 0.02, 0.02. Sum vertical = 0.06.
        # EAR = 0.06 / (2 * 0.04) = 0.06 / 0.08 = 0.75
        self.assertAlmostEqual(avg_ear, 0.75, places=2)
        self.assertEqual(perclos, 0.0)

        # Now simulate closed eyes (width = 0.04, vertical height = 0.002)
        for idx in [160, 158, 159, 385, 387, 386]:
            self.mock_landmarks[idx].y = 0.499
        for idx in [144, 153, 145, 380, 373, 374]:
            self.mock_landmarks[idx].y = 0.501
            
        left_ear, right_ear, avg_ear, perclos = tracker.process_frame(self.mock_landmarks)
        # Verticals = 0.002. Sum vertical = 0.006.
        # EAR = 0.006 / 0.08 = 0.075 (< 0.20 EAR threshold)
        self.assertAlmostEqual(avg_ear, 0.075, places=2)
        # The history has: [0.75, 0.075] -> 1 out of 2 closed = 0.50 PERCLOS
        self.assertEqual(perclos, 0.50)

    def test_yawn_detector_mar(self):
        detector = YawnDetector(mar_threshold=0.60, consecutive_frames_req=3)
        # Mock mouth: horizontal (78, 308)
        self.mock_landmarks[78] = MockLandmark(0.45, 0.60)
        self.mock_landmarks[308] = MockLandmark(0.55, 0.60) # width = 0.10
        # Vertical pairs: (13, 14), (82, 87), (312, 317)
        # Closed mouth: heights = 0.01
        self.mock_landmarks[13] = MockLandmark(0.50, 0.595)
        self.mock_landmarks[14] = MockLandmark(0.50, 0.605)
        self.mock_landmarks[82] = MockLandmark(0.48, 0.595)
        self.mock_landmarks[87] = MockLandmark(0.48, 0.605)
        self.mock_landmarks[312] = MockLandmark(0.52, 0.595)
        self.mock_landmarks[317] = MockLandmark(0.52, 0.605)

        mar, yawn_count, is_yawning = detector.process_frame(self.mock_landmarks)
        # Vertical sum = 0.03. MAR = 0.03 / (2 * 0.1) = 0.15
        self.assertAlmostEqual(mar, 0.15, places=2)
        self.assertEqual(yawn_count, 0)
        self.assertFalse(is_yawning)

        # Open mouth (yawning): heights = 0.08
        for idx in [13, 82, 312]:
            self.mock_landmarks[idx].y = 0.56
        for idx in [14, 87, 317]:
            self.mock_landmarks[idx].y = 0.64
            
        # Run 3 consecutive frames to trigger yawn
        for _ in range(3):
            mar, yawn_count, is_yawning = detector.process_frame(self.mock_landmarks)
            
        # Vertical sum = 0.24. MAR = 0.24 / 0.20 = 1.2 (>0.60 threshold)
        self.assertAlmostEqual(mar, 1.20, places=2)
        self.assertEqual(yawn_count, 1)
        self.assertTrue(is_yawning)

    def test_sensor_fusion(self):
        fusion = FatigueSensorFusion(perclos_threshold=0.15)
        
        # Test Case 1: Alert (Safe state)
        score, level = fusion.process(perclos=0.02, is_yawning=False, yawn_count=0, pitch=2.0, roll=1.0)
        self.assertEqual(level, "ALERT")
        self.assertLess(score, 40)
        
        # Test Case 2: Caution (Yawning, moderate PERCLOS)
        score, level = fusion.process(perclos=0.10, is_yawning=True, yawn_count=2, pitch=5.0, roll=0.0)
        # PERCLOS contrib = (0.10/0.15)*50 = 33.3
        # Yawn contrib = 2 * 5 + 5 (active) = 15.0
        # Total score = 48.3 -> CAUTION
        self.assertEqual(level, "CAUTION")
        self.assertGreaterEqual(score, 40)
        self.assertLess(score, 70)
        
        # Test Case 3: Danger (High PERCLOS + head nod)
        score, level = fusion.process(perclos=0.25, is_yawning=False, yawn_count=0, pitch=22.0, roll=0.0)
        # PERCLOS = 0.25 (exceeds threshold) -> >= 50 points
        # Head nod (pitch > 20) -> +15 points
        self.assertEqual(level, "DANGER")
        self.assertGreaterEqual(score, 70)

if __name__ == '__main__':
    unittest.main()

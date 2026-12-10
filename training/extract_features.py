import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp
import logging
import sys

# Ensure parent directory is in sys.path to import detectors
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detector.eye_tracker import EyeTracker
from detector.yawn_detector import YawnDetector
from detector.head_pose import HeadPoseEstimator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.FeatureExtractor")

def extract_features_from_video(video_path, label_str, output_csv_path):
    """
    Processes a single video file, extracts 7 features per frame, and writes to a CSV file.
    Label maps: "alert" -> 0, "drowsy" -> 1
    """
    label_id = 0 if label_str == "alert" else 1
    
    # Initialize trackers
    eye_tracker = EyeTracker(ear_threshold=0.20, window_size=30)
    yawn_detector = YawnDetector(mar_threshold=0.60)
    head_pose = HeadPoseEstimator()
    
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video {video_path}")
        return False
        
    frame_features = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Extract basic geometry
            left_ear, right_ear, avg_ear, perclos = eye_tracker.process_frame(landmarks)
            mar, _, _ = yawn_detector.process_frame(landmarks)
            pitch, yaw, roll = head_pose.process_frame(landmarks, w, h)
            
            # 7 features vector
            feature_row = {
                "left_ear": left_ear,
                "right_ear": right_ear,
                "avg_ear": avg_ear,
                "mar": mar,
                "pitch": pitch,
                "yaw": yaw,
                "perclos": perclos,
                "label": label_id
            }
            frame_features.append(feature_row)
            
    cap.release()
    
    if len(frame_features) == 0:
        logger.warning(f"No faces detected in video: {video_path}")
        return False
        
    df = pd.DataFrame(frame_features)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    logger.info(f"Processed {len(frame_features)} frames. Features saved to {output_csv_path}")
    return True

def process_all_raw_videos(raw_dir="data/raw", processed_dir="data/processed"):
    """
    Recursively scans the raw directory for alerts/drowsy videos and extracts features.
    """
    for label in ["alert", "drowsy"]:
        sub_dir = os.path.join(raw_dir, label)
        if not os.path.exists(sub_dir):
            logger.info(f"Directory {sub_dir} does not exist. Skipping.")
            continue
            
        for file in os.listdir(sub_dir):
            if file.endswith((".avi", ".mp4", ".mov")):
                video_path = os.path.join(sub_dir, file)
                out_csv = os.path.join(processed_dir, label, file.split('.')[0] + ".csv")
                extract_features_from_video(video_path, label, out_csv)

if __name__ == "__main__":
    process_all_raw_videos()

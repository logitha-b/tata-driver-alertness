import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.DatasetBuilder")

def create_sequences(df, window_size=30):
    """
    Creates sequences of window_size frames from a single dataframe.
    Features: left_ear, right_ear, avg_ear, mar, pitch, yaw, perclos
    Label: Determined by majority label inside the window (or final frame's label)
    """
    feature_cols = ["left_ear", "right_ear", "avg_ear", "mar", "pitch", "yaw", "perclos"]
    data = df[feature_cols].values
    labels = df["label"].values
    
    X, y = [], []
    for i in range(len(data) - window_size + 1):
        X.append(data[i:i + window_size])
        # Use label of the final frame in the sequence
        y.append(labels[i + window_size - 1])
        
    return np.array(X), np.array(y)

def generate_synthetic_features(num_sequences=200, window_size=30):
    """
    Generates synthetic training sequences for demonstration and pipeline testing.
    Class 0 (Alert): High EAR (0.26-0.34), Low MAR (0.05-0.20), Low PERCLOS (0.0-0.05), Stable Head.
    Class 1 (Drowsy): Low EAR (0.05-0.18), High MAR (0.45-0.80), High PERCLOS (0.15-0.80), Head Nodding/tilting.
    """
    logger.info(f"Generating synthetic feature dataset: {num_sequences} alert, {num_sequences} drowsy sequences...")
    X, y = [], []
    
    # 1. Alert sequence generation
    for _ in range(num_sequences):
        seq = []
        for _ in range(window_size):
            # Alert attributes
            ear = np.random.uniform(0.26, 0.34)
            left_ear = ear + np.random.uniform(-0.02, 0.02)
            right_ear = ear + np.random.uniform(-0.02, 0.02)
            mar = np.random.uniform(0.05, 0.20)
            pitch = np.random.uniform(-5.0, 5.0)
            yaw = np.random.uniform(-5.0, 5.0)
            perclos = np.random.uniform(0.0, 0.05)
            seq.append([left_ear, right_ear, (left_ear + right_ear)/2.0, mar, pitch, yaw, perclos])
        X.append(seq)
        y.append(0) # Alert label
        
    # 2. Drowsy sequence generation
    for _ in range(num_sequences):
        seq = []
        # Introduce sleep events (e.g. eyes closed, head nod, yawn)
        event_type = np.random.choice(["eyes_closed", "yawn", "head_nod"])
        
        for frame_idx in range(window_size):
            # Base features
            ear = np.random.uniform(0.20, 0.28)
            mar = np.random.uniform(0.10, 0.30)
            pitch = np.random.uniform(-10.0, 10.0)
            yaw = np.random.uniform(-10.0, 10.0)
            
            # Simulate events in sequences
            if event_type == "eyes_closed":
                # Closed eyes: EAR goes low, PERCLOS rises
                ear = np.random.uniform(0.05, 0.15)
                perclos = np.random.uniform(0.35, 0.70)
            elif event_type == "yawn":
                # Yawn: MAR goes high
                mar = np.random.uniform(0.55, 0.85)
                perclos = np.random.uniform(0.05, 0.15)
            elif event_type == "head_nod":
                # Head slump: Pitch angle drops (positive)
                pitch = np.random.uniform(18.0, 32.0)
                perclos = np.random.uniform(0.10, 0.25)
                
            left_ear = ear + np.random.uniform(-0.02, 0.02)
            right_ear = ear + np.random.uniform(-0.02, 0.02)
            
            seq.append([left_ear, right_ear, (left_ear + right_ear)/2.0, mar, pitch, yaw, perclos])
        X.append(seq)
        y.append(1) # Drowsy label
        
    return np.array(X), np.array(y)

def build_dataset(processed_dir="data/processed", dataset_dir="data/dataset"):
    X_list, y_list = [], []
    
    # Check for processed CSV files
    found_files = False
    for label in ["alert", "drowsy"]:
        sub_dir = os.path.join(processed_dir, label)
        if os.path.exists(sub_dir):
            for file in os.listdir(sub_dir):
                if file.endswith(".csv"):
                    found_files = True
                    csv_path = os.path.join(sub_dir, file)
                    df = pd.read_csv(csv_path)
                    X_seq, y_seq = create_sequences(df)
                    if len(X_seq) > 0:
                        X_list.append(X_seq)
                        y_list.append(y_seq)
                        
    if found_files and len(X_list) > 0:
        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        logger.info(f"Loaded real dataset from CSVs: X shape: {X.shape}, y shape: {y.shape}")
    else:
        # Fallback to synthetic data for pipeline validation
        X, y = generate_synthetic_features(num_sequences=400, window_size=30)
        
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    os.makedirs(dataset_dir, exist_ok=True)
    np.save(os.path.join(dataset_dir, "X_train.npy"), X_train)
    np.save(os.path.join(dataset_dir, "X_test.npy"), X_test)
    np.save(os.path.join(dataset_dir, "y_train.npy"), y_train)
    np.save(os.path.join(dataset_dir, "y_test.npy"), y_test)
    
    logger.info(f"Dataset compiled. Saved to {dataset_dir}")
    logger.info(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
    logger.info(f"Test shapes: X={X_test.shape}, y={y_test.shape}")

if __name__ == "__main__":
    build_dataset()

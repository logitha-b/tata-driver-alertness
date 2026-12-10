import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.DataAugmentation")

def jitter_sequence(X, noise_level=0.01):
    """Adds small Gaussian noise to simulate camera noise / jitter."""
    noise = np.random.normal(0, noise_level, X.shape)
    return X + noise

def shift_angles(X, pitch_shift_range=(-5.0, 5.0), yaw_shift_range=(-5.0, 5.0)):
    """Simulates different camera mounting heights or angles by constant offset."""
    augmented = X.copy()
    num_samples = X.shape[0]
    
    # Feature indices: 4 (pitch), 5 (yaw)
    pitch_shifts = np.random.uniform(pitch_shift_range[0], pitch_shift_range[1], size=num_samples)
    yaw_shifts = np.random.uniform(yaw_shift_range[0], yaw_shift_range[1], size=num_samples)
    
    for i in range(num_samples):
        augmented[i, :, 4] += pitch_shifts[i]
        augmented[i, :, 5] += yaw_shifts[i]
        
    return augmented

def simulate_illumination(X, scale_range=(0.85, 1.15)):
    """
    Simulates night vs day lighting changes.
    Influences detected landmarks slightly, scaled EAR indices 0, 1, 2.
    """
    augmented = X.copy()
    num_samples = X.shape[0]
    scales = np.random.uniform(scale_range[0], scale_range[1], size=num_samples)
    
    for i in range(num_samples):
        augmented[i, :, 0:3] *= scales[i]
        
    return augmented

def augment_dataset(dataset_dir="data/dataset"):
    """
    Loads training set, applies augmentations, and saves back an expanded dataset.
    """
    X_train_path = os.path.join(dataset_dir, "X_train.npy")
    y_train_path = os.path.join(dataset_dir, "y_train.npy")
    
    if not os.path.exists(X_train_path) or not os.path.exists(y_train_path):
        logger.error("Training dataset not found. Run build_dataset.py first.")
        return
        
    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    
    logger.info(f"Original training shape: {X_train.shape}")
    
    # Generate augmentations
    X_jittered = jitter_sequence(X_train, noise_level=0.015)
    X_shifted = shift_angles(X_train)
    X_scaled = simulate_illumination(X_train)
    
    # Concatenate original with augmented
    X_augmented = np.concatenate([X_train, X_jittered, X_shifted, X_scaled], axis=0)
    y_augmented = np.concatenate([y_train, y_train, y_train, y_train], axis=0)
    
    # Shuffle the augmented dataset
    shuffled_indices = np.random.permutation(len(X_augmented))
    X_augmented = X_augmented[shuffled_indices]
    y_augmented = y_augmented[shuffled_indices]
    
    # Save back
    np.save(os.path.join(dataset_dir, "X_train_augmented.npy"), X_augmented)
    np.save(os.path.join(dataset_dir, "y_train_augmented.npy"), y_augmented)
    
    logger.info(f"Augmented training dataset saved successfully. New shape: {X_augmented.shape}")

if __name__ == "__main__":
    augment_dataset()

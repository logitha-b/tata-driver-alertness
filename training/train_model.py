import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.ModelTrainer")

def train_lstm_classifier(dataset_dir="data/dataset", model_dir="../models", epochs=20, batch_size=32):
    """
    Trains a sequence classification LSTM model on the 7-feature sequences.
    """
    X_train_path = os.path.join(dataset_dir, "X_train_augmented.npy")
    y_train_path = os.path.join(dataset_dir, "y_train_augmented.npy")
    
    # Check if augmented dataset exists, fallback to standard dataset
    if not os.path.exists(X_train_path):
        logger.info("Augmented dataset not found, using base train dataset.")
        X_train_path = os.path.join(dataset_dir, "X_train.npy")
        y_train_path = os.path.join(dataset_dir, "y_train.npy")
        
    X_test_path = os.path.join(dataset_dir, "X_test.npy")
    y_test_path = os.path.join(dataset_dir, "y_test.npy")
    
    if not os.path.exists(X_train_path) or not os.path.exists(X_test_path):
        logger.error("Dataset arrays not found. Run build_dataset.py first.")
        return None
        
    X_train = np.load(X_train_path).astype(np.float32)
    y_train = np.load(y_train_path).astype(np.int64)
    X_test = np.load(X_test_path).astype(np.float32)
    y_test = np.load(y_test_path).astype(np.int64)
    
    logger.info(f"Loaded training features. X_train: {X_train.shape}, y_train: {y_train.shape}")
    logger.info(f"Loaded testing features.  X_test:  {X_test.shape},  y_test:  {y_test.shape}")
    
    # 2. Build LSTM Model
    inputs = tf.keras.Input(shape=(30, 7), name="input_features")
    x = tf.keras.layers.LSTM(32, return_sequences=True)(inputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.LSTM(16, return_sequences=False)(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(16, activation='relu')(x)
    outputs = tf.keras.layers.Dense(2, activation='softmax', name="output_probabilities")(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="EdgeGuard_Fatigue_LSTM")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # 3. Train
    logger.info("Beginning model training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        ],
        verbose=1
    )
    
    # 4. Save Keras Model
    os.makedirs(model_dir, exist_ok=True)
    keras_model_path = os.path.join(model_dir, "fatigue_model.keras")
    model.save(keras_model_path)
    logger.info(f"Keras model saved to {keras_model_path}")
    
    # 5. Export training curves plot
    plot_training_history(history, model_dir)
    
    return model

def plot_training_history(history, save_dir):
    """Generates and saves the training vs validation loss/accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy curves
    ax1.plot(history.history['accuracy'], label='Train Accuracy', color='#0066cc')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', color='#ff6600')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Loss curves
    ax2.plot(history.history['loss'], label='Train Loss', color='#0066cc')
    ax2.plot(history.history['val_loss'], label='Val Loss', color='#ff6600')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    logger.info(f"Training history plot saved to {plot_path}")

if __name__ == "__main__":
    train_lstm_classifier()

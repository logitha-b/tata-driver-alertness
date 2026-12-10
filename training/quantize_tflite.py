import os
import tensorflow as tf
import numpy as np
import logging
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.ModelQuantization")

def representative_data_gen():
    """
    Generator for representative data used during INT8 quantization calibration.
    Loads a subset of the test dataset.
    """
    dataset_dir = "data/dataset"
    X_test_path = os.path.join(dataset_dir, "X_test.npy")
    
    if not os.path.exists(X_test_path):
        logger.warning("Test dataset not found for calibration. Generating dummy calibration data...")
        for _ in range(100):
            yield [np.random.rand(1, 30, 7).astype(np.float32)]
    else:
        X_test = np.load(X_test_path).astype(np.float32)
        indices = np.random.choice(len(X_test), min(100, len(X_test)), replace=False)
        for idx in indices:
            yield [np.expand_dims(X_test[idx], axis=0)]

def quantize_model(keras_model_path="../models/fatigue_model.keras", output_tflite_path="../models/fatigue_model.tflite"):
    """
    Applies Post-Training INT8 Quantization on the Keras model.
    Uses Keras 3 model.export() to generate SavedModel directory for converter.
    """
    if not os.path.exists(keras_model_path):
        logger.error(f"Keras model {keras_model_path} not found. Run train_model.py first.")
        return
        
    logger.info(f"Loading Keras model from {keras_model_path}...")
    model = tf.keras.models.load_model(keras_model_path)
    
    # Save as SavedModel
    temp_saved_dir = "../models/temp_quant_saved_model"
    if os.path.exists(temp_saved_dir):
        shutil.rmtree(temp_saved_dir)
        
    logger.info(f"Exporting SavedModel to {temp_saved_dir}...")
    try:
        model.export(temp_saved_dir)
    except AttributeError:
        logger.info("model.export not found. Falling back to model.save with save_format='tf'...")
        model.save(temp_saved_dir, save_format="tf")
    
    # Initialize Converter from SavedModel
    converter = tf.lite.TFLiteConverter.from_saved_model(temp_saved_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    
    # Restrict operations to integer-only calculations
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    logger.info("Applying post-training INT8 quantization (this may take a moment)...")
    try:
        tflite_quant_model = converter.convert()
        
        os.makedirs(os.path.dirname(output_tflite_path), exist_ok=True)
        with open(output_tflite_path, "wb") as f:
            f.write(tflite_quant_model)
            
        original_size = os.path.getsize(keras_model_path) / (1024 * 1024)
        quant_size = len(tflite_quant_model) / (1024 * 1024)
        
        logger.info("=== QUANTIZATION SUMMARY ===")
        logger.info(f"Original model size: {original_size:.3f} MB")
        logger.info(f"Quantized INT8 model size: {quant_size:.3f} MB")
        logger.info(f"Size reduction factor: {original_size / quant_size:.1f}x")
        logger.info(f"Saved quantized model to {output_tflite_path}")
        
    except Exception as e:
        logger.error(f"Failed to quantize model: {e}")
        logger.info("Trying standard dynamic range quantization fallback from SavedModel...")
        
        try:
            converter_fallback = tf.lite.TFLiteConverter.from_saved_model(temp_saved_dir)
            converter_fallback.optimizations = [tf.lite.Optimize.DEFAULT]
            converter_fallback.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            tflite_model = converter_fallback.convert()
            
            with open(output_tflite_path, "wb") as f:
                f.write(tflite_model)
            logger.info(f"Dynamic range quantized model saved to {output_tflite_path} (Size: {len(tflite_model)/(1024*1024):.3f} MB)")
        except Exception as fallback_err:
            logger.error(f"Fallback conversion also failed: {fallback_err}")
    finally:
        if os.path.exists(temp_saved_dir):
            shutil.rmtree(temp_saved_dir)

if __name__ == "__main__":
    quantize_model()

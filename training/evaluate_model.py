import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.ModelEvaluator")

def evaluate_model(model_path="../models/fatigue_model.keras", dataset_dir="data/dataset", output_dir="../models"):
    """
    Evaluates the trained fatigue classifier and exports a confusion matrix image.
    """
    X_test_path = os.path.join(dataset_dir, "X_test.npy")
    y_test_path = os.path.join(dataset_dir, "y_test.npy")
    
    if not os.path.exists(X_test_path) or not os.path.exists(y_test_path):
        logger.error("Test dataset arrays not found. Run build_dataset.py first.")
        return
        
    X_test = np.load(X_test_path).astype(np.float32)
    y_test = np.load(y_test_path).astype(np.int64)
    
    if not os.path.exists(model_path):
        logger.error(f"Model file {model_path} not found. Run train_model.py first.")
        return
        
    logger.info(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # 2. Evaluate
    predictions = model.predict(X_test)
    pred_labels = np.argmax(predictions, axis=1)
    
    acc = accuracy_score(y_test, pred_labels)
    f1 = f1_score(y_test, pred_labels, average='weighted')
    
    logger.info("=== EVALUATION REPORT ===")
    logger.info(f"Test Accuracy: {acc * 100:.2f}%")
    logger.info(f"Weighted F1 Score: {f1 * 100:.2f}%")
    
    report = classification_report(y_test, pred_labels, target_names=["Alert", "Drowsy"])
    print(report)
    
    # 3. Confusion Matrix Plotting
    cm = confusion_matrix(y_test, pred_labels)
    plot_confusion_matrix(cm, ["Alert", "Drowsy"], output_dir)

def plot_confusion_matrix(cm, class_names, save_dir):
    """Draws and saves a confusion matrix plot using matplotlib."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           title='Confusion Matrix',
           ylabel='True Label',
           xlabel='Predicted Label')
           
    # Annotate counts inside the square
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
                    
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix plot saved to {cm_path}")

if __name__ == "__main__":
    evaluate_model()

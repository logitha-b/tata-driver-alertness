# EdgeGuard: Real-Time Driver Fatigue Detection System

EdgeGuard is an edge-native, real-time driver fatigue monitoring system built for Raspberry Pi 4 and NVIDIA Jetson Nano. Using a single infrared (IR) camera, it tracks facial features (eyes, mouth, head angles) offline with zero internet required.

---

## 🛠️ Hardware Specifications & Pin Wiring

| Component | Hardware Module | RPi Pin Name | Physical Pin | GPIO Pin | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Camera** | Pi Camera Module 3 NoIR or USB IR Webcam | CSI Port / USB | - | - | Needs infrared illumination at night |
| **Buzzer** | Active 5V piezo buzzer | GPIO 18 | Pin 12 | GPIO 18 | Digital out / active pulsing alert |
| **Haptic Seat** | 5V PWM Vibration Motor | GPIO 13 | Pin 33 | GPIO 13 | PWM speed/intensity warning alert |
| **Buzzer VCC** | - | 5V Power | Pin 2 or 4 | - | - |
| **Buzzer GND** | - | Ground | Pin 6 or 14 | - | - |

---

## 📂 Project Structure

```text
edgeguard/
├── main.py                    # Main headless & GUI inference engine
├── requirements.txt           # Python library dependencies
├── Dockerfile                 # Multi-arch deployment configuration
├── README.md                  # Documentation (this file)
├── innovent_submission.md     # InnoVent-27 Concept Submission proposal
├── pitch_script.md            # Demo Day 15-minute presentation script
├── detector/
│   ├── eye_tracker.py         # EAR computation and PERCLOS tracking
│   ├── yawn_detector.py       # Mouth Aspect Ratio (MAR) yawn counter
│   ├── head_pose.py           # 3D facial projection Perspective-n-Point solver
│   └── fusion.py              # Fuzzy sensor fusion logic (Score 0-100)
├── alerts/
│   ├── buzzer.py              # Threaded active GPIO 18 buzzer control
│   ├── haptic.py              # PWM-controlled seat vibrator (GPIO 13)
│   └── tts_alert.py           # Asynchronous pyttsx3 voice announcer
├── models/
│   ├── download_model.py      # Download MediaPipe face mesh and TFLite creator
│   └── fatigue_model.tflite   # Quantized INT8 model for sequence inference
├── dashboard/
│   └── live_dashboard.py      # Premium Light Mode Streamlit Touch UI
├── cloud/
│   └── greengrass_sync.py     # SQLite cache logging & AWS Greengrass sync
├── tests/
│   └── test_detectors.py      # Pytest suites for algorithms and math
└── training/                  # ML sequence model training pipeline
    ├── collect_data.py        # Webcam data recording tool
    ├── extract_features.py    # Frame feature logs creator (CSV)
    ├── build_dataset.py       # Sequence compiler & synthetic fallback generator
    ├── augment_data.py        # Jitter, camera angles, lighting augmentations
    ├── train_model.py         # LSTM sequence classifier training
    ├── evaluate_model.py      # Metric reports and confusion matrix exporter
    └── quantize_tflite.py     # INT8 post-training model quantizer
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the dependencies.

```bash
# Install Python packages
pip install -r requirements.txt

# Download MediaPipe models and prepare LSTM weights
python models/download_model.py
```

### 2. Run Live Streamlit Dashboard
To launch the premium light-themed touchscreen dashboard:
```bash
streamlit run dashboard/live_dashboard.py
```

### 3. Run Headless Inference (CLI)
For edge deployment directly in the terminal (runs headless by default):
```bash
# Headless run (outputs logs to console & local db cache)
python main.py

# Local window mode (renders camera frames and bounding boxes)
python main.py --gui

# Simulation mode (runs synthetic sequences to test alerts/GPIOs)
python main.py --mock
```

---

## 🧪 Running Unit Tests
To run unit tests validating EAR, MAR, head posture, and sensor fusion math:
```bash
python -m unittest tests.test_detectors
```

---

## 🧠 Machine Learning Training Pipeline

If you want to record custom face data and train the LSTM model:

1. **Record Labeled Video Clips:**
   ```bash
   python training/collect_data.py --subject Driver01 --label alert --duration 30
   python training/collect_data.py --subject Driver01 --label drowsy --duration 30
   ```
2. **Extract Features from Videos:**
   ```bash
   python training/extract_features.py
   ```
3. **Build sliding window dataset:**
   ```bash
   python training/build_dataset.py
   ```
4. **Augment dataset:**
   ```bash
   python training/augment_data.py
   ```
5. **Train LSTM model:**
   ```bash
   python training/train_model.py
   ```
6. **Evaluate accuracy and confusion matrix:**
   ```bash
   python training/evaluate_model.py
   ```
7. **Quantize model for edge deployment:**
   ```bash
   python training/quantize_tflite.py
   ```

---

## 🐳 Docker Deployment
To run EdgeGuard within a containerized environment (headless streaming mode):
```bash
# Build the container
docker build -t edgeguard .

# Run the Streamlit dashboard exposing port 8501
docker run -p 8501:8501 --device=/dev/video0 edgeguard
```

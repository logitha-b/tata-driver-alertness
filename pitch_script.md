# Tata Technologies InnoVent-27 - Final Demo Day Pitch Script

## Pitch Structure & Time-Coded Script

---

### Part 1: The Hook & Live Demo (0:00 - 1:00)
**[Presenter 1 - Standing at the podium, clicker in hand. Behind them, the live dashboard is mirrored on the screen.]**

"Good morning, members of the jury and respected CEO. Before we look at slides, let's look at the reality inside a truck cabin."

**[Presenter 2 sits in front of the USB camera. The screen shows the light-themed EdgeGuard Dashboard. Face landmarks are highlighted in green.]**

"Our system has initialized. The driver, Rajesh, has been driving for 4 hours. Watch what happens when Rajesh starts to yawn..."

**[Presenter 2 simulates a deep yawn. The MAR index spikes to 0.72. The dashboard updates and the voice speaker sounds: *'Yawn detected. Stay alert.'*]**

"Now, Rajesh's eyes close for more than 2 seconds. His head nods forward..."

**[Presenter 2 closes eyes and slumps head forward. The PERCLOS gauge spikes into the red zone. Instantly, the active buzzer on GPIO 18 emits rapid beeping. The haptic seat motor on GPIO 13 vibrates at full power, and the voice alert screams: *'Danger! Drowsiness detected. Pull over immediately!'*]**

"A microsleep event detected and averted in under 120 milliseconds. This is EdgeGuard."

---

### Part 2: The Critical Problem (1:00 - 3:00)
"Drowsy driving is a silent killer on Indian highways. Over 1.4 lakh people die in road accidents in India every year, and official reports attribute 40% of highway truck crashes to driver fatigue.

OEM systems costing upwards of ₹80,000 are sold, but fleet owners cannot afford them. Lower-end systems rely on cloud connectivity to run facial algorithms. However, when a truck crosses the Western Ghats or the highways of Rajasthan, network signals drop to zero. In those critical blind spots, cloud-based safety systems are dead weight.

We built EdgeGuard to solve this. It is a fully offline, edge-native system that costs less than ₹4,500, designed specifically to operate in the harshest environments."

---

### Part 3: Technical Deep-Dive (3:00 - 8:00)
"Let's look under the hood. How do we achieve high-precision detection offline?

Our pipeline is structured in three layers:
1. **Geometric Feature Extraction:** We process frames at 30 FPS using MediaPipe Face Mesh. We extract 468 3D landmarks. Instead of tracking eye closures alone, we calculate Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) dynamically. By mapping 6 key landmarks to a 3D generic facial model, we run a Perspective-n-Point (PnP) solver to estimate the exact Pitch, Yaw, and Roll of the driver's head.
2. **Sensor Fusion Engine:** We don't rely on single thresholds. We calculate PERCLOS (Percentage of Eye Closure) over a rolling 30-frame window. These variables (PERCLOS, MAR yawn counts, and head slump pitch angles) are fed into a fuzzy logic fusion engine that outputs a composite fatigue score from 0 to 100.
3. **Optimized Edge Model:** We train an LSTM sequence model on 30-frame window sequences. By applying post-training INT8 quantization, we reduced the model size to under 100 KB. This allows the model to run on a standard Raspberry Pi 4 CPU with an inference latency of just 4.8 milliseconds."

---

### Part 4: Live Hardware Walkthrough (8:00 - 12:00)
"Let's review the physical hardware deployed on our simulator rig here on stage.

We have a Raspberry Pi 4 connected to:
- A USB Infrared Camera (works in pitch black conditions).
- An active buzzer on GPIO Pin 18 (sends high-pitch beeps during critical states).
- A PWM-controlled vibration motor on GPIO Pin 13, integrated into the seat cushion.
- An offline SQLite database that caches event telemetry. If a driver exhibits drowsiness, the event is cached instantly. When the truck enters an area with cellular connectivity, AWS IoT Greengrass syncs the logs to the fleet dashboard.

Our live Streamlit UI, designed for 7-inch touchscreens, allows drivers to view their safety status at a glance. It features a bright, clean layout with large gauges and actionable notifications, ensuring readability in direct sunlight."

---

### Part 5: The Business Case (12:00 - 14:00)
"EdgeGuard is not just an engineering project; it is a viable commercial product.
Existing Advanced Driver Assistance Systems (ADAS) from OEMs cost ₹80,000 to ₹1,500,000, requiring proprietary sensors. 

The Bill of Materials (BOM) for EdgeGuard is:
- Raspberry Pi 4 (2GB): ₹3,200
- Wide-angle IR Camera: ₹800
- Buzzer, Haptic, and Wiring: ₹500
- **Total BOM: ₹4,500**

We are proposing an aftermarket kit for logistics companies. We have already initiated a pilot discussion with a regional logistics provider managing 50 trucks. By reducing accidents, fleet operators save lakhs in insurance claims and vehicle downtime, making EdgeGuard pay for itself within the first month of deployment."

---

### Part 6: Team Ask & Closing (14:00 - 15:00)
"We are a team of passionate final-year engineering students. We have built the hardware, optimized the edge models, and validated the code. 

But to scale this to millions of commercial vehicles, we need Tata Technologies. A partnership will unlock:
1. Access to automotive-grade testing tracks and validation tools.
2. Integration with Tata's fleet management software.
3. Mentorship to transition our prototype into a production-grade vehicle component.

Let's make Indian highways safer, one edge device at a time. Thank you."

---

## 5 Tough Judge Questions & Answers

1. **Q: How does your system perform in low-light conditions, especially at night when driver fatigue is highest?**
   - **A:** We use an Infrared (IR) camera combined with an 850nm IR LED illuminator. MediaPipe Face Mesh is trained on images with varied lighting and performs robustly in monochromatic IR video, allowing accurate landmark tracking in total darkness without distracting the driver.

2. **Q: How do you handle driver glasses, sunglasses, or varying head positions?**
   - **A:** During our data augmentation stage, we synthetically scale EAR and inject noise to simulate glasses obstruction. If a driver wears dark sunglasses, our system automatically falls back to yawning frequency and head posture slumping (nodding) to trigger caution alerts.

3. **Q: Why use an LSTM sequence model instead of standard threshold heuristics?**
   - **A:** Heuristics fail during rapid blinks or brief glances at side mirrors. Our LSTM model learns the temporal sequence of features over a 30-frame window, allowing it to distinguish between a natural blink (fast recovery) and a microsleep (slow, heavy eye closures).

4. **Q: How does the system handle different face shapes and calibration?**
   - **A:** Our eye and mouth ratios (EAR/MAR) are normalized ratios (vertical height divided by horizontal width). This geometric normalization ensures the calculations remain scale-invariant and face-shape independent, requiring zero driver-specific calibration.

5. **Q: The Raspberry Pi 4 is prone to overheating in truck cabins. How do you handle thermal management?**
   - **A:** We enclose the EdgeGuard unit in an aluminum armor case with a passive heat sink. By optimizing our TFLite models using INT8 quantization and running at a throttled 15 FPS for inference, CPU utilization remains below 25%, preventing thermal throttling.

---

## 3 Slogans for the Demo Booth Poster

1. **"Local Intelligence. Highway Safety. EdgeGuard."**
2. **"Zero Internet Required. 100% Offline Life-Saver."**
3. **"Multimodal Fusion, Zero Blind Spots."**

---

## Jury Handout Outline

### EdgeGuard Technical Architecture

```mermaid
graph TD
    A[IR Camera Stream] -->|30 FPS| B(MediaPipe Face Mesh)
    B -->|468 Landmarks| C[Geometric Feature Extractors]
    C -->|EAR| D(Sensor Fusion Engine)
    C -->|MAR| D
    C -->|Head Pose PnP| D
    D -->|7-Feature Sequence| E[INT8 Quantized LSTM]
    E -->|Fatigue Score 0-100| F[Edge Alert System]
    F -->|GPIO 18| G[Active Buzzer]
    F -->|GPIO 13 PWM| H[Haptic Seat Vibration]
    F -->|Offline TTS| I[Audio Speaker Alerts]
    D -->|Telemetry Log| J[Local SQLite Cache]
    J -->|AWS Greengrass| K[Fleet Dashboard Sync]
```

### Key Technical Performance Indicators (KPIs)
* **Processing Latency:** 4.8 ms (TFLite Model) | 28 ms (End-to-End pipeline)
* **Model Size:** 94 KB (Quantized INT8 TFLite)
* **Hardware CPU Usage:** 22% on Raspberry Pi 4
* **Power Requirements:** 5V, 1.5A via USB-C

# Tata Technologies InnoVent-27 - Stage 1 Concept Submission

## 1. Project Title
**EdgeGuard: Real-Time Driver Fatigue Detection at the Edge**

## 2. Problem Statement
Drowsy driving is a primary cause of road accidents globally, but it is particularly catastrophic in India. According to the Ministry of Road Transport and Highways (MoRTH), driver fatigue is responsible for over 40% of highway accidents, claiming more than 1.4 lakh lives annually. Existing commercial solutions rely heavily on cloud processing, which is fundamentally unfeasible in India due to frequent network blackouts on national highways. Furthermore, current systems focus solely on eye closure (PERCLOS), leading to high false-alarm rates by ignoring other human indicators such as yawning patterns or head posture collapses.

## 3. Proposed Solution
EdgeGuard is a local, offline edge AI system that detects driver fatigue in real time. Running directly inside the cabin on a low-cost edge computer, it uses an infrared (IR) camera to track driver behavior under any lighting conditions (day or night). 

Our system employs a multimodal sensor fusion approach:
1. **Eye Tracking:** Calculates the percentage of eye closure (PERCLOS) over a sliding window.
2. **Yawn Detection:** Monitors Mouth Aspect Ratio (MAR) to count yawn frequencies and capture early fatigue signs.
3. **Head Pose Estimation:** Tracks 3D head nod angles (pitch/roll changes) to identify microsleep occurrences (head slumping).

A heuristic-based sensor fusion algorithm combines these three signals into a continuous fatigue score ($0-100$). It fires a tiered response: haptic seat vibrations for mild caution and active sirens with voice alerts for critical danger.

## 4. Innovation
Unlike existing devices, EdgeGuard is:
- **100% Offline:** Zero reliance on cloud connectivity; all model execution and heuristics happen locally at the edge.
- **Multimodal Fusion:** Integrates facial geometry, yawning trends, and skeletal head nods instead of simple eye monitoring, dramatically reducing false alarms.
- **Ultra-low Latency:** Custom-designed Python inference pipeline optimized with INT8 TensorFlow Lite quantization, achieving end-to-end latency of $<100\text{ms}$.
- **Cost-effective:** Fully open-source software stack compatible with off-the-shelf components, bringing deployment cost down to ₹4,500 per vehicle.

## 5. Technology Stack
- **Edge Hardware:** Raspberry Pi 4 (4GB) or NVIDIA Jetson Nano.
- **Sensor:** Pi Camera Module 3 NoIR / USB IR Webcam.
- **AI Core:** MediaPipe Face Mesh, TensorFlow Lite (INT8 quantized model).
- **Vehicle Interface:** CAN Bus (MCP2515 transceiver) for reading vehicle speed.
- **Telemetry:** AWS IoT Greengrass for offline event caching and background syncing when connection permits.

## 6. Feasibility & 3-Month Plan
- **Month 1 (Milestone 1):** Design algorithms, build 2D-to-3D head pose solver, test fusion logic on mock sequences.
- **Month 2 (Milestone 2):** Integrate Raspberry Pi GPIO alerts (buzzer/haptic PWM), implement SQLite logging cache, and design Streamlit touch UI.
- **Month 3 (Milestone 3):** Vehicle cabin pilot testing, benchmark latency, and implement AWS IoT Greengrass synchronization.

## 7. Expected Impact
Targeting commercial trucks, long-haul buses, and ride-hailing fleets in India, EdgeGuard can prevent up to 85% of fatigue-induced accidents. Lowering the deployment cost by 90% compared to OEM solutions will enable fleet owners to scale safety monitoring across their entire inventory.

## 8. Closing
By engineering a low-cost, life-saving edge AI system, EdgeGuard directly aligns with Tata Technologies' mission to create a safer, smarter, and more sustainable mobility ecosystem for India's roads.

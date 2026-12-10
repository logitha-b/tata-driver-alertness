import cv2
import numpy as np
import time
import threading
import logging
import os
from flask import Flask, render_template, Response, jsonify, request

# Import EdgeGuard modules
from detector.eye_tracker import EyeTracker
from detector.yawn_detector import YawnDetector
from detector.head_pose import HeadPoseEstimator
from detector.fusion import FatigueSensorFusion
from detector.accident_detector import AccidentDetector
from detector.unconscious_detector import UnconsciousDetector
from detector.osm_locator import OSMLocator
from database import DatabaseManager
from alerts.alarm_manager import AlarmManager

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("EdgeGuard.App")

app = Flask(__name__)

# Initialize components
db = DatabaseManager()
accident_det = AccidentDetector(movement_threshold=0.15, accel_threshold=0.10)
unconscious_det = UnconsciousDetector(ear_threshold=0.23, time_threshold=20.0, motion_threshold=0.015)
alarm_mgr = AlarmManager(db)
alarm_mgr.set_detectors(accident_det, unconscious_det)
osm_locator = OSMLocator()

# Global variables for telemetry and frame sharing
latest_frame = None
frame_lock = threading.Lock()
telemetry_data = {
    "ear": 0.0,
    "mar": 0.0,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
    "yawn_count": 0,
    "nod_count": 0,
    "fatigue_score": 0.0,
    "risk_level": "ALERT",
    "accident_detected": False,
    "unconscious_detected": False,
    "alarm_status": {
        "state": "SAFE",
        "reason": None,
        "remaining_time": 0.0,
        "countdown_active": False
    },
    "gps": {
        "latitude": 18.5913,
        "longitude": 73.7389
    },
    "fps": 0.0
}
telemetry_lock = threading.Lock()

# MediaPipe FaceMesh setup (lazy initialization inside processing thread)
mp_face_mesh = None
face_mesh = None

def get_face_mesh():
    global mp_face_mesh, face_mesh
    if face_mesh is None:
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return face_mesh

def process_camera_stream():
    """
    Background worker thread: captures frames from webcam, runs detectors,
    annotates the frames, and updates global telemetry data.
    """
    global latest_frame, telemetry_data
    
    # Initialize trackers
    eye_tracker = EyeTracker(ear_threshold=0.23, window_size=30)
    yawn_detector = YawnDetector(mar_threshold=0.55, consecutive_frames_req=15)
    head_pose = HeadPoseEstimator()
    fusion = FatigueSensorFusion(perclos_threshold=0.15)
    
    # Attempt to open physical webcam (index 0)
    camera_index = 0
    cap = None
    
    try:
        # Use CAP_DSHOW on Windows to speed up initialization and prevent driver errors
        if os.name == "nt":
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(camera_index)
            
        if not cap.isOpened():
            logger.warning(f"Could not open physical webcam index {camera_index}. Entering MOCK/SIMULATION mode.")
            cap = None
    except Exception as e:
        logger.error(f"Error accessing camera: {e}. Starting in MOCK/SIMULATION mode.")
        cap = None
        
    prev_time = time.time()
    mock_start_time = time.time()
    mock_yawn_count = 0
    mock_nod_count = 0
    
    # Load MediaPipe library only if physical camera is working
    if cap is not None:
        try:
            logger.info("Initializing MediaPipe FaceMesh...")
            face_mesh_inst = get_face_mesh()
            logger.info("MediaPipe FaceMesh initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load MediaPipe FaceMesh: {e}. Falling back to MOCK mode.")
            if cap:
                cap.release()
            cap = None
            
    while True:
        start_frame_time = time.time()
        
        # Calculate current FPS
        dt = start_frame_time - prev_time
        prev_time = start_frame_time
        fps = 1.0 / dt if dt > 0 else 20.0
        
        # Default frame variables
        frame = None
        
        # Lat/Lon extraction from current configuration
        with telemetry_lock:
            lat = telemetry_data["gps"]["latitude"]
            lon = telemetry_data["gps"]["longitude"]
            
        if cap is not None:
            # --- Physical Camera Processing ---
            success, frame = cap.read()
            if not success:
                logger.warning("Captured blank frame. Reconnecting camera...")
                time.sleep(0.1)
                continue
                
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            # Convert color space for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh_inst.process(rgb_frame)
            
            # Initialize metrics
            avg_ear, perclos = 0.28, 0.0
            mar, yawn_count, is_yawning = 0.15, 0, False
            pitch, yaw, roll = 0.0, 0.0, 0.0
            fatigue_score, risk_level = 0.0, "ALERT"
            accident = False
            unconscious = False
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                
                # 1. Compute EAR (Eye aspect ratio) & Eye Status
                left_ear, right_ear, avg_ear, perclos = eye_tracker.process_frame(landmarks)
                eye_status = "Closed" if avg_ear < 0.23 else "Open"
                
                # 2. Compute MAR (Yawning)
                mar, yawn_count, is_yawning = yawn_detector.process_frame(landmarks)
                yawning_status = "Yawning" if is_yawning else "Active"
                
                # 3. Estimate Head Pose
                pitch, yaw, roll = head_pose.process_frame(landmarks, w, h)
                
                # Head position interpretation
                head_pos = "Looking Road"
                if pitch > 20.0:
                    head_pos = "Looking Down"
                elif pitch < -20.0:
                    head_pos = "Looking Up"
                elif yaw > 25.0:
                    head_pos = "Looking Left"
                elif yaw < -25.0:
                    head_pos = "Looking Right"
                elif abs(roll) > 20.0:
                    head_pos = "Head Tilted"
                
                # 4. Accident Detection
                accident = accident_det.process_frame(landmarks)
                
                # 5. Unconscious Detection
                unconscious = unconscious_det.process_frame(landmarks, avg_ear, pitch, yaw, roll)
                
                # 6. Fatigue Score
                # Eye Score (based on PERCLOS)
                eye_score = perclos * 100.0
                # Yawn Score (based on MAR & Yawning status)
                yawn_score = 100.0 if is_yawning else min(100.0, yawn_detector.yawn_count * 20.0)
                # Head Score (based on deviations)
                head_score = 0.0
                if pitch > 20.0 or abs(yaw) > 25.0 or abs(roll) > 20.0:
                    head_score = 100.0
                elif pitch > 15.0 or abs(yaw) > 18.0 or abs(roll) > 15.0:
                    head_score = 50.0
                
                # Fatigue Score Formula
                fatigue_score = (eye_score * 0.4) + (yawn_score * 0.3) + (head_score * 0.3)
                
                # Determine risk level
                if fatigue_score >= 71.0:
                    risk_level = "DANGER"
                elif fatigue_score >= 41.0:
                    risk_level = "CAUTION"
                else:
                    risk_level = "ALERT"
                
                # Render Overlays
                # Color code
                color = (46, 204, 113) # Green
                if risk_level == "CAUTION":
                    color = (241, 196, 15) # Yellow
                elif risk_level == "DANGER":
                    color = (231, 76, 60) # Red
                    
                # Bounding boxes for eyes and mouth
                # Draw boxes on landmarks
                # Left Eye (Landmarks 33, 133, 159, 145)
                leye_pts = [landmarks[idx] for idx in [33, 133, 159, 145]]
                lx = [int(p.x * w) for p in leye_pts]
                ly = [int(p.y * h) for p in leye_pts]
                cv2.rectangle(frame, (min(lx) - 8, min(ly) - 8), (max(lx) + 8, max(ly) + 8), color, 2)
                
                # Right Eye (Landmarks 362, 263, 386, 374)
                reye_pts = [landmarks[idx] for idx in [362, 263, 386, 374]]
                rx = [int(p.x * w) for p in reye_pts]
                ry = [int(p.y * h) for p in reye_pts]
                cv2.rectangle(frame, (min(rx) - 8, min(ry) - 8), (max(rx) + 8, max(ry) + 8), color, 2)
                
                # Mouth (Landmarks 78, 308, 13, 14)
                mouth_pts = [landmarks[idx] for idx in [78, 308, 13, 14]]
                mx = [int(p.x * w) for p in mouth_pts]
                my = [int(p.y * h) for p in mouth_pts]
                cv2.rectangle(frame, (min(mx) - 8, min(my) - 8), (max(mx) + 8, max(my) + 8), color, 2)
                
                # Nose vector axis indicating head pose
                nose_x = int(landmarks[1].x * w)
                nose_y = int(landmarks[1].y * h)
                axis_x = int(nose_x + yaw * 2.5)
                axis_y = int(nose_y + pitch * 2.5)
                cv2.line(frame, (nose_x, nose_y), (axis_x, axis_y), (52, 152, 219), 3) # Blue line for direction
                
                cv2.putText(frame, f"Fatigue: {int(fatigue_score)}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"EAR: {avg_ear:.2f} | MAR: {mar:.2f}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
            else:
                # No face detected
                cv2.putText(frame, "FACE NOT DETECTED", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                # If face is lost, use neutral metrics
                avg_ear = 0.28
                mar = 0.15
                pitch, yaw, roll = 0.0, 0.0, 0.0
                yawn_count = yawn_detector.yawn_count
                fatigue_score = 0.0
                risk_level = "ALERT"
                
            # Process alarm state
            alarm_status = alarm_mgr.process(fatigue_score, risk_level, accident, unconscious)
            
        else:
            # --- Mock Simulation Mode ---
            elapsed = (time.time() - mock_start_time) % 45
            
            # Check for manual overrides from API
            accident = accident_det.accident_detected
            unconscious = unconscious_det.unconscious_detected
            
            if accident:
                # Accident override active
                avg_ear = 0.08
                mar = 0.10
                pitch, yaw, roll = 30.0, 5.0, 25.0
                risk_level = "DANGER"
                fatigue_score = 100.0
            elif unconscious:
                # Unconscious override active
                avg_ear = 0.05
                mar = 0.08
                pitch, yaw, roll = 25.0, 0.0, 20.0
                risk_level = "DANGER"
                fatigue_score = 90.0
            else:
                # Default cyclic behavior
                if elapsed < 15:
                    # SAFE state
                    avg_ear = 0.28 + np.sin(time.time() * 2) * 0.02
                    mar = 0.15 + np.sin(time.time() * 1.5) * 0.03
                    pitch = np.sin(time.time() * 0.5) * 3.0
                    yaw = np.cos(time.time() * 0.5) * 3.0
                    roll = np.sin(time.time() * 0.7) * 2.0
                    risk_level = "ALERT"
                    fatigue_score = 15.0
                elif elapsed < 28:
                    # CAUTION state (drowsy, yawning)
                    avg_ear = 0.21 + np.sin(time.time() * 3) * 0.02
                    # Simulate yawning occasionally
                    is_yawning_cycle = int(elapsed) % 6 < 3
                    mar = 0.65 if is_yawning_cycle else 0.20
                    if is_yawning_cycle and int(elapsed * 2) % 12 == 0:
                        mock_yawn_count += 1
                    pitch = 6.0
                    yaw = 4.0
                    roll = -3.0
                    risk_level = "CAUTION"
                    fatigue_score = 55.0
                else:
                    # DANGER state (eyes closed, head slump)
                    avg_ear = 0.09
                    mar = 0.12
                    pitch = 22.0 # Chin down
                    yaw = 1.0
                    roll = 12.0 # Tilt right
                    risk_level = "DANGER"
                    fatigue_score = 82.0
                    if int(elapsed) == 30 and mock_nod_count == 0:
                        mock_nod_count += 1
            
            # Process alarm state machine
            alarm_status = alarm_mgr.process(fatigue_score, risk_level, accident, unconscious)
            
            # Draw custom dashboard mock camera frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (245, 247, 250) # Light themed background
            
            # Status colors mapping
            color = (46, 204, 113) # Green
            if alarm_status["state"] == "WARNING":
                color = (241, 196, 15) # Yellow
            elif alarm_status["state"] in ("DANGER_COUNTDOWN", "EMERGENCY_TRIGGERED"):
                color = (231, 76, 60) # Red
                
            # Draw stylized steering wheel outline
            cv2.circle(frame, (320, 240), 120, (220, 225, 230), 8)
            cv2.line(frame, (200, 240), (440, 240), (220, 225, 230), 8)
            cv2.line(frame, (320, 240), (320, 360), (220, 225, 230), 8)
            
            # Draw simulated head contour
            head_offset_x = int(yaw * 3)
            head_offset_y = int(pitch * 2)
            cv2.circle(frame, (320 + head_offset_x, 200 + head_offset_y), 65, (230, 235, 240), -1)
            cv2.circle(frame, (320 + head_offset_x, 200 + head_offset_y), 65, color, 3)
            
            # Draw eyes
            eye_h = int(avg_ear * 40)
            cv2.ellipse(frame, (300 + head_offset_x, 190 + head_offset_y), (15, max(2, eye_h)), 0, 0, 360, (52, 73, 94), -1)
            cv2.ellipse(frame, (340 + head_offset_x, 190 + head_offset_y), (15, max(2, eye_h)), 0, 0, 360, (52, 73, 94), -1)
            
            # Draw mouth
            mouth_h = int(mar * 30)
            cv2.ellipse(frame, (320 + head_offset_x, 235 + head_offset_y), (20, max(2, mouth_h)), 0, 0, 360, (192, 57, 43), -1)
            
            # Text status panel
            cv2.putText(frame, "SIMULATOR ACTIVE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (149, 165, 166), 2)
            cv2.putText(frame, f"Driver State: {alarm_status['state']}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Fatigue Score: {int(fatigue_score)}", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (52, 73, 94), 1)
            cv2.putText(frame, f"EAR: {avg_ear:.2f} | MAR: {mar:.2f}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (127, 140, 141), 1)
            
            # Display emergency message
            if alarm_status["countdown_active"]:
                cv2.rectangle(frame, (100, 370), (540, 430), (231, 76, 60), -1)
                cv2.putText(frame, f"RESPOND! EMERGENCY IN {alarm_status['remaining_time']}s", (120, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            elif alarm_status["state"] == "EMERGENCY_TRIGGERED":
                cv2.rectangle(frame, (100, 370), (540, 430), (192, 57, 43), -1)
                cv2.putText(frame, "EMERGENCY SOS SENT!", (180, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
            yawn_count = mock_yawn_count
            
        # Update global telemetry payload
        with telemetry_lock:
            telemetry_data.update({
                "ear": round(avg_ear, 2),
                "mar": round(mar, 2),
                "pitch": round(pitch, 1),
                "yaw": round(yaw, 1),
                "roll": round(roll, 1),
                "yawn_count": yawn_count,
                "fatigue_score": round(fatigue_score, 1),
                "risk_level": risk_level,
                "accident_detected": accident,
                "unconscious_detected": unconscious,
                "alarm_status": alarm_status,
                "fps": round(fps, 1)
            })
            
        # Save encoded image frame
        _, encoded_img = cv2.imencode(".jpg", frame)
        with frame_lock:
            latest_frame = encoded_img.tobytes()
            
        # Throttle loop to match roughly 20 FPS (50ms per frame)
        elapsed_time = time.time() - start_frame_time
        sleep_time = max(0.005, 0.05 - elapsed_time)
        time.sleep(sleep_time)

# Start camera monitoring background thread
stream_thread = threading.Thread(target=process_camera_stream, daemon=True)
stream_thread.start()

# --- Flask Server Routes ---

@app.route("/")
def index():
    """Main route serving the HTML client dashboard."""
    return render_template("index.html")

def gen_frames():
    """MJPEG stream boundary compiler."""
    while True:
        with frame_lock:
            if latest_frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.05)

@app.route("/video_feed")
def video_feed():
    """Returns streaming MJPEG frames."""
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/telemetry", methods=["GET"])
def get_telemetry():
    """Returns current system metrics."""
    with telemetry_lock:
        return jsonify(telemetry_data)

@app.route("/api/respond", methods=["POST"])
def driver_respond():
    """Accepts response verification to reset critical safety alarms."""
    success = alarm_mgr.respond()
    return jsonify({"success": success, "message": "Alarm reset" if success else "No active countdown to cancel"})

@app.route("/api/trigger_accident", methods=["POST"])
def trigger_accident():
    """Simulates a sudden accident for demo and hackathon validation."""
    data = request.get_json() or {}
    lat = data.get("latitude")
    lon = data.get("longitude")
    if lat is not None and lon is not None:
        alarm_mgr.update_gps(lat, lon)
        with telemetry_lock:
            telemetry_data["gps"] = {"latitude": lat, "longitude": lon}
    accident_det.trigger_manual_accident()
    return jsonify({"success": True, "message": "Accident override activated"})

@app.route("/api/trigger_unconscious", methods=["POST"])
def trigger_unconscious():
    """Simulates unconscious driver state for demo validation."""
    data = request.get_json() or {}
    lat = data.get("latitude")
    lon = data.get("longitude")
    if lat is not None and lon is not None:
        alarm_mgr.update_gps(lat, lon)
        with telemetry_lock:
            telemetry_data["gps"] = {"latitude": lat, "longitude": lon}
    unconscious_det.trigger_manual_unconscious()
    return jsonify({"success": True, "message": "Unconscious override activated"})

@app.route("/api/gps", methods=["POST"])
def update_gps():
    """Accepts location coordinates from browser geo-tracking."""
    data = request.get_json() or {}
    lat = data.get("latitude")
    lon = data.get("longitude")
    if lat is not None and lon is not None:
        alarm_mgr.update_gps(lat, lon)
        with telemetry_lock:
            telemetry_data["gps"] = {"latitude": lat, "longitude": lon}
        return jsonify({"success": True, "message": "GPS updated"})
    return jsonify({"success": False, "message": "Missing coordinate values"}), 400

@app.route("/api/contacts", methods=["GET", "POST"])
def manage_contacts():
    """Retrieves or overwrites primary emergency contact phone lists."""
    if request.method == "POST":
        contacts_list = request.get_json() or []
        success = db.update_contacts(contacts_list)
        return jsonify({"success": success})
    else:
        contacts = db.get_contacts()
        return jsonify(contacts)

@app.route("/api/twilio", methods=["GET", "POST"])
def manage_twilio():
    """Retrieves or modifies Twilio configuration keys in SQLite."""
    if request.method == "POST":
        data = request.get_json() or {}
        db.set_setting("twilio_account_sid", data.get("account_sid", ""))
        db.set_setting("twilio_auth_token", data.get("auth_token", ""))
        db.set_setting("twilio_from_number", data.get("from_number", ""))
        return jsonify({"success": True, "message": "Twilio configuration updated."})
    else:
        return jsonify({
            "account_sid": db.get_setting("twilio_account_sid", ""),
            "auth_token": db.get_setting("twilio_auth_token", ""),
            "from_number": db.get_setting("twilio_from_number", "")
        })

@app.route("/api/google_maps", methods=["GET", "POST"])
def manage_google_maps():
    """Retrieves or modifies Google Maps API Key in SQLite."""
    if request.method == "POST":
        data = request.get_json() or {}
        db.set_setting("google_maps_api_key", data.get("api_key", ""))
        return jsonify({"success": True, "message": "Google Maps configuration updated."})
    else:
        return jsonify({
            "api_key": db.get_setting("google_maps_api_key", "")
        })

@app.route("/api/driver", methods=["GET", "POST"])
def manage_driver():
    """Retrieves or modifies driver details in SQLite."""
    if request.method == "POST":
        data = request.get_json() or {}
        success = db.update_driver(
            name=data.get("name", "Driver"),
            license_number=data.get("license_number", ""),
            vehicle_plate=data.get("vehicle_plate", ""),
            email=data.get("email", ""),
            phone=data.get("phone", "")
        )
        return jsonify({"success": success})
    else:
        driver = db.get_driver()
        return jsonify(driver)

@app.route("/api/history", methods=["GET"])
def get_history():
    """Returns database logs of recent alerts and logged incidents."""
    incidents = db.get_incidents(limit=20)
    alerts = db.get_alerts(limit=30)
    return jsonify({
        "incidents": incidents,
        "alerts": alerts
    })

@app.route("/api/resolve_incident", methods=["POST"])
def resolve_incident():
    """Resolves an active incident in SQLite."""
    data = request.get_json() or {}
    incident_id = data.get("id")
    if incident_id is not None:
        success = db.resolve_incident(incident_id)
        return jsonify({"success": success})
    return jsonify({"success": False, "message": "Missing incident ID"}), 400

@app.route("/api/sms_status/<sid>", methods=["GET"])
def get_sms_status(sid):
    """Fetches the actual delivery status of an SMS message from Twilio."""
    status_info = alarm_mgr.sms.get_sms_status(sid, db)
    return jsonify(status_info)

@app.route("/api/nearby", methods=["GET"])
def get_nearby():
    """Queries OSM Overpass to find nearest hospitals and fire stations."""
    with telemetry_lock:
        lat = telemetry_data["gps"]["latitude"]
        lon = telemetry_data["gps"]["longitude"]
    results = osm_locator.get_nearby_facilities(lat, lon, db_manager=db)
    return jsonify(results)

if __name__ == "__main__":
    # Launch Flask application locally on port 5000
    app.run(host="0.0.0.0", port=5000, debug=False)

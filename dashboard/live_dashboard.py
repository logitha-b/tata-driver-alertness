import streamlit as st
import cv2
import numpy as np
import time
import os
import sys
import plotly.graph_objects as go
from datetime import datetime

# Adjust path to find edgeguard modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detector.eye_tracker import EyeTracker
from detector.yawn_detector import YawnDetector
from detector.head_pose import HeadPoseEstimator
from detector.fusion import FatigueSensorFusion
from cloud.greengrass_sync import GreengrassSyncManager

# Optional: try to import streamlit-webrtc
try:
    from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

# Set page layout to wide and title
st.set_page_config(page_title="EdgeGuard Dashboard", layout="wide", initial_sidebar_state="collapsed")

# Define CSS styling for a modern, light-theme interface optimized for 7-inch touchscreens
st.markdown("""
<style>
    .main {
        background-color: #f5f7fa;
        color: #2c3e50;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
        color: #1a252f;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #7f8c8d;
        font-weight: 600;
    }
    .status-card {
        padding: 15px;
        border-radius: 12px;
        background-color: #ffffff;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 15px;
        border-left: 5px solid #bdc3c7;
    }
    .status-alert { border-left-color: #2ecc71; background-color: #e8f8f0; }
    .status-caution { border-left-color: #f39c12; background-color: #fef9e7; }
    .status-danger { border-left-color: #e74c3c; background-color: #fdedd; }
    
    .status-text {
        font-size: 20px;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .section-title {
        font-size: 18px;
        font-weight: 600;
        margin-bottom: 10px;
        color: #34495e;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render Plotly gauge
def render_gauge(perclos_score):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = perclos_score * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "PERCLOS Score", 'font': {'size': 16, 'color': '#34495e'}},
        number = {'suffix': "%", 'font': {'size': 32, 'color': '#2c3e50'}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#7f8c8d"},
            'bar': {'color': "#34495e", 'thickness': 0.25},
            'bgcolor': "white",
            'borderwidth': 1,
            'bordercolor': "#d5dbdb",
            'steps': [
                {'range': [0, 15], 'color': '#e8f8f0'},       # Green (Alert)
                {'range': [15, 30], 'color': '#fef9e7'},      # Yellow (Caution)
                {'range': [30, 100], 'color': '#fdeae8'}      # Red (Danger)
            ],
            'threshold': {
                'line': {'color': "#e74c3c", 'width': 3},
                'thickness': 0.75,
                'value': 15.0
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=40, b=10),
        height=180
    )
    return fig

# Initialize Session States
if 'start_time' not in st.session_state:
    st.session_state.start_time = time.time()
if 'yawn_count' not in st.session_state:
    st.session_state.yawn_count = 0
if 'nod_count' not in st.session_state:
    st.session_state.nod_count = 0
if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_status' not in st.session_state:
    st.session_state.last_status = "ALERT"

# Streamlit Header Layout
col_header_logo, col_header_text = st.columns([1, 8])
with col_header_logo:
    # Small aesthetic logo placeholder
    st.write("🛡️ **EG**")
with col_header_text:
    st.title("EdgeGuard AI driver companion")

# Grid layout: Left column = Live Stream, Right column = Gauges, Metrics & Logs
col_left, col_right = st.columns([5, 4])

with col_left:
    st.markdown("<div class='section-title'>Live Camera View</div>", unsafe_allow_html=True)
    
    # State flags
    run_cam = st.toggle("Activate Webcam Stream", value=True)
    cam_placeholder = st.empty()
    
    # Session stats card
    st.markdown("<div class='section-title'>Session Analytics</div>", unsafe_allow_html=True)
    drive_time_min = int((time.time() - st.session_state.start_time) / 60)
    
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Total Drive Time", f"{drive_time_min} mins")
    with col_stat2:
        # Calculate recommended break time
        break_rec = "No break needed"
        if st.session_state.last_status == "DANGER":
            break_rec = "STOP IMMEDIATELY"
        elif st.session_state.last_status == "CAUTION" or st.session_state.yawn_count >= 2:
            break_rec = "Take 15-min break"
        st.metric("Recommendation", break_rec)
    with col_stat3:
        st.metric("Active Fatigue Level", st.session_state.last_status)

with col_right:
    # Gauge and current metrics
    gauge_placeholder = st.empty()
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        yawn_metric = st.empty()
    with col_m2:
        nod_metric = st.empty()
        
    st.markdown("<div class='section-title'>Live Status Alert</div>", unsafe_allow_html=True)
    status_card_placeholder = st.empty()
    
    st.markdown("<div class='section-title'>System Event Log</div>", unsafe_allow_html=True)
    log_placeholder = st.empty()

# Main video execution loop
if run_cam:
    import mediapipe as mp
    
    # Initialize components
    eye_tracker = EyeTracker(ear_threshold=0.20, window_size=30)
    yawn_detector = YawnDetector(mar_threshold=0.60)
    head_pose = HeadPoseEstimator()
    fusion = FatigueSensorFusion(perclos_threshold=0.15)
    
    # MediaPipe face mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open local webcam (index 0)
    # Use CAP_DSHOW on Windows to prevent frame buffer lag and driver freeze
    if os.name == "nt":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        st.error("Error: Could not access the webcam. Ensure no other applications are using it.")
    else:
        try:
            last_gauge_time = 0.0
            # Main streaming loop
            while run_cam:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to retrieve frames.")
                    break
                    
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                # Default defaults
                left_ear, right_ear, avg_ear, perclos = 0.0, 0.0, 0.0, 0.0
                mar, yawn_count, is_yawning = 0.0, 0, False
                pitch, yaw, roll = 0.0, 0.0, 0.0
                fatigue_score, risk_level = 0.0, "ALERT"
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    # 1. Process eye tracker
                    left_ear, right_ear, avg_ear, perclos = eye_tracker.process_frame(landmarks)
                    
                    # 2. Yawn Detection
                    prev_yawns = yawn_detector.yawn_count
                    mar, yawn_count, is_yawning = yawn_detector.process_frame(landmarks)
                    if yawn_count > prev_yawns:
                        # Log to system history
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        st.session_state.history.insert(0, f"[{timestamp}] 🥱 YAWN DETECTED")
                        
                    # 3. Head Pose
                    prev_nods = head_pose.get_nod_count()
                    pitch, yaw, roll = head_pose.process_frame(landmarks, w, h)
                    if head_pose.get_nod_count() > prev_nods:
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        st.session_state.history.insert(0, f"[{timestamp}] ⚠️ HEAD NOD (MICROSLEEP SIGN)")
                        
                    # 4. Fusion fatigue score
                    fatigue_score, risk_level = fusion.process(perclos, is_yawning, yawn_count, pitch, roll)
                    
                    # Draw boxes on landmarks
                    # Left Eye Box
                    leye_pts = [landmarks[idx] for idx in [33, 133, 159, 145]]
                    lx = [int(p.x * w) for p in leye_pts]
                    ly = [int(p.y * h) for p in leye_pts]
                    cv2.rectangle(frame, (min(lx) - 10, min(ly) - 10), (max(lx) + 10, max(ly) + 10), (0, 255, 0), 2)
                    
                    # Right Eye Box
                    reye_pts = [landmarks[idx] for idx in [362, 263, 386, 374]]
                    rx = [int(p.x * w) for p in reye_pts]
                    ry = [int(p.y * h) for p in reye_pts]
                    cv2.rectangle(frame, (min(rx) - 10, min(ry) - 10), (max(rx) + 10, max(ry) + 10), (0, 255, 0), 2)
                    
                    # Mouth Box
                    mouth_pts = [landmarks[idx] for idx in [78, 308, 13, 14]]
                    mx = [int(p.x * w) for p in mouth_pts]
                    my = [int(p.y * h) for p in mouth_pts]
                    cv2.rectangle(frame, (min(mx) - 10, min(my) - 10), (max(mx) + 10, max(my) + 10), (0, 255, 255), 2)
                    
                    # Draw simple head vector axis
                    # Draw line from nose tip (landmark 1) out towards yaw/pitch direction
                    nose_x = int(landmarks[1].x * w)
                    nose_y = int(landmarks[1].y * h)
                    axis_x = int(nose_x + yaw * 2)
                    axis_y = int(nose_y + pitch * 2)
                    cv2.line(frame, (nose_x, nose_y), (axis_x, axis_y), (255, 0, 0), 3)
                    
                    # Update counts in session state
                    st.session_state.yawn_count = yawn_count
                    st.session_state.nod_count = head_pose.get_nod_count()
                    
                    if risk_level != st.session_state.last_status:
                        st.session_state.last_status = risk_level
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        st.session_state.history.insert(0, f"[{timestamp}] 🚨 STATUS CHANGED TO {risk_level}")
                else:
                    cv2.putText(frame, "No face detected", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                # Stream the frames in Streamlit
                cam_placeholder.image(frame, channels="BGR", use_container_width=True)
                
                # Render Gauges and Plots (Throttled to 2Hz to prevent WebSocket and browser lag)
                now = time.time()
                if now - last_gauge_time >= 0.5:
                    gauge_fig = render_gauge(perclos)
                    gauge_placeholder.plotly_chart(gauge_fig, use_container_width=True, key="perclos_gauge")
                    last_gauge_time = now
                
                # Metrics
                yawn_metric.metric("Yawn Events (Session)", f"{st.session_state.yawn_count} yawns")
                nod_metric.metric("Head Nods Detected", f"{st.session_state.nod_count} events")
                
                # Set Alert Level Cards
                if risk_level == "ALERT":
                    status_card_placeholder.markdown("""
                    <div class='status-card status-alert'>
                        <div class='status-text' style='color:#27ae60;'>✔️ ALERT (SAFE)</div>
                        <div>Driver is responsive. Keep driving safely.</div>
                    </div>
                    """, unsafe_allow_html=True)
                elif risk_level == "CAUTION":
                    status_card_placeholder.markdown("""
                    <div class='status-card status-caution'>
                        <div class='status-text' style='color:#d35400;'>⚠️ CAUTION (DROWSINESS DETECTED)</div>
                        <div>Frequent eye closures or yawning. Recommended to drink water or plan a stop.</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    status_card_placeholder.markdown("""
                    <div class='status-card status-danger'>
                        <div class='status-text' style='color:#c0392b;'>🚨 DANGER (MICROSLEEP WARNING)</div>
                        <div>Continuous eye closure or nodding. Pull over immediately and rest!</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                # Render system logs
                log_html = "<div style='height:120px; overflow-y:auto; font-size:12px; background-color:#ffffff; padding:10px; border-radius:8px; border:1px solid #d5dbdb; color:#7f8c8d;'>"
                if not st.session_state.history:
                    log_html += "<div>System telemetry logs will appear here.</div>"
                else:
                    for log in st.session_state.history[:10]:
                        log_html += f"<div>{log}</div>"
                log_html += "</div>"
                log_placeholder.markdown(log_html, unsafe_allow_html=True)
                
                # Yield execution to control frame rate (~20 FPS)
                time.sleep(0.05)
                
        except Exception as e:
            st.error(f"Execution Error: {e}")
        finally:
            cap.release()
else:
    # Camera disabled message
    cam_placeholder.info("Activate Webcam Stream to begin real-time driver fatigue monitoring.")

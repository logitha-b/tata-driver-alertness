import cv2
import os
import time
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.DataCollector")

def record_session(subject_name, label, output_dir="data/raw", duration_seconds=30):
    """
    Records a webcam clip to be used as training data for the model.
    label: "alert" or "drowsy"
    """
    save_path = os.path.join(output_dir, label)
    os.makedirs(save_path, exist_ok=True)
    
    timestamp = int(time.time())
    file_name = f"{subject_name}_{label}_{timestamp}.avi"
    full_path = os.path.join(save_path, file_name)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Error: Could not access webcam.")
        return
        
    # Standard recording settings
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 30
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(full_path, fourcc, fps, (frame_width, frame_height))
    
    logger.info(f"Preparing to record class '{label}' for subject '{subject_name}'.")
    logger.info("Align your face and press SPACE to start recording.")
    
    started = False
    start_time = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        display_frame = frame.copy()
        h, w, _ = display_frame.shape
        
        # Display overlay text
        cv2.putText(display_frame, f"Subject: {subject_name} | Label: {label.upper()}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    
        if not started:
            cv2.putText(display_frame, "Press SPACE to START", (w // 2 - 130, h // 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            elapsed = time.time() - start_time
            remaining = duration_seconds - elapsed
            cv2.putText(display_frame, f"RECORDING: {remaining:.1f}s remaining", (20, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            cv2.circle(display_frame, (w - 30, 30), 10, (0, 0, 255), -1)
            
            # Write frames to video file
            out.write(frame)
            
            if elapsed >= duration_seconds:
                logger.info(f"Recording complete! Saved to {full_path}")
                break
                
        cv2.imshow("EdgeGuard Data Collector", display_frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' ') and not started:
            started = True
            start_time = time.time()
        elif key == ord('q'):
            logger.info("Recording cancelled.")
            break
            
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgeGuard Training Data Video Collector")
    parser.add_argument("--subject", type=str, required=True, help="Name or ID of subject")
    parser.add_argument("--label", type=str, choices=["alert", "drowsy"], required=True, help="Fatigue classification class")
    parser.add_argument("--duration", type=int, default=30, help="Clip duration in seconds")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory path")
    args = parser.parse_args()
    
    # Run interactive session
    record_session(args.subject, args.label, args.output, args.duration)

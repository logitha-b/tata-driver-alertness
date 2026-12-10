import time
import threading
import logging
from detector.osm_locator import OSMLocator
from alerts.sms_service import SMSService

logger = logging.getLogger("EdgeGuard.AlarmManager")

class AlarmManager:
    """
    Manages the safety state machine of the EdgeGuard system.
    States: SAFE, WARNING, DANGER_COUNTDOWN, EMERGENCY_TRIGGERED.
    Handles the 10-second countdown and coordinates database logs & SMS dispatches.
    """
    def __init__(self, db_manager):
        self.db = db_manager
        self.sms = SMSService()
        self.osm = OSMLocator()
        
        self.lock = threading.Lock()
        
        # State Machine Variables
        self.state = "SAFE" # SAFE, WARNING, DANGER_COUNTDOWN, EMERGENCY_TRIGGERED
        self.emergency_reason = None # FATIGUE, ACCIDENT, UNCONSCIOUS
        self.countdown_start = None
        self.countdown_duration = 10.0
        
        # Lat/Lon cache
        self.current_lat = 18.5913
        self.current_lon = 73.7389
        
        # Detectors reference to reset on response
        self.accident_detector = None
        self.unconscious_detector = None

    def set_detectors(self, accident_detector, unconscious_detector):
        self.accident_detector = accident_detector
        self.unconscious_detector = unconscious_detector

    def update_gps(self, lat, lon):
        with self.lock:
            self.current_lat = lat
            self.current_lon = lon

    def process(self, fatigue_score, risk_level, accident_detected, unconscious_detected):
        """
        Main tick method called on every frame. Updates state machine.
        Returns: Dict containing the current alarm state and countdown info.
        """
        with self.lock:
            now = time.time()
            
            # 1. State: SAFE or WARNING
            if self.state in ("SAFE", "WARNING"):
                if accident_detected:
                    self._transition_to_countdown("ACCIDENT", now)
                elif unconscious_detected:
                    self._transition_to_countdown("UNCONSCIOUS", now)
                elif fatigue_score >= 71.0 or risk_level == "DANGER":
                    self._transition_to_countdown("FATIGUE", now)
                elif fatigue_score >= 41.0 or risk_level == "CAUTION":
                    self.state = "WARNING"
                else:
                    self.state = "SAFE"
                    
            # 2. State: DANGER_COUNTDOWN
            elif self.state == "DANGER_COUNTDOWN":
                elapsed = now - self.countdown_start
                remaining = max(0.0, self.countdown_duration - elapsed)
                
                if remaining <= 0.0:
                    self._trigger_emergency(fatigue_score)
                    
            # 3. State: EMERGENCY_TRIGGERED (remains here until respond() is called)
            elif self.state == "EMERGENCY_TRIGGERED":
                pass
                
            # Prepare state payload for APIs
            remaining_time = 0.0
            if self.state == "DANGER_COUNTDOWN" and self.countdown_start:
                remaining_time = max(0.0, self.countdown_duration - (now - self.countdown_start))
                
            return {
                "state": self.state,
                "reason": self.emergency_reason,
                "remaining_time": round(remaining_time, 1),
                "countdown_active": self.state == "DANGER_COUNTDOWN"
            }

    def _transition_to_countdown(self, reason, now):
        self.state = "DANGER_COUNTDOWN"
        self.emergency_reason = reason
        self.countdown_start = now
        logger.warning(f"Alarm countdown triggered! Reason: {reason}. Starting 10-second driver response window...")
        
        # Log the warning alert in the database immediately
        self.db.add_alert(
            alert_type=f"DANGER_COUNTDOWN_{reason}",
            fatigue_score=100.0 if reason in ("ACCIDENT", "UNCONSCIOUS") else 75.0,
            latitude=self.current_lat,
            longitude=self.current_lon,
            sms_sent=0
        )

    def _trigger_emergency(self, fatigue_score):
        self.state = "EMERGENCY_TRIGGERED"
        logger.critical("Driver failed to respond within 10 seconds! Dispatching emergency services...")
        
        # 1. Log incident to database
        self.db.add_incident(
            incident_type=self.emergency_reason,
            fatigue_score=fatigue_score,
            latitude=self.current_lat,
            longitude=self.current_lon,
            status="ACTIVE"
        )
        
        # 2. Get emergency contacts
        contacts = self.db.get_contacts()
        to_numbers = [c["phone_number"] for c in contacts if c.get("phone_number")]
        
        # 3. Get nearby facilities (hospitals and fire stations)
        facilities = self.osm.get_nearby_facilities(self.current_lat, self.current_lon, db_manager=self.db)
        hospitals = facilities.get("hospitals", [])
        fire_stations = facilities.get("fire_stations", [])
        
        # 4. Formulate message body
        # Shorten and remove emojis to avoid Twilio Trial account limits (Error 30044)
        # Twilio Trial accounts limit messages to 160 GSM-7 characters or 70 UCS-2 characters.
        # Removing emojis ensures GSM-7 encoding (160 characters limit) is used.
        maps_link = f"https://maps.google.com/?q={self.current_lat:.4f},{self.current_lon:.4f}"
        msg_body = f"EdgeGuard Alert: Driver unresponsive! Reason: {self.emergency_reason}. Loc: {maps_link}"
        
        if hospitals:
            h_name = hospitals[0]['name'].replace("Multispecialty", "").replace("Hospital", "").replace("Clinic", "").strip()
            h_phone = hospitals[0]['phone'].replace(" ", "")
            hosp_info = f" Hosp:{h_name[:10]} ({h_phone})"
            if len(msg_body) + len(hosp_info) <= 160:
                msg_body += hosp_info
                
        if fire_stations:
            f_name = fire_stations[0]['name'].replace("Fire Station", "").replace("Fire", "").strip()
            f_phone = fire_stations[0]['phone'].replace(" ", "")
            fire_info = f" Fire:{f_name[:10]} ({f_phone})"
            if len(msg_body) + len(fire_info) <= 160:
                msg_body += fire_info
                
        # Hard constraint to guarantee delivery on Trial accounts
        if len(msg_body) > 160:
            msg_body = msg_body[:157] + "..."
        
        # 5. Dispatch SMS and update database alert record
        sms_results = self.sms.send_emergency_sms(to_numbers, msg_body, self.db)
        for res in sms_results:
            self.db.add_alert(
                alert_type=f"SMS_DISPATCH_{self.emergency_reason}",
                fatigue_score=fatigue_score,
                latitude=self.current_lat,
                longitude=self.current_lon,
                sms_sent=1 if res["success"] else 0,
                sms_sid=res["sid"]
            )

    def respond(self):
        """Called when driver responds and cancels the alarm."""
        with self.lock:
            if self.state in ("DANGER_COUNTDOWN", "EMERGENCY_TRIGGERED"):
                logger.info(f"Driver responded! Cancelling emergency active alerts. Resetting state from {self.state} to SAFE.")
                self.state = "SAFE"
                self.emergency_reason = None
                self.countdown_start = None
                
                # Reset detectors
                if self.accident_detector:
                    self.accident_detector.reset()
                if self.unconscious_detector:
                    self.unconscious_detector.reset()
                
                # Log response event
                self.db.add_alert(
                    alert_type="DRIVER_RESPONDED_OK",
                    fatigue_score=0.0,
                    latitude=self.current_lat,
                    longitude=self.current_lon,
                    sms_sent=0
                )
                return True
            return False
            
    def get_status(self):
        with self.lock:
            now = time.time()
            remaining_time = 0.0
            if self.state == "DANGER_COUNTDOWN" and self.countdown_start:
                remaining_time = max(0.0, self.countdown_duration - (now - self.countdown_start))
                
            return {
                "state": self.state,
                "reason": self.emergency_reason,
                "remaining_time": round(remaining_time, 1),
                "countdown_active": self.state == "DANGER_COUNTDOWN"
            }

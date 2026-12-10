import time
import threading
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.Buzzer")

# Fallback for non-Raspberry Pi environments
try:
    import RPi.GPIO as GPIO
except ImportError:
    GPIO = None
    logger.warning("RPi.GPIO not found. Buzzer will operate in MOCK mode.")

class BuzzerAlert:
    """
    Controls an active buzzer connected to GPIO pin 18.
    Supports asynchronous thread-safe warning and danger alert patterns.
    """
    def __init__(self, pin=18):
        self.pin = pin
        self.state = "OFF" # OFF, CAUTION, DANGER
        self.thread = None
        self.stop_event = threading.Event()
        
        if GPIO is not None:
            try:
                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(self.pin, GPIO.OUT)
                GPIO.output(self.pin, GPIO.LOW)
            except Exception as e:
                logger.error(f"Failed to initialize GPIO for Buzzer: {e}")

    def start_caution_alert(self):
        """Short double beep sequence in background thread."""
        self._set_state("CAUTION")

    def start_danger_alert(self):
        """Continuous rapid beeps in background thread."""
        self._set_state("DANGER")

    def stop_alert(self):
        """Turn off buzzer and stop worker thread."""
        self._set_state("OFF")

    def _set_state(self, new_state):
        if self.state == new_state:
            return
        
        # Stop existing background thread
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join()
            
        self.state = new_state
        self.stop_event.clear()
        
        if self.state != "OFF":
            self.thread = threading.Thread(target=self._alert_worker, daemon=True)
            self.thread.start()
        else:
            self._beep_off()

    def _alert_worker(self):
        while not self.stop_event.is_set():
            if self.state == "CAUTION":
                # Double beep pattern: beep, pause, beep, long pause
                self._beep_on()
                time.sleep(0.1)
                self._beep_off()
                time.sleep(0.1)
                
                self._beep_on()
                time.sleep(0.1)
                self._beep_off()
                
                # Check stop event during long pause
                for _ in range(10):
                    if self.stop_event.is_set():
                        break
                    time.sleep(0.1)
                    
            elif self.state == "DANGER":
                # Continuous rapid beep
                self._beep_on()
                time.sleep(0.15)
                self._beep_off()
                time.sleep(0.15)

    def _beep_on(self):
        if GPIO is not None:
            try:
                GPIO.output(self.pin, GPIO.HIGH)
            except Exception as e:
                logger.error(f"GPIO Error: {e}")
        else:
            logger.info("[MOCK BUZZER] BEEP ON")

    def _beep_off(self):
        if GPIO is not None:
            try:
                GPIO.output(self.pin, GPIO.LOW)
            except Exception as e:
                logger.error(f"GPIO Error: {e}")
        else:
            logger.info("[MOCK BUZZER] BEEP OFF")

    def cleanup(self):
        self.stop_alert()
        if GPIO is not None:
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass

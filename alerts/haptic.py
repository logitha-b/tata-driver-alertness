import time
import threading
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.Haptic")

try:
    import RPi.GPIO as GPIO
except ImportError:
    GPIO = None
    logger.warning("RPi.GPIO not found. Haptic seat vibrator will operate in MOCK mode.")

class HapticAlert:
    """
    Controls seat vibration feedback using a PWM motor on GPIO pin 13.
    Caution: Low intensity pulses.
    Danger: High intensity constant vibration.
    """
    def __init__(self, pin=13, frequency=100):
        self.pin = pin
        self.frequency = frequency
        self.pwm = None
        self.state = "OFF"
        self.thread = None
        self.stop_event = threading.Event()

        if GPIO is not None:
            try:
                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(self.pin, GPIO.OUT)
                self.pwm = GPIO.PWM(self.pin, self.frequency)
                self.pwm.start(0)
            except Exception as e:
                logger.error(f"Failed to initialize GPIO PWM for Haptic: {e}")

    def start_caution_alert(self):
        self._set_state("CAUTION")

    def start_danger_alert(self):
        self._set_state("DANGER")

    def stop_alert(self):
        self._set_state("OFF")

    def _set_state(self, new_state):
        if self.state == new_state:
            return

        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join()

        self.state = new_state
        self.stop_event.clear()

        if self.state != "OFF":
            self.thread = threading.Thread(target=self._vibration_worker, daemon=True)
            self.thread.start()
        else:
            self._set_vibration(0)

    def _vibration_worker(self):
        while not self.stop_event.is_set():
            if self.state == "CAUTION":
                # Pulse: 30% intensity for 0.4s, then off for 0.4s
                self._set_vibration(30)
                time.sleep(0.4)
                self._set_vibration(0)
                time.sleep(0.4)
            elif self.state == "DANGER":
                # Continuous strong vibration (85% duty cycle)
                self._set_vibration(85)
                time.sleep(0.1)

    def _set_vibration(self, duty_cycle):
        if GPIO is not None and self.pwm is not None:
            try:
                self.pwm.ChangeDutyCycle(duty_cycle)
            except Exception as e:
                logger.error(f"GPIO PWM Error: {e}")
        else:
            if duty_cycle > 0:
                logger.info(f"[MOCK HAPTIC] VIBRATION ON (Intensity: {duty_cycle}%)")
            else:
                logger.info("[MOCK HAPTIC] VIBRATION OFF")

    def cleanup(self):
        self.stop_alert()
        if self.pwm is not None:
            try:
                self.pwm.stop()
            except Exception:
                pass
        if GPIO is not None:
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass

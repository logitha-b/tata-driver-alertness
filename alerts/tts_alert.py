import pyttsx3
import threading
import queue
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.TTS")

class TTSAlert:
    """
    Asynchronous voice announcer using pyttsx3.
    Operates via a background worker thread and queue.
    Prevents duplicate announcements by implementing a rate-limiting mechanism.
    """
    def __init__(self, repeat_cooldown=10.0):
        self.repeat_cooldown = repeat_cooldown
        self.speech_queue = queue.Queue()
        self.stop_event = threading.Event()
        
        self.last_spoken = {} # Map of phrase -> timestamp
        
        # Start background TTS loop
        self.thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.thread.start()

    def speak(self, text, force=False):
        """
        Pushes an announcement text to the speech queue, checking for cooldowns.
        """
        now = time.time()
        # Cooldown check to prevent voice spam
        if not force and text in self.last_spoken:
            if now - self.last_spoken[text] < self.repeat_cooldown:
                return False
                
        self.last_spoken[text] = now
        self.speech_queue.put(text)
        return True

    def _tts_worker(self):
        # Initialize pyttsx3 engine INSIDE the worker thread
        # pyttsx3 engine requires execution in the thread where it was initialized.
        try:
            engine = pyttsx3.init()
            # Set speaking rate and volume
            engine.setProperty('rate', 150)
            engine.setProperty('volume', 0.9)
        except Exception as e:
            logger.error(f"Failed to initialize TTS engine: {e}")
            engine = None

        while not self.stop_event.is_set():
            try:
                # Blocks with timeout to check stop event
                text = self.speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if engine is not None:
                try:
                    logger.info(f"[TTS ANNOUNCEMENT] Speaking: \"{text}\"")
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    logger.error(f"TTS execution error: {e}")
            else:
                logger.info(f"[MOCK TTS] Speaking: \"{text}\"")
            
            self.speech_queue.task_done()

    def cleanup(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)

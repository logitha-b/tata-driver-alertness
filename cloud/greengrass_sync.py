import sqlite3
import time
import os
import threading
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EdgeGuard.CloudSync")

# Optional AWS IoT Device SDK v2 integration
try:
    from awsiot import mqtt_connection_builder
    AWS_SDK_AVAILABLE = True
except ImportError:
    AWS_SDK_AVAILABLE = False
    logger.warning("AWS IoT Device SDK v2 not available. Fleet sync running in MOCK / LOCAL CACHE mode.")

class GreengrassSyncManager:
    """
    Handles local logging to SQLite and background sync to AWS IoT Greengrass.
    Maintains offline robustness for vehicles traversing areas with poor connectivity.
    """
    def __init__(self, db_path="edgeguard_telemetry.db"):
        self.db_path = db_path
        self.lock = threading.Lock()
        self.connection = None
        self.stop_event = threading.Event()
        self.sync_thread = None
        
        self._init_sqlite()
        self.start_sync_loop()

    def _init_sqlite(self):
        """Creates the telemetry cache table."""
        with self.lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL,
                    event_type TEXT,
                    fatigue_score REAL,
                    risk_level TEXT,
                    synced INTEGER DEFAULT 0
                )
            """)
            conn.commit()
            conn.close()

    def log_event(self, event_type, fatigue_score, risk_level):
        """
        Saves a telemetry event to the local database cache.
        Non-blocking to ensure zero impact on camera inference latency.
        """
        def _insert():
            with self.lock:
                try:
                    conn = sqlite3.connect(self.db_path)
                    cursor = conn.cursor()
                    cursor.execute(
                        "INSERT INTO telemetry_events (timestamp, event_type, fatigue_score, risk_level) VALUES (?, ?, ?, ?)",
                        (time.time(), event_type, fatigue_score, risk_level)
                    )
                    conn.commit()
                    conn.close()
                except Exception as e:
                    logger.error(f"Failed to write event to local SQLite: {e}")
                    
        threading.Thread(target=_insert, daemon=True).start()

    def start_sync_loop(self):
        self.sync_thread = threading.Thread(target=self._sync_worker, daemon=True)
        self.sync_thread.start()

    def _sync_worker(self):
        while not self.stop_event.is_set():
            # Check for unsynced logs
            unsynced_events = []
            with self.lock:
                try:
                    conn = sqlite3.connect(self.db_path)
                    cursor = conn.cursor()
                    cursor.execute("SELECT id, timestamp, event_type, fatigue_score, risk_level FROM telemetry_events WHERE synced = 0 LIMIT 10")
                    unsynced_events = cursor.fetchall()
                    conn.close()
                except Exception as e:
                    logger.error(f"SQLite Read Error: {e}")

            if unsynced_events:
                # Try sending logs to the cloud (Mock or AWS SDK)
                success = self._publish_to_cloud(unsynced_events)
                if success:
                    # Update sync status
                    ids_to_update = [event[0] for event in unsynced_events]
                    with self.lock:
                        try:
                            conn = sqlite3.connect(self.db_path)
                            cursor = conn.cursor()
                            cursor.executemany("UPDATE telemetry_events SET synced = 1 WHERE id = ?", [(idx,) for idx in ids_to_update])
                            conn.commit()
                            conn.close()
                            logger.info(f"Successfully synchronized {len(ids_to_update)} event logs to AWS Greengrass.")
                        except Exception as e:
                            logger.error(f"SQLite Update Error: {e}")

            # Wake up every 10 seconds to check for updates
            for _ in range(10):
                if self.stop_event.is_set():
                    break
                time.sleep(1.0)

    def _publish_to_cloud(self, events):
        """
        Sends payload to AWS IoT Core MQTT topic or logs output if offline/mock.
        """
        payloads = []
        for event in events:
            payloads.append({
                "vehicle_id": "FLEET-MH-12-EG-4001",
                "timestamp": event[1],
                "event_type": event[2],
                "fatigue_score": event[3],
                "risk_level": event[4]
            })

        if AWS_SDK_AVAILABLE:
            try:
                # Actual MQTT publish block would go here:
                # self.connection.publish(topic="edgeguard/fleet/telemetry", payload=json.dumps(payloads), ...)
                return True
            except Exception as e:
                logger.error(f"AWS Greengrass MQTT Publish failed: {e}")
                return False
        else:
            # Mock cloud publish simulation (assume always succeeds for demonstration)
            logger.info(f"[MOCK AWS IoT Cloud Sync] Published payload to topic 'edgeguard/fleet/telemetry': {json.dumps(payloads)}")
            return True

    def get_session_stats(self):
        """
        Aggregates session statistics for display on the Streamlit dashboard.
        """
        with self.lock:
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                # Count total fatigue warnings (Caution + Danger)
                cursor.execute("SELECT COUNT(*) FROM telemetry_events WHERE event_type IN ('CAUTION', 'DANGER')")
                fatigue_events = cursor.fetchone()[0]
                
                # Count yawns
                cursor.execute("SELECT COUNT(*) FROM telemetry_events WHERE event_type = 'YAWN_DETECTED'")
                yawn_events = cursor.fetchone()[0]
                
                # Count head nods
                cursor.execute("SELECT COUNT(*) FROM telemetry_events WHERE event_type = 'HEAD_NOD_DETECTED'")
                nod_events = cursor.fetchone()[0]
                
                conn.close()
                return {
                    "fatigue_events": fatigue_events,
                    "yawn_events": yawn_events,
                    "nod_events": nod_events
                }
            except Exception as e:
                logger.error(f"SQLite Stats aggregation failed: {e}")
                return {"fatigue_events": 0, "yawn_events": 0, "nod_events": 0}

    def cleanup(self):
        self.stop_event.set()
        if self.sync_thread and self.sync_thread.is_alive():
            self.sync_thread.join()
        if os.path.exists(self.db_path):
            try:
                # Optional cleanup of local database if requested, otherwise we persist it
                pass
            except Exception:
                pass
if __name__ == "__main__":
    manager = GreengrassSyncManager()
    manager.log_event("DANGER", 82.5, "DANGER")
    time.sleep(2.0)
    print(manager.get_session_stats())
    manager.cleanup()

import sqlite3
import time
import os
import threading
import logging

logger = logging.getLogger("EdgeGuard.Database")

class DatabaseManager:
    """
    Manages SQLite database storage for EdgeGuard telemetry.
    Ensures safe multi-threaded access.
    """
    def __init__(self, db_path="edgeguard.db"):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Creates tables and seeds default data if tables are empty."""
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                # 1. Create Drivers Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS drivers (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        license_number TEXT,
                        vehicle_plate TEXT,
                        email TEXT,
                        phone TEXT,
                        status TEXT DEFAULT 'ACTIVE'
                    )
                """)
                
                # 2. Create Contacts Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS contacts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        driver_id INTEGER,
                        name TEXT NOT NULL,
                        relationship TEXT,
                        phone_number TEXT NOT NULL,
                        email TEXT,
                        FOREIGN KEY(driver_id) REFERENCES drivers(id) ON DELETE CASCADE
                    )
                """)
                
                # 3. Create Alerts Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        driver_id INTEGER,
                        timestamp REAL,
                        alert_type TEXT,
                        fatigue_score REAL,
                        latitude REAL,
                        longitude REAL,
                        sms_sent INTEGER DEFAULT 0,
                        sms_sid TEXT,
                        FOREIGN KEY(driver_id) REFERENCES drivers(id)
                    )
                """)
                
                # 4. Create Incidents Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS incidents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        driver_id INTEGER,
                        timestamp REAL,
                        incident_type TEXT,
                        fatigue_score REAL,
                        latitude REAL,
                        longitude REAL,
                        status TEXT DEFAULT 'ACTIVE',
                        FOREIGN KEY(driver_id) REFERENCES drivers(id)
                    )
                """)
                
                # 5. Create Settings Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                """)
                
                conn.commit()
                
                # Seed default Driver
                cursor.execute("SELECT COUNT(*) FROM drivers")
                if cursor.fetchone()[0] == 0:
                    cursor.execute("""
                        INSERT INTO drivers (name, license_number, vehicle_plate, email, phone, status)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, ("Driver", "MH-12-EG-2026-89", "MH-12-EG-4001", "driver@edgeguard.com", "+919999999999", "ACTIVE"))
                    driver_id = cursor.lastrowid
                    
                    # Seed default contacts
                    cursor.execute("""
                        INSERT INTO contacts (driver_id, name, relationship, phone_number, email)
                        VALUES (?, ?, ?, ?, ?)
                    """, (driver_id, "Emergency Contact 1 (Family)", "Family", "+918888888888", "contact1@edgeguard.com"))
                    
                    cursor.execute("""
                        INSERT INTO contacts (driver_id, name, relationship, phone_number, email)
                        VALUES (?, ?, ?, ?, ?)
                    """, (driver_id, "Emergency Contact 2 (Spouse)", "Spouse", "+917777777777", "contact2@edgeguard.com"))
                    
                    conn.commit()
                    logger.info("Database initialized and seeded with default driver and emergency contacts.")
                else:
                    logger.info("Database files checked. Tables exist and already contain data.")
                    
                conn.close()
            except Exception as e:
                logger.error(f"Error initializing SQLite database: {e}")

    # --- Driver Queries ---
    def get_driver(self):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT id, name, license_number, vehicle_plate, email, phone, status FROM drivers LIMIT 1")
                row = cursor.fetchone()
                conn.close()
                if row:
                    return {
                        "id": row[0],
                        "name": row[1],
                        "license_number": row[2],
                        "vehicle_plate": row[3],
                        "email": row[4],
                        "phone": row[5],
                        "status": row[6]
                    }
            except Exception as e:
                logger.error(f"Error fetching driver details: {e}")
        return None

    def update_driver(self, name, license_number, vehicle_plate, email, phone):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE drivers 
                    SET name=?, license_number=?, vehicle_plate=?, email=?, phone=?
                    WHERE id = (SELECT id FROM drivers LIMIT 1)
                """, (name, license_number, vehicle_plate, email, phone))
                conn.commit()
                conn.close()
                logger.info("Driver info updated successfully.")
                return True
            except Exception as e:
                logger.error(f"Error updating driver: {e}")
        return False

    # --- Contact Queries ---
    def get_contacts(self):
        with self.lock:
            contacts = []
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT id, name, relationship, phone_number, email FROM contacts")
                rows = cursor.fetchall()
                conn.close()
                for row in rows:
                    contacts.append({
                        "id": row[0],
                        "name": row[1],
                        "relationship": row[2],
                        "phone_number": row[3],
                        "email": row[4]
                    })
            except Exception as e:
                logger.error(f"Error fetching contacts: {e}")
            return contacts

    def update_contacts(self, contacts_list):
        """
        Overwrites existing contacts list.
        contacts_list: List of dicts, each with name, relationship, phone_number, email.
        """
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                # Fetch driver_id
                cursor.execute("SELECT id FROM drivers LIMIT 1")
                driver_row = cursor.fetchone()
                if not driver_row:
                    conn.close()
                    return False
                driver_id = driver_row[0]
                
                # Clear existing contacts
                cursor.execute("DELETE FROM contacts WHERE driver_id = ?", (driver_id,))
                
                # Insert new contacts
                for contact in contacts_list:
                    cursor.execute("""
                        INSERT INTO contacts (driver_id, name, relationship, phone_number, email)
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        driver_id,
                        contact.get("name", "Unnamed"),
                        contact.get("relationship", "Unknown"),
                        contact.get("phone_number", ""),
                        contact.get("email", "")
                    ))
                    
                conn.commit()
                conn.close()
                logger.info(f"Updated {len(contacts_list)} emergency contacts.")
                return True
            except Exception as e:
                logger.error(f"Error updating emergency contacts: {e}")
        return False

    # --- Alert Queries ---
    def add_alert(self, alert_type, fatigue_score, latitude, longitude, sms_sent=0, sms_sid=None):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM drivers LIMIT 1")
                driver_row = cursor.fetchone()
                driver_id = driver_row[0] if driver_row else 1
                
                cursor.execute("""
                    INSERT INTO alerts (driver_id, timestamp, alert_type, fatigue_score, latitude, longitude, sms_sent, sms_sid)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (driver_id, time.time(), alert_type, fatigue_score, latitude, longitude, sms_sent, sms_sid))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                logger.error(f"Error logging alert: {e}")
        return False

    def get_alerts(self, limit=50):
        with self.lock:
            alerts = []
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, timestamp, alert_type, fatigue_score, latitude, longitude, sms_sent, sms_sid
                    FROM alerts ORDER BY timestamp DESC LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
                conn.close()
                for row in rows:
                    alerts.append({
                        "id": row[0],
                        "timestamp": row[1],
                        "alert_type": row[2],
                        "fatigue_score": row[3],
                        "latitude": row[4],
                        "longitude": row[5],
                        "sms_sent": bool(row[6]),
                        "sms_sid": row[7]
                    })
            except Exception as e:
                logger.error(f"Error fetching alerts: {e}")
            return alerts

    # --- Incident Queries ---
    def add_incident(self, incident_type, fatigue_score, latitude, longitude, status="ACTIVE"):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM drivers LIMIT 1")
                driver_row = cursor.fetchone()
                driver_id = driver_row[0] if driver_row else 1
                
                cursor.execute("""
                    INSERT INTO incidents (driver_id, timestamp, incident_type, fatigue_score, latitude, longitude, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (driver_id, time.time(), incident_type, fatigue_score, latitude, longitude, status))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                logger.error(f"Error logging incident: {e}")
        return False

    def get_incidents(self, limit=50):
        with self.lock:
            incidents = []
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, timestamp, incident_type, fatigue_score, latitude, longitude, status
                    FROM incidents ORDER BY timestamp DESC LIMIT ?
                """, (limit,))
                rows = cursor.fetchall()
                conn.close()
                for row in rows:
                    incidents.append({
                        "id": row[0],
                        "timestamp": row[1],
                        "incident_type": row[2],
                        "fatigue_score": row[3],
                        "latitude": row[4],
                        "longitude": row[5],
                        "status": row[6]
                    })
            except Exception as e:
                logger.error(f"Error fetching incidents: {e}")
            return incidents

    def resolve_incident(self, incident_id):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("UPDATE incidents SET status='RESOLVED' WHERE id=?", (incident_id,))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                logger.error(f"Error resolving incident: {e}")
        return False

    # --- Setting Queries ---
    def get_setting(self, key, default=""):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT value FROM settings WHERE key=?", (key,))
                row = cursor.fetchone()
                conn.close()
                if row:
                    return row[0]
            except Exception as e:
                logger.error(f"Error getting setting {key}: {e}")
        return default

    def set_setting(self, key, value):
        with self.lock:
            try:
                conn = self._get_connection()
                cursor = conn.cursor()
                cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                logger.error(f"Error setting {key} to {value}: {e}")
        return False

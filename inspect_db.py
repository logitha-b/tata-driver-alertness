import sqlite3
import time

conn = sqlite3.connect("edgeguard.db")
cursor = conn.cursor()

print("--- SETTINGS ---")
try:
    cursor.execute("SELECT key, value FROM settings")
    for row in cursor.fetchall():
        key, val = row
        if "token" in key or "secret" in key or "sid" in key:
            val = val[:4] + "..." + val[-4:] if len(val) > 8 else "..."
        print(f"{key}: {val}")
except Exception as e:
    print(f"Error reading settings: {e}")

print("\n--- CONTACTS ---")
try:
    cursor.execute("SELECT id, name, relationship, phone_number, email FROM contacts")
    for row in cursor.fetchall():
        print(row)
except Exception as e:
    print(f"Error reading contacts: {e}")

print("\n--- ALERTS (Last 10) ---")
try:
    cursor.execute("SELECT id, timestamp, alert_type, fatigue_score, sms_sent, sms_sid FROM alerts ORDER BY timestamp DESC LIMIT 10")
    for row in cursor.fetchall():
        t_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(row[1]))
        print((row[0], t_str, row[2], row[3], row[4], row[5]))
except Exception as e:
    print(f"Error reading alerts: {e}")

print("\n--- INCIDENTS (Last 10) ---")
try:
    cursor.execute("SELECT id, timestamp, incident_type, fatigue_score, status FROM incidents ORDER BY timestamp DESC LIMIT 10")
    for row in cursor.fetchall():
        t_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(row[1]))
        print((row[0], t_str, row[2], row[3], row[4]))
except Exception as e:
    print(f"Error reading incidents: {e}")

conn.close()

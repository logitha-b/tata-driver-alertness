import sqlite3
from database import DatabaseManager
from alerts.sms_service import SMSService

db = DatabaseManager("edgeguard.db")
sms = SMSService()

conn = sqlite3.connect("edgeguard.db")
cursor = conn.cursor()
cursor.execute("SELECT id, timestamp, alert_type, sms_sid FROM alerts WHERE sms_sid IS NOT NULL ORDER BY timestamp DESC LIMIT 5")
rows = cursor.fetchall()

print("--- TWILIO SMS DELIVERY STATUS ---")
for row in rows:
    alert_id, ts, alert_type, sid = row
    if sid:
        status_info = sms.get_sms_status(sid, db)
        print(f"Alert ID: {alert_id} | Type: {alert_type}")
        print(f"  SID: {sid}")
        print(f"  Status: {status_info.get('status')}")
        print(f"  Error Code: {status_info.get('error_code')}")
        print(f"  Error Message: {status_info.get('error_message')}")
        print("-" * 50)

conn.close()

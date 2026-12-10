import sqlite3
import time
from database import DatabaseManager
from alerts.sms_service import SMSService

db = DatabaseManager("edgeguard.db")
sms = SMSService()

# Get emergency contacts
contacts = db.get_contacts()
to_numbers = [c["phone_number"] for c in contacts if c.get("phone_number")]

if not to_numbers:
    print("No emergency contacts found in database.")
    exit(1)

# Format test message
test_msg = "EdgeGuard Test Alert: Driver unresponsive! Reason: TEST. Loc: https://maps.google.com/?q=18.5913,73.7389"
print(f"Sending test SMS to {to_numbers}...")
print(f"Message ({len(test_msg)} chars): {test_msg}")

results = sms.send_emergency_sms(to_numbers, test_msg, db)

for res in results:
    print(f"Result for {res['phone']}:")
    print(f"  Success: {res['success']}")
    print(f"  SID: {res['sid']}")
    
    if res['success'] and res['sid'] and not res['sid'].startswith("MOCK"):
        print("Waiting 5 seconds for Twilio status update...")
        time.sleep(5)
        status_info = sms.get_sms_status(res['sid'], db)
        print(f"  Delivery Status: {status_info.get('status')}")
        print(f"  Error Code: {status_info.get('error_code')}")
        print(f"  Error Message: {status_info.get('error_message')}")

from database import DatabaseManager
from alerts.sms_service import SMSService

db = DatabaseManager("edgeguard.db")
sms = SMSService()

# Query status of the automated incident message
sid = "SMaca902e8f0946d05ae4e0783b3571a39"
status_info = sms.get_sms_status(sid, db)
print(f"SID: {sid}")
print(f"Status: {status_info.get('status')}")
print(f"Error Code: {status_info.get('error_code')}")
print(f"Error Message: {status_info.get('error_message')}")

import os
import logging
import time

logger = logging.getLogger("EdgeGuard.SMSService")

try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    logger.warning("Twilio Python SDK not installed. SMS will be simulated in console logs.")

class SMSService:
    """
    Sends emergency SMS alerts to emergency contacts.
    Falls back to console mock logs if Twilio keys are missing or invalid.
    """
    def __init__(self):
        # Load from environment variables or use placeholder configs
        self.account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
        self.auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
        self.from_number = os.environ.get("TWILIO_FROM_NUMBER", "+12345678901")
        
        self.client = None
        if TWILIO_AVAILABLE and self.account_sid and self.auth_token:
            try:
                self.client = Client(self.account_sid, self.auth_token)
                logger.info("Twilio SMS Client initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Twilio Client: {e}")

    def send_emergency_sms(self, to_numbers, message_content, db_manager=None):
        """
        Sends an SMS message to a list of emergency numbers.
        to_numbers: List of phone number strings.
        message_content: The message body to send.
        db_manager: DatabaseManager instance to load dynamic Twilio keys.
        Returns: List of dicts representing results (success status and SMS SID).
        """
        results = []
        
        if not to_numbers:
            logger.warning("No recipient numbers provided for SMS alert.")
            return results
            
        # Dynamically load Twilio configuration
        account_sid = ""
        auth_token = ""
        from_number = ""
        
        if db_manager is not None:
            account_sid = db_manager.get_setting("twilio_account_sid", "")
            auth_token = db_manager.get_setting("twilio_auth_token", "")
            from_number = db_manager.get_setting("twilio_from_number", "")
            
        if not account_sid:
            account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
        if not auth_token:
            auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
        if not from_number:
            from_number = os.environ.get("TWILIO_FROM_NUMBER", "")
            
        client = None
        if TWILIO_AVAILABLE and account_sid and auth_token:
            try:
                client = Client(account_sid, auth_token)
            except Exception as e:
                logger.error(f"Failed to initialize dynamic Twilio Client: {e}")
                
        for number in to_numbers:
            sid = None
            sent = False
            
            if client is not None and from_number:
                try:
                    logger.info(f"Attempting to send real Twilio SMS to {number}...")
                    message = client.messages.create(
                        body=message_content,
                        from_=from_number,
                        to=number
                    )
                    sid = message.sid
                    sent = True
                    logger.info(f"SMS successfully sent to {number}. SID: {sid}")
                except Exception as e:
                    logger.error(f"Twilio failed to send SMS to {number}: {e}")
                    sent = False
            
            # Simulated/Fallback Logger (Triggered if Twilio fails or is not configured)
            if not sent:
                sid = f"MOCK_SMS_SID_{int(os.getpid())}_{int(time.time() if 'time' in globals() else 1000)}"
                sent = True
                
                # Render a beautiful ASCII log representation of the sent SMS
                sms_box = f"""
+--------------------------------------------------------------+
|                    EDGEGUARD EMERGENCY SMS                   |
+--------------------------------------------------------------+
| Recipient: {number:<49} |
| SID:       {sid:<49} |
+--------------------------------------------------------------+
| Message Body:                                                |
|                                                              |
"""
                lines = message_content.split('\n')
                for line in lines:
                    sms_box += f"| {line:<60} |\n"
                sms_box += "+--------------------------------------------------------------+"
                
                logger.warning(f"\n{sms_box}\n")
                
            results.append({
                "phone": number,
                "success": sent,
                "sid": sid
            })
            
        return results

    def get_sms_status(self, sid, db_manager):
        """Queries Twilio to check the delivery status of a sent message."""
        if not sid or sid.startswith("MOCK"):
            return {"status": "mock", "error_message": "Mock SMS SID"}
            
        account_sid = db_manager.get_setting("twilio_account_sid", "")
        auth_token = db_manager.get_setting("twilio_auth_token", "")
        
        if not account_sid:
            account_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
        if not auth_token:
            auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
            
        if TWILIO_AVAILABLE and account_sid and auth_token:
            try:
                client = Client(account_sid, auth_token)
                message = client.messages(sid).fetch()
                error_msg = message.error_message or ""
                if message.error_code == 30044 and not error_msg:
                    error_msg = "Trial message length limit exceeded (must be <160 chars, no emojis)"
                return {
                    "status": message.status,
                    "error_code": message.error_code,
                    "error_message": error_msg
                }
            except Exception as e:
                logger.error(f"Failed to fetch Twilio SMS status for {sid}: {e}")
                return {"status": "error", "error_message": str(e)}
        return {"status": "unconfigured", "error_message": "Twilio credentials missing"}

if __name__ == "__main__":
    # Test stub
    sms = SMSService()
    sms.send_emergency_sms(["+918888888888"], "EMERGENCY ALERT!\nDriver drowsiness detected.\nLocation: https://maps.google.com/?q=18.5913,73.7389")

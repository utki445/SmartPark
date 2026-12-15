"""
Smart Park — Email Notification Sender
Sends violation notification emails via SMTP (Gmail App Password).
"""

import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from pathlib import Path
from typing import Optional
import logging
logger = logging.getLogger("smart_park")

from config.settings import (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM_NAME,
                             SMTP_SECURITY, SMTP_FROM_ADDRESS, smtp_configured,
                             main_smtp_configured, LOCAL_SMTP_HOST, LOCAL_SMTP_PORT)


class EmailSender:
    """Sends parking violation notification emails."""

    def __init__(self):
        self.host = SMTP_HOST
        self.port = SMTP_PORT
        self.user = SMTP_USER
        self.password = SMTP_PASSWORD
        self.from_name = SMTP_FROM_NAME
        self.from_address = SMTP_FROM_ADDRESS
        self.security = SMTP_SECURITY
        self._configured = smtp_configured()
        self.last_error = None

        if not self._configured:
            logger.warning("Email not configured. Set SMTP_USER and SMTP_PASSWORD in .env, "
                           "or SMTP_SECURITY=none for a local SMTP server")

    def _deliver(self, msg, to_email: str = "") -> None:
        """Send one message: *.local recipients to the local server, others to
        the main SMTP server (Gmail with STARTTLS and an app password)."""
        if LOCAL_SMTP_HOST and to_email.lower().endswith(".local"):
            with smtplib.SMTP(LOCAL_SMTP_HOST, LOCAL_SMTP_PORT, timeout=15) as server:
                server.send_message(msg)
            return
        if not main_smtp_configured():
            raise RuntimeError("Gmail/SMTP not configured: set SMTP_USER and SMTP_PASSWORD "
                               "(an app password) in .env and restart the server")
        with smtplib.SMTP(self.host, self.port, timeout=15) as server:
            if self.security == "starttls":
                server.starttls(context=ssl.create_default_context())
            if self.security != "none" and self.user and self.password:
                server.login(self.user, self.password)
            server.send_message(msg)

    def send_violation_email(
        self,
        to_email: str,
        owner_name: str,
        plate_number: str,
        violation_type: str,
        violation_label: str,
        zone_name: str,
        timestamp: str,
        details: str = "",
        image_path: Optional[str] = None,
    ) -> bool:
        """
        Send a parking violation notification email.
        
        Returns:
            True if sent successfully, False otherwise.
        """
        if not self._configured:
            logger.warning(f"Email not sent (not configured): {to_email}")
            return False

        try:
            msg = MIMEMultipart("related")
            sender = (self.user if (self.security != "none" and self.user
                                    and not to_email.lower().endswith(".local")) else self.from_address)
            msg["From"] = f"{self.from_name} <{sender}>"
            msg["To"] = to_email
            msg["Subject"] = f"[Smart Park] Parking Violation Notice — {plate_number}"

            # HTML body
            html = f"""
            <html>
            <body style="font-family: 'Segoe UI', Arial, sans-serif; max-width: 600px; margin: 0 auto; background-color: #f8f9fa;">
                <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); padding: 30px; text-align: center;">
                    <h1 style="color: #e94560; margin: 0; font-size: 24px;">⚠️ Parking Violation Notice</h1>
                    <p style="color: #a0a0b0; margin-top: 8px;">Smart Park Compliance System</p>
                </div>
                
                <div style="background: white; padding: 30px; border-radius: 0 0 12px 12px;">
                    <p style="font-size: 16px; color: #333;">Dear <strong>{owner_name}</strong>,</p>
                    
                    <p style="color: #555;">Your vehicle has been detected with a parking violation. 
                    Please review the details below and take corrective action.</p>
                    
                    <div style="background: #fff3f3; border-left: 4px solid #e94560; padding: 16px; margin: 20px 0; border-radius: 4px;">
                        <table style="width: 100%; border-collapse: collapse;">
                            <tr>
                                <td style="padding: 8px 0; color: #888; width: 140px;">Vehicle Plate</td>
                                <td style="padding: 8px 0; font-weight: bold; color: #1a1a2e;">{plate_number}</td>
                            </tr>
                            <tr>
                                <td style="padding: 8px 0; color: #888;">Violation Type</td>
                                <td style="padding: 8px 0; font-weight: bold; color: #e94560;">{violation_label}</td>
                            </tr>
                            <tr>
                                <td style="padding: 8px 0; color: #888;">Location</td>
                                <td style="padding: 8px 0; color: #333;">{zone_name}</td>
                            </tr>
                            <tr>
                                <td style="padding: 8px 0; color: #888;">Date & Time</td>
                                <td style="padding: 8px 0; color: #333;">{timestamp}</td>
                            </tr>
                        </table>
                    </div>
                    
                    {f'<p style="color: #555;"><strong>Details:</strong> {details}</p>' if details else ''}
                    
                    <p style="color: #555;">Please correct your parking at the earliest. Repeated violations 
                    may result in further action.</p>
                    
                    <hr style="border: none; border-top: 1px solid #eee; margin: 24px 0;">
                    
                    <p style="font-size: 12px; color: #999; text-align: center;">
                        This is an automated notification from the Smart Park Parking Compliance System.<br>
                        If you believe this is an error, please contact the parking office.
                    </p>
                </div>
            </body>
            </html>
            """

            html_part = MIMEText(html, "html")
            msg.attach(html_part)

            # Attach violation image if available
            if image_path and Path(image_path).exists():
                with open(image_path, "rb") as f:
                    img = MIMEImage(f.read())
                    img.add_header("Content-Disposition", "attachment",
                                   filename="violation_evidence.jpg")
                    msg.attach(img)

            self._deliver(msg, to_email)
            self.last_error = None
            logger.info(f"Violation email sent to {to_email} ({plate_number})")
            return True

        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Failed to send email to {to_email}: {e}")
            return False

    def send_test_email(self, to_email: str) -> bool:
        """Send a test email to verify configuration."""
        if not self._configured:
            return False

        try:
            msg = MIMEText("This is a test email from Smart Park system. Configuration is working!")
            msg["From"] = f"{self.from_name} <{self.from_address}>"
            msg["To"] = to_email
            msg["Subject"] = "[Smart Park] Test Email — Configuration OK"
            self._deliver(msg, to_email)

            logger.info(f"Test email sent to {to_email}")
            return True
        except Exception as e:
            logger.error(f"Test email failed: {e}")
            return False

"""
Smart Park — Notification Manager
Orchestrates sending notifications via email (and SMS in future).
Handles deduplication, throttling, and logging.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, List
import logging
logger = logging.getLogger("smart_park")
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import VehicleOwner, Violation, NotificationLog
from notification.email_sender import EmailSender
from config.settings import ViolationType, evidence_fs_path, PARKING_LOCATION


class NotificationManager:
    """Manages violation notifications with deduplication and logging."""

    def __init__(self):
        self.email_sender = EmailSender()
        # Cooldown: don't send multiple notifications for the same plate within this period
        self.cooldown_minutes = 30
        self._recent_notifications: Dict[str, datetime] = {}

    async def notify_violation(
        self,
        session: AsyncSession,
        violation: Violation,
        zone_name: str = PARKING_LOCATION,
        ignore_cooldown: bool = False,
    ) -> bool:
        """
        Send notification for a violation. Looks up owner, sends email, logs result.
        ignore_cooldown is set when an operator confirms a plate by hand: an
        explicit action should always produce its notice.
        
        Args:
            session: Database session
            violation: Violation ORM object (must have plate_number)
            zone_name: Human-readable zone name
            
        Returns:
            True if notification was sent
        """
        if not violation.plate_number:
            logger.debug("No plate number — skipping notification")
            return False

        # Check cooldown
        if not ignore_cooldown and self._is_in_cooldown(violation.plate_number):
            logger.debug(f"Notification cooldown active for {violation.plate_number}")
            return False

        # Look up owner
        result = await session.execute(
            select(VehicleOwner).where(
                VehicleOwner.plate_number == violation.plate_number
            )
        )
        owner = result.scalar_one_or_none()

        if not owner or not owner.email:
            logger.warning(f"No owner/email found for plate: {violation.plate_number}")
            return False

        # Send email
        violation_label = ViolationType.LABELS.get(
            violation.violation_type, violation.violation_type
        )
        details = f"Violation record #{violation.id}. "
        if violation.image_path:
            details += "The annotated photograph taken at detection is attached as evidence. "
        if violation.angle_deviation:
            details += f"Angle deviation: {violation.angle_deviation:.1f}°. "
        if violation.duration_minutes:
            details += f"Duration: {violation.duration_minutes:.0f} minutes. "

        success = self.email_sender.send_violation_email(
            to_email=owner.email,
            owner_name=owner.name,
            plate_number=violation.plate_number,
            violation_type=violation.violation_type,
            violation_label=violation_label,
            zone_name=zone_name,
            # detected_at is stored as naive UTC; show the local time in the notice.
            timestamp=violation.detected_at.replace(tzinfo=timezone.utc).astimezone()
                      .strftime("%d %b %Y, %I:%M %p"),
            details=details,
            # image_path is stored relative to VIOLATIONS_DIR; the sender needs
            # a real filesystem path to attach the file.
            image_path=evidence_fs_path(violation.image_path),
        )

        # Log notification
        log = NotificationLog(
            violation_id=violation.id,
            channel="email",
            recipient=owner.email,
            subject=f"Parking Violation — {violation.plate_number}",
            status="sent" if success else "failed",
        )
        session.add(log)

        # Update violation
        if success:
            violation.notified = True
            violation.notified_at = datetime.utcnow()
            violation.owner_id = owner.id
            self._recent_notifications[violation.plate_number] = datetime.utcnow()

        await session.commit()
        return success

    async def notify_batch(
        self,
        session: AsyncSession,
        violations: List[Violation],
        zone_name: str = "Parking Zone",
    ) -> Dict:
        """Send notifications for a batch of violations."""
        results = {"sent": 0, "skipped": 0, "failed": 0}

        for violation in violations:
            try:
                sent = await self.notify_violation(session, violation, zone_name)
                if sent:
                    results["sent"] += 1
                else:
                    results["skipped"] += 1
            except Exception as e:
                logger.error(f"Notification error for {violation.plate_number}: {e}")
                results["failed"] += 1

        logger.info(f"Batch notification: {results}")
        return results

    def _is_in_cooldown(self, plate_number: str) -> bool:
        """Check if a plate is in notification cooldown."""
        last_sent = self._recent_notifications.get(plate_number)
        if last_sent is None:
            return False
        elapsed = (datetime.utcnow() - last_sent).total_seconds()
        return elapsed < (self.cooldown_minutes * 60)

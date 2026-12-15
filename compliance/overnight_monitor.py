"""
Smart Park — Overnight Parking Monitor
Tracks vehicle duration in parking zones and flags overnight violations.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
logger = logging.getLogger("smart_park")

from config.settings import OVERNIGHT_HOURS, DEMO_OVERNIGHT_SECONDS, ViolationType


class OvernightMonitor:
    """
    Monitors how long each tracked vehicle has been parked.
    Flags vehicles that exceed the allowed duration (overnight parking).
    """

    def __init__(self, demo_mode: bool = False):
        """
        Args:
            demo_mode: If True, uses seconds-based threshold instead of hours
                       for fast-forward demonstration.
        """
        self.demo_mode = demo_mode
        self.threshold_seconds = (
            DEMO_OVERNIGHT_SECONDS if demo_mode
            else OVERNIGHT_HOURS * 3600
        )

        # Track vehicle presence: track_id → {first_seen, last_seen, zone}
        self._vehicle_log: Dict[int, Dict] = {}

        # Track IDs already flagged (to avoid duplicate violations)
        self._flagged_ids: set = set()

        logger.info(f"Overnight monitor initialized. "
                    f"Threshold: {self.threshold_seconds}s "
                    f"({'DEMO MODE' if demo_mode else 'NORMAL'})")

    def update(self, detections: List[Dict], current_time: Optional[datetime] = None) -> List[Dict]:
        """
        Update vehicle tracking and check for duration violations.
        
        Args:
            detections: List from VehicleDetector.detect_with_tracking() 
                       (must contain 'track_id')
            current_time: Override timestamp (for testing/demo)
            
        Returns:
            List of overnight violation dicts
        """
        now = current_time or datetime.now()
        violations = []
        active_ids = set()

        for det in detections:
            track_id = det.get("track_id")
            if track_id is None:
                continue

            active_ids.add(track_id)

            if track_id not in self._vehicle_log:
                # New vehicle — start tracking
                self._vehicle_log[track_id] = {
                    "first_seen": now,
                    "last_seen": now,
                    "center": det["center"],
                    "bbox": det["bbox"],
                }
            else:
                # Update last_seen
                self._vehicle_log[track_id]["last_seen"] = now
                self._vehicle_log[track_id]["center"] = det["center"]
                self._vehicle_log[track_id]["bbox"] = det["bbox"]

                # Check duration
                if track_id not in self._flagged_ids:
                    entry = self._vehicle_log[track_id]
                    duration = (now - entry["first_seen"]).total_seconds()

                    if duration >= self.threshold_seconds:
                        violations.append({
                            "violation_type": ViolationType.OVERNIGHT,
                            "bbox": det["bbox"],
                            "center": det["center"],
                            "track_id": track_id,
                            "details": {
                                "first_seen": entry["first_seen"].isoformat(),
                                "duration_hours": round(duration / 3600, 2),
                                "duration_minutes": round(duration / 60, 1),
                                "threshold_hours": self.threshold_seconds / 3600,
                                "message": (
                                    f"Vehicle parked for {duration / 3600:.1f} hours "
                                    f"(limit: {self.threshold_seconds / 3600:.1f}h)"
                                ),
                            },
                            "severity": "high",
                        })
                        self._flagged_ids.add(track_id)

        # Clean up vehicles that have left (not seen for > 30 min)
        disappeared_ids = set(self._vehicle_log.keys()) - active_ids
        for tid in disappeared_ids:
            entry = self._vehicle_log[tid]
            gap = (now - entry["last_seen"]).total_seconds()
            if gap > 1800:  # 30 minutes
                del self._vehicle_log[tid]
                self._flagged_ids.discard(tid)

        return violations

    def get_duration_report(self) -> List[Dict]:
        """Get current duration status for all tracked vehicles."""
        now = datetime.now()
        report = []

        for track_id, entry in self._vehicle_log.items():
            duration = (now - entry["first_seen"]).total_seconds()
            report.append({
                "track_id": track_id,
                "first_seen": entry["first_seen"].isoformat(),
                "duration_minutes": round(duration / 60, 1),
                "duration_hours": round(duration / 3600, 2),
                "is_flagged": track_id in self._flagged_ids,
                "center": entry["center"],
            })

        # Sort by duration descending
        report.sort(key=lambda x: x["duration_minutes"], reverse=True)
        return report

    def reset(self):
        """Reset all tracking data."""
        self._vehicle_log.clear()
        self._flagged_ids.clear()
        logger.info("Overnight monitor reset")

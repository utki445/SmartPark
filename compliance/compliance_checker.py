"""
Smart Park — Compliance Checker
Core violation detection engine: checks alignment, boundaries, blockage, double-parking.
This is the NOVEL component of the project.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import logging
logger = logging.getLogger("smart_park")

from config.settings import (
    ALIGNMENT_ANGLE_THRESHOLD, IOU_THRESHOLD,
    BLOCKING_OVERLAP, DOUBLE_PARK_IOU, ViolationType,
    ENABLE_ANGLE_RULES, SLOT_CONTAINMENT_MIN, OUT_OF_SLOT_MAX, BAY_MAX_AREA_RATIO, BAY_MAX_OCCUPANTS,
    VEHICLE_OVERLAP_IOU, ZONE_MISMATCH_RATIO, ZONE_MISMATCH_MIN_VEHICLES,
    ZONE_MISMATCH_GUARD,
)
from compliance.zone_manager import ZoneManager


class ComplianceChecker:
    """
    Evaluates parking compliance for detected vehicles.
    
    Violation Rules:
    1. OUT_OF_SLOT: less than OUT_OF_SLOT_MAX of the vehicle's box falls inside
       any bay, i.e. it is essentially outside every bay. A vehicle merely
       overlapping a painted line is tolerated and NOT reported.
    2. MISALIGNED: vehicle angle deviates > threshold from the bay's expected
       orientation. See the limitation note below.
    3. BLOCKING_ACCESS: vehicle overlaps an entry/exit zone.
    4. DOUBLE_PARKED: either two vehicle boxes are substantially merged
       (VEHICLE_OVERLAP_IOU, independent of zone geometry), or one bay-sized
       slot holds more than one vehicle. Polygons that are clearly parking
       REGIONS rather than single bays are excluded from the second test — see
       _check_double_parking.

    All slot rules require operator-defined zone geometry. If none is
    configured, check_all() reports nothing rather than flagging every vehicle.
    If nearly every vehicle comes out OUT_OF_SLOT, the geometry is assumed not
    to match the image and those findings are suppressed with a warning.

    ANGULAR RULES — orientation source matters.
    These rules consume a real orientation when one is available. A
    segmentation checkpoint supplies a mask per instance and VehicleDetector
    publishes its minimum-area-rectangle long axis as 'mask_orientation'; that
    is an actual tilt measurement. When only an axis-aligned detector is
    served there is no mask, and the rules fall back to 'orientation_angle',
    which is degrees(arctan2(h, w)) of the box -- a shape proxy, not a
    heading. Under that fallback the original limitation stands in full:
      - MISALIGNED responds to box shape rather than to actual tilt;
      - WRONG_DIRECTION requires a >150 deg difference and can never fire
        against the default expected slot orientation of 90 deg.
    Both quantities are normalised to [0, 90), so the configured thresholds
    carry the same meaning either way. The measured difference the orientation
    source makes is large: on the annotated set, angle_status macro-F1 is
    0.519 from the box proxy against 0.595 from the mask
    (data/cvat/seg_orientation.json). Report angular output as validated only
    when a segmentation checkpoint is in use.
    """

    def __init__(self, zone_manager: ZoneManager):
        self.zone_manager = zone_manager
        self.angle_threshold = ALIGNMENT_ANGLE_THRESHOLD
        self.iou_threshold = IOU_THRESHOLD
        self._warned_unconfigured = False
        # Set by check_all() when the zone geometry appears not to match the
        # analysed image; surfaced to the operator through /api/detect.
        self.last_zone_mismatch = None

    def check_all(self, detections: List[Dict]) -> List[Dict]:
        """
        Run all compliance checks on a list of vehicle detections.
        
        Args:
            detections: List from VehicleDetector.detect()
            
        Returns:
            List of violation dicts, each containing:
                - violation_type: str
                - bbox: [x1,y1,x2,y2]
                - center: (cx, cy)
                - details: dict with specific violation info
                - severity: str (low/medium/high)
        """
        violations = []

        # Every rule in this engine is expressed relative to operator-defined
        # polygons. With no geometry loaded there is no frame of reference, so
        # the only correct answer is "cannot assess" — NOT "everything is a
        # violation". The previous behaviour flagged every detected vehicle as
        # OUT_OF_SLOT when parking_zones.json was empty, which produced a large
        # number of false positives against correctly parked vehicles.
        if not self.zone_manager.is_configured():
            if not self._warned_unconfigured:
                logger.warning(
                    "No parking zones configured — compliance checking is "
                    "disabled and no violations will be reported. Define slots "
                    "and entry/exit zones in the Zone Editor to enable it."
                )
                self._warned_unconfigured = True
            return violations

        self._warned_unconfigured = False

        # Check each vehicle individually
        for i, det in enumerate(detections):
            vehicle_violations = self._check_single_vehicle(det)
            violations.extend(vehicle_violations)

        # Sanity guard: if nearly every vehicle came out as OUT_OF_SLOT, the
        # zone geometry almost certainly does not match this image — zones drawn
        # on a different frame, a moved camera, or a different parking area.
        # Reporting a violation per vehicle in that situation is noise, so
        # suppress the slot-based findings and tell the operator what is wrong.
        out_of_slot = [v for v in violations
                       if v["violation_type"] == ViolationType.OUT_OF_SLOT]
        self.last_zone_mismatch = None

        if (ZONE_MISMATCH_GUARD
                and len(detections) >= ZONE_MISMATCH_MIN_VEHICLES
                and len(out_of_slot) >= ZONE_MISMATCH_RATIO * len(detections)):
            ratio = len(out_of_slot) / len(detections)
            self.last_zone_mismatch = (
                f"{len(out_of_slot)} of {len(detections)} detected vehicles fell "
                f"outside every defined bay ({ratio * 100:.0f}%). The parking "
                f"zones almost certainly do not match this image — they may have "
                f"been drawn on a different photo or camera view. Slot-based "
                f"violations were not recorded. Redraw the zones over this "
                f"image's own bay markings in the Zone Editor."
            )
            logger.warning(self.last_zone_mismatch)
            violations = [v for v in violations
                          if v["violation_type"] != ViolationType.OUT_OF_SLOT]

        # Vehicles substantially merged with one another
        violations.extend(self._check_vehicle_overlap(detections))

        # Two vehicles both occupying the same bay
        violations.extend(self._check_double_parking(detections))

        # Check for entry/exit blockage
        violations.extend(self._check_blocking(detections))

        logger.info(f"Compliance check: {len(detections)} vehicles → {len(violations)} violations")
        return violations

    def _check_single_vehicle(self, detection: Dict) -> List[Dict]:
        """Check a single vehicle for slot and alignment violations."""
        violations = []
        center = detection["center"]
        bbox = detection["bbox"]

        # Slot-relative rules (OUT_OF_SLOT, MISALIGNED, WRONG_DIRECTION) are
        # only meaningful when slot polygons exist. Without them there is no
        # designated slot for a vehicle to be outside of, so we assess nothing.
        # Entry/exit blocking is handled separately in _check_blocking and does
        # not depend on slots.
        if not self.zone_manager.has_slots():
            return violations

        # Match the vehicle to the bay it mostly occupies. This replaces a
        # strict centre-in-polygon test, which flagged a vehicle whose centre
        # fell a few pixels the wrong side of a painted line even though it was
        # parked acceptably.
        slot_id, containment = self.zone_manager.find_best_slot(bbox)

        if containment < OUT_OF_SLOT_MAX:
            # Essentially outside every bay — this is the only case reported.
            # If boundaries are defined, only report vehicles inside one, so
            # passing traffic and vehicles outside the parking area are ignored.
            if self.zone_manager.has_boundaries():
                in_zone = self.zone_manager.is_within_any_boundary(center)
            else:
                in_zone = True

            if in_zone:
                violations.append({
                    "violation_type": ViolationType.OUT_OF_SLOT,
                    "bbox": bbox,
                    "center": center,
                    "details": {
                        "message": (
                            f"Vehicle is outside every marked bay "
                            f"(only {containment * 100:.0f}% of it falls inside "
                            f"the nearest one)"
                        ),
                        "containment": round(containment, 3),
                        "nearest_slot": self._find_nearest_slot(center),
                        "boundary_defined": self.zone_manager.has_boundaries(),
                    },
                    "severity": "high",
                })
            return violations

        if containment < SLOT_CONTAINMENT_MIN:
            # Partially over a line. Tolerated by policy — not reported, and
            # alignment is not judged either, because a partially visible or
            # partially parked vehicle gives an unreliable angle reading.
            logger.debug(
                f"Vehicle {bbox} partially in {slot_id} "
                f"(containment {containment:.2f}) — tolerated, not reported"
            )
            return violations

        # Vehicle is properly occupying a slot — judge alignment only.
        if slot_id is not None:
            iou = self.zone_manager.compute_iou(bbox, slot_id)
            expected_angle = self.zone_manager.get_slot_orientation(slot_id)
            # Prefer the measured mask orientation; fall back to the box
            # proxy only when no mask was produced. An explicit None test is
            # required because 0.0 is a legitimate orientation.
            # mask_axis_angle is the long-axis direction in [0, 180);
            # mask_orientation is kept only as a fallback for older callers.
            actual_angle = detection.get("mask_axis_angle")
            if actual_angle is None:
                actual_angle = detection.get("mask_orientation")
            if actual_angle is None:
                actual_angle = detection.get("orientation_angle", 0)
            angle_deviation = abs(actual_angle - expected_angle) % 180
            if angle_deviation > 90:
                angle_deviation = 180 - angle_deviation

            # WRONG_DIRECTION needs a heading (which way the vehicle faces).
            # Neither a mask axis nor a box has one: an axis at 175 degrees and
            # one at 5 degrees are the same line, so comparing raw angles would
            # report false reversals. The rule therefore never fires.
            raw_diff = 0.0
            
            if not ENABLE_ANGLE_RULES:
                # Angular rules suppressed by configuration; the orientation
                # input is a bounding-box aspect ratio, not a heading.
                raw_diff = 0.0
                angle_deviation = 0.0

            if raw_diff > 150:
                # Facing the completely wrong way
                violations.append({
                    "violation_type": ViolationType.WRONG_DIRECTION,
                    "bbox": bbox,
                    "center": center,
                    "details": {
                        "slot_id": slot_id,
                        "expected_angle": expected_angle,
                        "actual_angle": actual_angle,
                        "deviation": round(raw_diff, 1),
                        "message": f"Vehicle facing wrong direction ({raw_diff:.0f}° from expected)",
                    },
                    "severity": "high",
                })
            elif angle_deviation > self.angle_threshold:
                # Tilted but not completely backwards
                violations.append({
                    "violation_type": ViolationType.MISALIGNED,
                    "bbox": bbox,
                    "center": center,
                    "details": {
                        "slot_id": slot_id,
                        "expected_angle": expected_angle,
                        "actual_angle": actual_angle,
                        "deviation": round(angle_deviation, 1),
                        "iou": round(iou, 3),
                        "message": f"Vehicle misaligned by {angle_deviation:.1f}° (threshold: {self.angle_threshold}°)",
                    },
                    "severity": "medium",
                })

            # A second OUT_OF_SLOT rule used to fire here whenever IoU with the
            # slot fell below 0.3. It was removed: a two-wheeler correctly
            # parked in a bay routinely scores a low IoU simply because the bay
            # polygon and the axis-aligned vehicle box are different shapes and
            # sizes. It flagged compliant vehicles and told the operator
            # nothing. Whether a vehicle is in its bay is now decided by
            # containment, above.

        return violations

    def _check_blocking(self, detections: List[Dict]) -> List[Dict]:
        """Check if any vehicles are blocking entry/exit zones."""
        violations = []

        for det in detections:
            is_blocking, entry_id = self.zone_manager.is_blocking_entry(det["bbox"])
            if is_blocking:
                violations.append({
                    "violation_type": ViolationType.BLOCKING_ACCESS,
                    "bbox": det["bbox"],
                    "center": det["center"],
                    "details": {
                        "blocked_zone": entry_id,
                        "message": f"Vehicle blocking {entry_id}",
                    },
                    "severity": "high",
                })

        return violations

    def _check_vehicle_overlap(self, detections: List[Dict]) -> List[Dict]:
        """Flag vehicles that are substantially merged with another vehicle.

        This is the "smashed into the next bike" case: two vehicle boxes
        overlapping by at least VEHICLE_OVERLAP_IOU. The threshold is high on
        purpose, because a dense but perfectly acceptable row of two-wheelers
        produces plenty of small box overlaps that are not violations.

        Reported once per pair, against the later detection.
        """
        violations = []
        seen = set()

        for i, a in enumerate(detections):
            for j, b in enumerate(detections):
                if j <= i:
                    continue
                iou = self._bbox_iou(a["bbox"], b["bbox"])
                if iou < VEHICLE_OVERLAP_IOU:
                    continue
                key = (i, j)
                if key in seen:
                    continue
                seen.add(key)
                violations.append({
                    "violation_type": ViolationType.DOUBLE_PARKED,
                    "bbox": b["bbox"],
                    "center": b["center"],
                    "details": {
                        "overlap_iou": round(iou, 3),
                        "message": (
                            f"Vehicle substantially overlapping another vehicle "
                            f"(IoU {iou:.2f})"
                        ),
                    },
                    "severity": "medium",
                })

        return violations

    @staticmethod
    def _bbox_iou(a: List[int], b: List[int]) -> float:
        """IoU between two axis-aligned boxes."""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _check_double_parking(self, detections: List[Dict]) -> List[Dict]:
        """Report extra occupants of a single-vehicle parking bay.

        Uses containment rather than a centre-in-polygon test, so a vehicle
        wedged into a neighbour's bay is caught even if its centre sits on the
        line. Both vehicles must genuinely occupy the bay
        (>= SLOT_CONTAINMENT_MIN) before this fires.

        A polygon is only treated as a bay if it is at most BAY_MAX_AREA_RATIO
        times a typical vehicle box in this frame. Operators often trace one
        large polygon over a whole row rather than one per bay; every vehicle
        then lands in that single slot, and reporting all but the first as
        double parked is meaningless. Oversized polygons are skipped here.
        """
        violations = []
        slot_occupants: Dict[str, List[Dict]] = {}

        if not detections:
            return violations

        # Typical vehicle footprint in this frame, used to tell a bay from a
        # whole-row region.
        areas = sorted(max(1, d["bbox"][2] - d["bbox"][0]) *
                       max(1, d["bbox"][3] - d["bbox"][1]) for d in detections)
        median_vehicle_area = areas[len(areas) // 2]

        # Group detections by the bay they substantially occupy
        for det in detections:
            slot_id, containment = self.zone_manager.find_best_slot(det["bbox"])
            if slot_id and containment >= SLOT_CONTAINMENT_MIN:
                slot_occupants.setdefault(slot_id, []).append(det)

        # Check slots with multiple vehicles
        for slot_id, occupants in slot_occupants.items():
            if len(occupants) <= 1:
                continue

            poly = self.zone_manager.get_slot_polygon(slot_id)
            ratio = (poly.area / median_vehicle_area) if poly is not None else 0.0
            too_big = ratio > BAY_MAX_AREA_RATIO
            too_many = len(occupants) >= BAY_MAX_OCCUPANTS

            if too_big or too_many:
                reason = (f"{ratio:.1f}x a typical vehicle box" if too_big
                          else f"holds {len(occupants)} vehicles")
                logger.info(
                    f"Slot {slot_id} {reason} — treating it as a parking region, "
                    f"not a single bay. Double-parking not assessed for it. Trace "
                    f"one polygon per bay if per-bay checking is wanted."
                )
                continue

            # Flag all but the first (assume first detected is the "primary" occupant)
            for extra in occupants[1:]:
                violations.append({
                    "violation_type": ViolationType.DOUBLE_PARKED,
                    "bbox": extra["bbox"],
                    "center": extra["center"],
                    "details": {
                        "slot_id": slot_id,
                        "vehicles_in_slot": len(occupants),
                        "message": f"{len(occupants)} vehicles in slot {slot_id}",
                    },
                    "severity": "medium",
                })

        return violations

    def _find_nearest_slot(self, center: Tuple[int, int]) -> Optional[str]:
        """Find the nearest defined slot to a given point."""
        min_dist = float('inf')
        nearest = None

        all_slots = self.zone_manager.get_all_slots()
        for slot_id, slot_info in all_slots.items():
            sx, sy = slot_info["centroid"]
            dist = np.sqrt((center[0] - sx) ** 2 + (center[1] - sy) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest = slot_id

        return nearest

    def generate_summary(self, violations: List[Dict]) -> Dict:
        """
        Generate a summary of all violations for the dashboard.
        
        Returns:
            Dict with counts by type, severity breakdown, and total.
        """
        summary = {
            "total": len(violations),
            "by_type": {},
            "by_severity": {"low": 0, "medium": 0, "high": 0},
        }

        for v in violations:
            vtype = v["violation_type"]
            severity = v.get("severity", "medium")

            if vtype not in summary["by_type"]:
                summary["by_type"][vtype] = {
                    "count": 0,
                    "label": ViolationType.LABELS.get(vtype, vtype),
                }
            summary["by_type"][vtype]["count"] += 1
            summary["by_severity"][severity] += 1

        return summary

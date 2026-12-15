"""
Smart Park — Parking Zone Manager
Loads, manages, and provides spatial queries for parking zone polygons.
"""

import json
import cv2
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
import logging
logger = logging.getLogger("smart_park")

from config.settings import ZONES_CONFIG, BLOCKING_OVERLAP


class ZoneManager:
    """Manages parking zone definitions (slots, boundaries, entry/exit areas)."""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else ZONES_CONFIG
        self.zones: Dict = {}
        self._slot_polygons: Dict[str, Polygon] = {}       # slot_id → Shapely Polygon
        self._entry_polygons: Dict[str, Polygon] = {}      # entry_id → Shapely Polygon
        self._boundary_polygons: Dict[str, Polygon] = {}   # zone_id → boundary Polygon
        self._slot_orientations: Dict[str, float] = {}     # slot_id → angle
        self.load_zones()

    def load_zones(self):
        """Load parking zone configuration from JSON file."""
        # Clear existing data so this can be called multiple times safely
        self._slot_polygons.clear()
        self._entry_polygons.clear()
        self._boundary_polygons.clear()
        self._slot_orientations.clear()
        self.zones.clear()

        if not self.config_path.exists():
            logger.warning(f"Zone config not found: {self.config_path}")
            return

        with open(self.config_path, "r") as f:
            data = json.load(f)

        self.zones = data.get("parking_zones", {})

        for zone_id, zone_data in self.zones.items():
            # Load slots
            for slot in zone_data.get("slots", []):
                slot_id = f"{zone_id}_{slot['id']}"
                poly = Polygon(slot["polygon"])
                self._slot_polygons[slot_id] = poly
                self._slot_orientations[slot_id] = slot.get("orientation_angle", 90)

            # Load entry/exit zones
            for entry in zone_data.get("entry_exit_zones", []):
                entry_id = f"{zone_id}_{entry['id']}"
                poly = Polygon(entry["polygon"])
                self._entry_polygons[entry_id] = poly

            # Load boundary
            boundary = zone_data.get("boundary")
            if boundary:
                self._boundary_polygons[zone_id] = Polygon(boundary)

        logger.info(f"Loaded {len(self._slot_polygons)} slots, "
                    f"{len(self._entry_polygons)} entry/exit zones, "
                    f"{len(self._boundary_polygons)} boundaries")

    # ── Configuration state ───────────────────────────────
    # The compliance rules are all expressed relative to these polygons. When
    # nothing has been configured the rules have no frame of reference, so
    # callers must be able to ask whether a meaningful check is even possible.

    def has_slots(self) -> bool:
        """True if at least one parking slot polygon is defined."""
        return len(self._slot_polygons) > 0

    def has_entry_zones(self) -> bool:
        """True if at least one entry/exit polygon is defined."""
        return len(self._entry_polygons) > 0

    def has_boundaries(self) -> bool:
        """True if at least one zone boundary polygon is defined."""
        return len(self._boundary_polygons) > 0

    def is_configured(self) -> bool:
        """True if any usable geometry exists for compliance checking."""
        return self.has_slots() or self.has_entry_zones()

    def summary(self) -> Dict:
        """Counts of the currently loaded geometry, for API/UI reporting."""
        return {
            "configured": self.is_configured(),
            "zones": len(self.zones),
            "slots": len(self._slot_polygons),
            "entry_exit_zones": len(self._entry_polygons),
            "boundaries": len(self._boundary_polygons),
            "config_path": str(self.config_path),
        }

    def update_zones(self, zone_data: Dict):
        """Update zone configuration and save to file."""
        with open(self.config_path, "w") as f:
            json.dump({"parking_zones": zone_data}, f, indent=4)
        # Reload
        self.load_zones()
        logger.info("Zone configuration updated and reloaded")

    def find_slot_for_point(self, point: Tuple[int, int]) -> Optional[str]:
        """Find which slot a point (vehicle center) falls in. Returns slot_id or None."""
        p = Point(point)
        for slot_id, poly in self._slot_polygons.items():
            if poly.contains(p):
                return slot_id
        return None

    def find_zone_for_point(self, point: Tuple[int, int]) -> Optional[str]:
        """Find which zone boundary a point falls within."""
        p = Point(point)
        for zone_id, poly in self._boundary_polygons.items():
            if poly.contains(p):
                return zone_id
        return None

    def get_slot_polygon(self, slot_id: str) -> Optional[Polygon]:
        """Get the Shapely polygon for a specific slot."""
        return self._slot_polygons.get(slot_id)

    def get_slot_orientation(self, slot_id: str) -> float:
        """Get the expected orientation angle for a slot."""
        return self._slot_orientations.get(slot_id, 90.0)

    def compute_iou(self, vehicle_bbox: List[int], slot_id: str) -> float:
        """
        Compute IoU between a vehicle bounding box and a parking slot polygon.
        
        Args:
            vehicle_bbox: [x1, y1, x2, y2]
            slot_id: ID of the parking slot
            
        Returns:
            IoU score (0.0 to 1.0)
        """
        slot_poly = self._slot_polygons.get(slot_id)
        if slot_poly is None:
            return 0.0

        x1, y1, x2, y2 = vehicle_bbox
        vehicle_poly = box(x1, y1, x2, y2)

        if not vehicle_poly.is_valid or not slot_poly.is_valid:
            return 0.0

        intersection = vehicle_poly.intersection(slot_poly).area
        union = vehicle_poly.union(slot_poly).area

        if union == 0:
            return 0.0

        return intersection / union

    def compute_containment(self, vehicle_bbox: List[int], slot_id: str) -> float:
        """Fraction of the vehicle box that lies inside a slot polygon.

            containment = area(vehicle ∩ slot) / area(vehicle)

        This answers "how much of this vehicle is in that bay", which is what
        the compliance rules actually need. IoU is unsuitable here because it
        also drops when the bay is simply larger than the vehicle, which says
        nothing about whether the vehicle is parked correctly.
        """
        slot_poly = self._slot_polygons.get(slot_id)
        if slot_poly is None:
            return 0.0

        x1, y1, x2, y2 = vehicle_bbox
        vehicle_poly = box(x1, y1, x2, y2)
        if not vehicle_poly.is_valid or not slot_poly.is_valid:
            return 0.0
        if vehicle_poly.area == 0:
            return 0.0

        return vehicle_poly.intersection(slot_poly).area / vehicle_poly.area

    def find_best_slot(self, vehicle_bbox: List[int]) -> Tuple[Optional[str], float]:
        """Return the slot this vehicle mostly occupies, and by how much.

        Returns (slot_id, containment). Both are None/0.0 when no slot overlaps
        the vehicle at all. Unlike find_slot_for_point(), this does not require
        the vehicle centre to fall strictly inside the polygon, so a vehicle
        sitting slightly over a painted line is still matched to its bay.
        """
        best_id, best_val = None, 0.0
        for slot_id in self._slot_polygons:
            c = self.compute_containment(vehicle_bbox, slot_id)
            if c > best_val:
                best_id, best_val = slot_id, c
        return best_id, best_val

    def is_blocking_entry(self, vehicle_bbox: List[int]) -> Tuple[bool, Optional[str]]:
        """
        Check if a vehicle bounding box overlaps with any entry/exit zone.
        
        Returns:
            (is_blocking, entry_zone_id)
        """
        x1, y1, x2, y2 = vehicle_bbox
        vehicle_poly = box(x1, y1, x2, y2)

        for entry_id, entry_poly in self._entry_polygons.items():
            intersection = vehicle_poly.intersection(entry_poly).area
            vehicle_area = vehicle_poly.area
            if vehicle_area > 0 and (intersection / vehicle_area) > BLOCKING_OVERLAP:
                return True, entry_id

        return False, None

    def is_within_any_boundary(self, point: Tuple[int, int]) -> bool:
        """Check if a point is within any parking zone boundary."""
        p = Point(point)
        for poly in self._boundary_polygons.values():
            if poly.contains(p):
                return True
        return False

    def get_all_slots(self) -> Dict[str, Dict]:
        """Get all slot definitions with their polygons and orientations."""
        result = {}
        for slot_id, poly in self._slot_polygons.items():
            result[slot_id] = {
                "polygon": list(poly.exterior.coords),
                "orientation": self._slot_orientations.get(slot_id, 90),
                "centroid": (poly.centroid.x, poly.centroid.y),
            }
        return result

    def get_all_entry_zones(self) -> Dict[str, Dict]:
        """Get all entry/exit zone definitions."""
        result = {}
        for entry_id, poly in self._entry_polygons.items():
            result[entry_id] = {
                "polygon": list(poly.exterior.coords),
                "centroid": (poly.centroid.x, poly.centroid.y),
            }
        return result

    def draw_zones(self, image: np.ndarray, alpha: float = 0.3) -> np.ndarray:
        """
        Draw all parking zones on an image overlay.
        Green = slots, Red = entry/exit, Blue = boundaries.
        """
        overlay = image.copy()

        # Draw boundaries
        for zone_id, poly in self._boundary_polygons.items():
            pts = np.array(list(poly.exterior.coords), dtype=np.int32)
            cv2.polylines(overlay, [pts], True, (255, 200, 0), 2)

        # Draw slots
        for slot_id, poly in self._slot_polygons.items():
            pts = np.array(list(poly.exterior.coords), dtype=np.int32)
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            # Label
            cx, cy = int(poly.centroid.x), int(poly.centroid.y)
            label = slot_id.split("_")[-1]  # Just the slot number
            cv2.putText(overlay, label, (cx - 10, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        # Draw entry/exit zones
        for entry_id, poly in self._entry_polygons.items():
            pts = np.array(list(poly.exterior.coords), dtype=np.int32)
            cv2.fillPoly(overlay, [pts], (0, 0, 255))

        # Blend
        result = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        return result

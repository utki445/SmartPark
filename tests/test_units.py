"""
Unit tests for the deterministic parts of Smart Park: zone geometry, the
rule-based compliance checker, the instance-geometry features shared by
training and serving, the learned attribute classifier, the Indian plate
format check, and the immutable dataset identifiers.

Run:  python -m unittest discover -s tests -v
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from compliance.compliance_checker import ComplianceChecker          # noqa: E402
from compliance.instance_features import instance_geometry, mask_axis_angle, mask_orientation  # noqa: E402
from compliance.zone_manager import ZoneManager                       # noqa: E402
from config.settings import INDIAN_PLATE_REGEX, ViolationType          # noqa: E402
from scripts.dataset_ids import image_id, instance_id                 # noqa: E402


def zones_file(slots, angle=90):
    """Temporary zone configuration with one zone of rectangular slots."""
    cfg = {"parking_zones": {"Z": {"name": "test", "slots": [
        {"id": f"S{i}", "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "orientation_angle": angle}
        for i, (x1, y1, x2, y2) in enumerate(slots, 1)]}}}
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(cfg, f)
    f.close()
    return f.name


def det(x1, y1, x2, y2, mask_angle=None):
    w, h = x2 - x1, y2 - y1
    return {"bbox": [x1, y1, x2, y2], "center": [(x1 + x2) / 2, (y1 + y2) / 2], "confidence": 0.9,
            "orientation_angle": float(np.degrees(np.arctan2(h, w))), "mask_orientation": mask_angle,
            "width": w, "height": h}


class ZoneGeometry(unittest.TestCase):
    def test_containment_inside_partial_outside(self):
        zm = ZoneManager(zones_file([(0, 0, 100, 200)]))
        self.assertAlmostEqual(zm.compute_containment([10, 10, 90, 190], "Z_S1"), 1.0)
        self.assertAlmostEqual(zm.compute_containment([50, 0, 150, 200], "Z_S1"), 0.5)
        self.assertEqual(zm.compute_containment([300, 300, 400, 400], "Z_S1"), 0.0)

    def test_best_slot(self):
        zm = ZoneManager(zones_file([(0, 0, 100, 200), (200, 0, 300, 200)]))
        slot, c = zm.find_best_slot([210, 10, 290, 190])
        self.assertEqual(slot, "Z_S2")
        self.assertAlmostEqual(c, 1.0)


class RuleEngine(unittest.TestCase):
    def types(self, zm_path, dets):
        return sorted(v["violation_type"] for v in ComplianceChecker(ZoneManager(zm_path)).check_all(dets))

    def test_no_zones_reports_nothing(self):
        path = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"parking_zones": {}}, path); path.close()
        self.assertEqual(self.types(path.name, [det(0, 0, 50, 100)]), [])

    def test_vehicle_in_slot_is_compliant(self):
        self.assertEqual(self.types(zones_file([(0, 0, 100, 200), (200, 0, 300, 200), (400, 0, 500, 200)]),
                                    [det(10, 10, 90, 190, 90)]), [])

    def test_vehicle_outside_every_slot(self):
        z = zones_file([(0, 0, 100, 200), (200, 0, 300, 200), (400, 0, 500, 200)])
        out = self.types(z, [det(10, 10, 90, 190, 90), det(210, 10, 290, 190, 90), det(600, 300, 680, 480, 90)])
        self.assertEqual(out, [ViolationType.OUT_OF_SLOT])

    def test_partial_crossing_is_tolerated(self):
        # 25% of the box inside the bay: inside the tolerated 0.15-0.35 band
        z = zones_file([(0, 0, 100, 200), (300, 0, 400, 200), (500, 0, 600, 200)])
        out = self.types(z, [det(75, 0, 175, 200, 90), det(310, 10, 390, 190, 90)])
        self.assertNotIn(ViolationType.OUT_OF_SLOT, out)

    def test_misaligned_by_mask_orientation(self):
        z = zones_file([(0, 0, 100, 200), (200, 0, 300, 200), (400, 0, 500, 200)], angle=80)
        out = self.types(z, [det(10, 10, 90, 190, 20), det(210, 10, 290, 190, 80)])
        self.assertEqual(out, [ViolationType.MISALIGNED])

    def test_axis_angle_perpendicular_and_wraparound(self):
        # A vehicle across the row (axis 0 against an expected 90) is misaligned;
        # an axis of 178 against an expected 2 is the same line, so it is not,
        # and no wrong-direction claim is made from an axis.
        def axis_det(x1, y1, x2, y2, a):
            d = det(x1, y1, x2, y2)
            d["mask_axis_angle"] = a
            return d
        z = zones_file([(0, 0, 100, 200), (200, 0, 300, 200), (400, 0, 500, 200)], angle=90)
        self.assertEqual(self.types(z, [axis_det(10, 10, 90, 190, 0.0)]), [ViolationType.MISALIGNED])
        z2 = zones_file([(0, 0, 100, 200), (200, 0, 300, 200), (400, 0, 500, 200)], angle=2)
        self.assertEqual(self.types(z2, [axis_det(10, 10, 90, 190, 178.0)]), [])

    def test_overlapping_vehicles_double_parked(self):
        z = zones_file([(0, 0, 300, 200)])
        out = self.types(z, [det(10, 10, 110, 190, 90), det(20, 15, 120, 195, 90)])
        self.assertIn(ViolationType.DOUBLE_PARKED, out)


class InstanceFeatures(unittest.TestCase):
    def test_shapes(self):
        boxes = [[0, 0, 50, 100], [60, 0, 110, 100], [300, 300, 350, 400]]
        self.assertEqual(instance_geometry(boxes, 960, 1280).shape, (3, 14))
        self.assertEqual(instance_geometry(boxes, 960, 1280, include_box_angle=True).shape, (3, 15))
        self.assertEqual(instance_geometry([], 960, 1280).shape[0], 0)

    def test_neighbour_distance_reflects_spacing(self):
        F = instance_geometry([[0, 0, 50, 100], [60, 0, 110, 100], [800, 1100, 850, 1200]], 960, 1280)
        self.assertLess(F[0, 5], F[2, 5])      # nearest-neighbour distance: crowded < isolated

    def test_mask_orientation_long_axis(self):
        rect = np.array([[0, 0], [200, 0], [200, 40], [0, 40]], np.float32)       # horizontal
        self.assertAlmostEqual(mask_orientation(rect) % 90, 0.0, places=3)
        theta = np.radians(30)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        a = mask_orientation(rect @ R.T + 300)
        self.assertTrue(abs(a - 30) < 1.0 or abs(a - 60) < 1.0, a)


    def test_mask_axis_angle_separates_perpendicular(self):
        horiz = np.array([[0, 0], [200, 0], [200, 40], [0, 40]], np.float32)
        vert = horiz[:, ::-1].copy()
        self.assertAlmostEqual(mask_axis_angle(horiz) % 180, 0.0, delta=0.5)
        self.assertAlmostEqual(mask_axis_angle(vert), 90.0, delta=0.5)
        theta = np.radians(120)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        self.assertAlmostEqual(mask_axis_angle(horiz @ R.T + 300), 120.0, delta=0.5)


class LearnedStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from compliance.attribute_classifier import ACTIONABLE, AttributeClassifier
        cls.clf, cls.ACTIONABLE = AttributeClassifier(), ACTIONABLE

    def test_checkpoint_loads_with_expected_configuration(self):
        self.assertTrue(self.clf.ready)
        s = self.clf.summary()
        self.assertEqual(set(self.clf.attrs), {"angle_status", "position_status", "clutter_status"})
        self.assertIn("yolov8s-seg", json.dumps(s))

    def test_only_position_is_actionable(self):
        self.assertEqual(self.ACTIONABLE, {"position_status"})

    def test_predict_contract(self):
        dets = [det(100 + 70 * i, 500, 160 + 70 * i, 700, 85) for i in range(6)]
        out = self.clf.predict(dets, (1280, 960, 3))
        self.assertEqual(len(out), 6)
        for o in out:
            self.assertEqual(set(o["attributes"]), {"angle_status", "position_status", "clutter_status"})
            for a in o["attributes"].values():
                self.assertTrue(0.0 <= a["probability"] <= 1.0)
            self.assertEqual(o["parking_status"], "violation" if o["fired"] else "proper")
            self.assertTrue(set(o["violation_types"]) <= {ViolationType.OUT_OF_SLOT})


class PlateFormat(unittest.TestCase):
    def test_indian_registration_format(self):
        pat = re.compile(INDIAN_PLATE_REGEX)
        for good in ("TN09AB1234", "KA 05 MH 4321", "DL3CAB1234"):
            self.assertIsNotNone(pat.search(good), good)
        for bad in ("ALAMY", "179944", "HELLO WORLD"):
            self.assertIsNone(pat.search(bad), bad)


class DatasetIds(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(image_id("photo_42_2026-09-06_23-11-29.jpg"), "campusA_s01_img0042")
        self.assertEqual(instance_id("photo_42_2026-09-06_23-11-29.jpg", 7), "campusA_s01_img0042_obj007")
        with self.assertRaises(ValueError):
            image_id("IMG_0001.jpg")


if __name__ == "__main__":
    unittest.main(verbosity=2)

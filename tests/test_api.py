"""
Integration tests: the FastAPI application end to end, with the real models.

A temporary SQLite database is used, the zone configuration is restored after
the zone test, and evidence folders created by the tests are removed, so the
working installation is left untouched.

Run:  python -m unittest tests.test_api -v
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
_TMP = tempfile.mkdtemp(prefix="smartpark_test_")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{Path(_TMP) / 'test.db'}"

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app                    # noqa: E402
from config.settings import VIOLATIONS_DIR, ZONES_CONFIG  # noqa: E402

SAMPLE = sorted((BASE / "data" / "cvat" / "batch1" / "images").glob("*.jpg"))[0]


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = set(p.name for p in VIOLATIONS_DIR.iterdir()) if VIOLATIONS_DIR.exists() else set()
        cls.zones_backup = ZONES_CONFIG.read_bytes() if ZONES_CONFIG.exists() else None
        cls.ctx = TestClient(app)
        cls.client = cls.ctx.__enter__()          # runs the startup event: DB + models

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)
        if cls.zones_backup is not None:
            ZONES_CONFIG.write_bytes(cls.zones_backup)
        for p in VIOLATIONS_DIR.iterdir():
            if p.name not in cls.before and p.is_dir():
                shutil.rmtree(p, ignore_errors=True)

    def test_01_system_status(self):
        r = self.client.get("/api/system/status")
        self.assertEqual(r.status_code, 200)
        s = r.json()
        self.assertTrue(s["pipeline_ready"])
        self.assertTrue(s["vehicle_model"]["loaded"])
        self.assertTrue(s["attribute_classifier"]["available"])
        self.assertFalse(s["attribute_classifier"]["train_serve_mismatch"])

    def test_02_dashboard_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Smart Park", r.text)

    def test_03_detect_on_campus_image(self):
        t0 = time.time()
        with open(SAMPLE, "rb") as f:
            r = self.client.post("/api/detect", files={"file": (SAMPLE.name, f, "image/jpeg")})
        elapsed = time.time() - t0
        self.assertEqual(r.status_code, 200, r.text[:300])
        d = r.json()
        self.assertTrue(d["success"])
        self.assertGreater(d["detections_count"], 0)
        self.assertTrue(d["learned_available"])
        self.assertEqual(len(d["attribute_results"]), d["detections_count"])
        for a in d["attribute_results"]:
            self.assertEqual({"angle_status", "position_status", "clutter_status"} & set(a), {
                "angle_status", "position_status", "clutter_status"})
            # Only position is actionable, so the card's verdict follows it alone.
            self.assertEqual(a["actionable_violation"], a["position_status"] == "outside")
        self.assertEqual(sum(a["actionable_violation"] for a in d["attribute_results"]),
                         len(d["learned_violations"]))
        self.assertTrue(d["annotated_image"])
        type(self).detect_response = d
        print(f"\n    detect: {d['detections_count']} vehicles, {len(d['learned_violations'])} learned "
              f"violation(s), {d['violations_count']} geometric, {elapsed:.1f}s")

    def test_04_no_zones_warns_instead_of_reporting(self):
        d = getattr(type(self), "detect_response", None)
        if d is None:
            self.skipTest("detect test did not run")
        if not d["zones_configured"]:
            self.assertEqual(d["violations"], [])
            self.assertTrue(any("zone" in w.lower() for w in d["warnings"]), d["warnings"])

    def test_05_invalid_upload_rejected(self):
        r = self.client.post("/api/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(r.status_code, 400)

    def test_06_violations_recorded_and_counted(self):
        d = getattr(type(self), "detect_response", None)
        if d is None:
            self.skipTest("detect test did not run")
        stored = len(d["violations"]) + len(d["learned_violations"])
        r = self.client.get("/api/violations?limit=500")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()), stored)
        s = self.client.get("/api/violations/stats").json()
        self.assertEqual(s["total"], stored)

    def test_07_violation_status_update(self):
        rows = self.client.get("/api/violations?limit=1").json()
        if not rows:
            self.skipTest("no violation recorded for the sample image")
        vid = rows[0]["id"]
        r = self.client.patch(f"/api/violations/{vid}?status=resolved")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/violations?status=resolved").json()[0]["id"], vid)

    def test_08_zone_configuration_roundtrip(self):
        cfg = {"zones": {"T": {"name": "test", "slots": [
            {"id": "S1", "polygon": [[0, 0], [100, 0], [100, 200], [0, 200]], "orientation_angle": 80}]}}}
        r = self.client.post("/api/zones", json=cfg)
        self.assertEqual(r.status_code, 200)
        z = self.client.get("/api/zones").json()
        self.assertEqual(len(z["slots"]), 1)

    def test_09_owner_crud(self):
        o = {"name": "Test Owner", "plate_number": "TN09ZZ9999", "email": "t@example.com", "role": "student"}
        r = self.client.post("/api/owners", json=o)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.client.post("/api/owners", json=o).status_code, 409)
        found = self.client.get("/api/owners?search=TN09ZZ").json()
        self.assertEqual(len(found), 1)
        self.assertEqual(self.client.delete(f"/api/owners/{found[0]['id']}").status_code, 200)
        self.assertEqual(self.client.get("/api/owners?search=TN09ZZ").json(), [])


    def test_10_confirm_plate_links_owner_or_records_unregistered(self):
        rows = self.client.get("/api/violations?limit=50").json()
        rows = [r for r in rows if r["violation_type"] != "UNREGISTERED"]
        if not rows:
            self.skipTest("no violation recorded for the sample image")
        vid = rows[0]["id"]
        self.assertEqual(self.client.post(f"/api/violations/{vid}/plate",
                                          json={"plate_number": "9408"}).status_code, 422)
        o = {"name": "Plate Test", "plate_number": "TN01AB1234", "email": "p@example.com", "role": "staff"}
        self.assertEqual(self.client.post("/api/owners", json=o).status_code, 200)
        d = self.client.post(f"/api/violations/{vid}/plate", json={"plate_number": "tn 01 ab 1234"}).json()
        self.assertTrue(d["registered"])
        self.assertEqual(d["plate_number"], "TN01AB1234")
        self.assertEqual(d["owner"]["name"], "Plate Test")
        self.assertTrue(d["notified"] or d["email_error"])      # sent, or the reason it was not
        u = self.client.post(f"/api/violations/{vid}/plate", json={"plate_number": "KA05MN0001"}).json()
        self.assertFalse(u["registered"])
        self.assertIsNotNone(u["unregistered_violation_id"])
        oid = self.client.get("/api/owners?search=TN01AB").json()[0]["id"]
        self.client.delete(f"/api/owners/{oid}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

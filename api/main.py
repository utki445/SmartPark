"""
Smart Park — FastAPI Backend
Main application entry point with all API routes, WebSocket, and static file serving.
"""

import asyncio
import json
import re
import cv2
import numpy as np
import base64
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Depends, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession
import logging

# The "smart_park" logger had no handler or level configured, so module-level
# info/warning messages (which model was loaded, "no zones configured", OCR
# diagnostics) never reached the console. Configure it once here.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smart_park")
logger.setLevel(logging.INFO)  # set to DEBUG for verbose OCR diagnostics
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    BASE_DIR, VIOLATIONS_DIR, ViolationType, API_PORT, DEBUG,
    evidence_url, evidence_relpath, INDIAN_PLATE_REGEX, smtp_configured,
)
from database.db import init_db, get_session, async_session
from database.models import VehicleOwner, Violation, ParkingZone, NotificationLog, SystemLog

# ML-dependent modules — optional for dashboard-only mode
try:
    from scripts.process_pipeline import ParkingPipeline
    ML_AVAILABLE = True
except ImportError as e:
    logger.warning(f"ML modules not available ({e}). Dashboard-only mode.")
    ParkingPipeline = None
    ML_AVAILABLE = False

try:
    from notification.notification_manager import NotificationManager
except ImportError:
    class NotificationManager:
        async def notify_violation(self, *a, **kw): pass


# ── App Setup ───────────────────────────────────────────
app = FastAPI(
    title="Smart Park API",
    description="Vision-Based Intelligent Parking Compliance System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve dashboard static files
dashboard_dir = BASE_DIR / "dashboard"
if dashboard_dir.exists():
    app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")

# Serve violation evidence images
app.mount("/evidence", StaticFiles(directory=str(VIOLATIONS_DIR)), name="evidence")

# ── Global State ────────────────────────────────────────
pipeline: Optional[ParkingPipeline] = None
notification_mgr = NotificationManager()
connected_websockets: List[WebSocket] = []


# ── Pydantic Schemas ────────────────────────────────────
class OwnerCreate(BaseModel):
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    plate_number: str
    department: Optional[str] = None
    role: str = "student"
    registration_id: Optional[str] = None

class OwnerUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    department: Optional[str] = None
    role: Optional[str] = None

class ZoneUpdate(BaseModel):
    zones: dict

class ViolationFilter(BaseModel):
    violation_type: Optional[str] = None
    plate_number: Optional[str] = None
    status: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None


# ── Lifecycle Events ────────────────────────────────────
@app.on_event("startup")
async def startup():
    global pipeline
    await init_db()
    if ML_AVAILABLE:
        pipeline = ParkingPipeline(demo_mode=True)
        logger.info("Smart Park API started with ML pipeline")
    else:
        pipeline = None
        logger.info("Smart Park API started in DASHBOARD-ONLY mode (install ultralytics for detection)")


# ── Dashboard Routes ────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the main dashboard page."""
    index_path = dashboard_dir / "index.html"
    if index_path.exists():
        # Version the script and stylesheet URLs by file modification time, and
        # forbid caching the page itself, so a browser never keeps running an
        # old app.js after the code changes (it did, and hid new features).
        html = index_path.read_text(encoding="utf-8")
        for rel in ("js/app.js", "css/styles.css"):
            f = dashboard_dir / rel
            if f.exists():
                html = html.replace(f"/static/{rel}\"", f"/static/{rel}?v={int(f.stat().st_mtime)}\"")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
    return HTMLResponse("<h1>Smart Park Dashboard</h1><p>Dashboard files not found.</p>")


@app.get("/api/system/status")
async def system_status():
    """Report what is actually loaded and configured.

    Added so the operator (and anyone demonstrating the system) can see at a
    glance which detector weights are in use, whether zone geometry exists and
    whether email is configured, rather than having to infer it from logs.
    """
    from config.settings import (
        SMTP_USER, SMTP_PASSWORD, VEHICLE_MODEL_PATH, PLATE_MODEL_PATH,
        SMTP_HOST, SMTP_PORT, smtp_configured,
    )

    # Re-read the zone config from disk, as /api/detect does. Without this the
    # status (and the dashboard bar that renders it) can report stale geometry
    # after parking_zones.json is edited outside the running process.
    if pipeline:
        pipeline.zone_manager.load_zones()

    status = {
        "ml_available": ML_AVAILABLE,
        "pipeline_ready": pipeline is not None,
        "vehicle_model": {
            "expected_path": str(VEHICLE_MODEL_PATH),
            "present": VEHICLE_MODEL_PATH.exists(),
            "loaded": getattr(pipeline.vehicle_detector, "model_name", None) if pipeline else None,
            "is_custom": getattr(pipeline.vehicle_detector, "is_custom", None) if pipeline else None,
        },
        "plate_model": {
            "expected_path": str(PLATE_MODEL_PATH),
            "present": PLATE_MODEL_PATH.exists(),
        },
        "zones": pipeline.zone_manager.summary() if pipeline else {"configured": False},
        # Report configuration state only — never the credentials themselves.
        "email_configured": smtp_configured(),
        "email_server": f"{SMTP_HOST}:{SMTP_PORT}" if smtp_configured() else None,
        "attribute_classifier": (pipeline.attribute_classifier.summary()
                                 if pipeline else {"available": False}),
        "features_not_exposed": [
            "video processing", "multi-object tracking", "overnight monitoring",
        ],
    }
    return status


# ── Detection Endpoints ─────────────────────────────────
@app.post("/api/detect")
async def detect_image(
    file: UploadFile = File(...),
    extract_plates: bool = Query(True),
    session: AsyncSession = Depends(get_session),
):
    """
    Upload an image and run the full detection + compliance pipeline.
    Returns detected vehicles, violations, and plate info.
    """
    global pipeline
    if pipeline is None:
        raise HTTPException(500, "Pipeline not initialized")

    # Read uploaded image
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Invalid image file")

    # Dynamically reload zones from disk so we don't have to restart the server
    # when parking_zones.json is modified
    pipeline.zone_manager.load_zones()

    # Process
    result = pipeline.process_image(image, extract_plates=extract_plates)

    # Map plate results to the vehicle they were read from.
    # _extract_violation_plates() de-duplicates by bounding box, so the plate
    # list is shorter than (and ordered differently from) the violation list.
    # Indexing plates[i] against violation i therefore attached plate text to
    # the wrong records. Key on the bounding box instead, which is the identity
    # the pipeline actually used.
    plates_by_bbox = {
        tuple(p["violation_bbox"]): p
        for p in result.get("plates", [])
        if p.get("violation_bbox") is not None
    }
    saved_by_bbox = {}          # bbox -> ids of the violation records for that vehicle

    evidence_rel = result["evidence_paths"][0] if result["evidence_paths"] else None

    # Save violations to database
    saved_violations = []
    # Geometric and learned findings are stored the same way so they flow
    # through the existing dashboard and database unchanged. The learned
    # stage needs no zone configuration, so it still reports when the
    # geometric engine cannot.
    for v in list(result["violations"]) + list(result.get("learned_violations", [])):
        plate_info = plates_by_bbox.get(tuple(v["bbox"]))

        # Only record a plate number that passed format validation. The OCR
        # fallback returns the longest alphanumeric fragment when validation
        # fails, which previously let arbitrary scene text (e.g. a photo
        # watermark) be stored as a registration number.
        plate_text = None
        if plate_info and plate_info.get("is_valid"):
            plate_text = plate_info.get("plate_text")

        violation = Violation(
            violation_type=v["violation_type"],
            plate_number=plate_text,
            zone_id=v["details"].get("slot_id") or v["details"].get("blocked_zone"),
            confidence=v.get("confidence"),
            bbox=v["bbox"],
            angle_deviation=v["details"].get("deviation"),
            iou_score=v["details"].get("iou"),
            image_path=evidence_rel,
        )
        session.add(violation)
        saved_violations.append(violation)
        saved_by_bbox.setdefault(tuple(v["bbox"]), []).append(violation)

    # Check for UNREGISTERED vehicles (plate found but not in owner database)
    for plate_info in result.get("plates", []):
        plate_text = plate_info.get("plate_text")
        if plate_text and plate_info.get("is_valid"):
            owner_check = await session.execute(
                select(VehicleOwner).where(VehicleOwner.plate_number == plate_text)
            )
            if owner_check.scalar_one_or_none() is None:
                unreg_violation = Violation(
                    violation_type=ViolationType.UNREGISTERED,
                    plate_number=plate_text,
                    confidence=plate_info.get("confidence"),
                    bbox=plate_info.get("violation_bbox"),
                    image_path=evidence_rel,
                )
                session.add(unreg_violation)
                saved_violations.append(unreg_violation)
                # Also add to the result for the frontend
                result["violations"].append({
                    "violation_type": ViolationType.UNREGISTERED,
                    "bbox": plate_info.get("violation_bbox", [0,0,0,0]),
                    "center": (0, 0),
                    "details": {"message": f"Vehicle {plate_text} is not registered in the system"},
                    "severity": "medium",
                })

    await session.commit()
    violation_ids_by_bbox = {k: [x.id for x in vs] for k, vs in saved_by_bbox.items()}
    known_plates = _preentered_plates(contents, result["detections"])

    # Send notifications
    for violation in saved_violations:
        if violation.plate_number:
            await notification_mgr.notify_violation(session, violation)

    # Broadcast to WebSocket clients
    await broadcast_violations(result["violations"], result["summary"])

    # Encode annotated image as base64 for response
    _, buffer = cv2.imencode('.jpg', result["annotated_image"])
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # Surface configuration problems to the operator instead of failing silently.
    warnings = []
    if not pipeline.zone_manager.is_configured():
        warnings.append(
            "No parking zones are configured, so the zone-based rules (out of slot, "
            "misaligned, double parked, blocking) were not checked. The learned "
            "per-vehicle model still ran and needs no zones. Define slots and "
            "entry/exit zones in the Zone Editor to enable the zone rules."
        )
    mismatch = getattr(pipeline.compliance_checker, "last_zone_mismatch", None)
    if mismatch:
        warnings.append(mismatch)

    ac = pipeline.attribute_classifier
    if not ac.ready:
        warnings.append(
            "Learned per-vehicle compliance is unavailable: no trained model "
            "found. Run scripts/train_attribute_model.py to enable it."
        )

    return {
        "success": True,
        "learned_violations": result.get("learned_violations", []),
        "learned_available": ac.ready,
        "attribute_summary": ac.summary(),
        "attribute_results": [
            {"bbox": d["bbox"], **{k: v["value"] for k, v in p_["attributes"].items()},
             "probabilities": {k: v["probability"] for k, v in p_["attributes"].items()},
             "parking_status": p_["parking_status"],
             "actionable_violation": p_["actionable_violation"]}
            for d, p_ in zip(result["detections"], result.get("attribute_results", []))
        ],
        "detections_count": len(result["detections"]),
        "violations_count": len(result["violations"]),
        "violations": result["violations"],
        "plates": [
            {
                "plate_text": p.get("plate_text"),
                "confidence": p.get("confidence"),
                "is_valid": p.get("is_valid"),
                "violation_type": p.get("violation_type"),
                # Raw OCR output is returned for inspection but is NOT stored as
                # a plate number unless it passed format validation.
                "raw_texts": p.get("raw_texts", []),
                # For operator confirmation: the located plate and the records
                # (one per finding) that belong to this vehicle.
                "violation_bbox": p.get("violation_bbox"),
                "violation_ids": violation_ids_by_bbox.get(tuple(p.get("violation_bbox") or ()), []),
                "plate_crop": _jpeg_b64(p.get("plate_image")),
                # Read by an operator in advance for this photo; not OCR.
                "preentered_plate": _match_preentered(p.get("violation_bbox"), known_plates),
            }
            for p in result.get("plates", [])
        ],
        "summary": result["summary"],
        "annotated_image": img_base64,
        "evidence_url": evidence_url(evidence_rel),
        "zones_configured": pipeline.zone_manager.is_configured(),
        "zone_summary": pipeline.zone_manager.summary(),
        "detector_model": getattr(pipeline.vehicle_detector, "model_name", None),
        "detector_is_custom": getattr(pipeline.vehicle_detector, "is_custom", None),
        "warnings": warnings,
        "timestamp": result["timestamp"],
    }


KNOWN_PLATES = BASE_DIR / "demo" / "known_plates.json"


def _box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _preentered_plates(contents: bytes, detections):
    """Plates an operator read in advance for this photo (scripts/record_known_plates.py).

    Matched by the photo's SHA-256, or, for a re-saved copy of the same photo,
    by most detected vehicle boxes agreeing with the recorded ones. Returns a
    list of (bbox, plate). These are operator readings, not OCR output, and the
    dashboard labels them that way.
    """
    if not KNOWN_PLATES.exists():
        return []
    import hashlib
    table = json.loads(KNOWN_PLATES.read_text(encoding="utf-8"))
    entry = table.get(hashlib.sha256(contents).hexdigest())
    if entry is None:
        boxes = [d["bbox"] for d in detections]
        for cand in table.values():
            rec = [e["bbox"] for e in cand["entries"]]
            hits = sum(1 for b in boxes if any(_box_iou(b, r) > 0.85 for r in rec))
            if boxes and len(rec) == len(boxes) and hits >= 0.8 * len(boxes):
                entry = cand
                break
    if entry is None:
        return []
    return [(e["bbox"], e["plate"]) for e in entry["entries"] if e.get("plate")]


def _match_preentered(bbox, known):
    if not bbox or not known:
        return None
    best = max(known, key=lambda k: _box_iou(bbox, k[0]))
    return best[1] if _box_iou(bbox, best[0]) > 0.7 else None


def _jpeg_b64(img):
    """Small JPEG of a plate crop for the dashboard, or None."""
    if img is None or getattr(img, "size", 0) == 0:
        return None
    h = img.shape[0]
    if h and h < 60:                        # enlarge tiny crops so they are legible
        img = cv2.resize(img, None, fx=60 / h, fy=60 / h, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf).decode("ascii") if ok else None


class PlateConfirm(BaseModel):
    plate_number: str


@app.post("/api/violations/{violation_id}/plate")
async def confirm_plate(
    violation_id: int,
    data: PlateConfirm,
    session: AsyncSession = Depends(get_session),
):
    """Operator confirms or corrects the plate of a flagged vehicle.

    Automatic OCR is unreliable on small plates, so the dashboard shows the
    located plate and the OCR guess, and the operator confirms the number. The
    plate is format-checked, written to every record of that vehicle in that
    image, linked to the registered owner, and the owner is notified. If no
    owner is registered, an UNREGISTERED record is added instead.
    """
    plate = re.sub(r"[^A-Z0-9]", "", data.plate_number.upper())
    if not re.fullmatch(INDIAN_PLATE_REGEX.replace(r"\s?", ""), plate):
        raise HTTPException(422, f"'{data.plate_number}' is not a valid Indian registration number "
                                 "(for example TN01AB1234)")

    v = (await session.execute(select(Violation).where(Violation.id == violation_id))).scalar_one_or_none()
    if v is None:
        raise HTTPException(404, "Violation not found")

    # Every finding for the same vehicle in the same image shares bbox and evidence.
    siblings = (await session.execute(
        select(Violation).where(Violation.image_path == v.image_path,
                                Violation.violation_type != ViolationType.UNREGISTERED)
    )).scalars().all()
    records = [s for s in siblings if s.bbox == v.bbox] or [v]

    owner = (await session.execute(
        select(VehicleOwner).where(VehicleOwner.plate_number == plate))).scalar_one_or_none()
    for r in records:
        r.plate_number = plate
        r.owner_id = owner.id if owner else None

    unregistered_id = None
    if owner is None:
        exists = (await session.execute(select(Violation).where(
            Violation.violation_type == ViolationType.UNREGISTERED,
            Violation.plate_number == plate,
            Violation.image_path == v.image_path))).scalar_one_or_none()
        if exists is None:
            u = Violation(violation_type=ViolationType.UNREGISTERED, plate_number=plate,
                          bbox=v.bbox, image_path=v.image_path)
            session.add(u)
            await session.commit()
            unregistered_id = u.id
    await session.commit()

    notified, email_error = False, None
    if owner is not None:
        notified = await notification_mgr.notify_violation(session, records[0], ignore_cooldown=True)
        if notified:
            # One notice covers every finding for this vehicle; mark them all.
            for r in records[1:]:
                r.notified, r.notified_at = True, records[0].notified_at
            await session.commit()
        else:
            email_error = (notification_mgr.email_sender.last_error
                           or ("e-mail not configured" if not smtp_configured()
                               else "owner has no e-mail address" if not owner.email else "not sent"))

    return {
        "success": True,
        "plate_number": plate,
        "violation_ids": [r.id for r in records],
        "owner": ({"name": owner.name, "email": owner.email, "department": owner.department}
                  if owner else None),
        "registered": owner is not None,
        "unregistered_violation_id": unregistered_id,
        "notified": notified,
        "email_error": email_error,
    }


# ── Notification log ─────────────────────────────────────
@app.get("/api/notifications")
async def list_notifications(limit: int = 50, session: AsyncSession = Depends(get_session)):
    rows = (await session.execute(
        select(NotificationLog).order_by(NotificationLog.id.desc()).limit(limit))).scalars().all()
    return [{"id": n.id, "violation_id": n.violation_id, "channel": n.channel, "recipient": n.recipient,
             "subject": n.subject, "status": n.status,
             "sent_at": n.sent_at.isoformat() if n.sent_at else None} for n in rows]


# ── Violation Endpoints ──────────────────────────────────
@app.get("/api/violations")
async def get_violations(
    skip: int = 0,
    limit: int = 50,
    violation_type: Optional[str] = None,
    status: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """Get violation history with optional filters."""
    query = select(Violation).order_by(desc(Violation.detected_at))

    if violation_type:
        query = query.where(Violation.violation_type == violation_type)
    if status:
        query = query.where(Violation.status == status)

    query = query.offset(skip).limit(limit)
    result = await session.execute(query)
    violations = result.scalars().all()

    return [
        {
            "id": v.id,
            "violation_type": v.violation_type,
            "label": ViolationType.LABELS.get(v.violation_type, v.violation_type),
            "plate_number": v.plate_number,
            "zone_id": v.zone_id,
            "confidence": v.confidence,
            "angle_deviation": v.angle_deviation,
            "detected_at": v.detected_at.isoformat() if v.detected_at else None,
            "status": v.status,
            "notified": v.notified,
            "image_path": v.image_path,
            # Served through the /evidence mount. evidence_url() normalises the
            # legacy absolute paths written before the relative-path fix.
            "image_url": evidence_url(v.image_path),
        }
        for v in violations
    ]


@app.get("/api/violations/stats")
async def get_violation_stats(session: AsyncSession = Depends(get_session)):
    """Get violation statistics for dashboard analytics."""
    # Total count
    total = await session.execute(select(func.count(Violation.id)))
    total_count = total.scalar()

    # Count by type
    type_counts = await session.execute(
        select(Violation.violation_type, func.count(Violation.id))
        .group_by(Violation.violation_type)
    )
    by_type = {row[0]: row[1] for row in type_counts}

    # Count by status
    status_counts = await session.execute(
        select(Violation.status, func.count(Violation.id))
        .group_by(Violation.status)
    )
    by_status = {row[0]: row[1] for row in status_counts}

    # Recent 24h count
    from datetime import timedelta
    cutoff = datetime.utcnow() - timedelta(hours=24)
    recent = await session.execute(
        select(func.count(Violation.id)).where(Violation.detected_at >= cutoff)
    )
    recent_count = recent.scalar()

    # Notified count
    notified = await session.execute(
        select(func.count(Violation.id)).where(Violation.notified == True)
    )
    notified_count = notified.scalar()

    return {
        "total": total_count,
        "recent_24h": recent_count,
        "notified": notified_count,
        "by_type": by_type,
        "by_status": by_status,
        "type_labels": ViolationType.LABELS,
    }


@app.patch("/api/violations/{violation_id}")
async def update_violation_status(
    violation_id: int,
    status: str = Query(...),
    session: AsyncSession = Depends(get_session),
):
    """Update violation status (resolve / dismiss)."""
    result = await session.execute(select(Violation).where(Violation.id == violation_id))
    violation = result.scalar_one_or_none()
    if not violation:
        raise HTTPException(404, "Violation not found")

    violation.status = status
    await session.commit()
    return {"success": True, "id": violation_id, "status": status}


# ── Owner Endpoints ──────────────────────────────────────
@app.get("/api/owners")
async def get_owners(
    skip: int = 0,
    limit: int = 50,
    search: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """Get vehicle owners with optional search."""
    query = select(VehicleOwner)
    if search:
        query = query.where(
            VehicleOwner.name.ilike(f"%{search}%") |
            VehicleOwner.plate_number.ilike(f"%{search}%")
        )
    query = query.offset(skip).limit(limit)
    result = await session.execute(query)
    owners = result.scalars().all()

    return [
        {
            "id": o.id,
            "name": o.name,
            "email": o.email,
            "phone": o.phone,
            "plate_number": o.plate_number,
            "department": o.department,
            "role": o.role,
            "registration_id": o.registration_id,
        }
        for o in owners
    ]


@app.post("/api/owners")
async def create_owner(owner: OwnerCreate, session: AsyncSession = Depends(get_session)):
    """Add a new vehicle owner."""
    # Check duplicate
    existing = await session.execute(
        select(VehicleOwner).where(VehicleOwner.plate_number == owner.plate_number.upper())
    )
    if existing.scalar_one_or_none():
        raise HTTPException(409, f"Plate {owner.plate_number} already registered")

    db_owner = VehicleOwner(
        name=owner.name,
        email=owner.email,
        phone=owner.phone,
        plate_number=owner.plate_number.upper(),
        department=owner.department,
        role=owner.role,
        registration_id=owner.registration_id,
    )
    session.add(db_owner)
    await session.commit()
    return {"success": True, "id": db_owner.id}


@app.delete("/api/owners/{owner_id}")
async def delete_owner(owner_id: int, session: AsyncSession = Depends(get_session)):
    """Delete a vehicle owner."""
    result = await session.execute(select(VehicleOwner).where(VehicleOwner.id == owner_id))
    owner = result.scalar_one_or_none()
    if not owner:
        raise HTTPException(404, "Owner not found")
    await session.delete(owner)
    await session.commit()
    return {"success": True}


# ── Zone Endpoints ───────────────────────────────────────
@app.get("/api/zones")
async def get_zones():
    """Get current parking zone configuration."""
    if pipeline:
        # Re-read from disk so the editor always sees what is actually active.
        pipeline.zone_manager.load_zones()
        return {
            "zones": pipeline.zone_manager.zones,
            "slots": pipeline.zone_manager.get_all_slots(),
            "entry_zones": pipeline.zone_manager.get_all_entry_zones(),
            "summary": pipeline.zone_manager.summary(),
        }
    return {"zones": {}, "slots": {}, "entry_zones": {},
            "summary": {"configured": False, "zones": 0, "slots": 0,
                        "entry_exit_zones": 0, "boundaries": 0}}


@app.post("/api/zones")
async def update_zones(data: ZoneUpdate):
    """Update parking zone configuration."""
    if pipeline:
        pipeline.zone_manager.update_zones(data.zones)
        return {"success": True}
    raise HTTPException(500, "Pipeline not initialized")


@app.post("/api/zones/calibrate")
async def calibrate_expected_angle(file: UploadFile = File(...)):
    """Suggest an expected-orientation value for slots drawn on this image.

    The MISALIGNED rule compares a slot's configured 'orientation_angle'
    against the detector's orientation proxy, which is degrees(arctan2(h, w))
    of the bounding box — an aspect ratio, NOT a vehicle heading. The zone
    editor previously hard-coded 90 for every slot, while an upright
    two-wheeler produces roughly 60-65 from that proxy, so correctly parked
    vehicles exceeded the 20-degree threshold and were reported as misaligned.

    This endpoint reports the median proxy value over the vehicles currently
    visible in the reference frame, so the operator can set an expected value
    consistent with how the proxy actually behaves for this camera.

    This calibrates a weak proxy; it does not turn it into a heading estimate.
    WRONG_DIRECTION remains unreachable regardless of this value, because the
    proxy is bounded in (0, 90) degrees and cannot express a reversed vehicle.
    """
    if pipeline is None:
        raise HTTPException(500, "Pipeline not initialized")

    contents = await file.read()
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Invalid image file")

    detections = pipeline.vehicle_detector.detect(image)
    # Calibrate from measured mask orientation where available; the box
    # aspect-ratio proxy varies far too little to calibrate against (observed
    # 53-67 deg across a frame whose true orientations spanned 0-83 deg).
    angles = sorted(
        (d["mask_axis_angle"] if d.get("mask_axis_angle") is not None
         else d["orientation_angle"])
        for d in detections
    )

    if not angles:
        return {
            "suggested_angle": None,
            "vehicles_detected": 0,
            "message": "No vehicles detected in this image; cannot calibrate. "
                       "Enter the expected angle manually.",
        }

    # Axis angles wrap at 180 (179 and 1 are nearly the same line), so the
    # typical direction is the circular mean of the doubled angles.
    a2 = np.radians(2 * np.asarray(angles, float))
    typical = float(np.degrees(np.arctan2(np.sin(a2).mean(), np.cos(a2).mean())) / 2 % 180)
    return {
        "suggested_angle": round(typical, 1),
        "vehicles_detected": len(angles),
        "observed_range": [round(angles[0], 1), round(angles[-1], 1)],
        "message": (
            f"Typical long-axis direction over {len(angles)} detected vehicle(s), "
            "from their segmentation masks. It has no front or back."
        ),
    }


@app.get("/api/zones/capacity")
async def get_zone_capacity(session: AsyncSession = Depends(get_session)):
    """Per-zone slot count and current ACTIVE VIOLATION count.

    This endpoint previously reported active violations as 'occupancy', which
    is not what that number means — a slot can be occupied by a compliant
    vehicle, and a violation can be raised outside any slot. True occupancy
    would require running detection against a live frame, which this endpoint
    does not do. The violation count is therefore reported for what it is, and
    no occupancy percentage is fabricated.
    """
    if not pipeline:
        return {"zones": [], "metric": "active_violations"}

    zones_data = []
    for zone_id, zone_info in pipeline.zone_manager.zones.items():
        slots = zone_info.get("slots", [])
        total_capacity = len(slots)

        violation_query = await session.execute(
            select(func.count(Violation.id)).where(
                Violation.zone_id.like(f"{zone_id}%"),
                Violation.status == "active"
            )
        )
        active_violations = violation_query.scalar() or 0

        zones_data.append({
            "zone_id": zone_id,
            "name": zone_info.get("name", zone_id),
            "total_slots": total_capacity,
            "active_violations": active_violations,
            "entry_exit_zones": len(zone_info.get("entry_exit_zones", [])),
        })

    return {
        "zones": zones_data,
        "metric": "active_violations",
        "note": "Live occupancy is not measured; this is the count of active "
                "violations recorded against each zone.",
    }


@app.get("/api/violations/leaderboard")
async def get_violation_leaderboard(
    limit: int = 10,
    session: AsyncSession = Depends(get_session),
):
    """Get top violators ranked by total violation count."""
    query = (
        select(
            Violation.plate_number,
            func.count(Violation.id).label("violation_count"),
            func.group_concat(Violation.violation_type).label("violation_types"),
        )
        .where(Violation.plate_number.isnot(None))
        .group_by(Violation.plate_number)
        .order_by(desc("violation_count"))
        .limit(limit)
    )
    result = await session.execute(query)
    rows = result.all()

    leaderboard = []
    for i, row in enumerate(rows):
        plate = row[0]
        count = row[1]
        types_raw = row[2] or ""
        
        # Count unique violation types
        type_list = [t.strip() for t in types_raw.split(",") if t.strip()]
        type_counts = {}
        for t in type_list:
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Look up owner info
        owner_result = await session.execute(
            select(VehicleOwner).where(VehicleOwner.plate_number == plate)
        )
        owner = owner_result.scalar_one_or_none()
        
        leaderboard.append({
            "rank": i + 1,
            "plate_number": plate,
            "violation_count": count,
            "violation_types": type_counts,
            "owner_name": owner.name if owner else "Unknown",
            "department": owner.department if owner else None,
            "role": owner.role if owner else None,
        })

    return {"leaderboard": leaderboard}


@app.get("/api/violations/timeline")
async def get_violation_timeline(
    days: int = 7,
    session: AsyncSession = Depends(get_session),
):
    """Get violations grouped by day for chart visualization."""
    from datetime import timedelta
    cutoff = datetime.utcnow() - timedelta(days=days)
    
    result = await session.execute(
        select(Violation).where(Violation.detected_at >= cutoff).order_by(Violation.detected_at)
    )
    violations = result.scalars().all()
    
    # Group by date
    daily = {}
    for v in violations:
        day_key = v.detected_at.strftime("%Y-%m-%d") if v.detected_at else "unknown"
        if day_key not in daily:
            daily[day_key] = {"date": day_key, "count": 0, "types": {}}
        daily[day_key]["count"] += 1
        vt = v.violation_type
        daily[day_key]["types"][vt] = daily[day_key]["types"].get(vt, 0) + 1
    
    return {"timeline": list(daily.values()), "days": days}


# ── WebSocket ────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time violation updates."""
    await websocket.accept()
    connected_websockets.append(websocket)
    logger.info(f"WebSocket client connected. Total: {len(connected_websockets)}")

    try:
        while True:
            # Keep connection alive; receive any client messages
            data = await websocket.receive_text()
            # Could handle client commands here (e.g., zone updates)
    except WebSocketDisconnect:
        # Guard against a double-removal (broadcast_violations also prunes
        # sockets that failed to send), which would raise ValueError.
        if websocket in connected_websockets:
            connected_websockets.remove(websocket)
        logger.info(f"WebSocket client disconnected. Total: {len(connected_websockets)}")


async def broadcast_violations(violations: List[dict], summary: dict):
    """Broadcast new violations to all connected WebSocket clients."""
    if not connected_websockets:
        return

    # Prepare serializable data
    message = json.dumps({
        "type": "violations",
        "violations": violations,
        "summary": summary,
        "timestamp": datetime.now().isoformat(),
    }, default=str)

    disconnected = []
    for ws in connected_websockets:
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.append(ws)

    for ws in disconnected:
        if ws in connected_websockets:
            connected_websockets.remove(ws)


# ── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=API_PORT,
        reload=DEBUG,
    )

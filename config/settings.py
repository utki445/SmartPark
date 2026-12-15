"""
Smart Park — Global Configuration
Loads settings from .env file with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# ── Paths ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = DATA_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
VIOLATIONS_DIR = UPLOADS_DIR / "violations"
ZONES_CONFIG = BASE_DIR / "config" / "parking_zones.json"

# Create directories if they don't exist
for d in [RAW_DIR, MODELS_DIR, UPLOADS_DIR, VIOLATIONS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ── Evidence Path Helpers ─────────────────────────────
# Evidence images are stored in the database as paths RELATIVE to VIOLATIONS_DIR
# (e.g. "20260906_223000/full_frame.jpg") so that the same record works on any
# machine and can be served directly from the /evidence static mount.
#
# Records written before this change contain absolute Windows paths. Both
# helpers below accept either form, so old rows keep working.

def evidence_relpath(path) -> str:
    """Normalise any stored/absolute evidence path to a POSIX path relative to
    VIOLATIONS_DIR. Returns the input unchanged if it lies outside that root."""
    if not path:
        return ""
    p = Path(str(path))
    try:
        return p.resolve().relative_to(VIOLATIONS_DIR.resolve()).as_posix()
    except (ValueError, OSError):
        # Already relative, or points somewhere outside the evidence root.
        return p.as_posix().lstrip("/")


def evidence_fs_path(stored):
    """Resolve a stored evidence path to an absolute filesystem path.
    Used when the file itself must be opened (e.g. email attachment)."""
    if not stored:
        return None
    p = Path(str(stored))
    if p.is_absolute():
        return p
    return VIOLATIONS_DIR / p


def evidence_url(stored):
    """Build the URL that serves a stored evidence image via the /evidence mount.
    Returns None when there is nothing servable at that location."""
    if not stored:
        return None
    # A path that is absolute and outside the evidence root cannot be served by
    # the static mount, so report no URL rather than emitting a broken one.
    if Path(str(stored)).is_absolute():
        try:
            Path(str(stored)).resolve().relative_to(VIOLATIONS_DIR.resolve())
        except (ValueError, OSError):
            return None
    rel = evidence_relpath(stored)
    return f"/evidence/{rel}" if rel else None

# ── Model Weights ─────────────────────────────────────
# Custom fine-tuned weights are resolved by convention from MODELS_DIR.
# If a file is missing, the corresponding detector falls back to stock COCO
# weights and logs a warning (see detection/vehicle_detector.py).
VEHICLE_MODEL_PATH = MODELS_DIR / "vehicle_detector.pt"
PLATE_MODEL_PATH = MODELS_DIR / "plate_detector.pt"

# Stock fallbacks, used only when the custom weights above are absent.
#
# A SEGMENTATION checkpoint is served, not a plain detector, because the mask
# supplies a real orientation and an axis-aligned box cannot. Measured over
# the 1,114 annotated instances with five folds grouped by image
# (data/cvat/seg_orientation.json, yolov8s-seg):
#
#     orientation source        angle   position  clutter
#     box aspect-ratio proxy    0.519    0.773     0.580
#     mask long axis            0.595    0.789     0.600
#
# The mask figure independently reproduces the 0.593 obtained from the
# annotated polygons, so ~0.59 is the real ceiling for angle_status and the
# box proxy was giving up about 0.08 of it.
#
# WHY yolov8s-seg AND NOT yolov8n-seg: scripts/annotation_provenance.py
# establishes that this dataset's geometry was produced by CVAT
# auto-annotation running yolov8n-seg.pt. That checkpoint recovers all 1,114
# instances at mean IoU 0.929 while its siblings manage ~0.75, so scoring it
# here would be scoring a model against its own output. It is excluded on
# those grounds and yolov8s-seg, an independent model, is served instead.
#
# Detection scores on this set measure AGREEMENT WITH THE AUTO-ANNOTATION
# TOOL, not accuracy against independent ground truth:
#
#     yolov8m.pt      P 0.741  R 0.778  F1 0.759
#     yolov8n.pt      P 0.800  R 0.804  F1 0.802
#     yolov8s-seg.pt  P 0.753  R 0.806  F1 0.779
#
# The attribute labels are human judgements and remain valid, so the attribute
# figures above are not affected by that circularity.
FALLBACK_VEHICLE_MODEL = os.getenv("STOCK_VEHICLE_MODEL", "yolov8s-seg.pt").strip()
FALLBACK_PLATE_MODEL = "yolov8n.pt"

# Which two-wheeler detector to serve. Accepted values:
#   "custom" - use VEHICLE_MODEL_PATH (the fine-tuned single-class model)
#   "stock"  - use FALLBACK_VEHICLE_MODEL and filter COCO two-wheeler classes
#   <path>   - an explicit path to any Ultralytics .pt file
#
# This is exposed as configuration because the two models behave very
# differently on the sample frames retained in uploads/. Measured on those
# frames at conf=0.5, the fine-tuned model returned 0-2 detections while stock
# YOLOv8m returned 3-7 on the same inputs, despite the fine-tuned model's own
# validation mAP@0.5 of 0.979. NOTE: every retained sample is an ANNOTATED
# output frame (boxes and labels already drawn on it), so that comparison is
# indicative only and is not a clean benchmark. Re-run it on original
# unannotated photographs before drawing any conclusion.
# Default "stock": the served configuration, and the one the learned
# attribute stage was trained against.
VEHICLE_MODEL = os.getenv("VEHICLE_MODEL", "stock").strip()

# ── Database ──────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{BASE_DIR / 'smart_park.db'}")

# ── Detection Thresholds ──────────────────────────────
# 0.25, not 0.5. The learned attribute stage is fitted on boxes produced at
# this threshold, so serving a different one would feed the classifier a box
# distribution it was never fitted on. It is also the measured optimum:
# recall at 0.5 is only 0.674 against 0.804 at 0.25 (detector_sweep.json).
# AttributeClassifier re-checks this pairing at load time and warns if the
# two drift apart again.
VEHICLE_CONFIDENCE = float(os.getenv("VEHICLE_CONFIDENCE_THRESHOLD", "0.25"))
PLATE_CONFIDENCE = float(os.getenv("PLATE_CONFIDENCE_THRESHOLD", "0.4"))

# ── Compliance Thresholds ─────────────────────────────
# Tolerance policy.
#
# Real two-wheeler parking is not tidy. Vehicles routinely sit slightly over a
# painted line, overhang a bay, or straddle a corner while still being parked
# perfectly acceptably. An enforcement system that flags every such vehicle is
# useless, because an operator cannot act on a list where almost everything is
# a violation.
#
# The rules below therefore only report a vehicle when it is CLEARLY wrong:
#   - essentially outside every bay, not merely overlapping a line;
#   - grossly misaligned, not slightly angled;
#   - substantially merged with another vehicle.
# Anything in between is treated as acceptable and is not reported.
#
# Containment is measured as area(vehicle_box ∩ slot) / area(vehicle_box):
# "how much of this vehicle is inside that bay". This is used instead of IoU,
# because IoU also penalises a bay being larger than the vehicle, which says
# nothing about whether the vehicle is parked correctly.

# At or above this, the vehicle counts as occupying the slot.
SLOT_CONTAINMENT_MIN = float(os.getenv("SLOT_CONTAINMENT_MIN", "0.35"))

# Below this, the vehicle is treated as genuinely outside every bay and is
# reported as OUT_OF_SLOT. Between the two values the vehicle is partially over
# a line, which is tolerated and NOT reported.
OUT_OF_SLOT_MAX = float(os.getenv("OUT_OF_SLOT_MAX", "0.15"))

# Gross misalignment only. See the warning on ENABLE_ANGLE_RULES below.
ALIGNMENT_ANGLE_THRESHOLD = float(os.getenv("ALIGNMENT_ANGLE_THRESHOLD", "35"))  # degrees

# Two vehicle boxes overlapping by at least this IoU are treated as merged
# ("smashed into each other" / double parked on top of one another). Densely
# but correctly parked rows do overlap somewhat, so this is deliberately high.
VEHICLE_OVERLAP_IOU = float(os.getenv("VEHICLE_OVERLAP_IOU", "0.40"))

# A slot only counts as a single-vehicle BAY if its area is at most this
# multiple of a typical vehicle's bounding box in the same frame.
#
# The DOUBLE_PARKED rule reports extra occupants of one bay. If the operator
# traces a single large polygon over a whole parking row instead of one polygon
# per bay, every vehicle in the row lands in that one "slot" and all but the
# first were reported as double parked. Above this ratio the polygon is treated
# as a parking REGION rather than a bay, and the rule is skipped for it.
# Genuine merging between vehicles is still caught by VEHICLE_OVERLAP_IOU,
# which does not depend on zone geometry at all.
#
# 4.0 was chosen from measurement, not taste: a bay drawn generously around a
# single two-wheeler and holding two squeezed-in bikes measured 2.6x, while a
# polygon traced over a whole parking row measured 7.4x. A tighter value
# suppressed the genuine double-parking case as well.
BAY_MAX_AREA_RATIO = float(os.getenv("BAY_MAX_AREA_RATIO", "4.0"))

# Independent of area: a polygon holding at least this many vehicles is a
# region, not a bay. A bay realistically holds one vehicle, or two when
# someone squeezes in. This catches a large region whose area ratio happens to
# look bay-like because the vehicles in it are detected small.
BAY_MAX_OCCUPANTS = int(os.getenv("BAY_MAX_OCCUPANTS", "3"))

# Sanity guard. If this fraction or more of the detected vehicles come out as
# OUT_OF_SLOT, the zone geometry almost certainly does not match the image
# being analysed (wrong camera view, moved camera, zones drawn on a different
# frame). Reporting dozens of violations in that situation is noise, so the
# engine suppresses them and reports a configuration warning instead.
# Set ZONE_MISMATCH_GUARD=false to disable.
ZONE_MISMATCH_RATIO = float(os.getenv("ZONE_MISMATCH_RATIO", "0.8"))
ZONE_MISMATCH_MIN_VEHICLES = int(os.getenv("ZONE_MISMATCH_MIN_VEHICLES", "3"))
ZONE_MISMATCH_GUARD = os.getenv("ZONE_MISMATCH_GUARD", "true").lower() == "true"

# The MISALIGNED / WRONG_DIRECTION rules consume an orientation value that is
# derived from the bounding-box aspect ratio, NOT from a real vehicle heading
# (see detection/vehicle_detector.py::_estimate_orientation). Because an upright
# two-wheeler yields roughly 60-65 deg from that proxy while the zone editor
# writes an expected orientation of 90 deg, correctly parked vehicles are
# systematically reported as MISALIGNED.
#
# Default is "true", which preserves the original baseline behaviour unchanged.
# Set ENABLE_ANGLE_RULES=false in .env to suppress these two rules while the
# orientation estimate remains unvalidated. This does not change any other rule.
ENABLE_ANGLE_RULES = os.getenv("ENABLE_ANGLE_RULES", "true").lower() == "true"
IOU_THRESHOLD = 0.3          # Minimum IoU to consider vehicle "in slot"
BLOCKING_OVERLAP = 0.3       # Overlap with entry/exit zone to flag blocking
DOUBLE_PARK_IOU = 0.3        # IoU between two vehicles to flag double parking

# ── Overnight Monitoring ──────────────────────────────
OVERNIGHT_HOURS = float(os.getenv("OVERNIGHT_HOURS_THRESHOLD", "12"))
# For demo: fast-forward mode (in seconds instead of hours)
DEMO_OVERNIGHT_SECONDS = 30

# ── Email / SMTP ──────────────────────────────────────
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "Smart Park System")
# "starttls" for Gmail and similar; "none" for a local SMTP server such as
# scripts/local_mail_server.py, which needs neither encryption nor a login.
SMTP_SECURITY = os.getenv("SMTP_SECURITY", "starttls").strip().lower()
SMTP_FROM_ADDRESS = os.getenv("SMTP_FROM_ADDRESS", "") or SMTP_USER or "smartpark@localhost"


# Recipients whose address ends in ".local" (the demo owners) are delivered to
# this local server instead, so a demo can send one real Gmail notice while the
# rest go to the local inbox. Empty disables the routing.
LOCAL_SMTP_HOST = os.getenv("LOCAL_SMTP_HOST", "localhost")
LOCAL_SMTP_PORT = int(os.getenv("LOCAL_SMTP_PORT", "1025"))
# Shown as the location in notices.
PARKING_LOCATION = os.getenv("PARKING_LOCATION", "Campus two-wheeler parking")


def main_smtp_configured() -> bool:
    """True when the main SMTP server (e.g. Gmail) can be used."""
    if not SMTP_HOST:
        return False
    if SMTP_SECURITY == "none":
        return True                         # local server: no credentials needed
    return bool(SMTP_USER and SMTP_PASSWORD and "your_email" not in SMTP_USER
                and "your_" not in SMTP_PASSWORD)


def smtp_configured() -> bool:
    """True when notification e-mail can be sent to at least some recipients."""
    return main_smtp_configured() or bool(LOCAL_SMTP_HOST)

# ── FastAPI ───────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DEBUG = os.getenv("DEBUG", "true").lower() == "true"

# ── YOLO Classes (COCO) ──────────────────────────────
# Two-wheeler class IDs in COCO dataset
COCO_MOTORCYCLE_ID = 3   # 'motorcycle' in COCO
COCO_BICYCLE_ID = 1      # 'bicycle' in COCO
TWO_WHEELER_CLASSES = [COCO_MOTORCYCLE_ID, COCO_BICYCLE_ID]

# ── Indian Plate Regex ────────────────────────────────
# Relaxed regex to capture plates even if OCR adds noise at the start/end
INDIAN_PLATE_REGEX = r'[A-Z0-9]{1,3}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{4}'

# ── Violation Types ───────────────────────────────────
class ViolationType:
    OUT_OF_SLOT = "OUT_OF_SLOT"
    MISALIGNED = "MISALIGNED"
    WRONG_DIRECTION = "WRONG_DIRECTION"
    BLOCKING_ACCESS = "BLOCKING_ACCESS"
    DOUBLE_PARKED = "DOUBLE_PARKED"
    UNREGISTERED = "UNREGISTERED"
    OVERNIGHT = "OVERNIGHT"

    LABELS = {
        "OUT_OF_SLOT": "Parked Outside Designated Slot",
        "MISALIGNED": "Improperly Aligned (Tilted)",
        "WRONG_DIRECTION": "Facing Wrong Direction",
        "BLOCKING_ACCESS": "Blocking Entry/Exit",
        "DOUBLE_PARKED": "Double Parked / Merged With Another Vehicle",
        "UNREGISTERED": "Unregistered Vehicle",
        "OVERNIGHT": "Unauthorized Overnight Parking",
    }

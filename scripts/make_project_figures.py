"""
Smart Park — Project-I report figures that are not experiment results.

    docs/figures/fig1_gantt_review3.png   project schedule up to Review 3

Every bar is positioned from a date recorded in the project, not assumed:

    17 Aug   project scaffold created
    21-26 Aug  reference papers collected; literature survey document produced
    23 Aug   vehicle and plate detectors trained
    06 Sep   CVAT annotation of 100 images; integration fixes (commits 42c4fc5..4b14d48)
    07-09 Sep  attribute dataset pipeline, report figures, Review 2 (07 Sep)
    23 Sep   end-to-end evaluation; research manuscript (83a3283, b393be8)
    11 Oct   learned stage integrated; segmentation detector; system-level and
             controlled evaluation; first review response (32b3583..c8ac153)
    12 Oct   railway capture and annotation guidelines; agreement script (26d6283)
    20 Oct   seeded regeneration; dataset package; literature search; second
             review response (b786aed..41b72af)
    21-28 Oct  Review 3 report (this document); Review 3 on 28 Oct

Bars after the Review 3 date are PLANNED and drawn hatched. No activity is drawn
between 23 Sep and 11 Oct, because nothing was recorded in that period.

Usage:
    python scripts/make_project_figures.py
"""
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
DONE, PLAN = "#2c5f8a", "#e08a3c"

# (label, start, end, status)  status: done | planned
TASKS = [
    ("Problem identification and literature survey", date(2026, 8, 17), date(2026, 8, 26), "done"),
    ("Requirement analysis and system design", date(2026, 8, 17), date(2026, 8, 23), "done"),
    ("Detector training (vehicle and plate)", date(2026, 8, 23), date(2026, 8, 25), "done"),
    ("System modules, database and dashboard", date(2026, 8, 17), date(2026, 9, 6), "done"),
    ("Dataset collection and CVAT annotation", date(2026, 8, 23), date(2026, 9, 6), "done"),
    ("Per-vehicle attribute pipeline and probes", date(2026, 9, 7), date(2026, 9, 8), "done"),
    ("End-to-end evaluation and research manuscript", date(2026, 9, 23), date(2026, 9, 24), "done"),
    ("Learned stage integrated; segmentation detector", date(2026, 10, 11), date(2026, 10, 12), "done"),
    ("System-level and controlled evaluation", date(2026, 10, 11), date(2026, 10, 21), "done"),
    ("Annotation protocol, dataset package, literature search", date(2026, 10, 12), date(2026, 10, 21), "done"),
    ("Review 3 report", date(2026, 10, 21), date(2026, 10, 28), "done"),
    ("Railway-site capture and double annotation", date(2026, 10, 29), date(2026, 11, 20), "planned"),
    ("Revised experiments and journal submission", date(2026, 11, 20), date(2026, 12, 15), "planned"),
]
MILESTONES = [("Review 2", date(2026, 9, 7)), ("Review 3", date(2026, 10, 28))]


def gantt():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    for i, (label, s, e, st) in enumerate(TASKS):
        width = max((e - s).days, 1)
        ax.barh(i, width, left=mdates.date2num(s), height=0.55,
                color=DONE if st == "done" else "white", edgecolor=PLAN if st == "planned" else "black",
                hatch="///" if st == "planned" else None, linewidth=0.8)
    for name, d in MILESTONES:
        x = mdates.date2num(d)
        ax.axvline(x, color="#b03030", linestyle="--", linewidth=1)
        ax.text(x, -0.9, name, color="#b03030", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels([t[0] for t in TASKS], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_ylim(len(TASKS) - 0.4, -1.4)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlim(mdates.date2num(date(2026, 8, 14)), mdates.date2num(date(2026, 12, 18)))
    ax.xaxis.grid(True, linestyle=":", color="#bbbbbb")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("2026", fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=DONE, edgecolor="black", label="Completed (dated evidence)"),
                       Patch(facecolor="white", edgecolor=PLAN, hatch="///", label="Planned")],
              loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_gantt_review3.png", bbox_inches="tight")
    plt.close(fig)


# ── design diagrams (drawn from the code as of the Review 3 commit) ─────
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle  # noqa: E402

INK, PALE, TIER = "#222222", "#eef3f8", {"p": "#e8f0fa", "a": "#fdf1e4", "d": "#e9f5ea"}


def canvas(w=11, h=7.5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=INK, fs=8, bold=False, rounded=True, ls="-"):
    if rounded:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=1.0, ls=ls))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.0, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label=None, fs=6.8, dx=0, dy=0, style="-|>", ls="-", color=INK):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, lw=0.9, color=color, linestyle=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=fs, ha="center", va="center",
                style="italic", bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = canvas(11.5, 8.2)
    # tiers
    for y, h, k, name in ((80, 18, "p", "PRESENTATION TIER  (web dashboard: HTML, CSS, JavaScript, Chart.js)"),
                          (30, 47, "a", "APPLICATION TIER  (Python, FastAPI)"),
                          (1, 26, "d", "DATA TIER")):
        ax.add_patch(Rectangle((1, y), 98, h, fc=TIER[k], ec="#888888", lw=0.8, ls="--"))
        ax.text(2.5, y + h - 2.2, name, fontsize=8.5, fontweight="bold", color="#444444")
    pages = ["Dashboard", "Detect\nViolations", "Violation\nLog", "Zone Editor\n(+ Calibrate)", "Owner\nDatabase", "Analytics"]
    for i, t in enumerate(pages):
        box(ax, 3 + i * 16, 83, 14, 9, t, fs=7.5)
    ax.text(50, 81.2, "System status bar  ·  WebSocket live updates", ha="center", fontsize=7, color="#444444")
    box(ax, 25, 66, 50, 6, "FastAPI service: REST endpoints (/api/detect, /api/violations, /api/zones,\n"
                           "/api/owners, /api/system/status) and WebSocket /ws", fc="white", fs=7.5, bold=True)
    arrow(ax, 50, 80, 50, 72.2, "HTTP / WebSocket", dx=7)
    box(ax, 30, 56, 40, 5.5, "ParkingPipeline  (orchestrator, scripts/process_pipeline.py)", fs=7.5, bold=True)
    arrow(ax, 50, 66, 50, 61.7)
    mods = [("VehicleDetector\nYOLOv8s-seg\nboxes + masks", 3),
            ("ComplianceChecker\n+ ZoneManager\nrule-based, needs zones", 19.5),
            ("AttributeClassifier\nlearned, no zones\n(instance_features)", 36),
            ("PlateDetector\nYOLO plate + EasyOCR\nformat check", 52.5),
            ("Annotation and\nevidence writer", 69)]
    for t, x in mods:
        box(ax, x, 36, 14.5, 12, t, fc=PALE if "Attribute" in t else "white", fs=7)
        arrow(ax, 50, 56, x + 7.25, 48.3)
    box(ax, 84.5, 47, 13.5, 13, "Notification\nManager\n+ EmailSender\n(SMTP)", fs=7)
    arrow(ax, 75, 69, 91, 60.2, "after storing", dx=3, dy=2)
    ax.text(50, 32.5, "Plates are read only for rule-based violations; only the learned position attribute raises a violation.",
            ha="center", fontsize=6.8, style="italic", color="#444444")
    stores = [("SQLite (SQLAlchemy)\nowners, violations,\nnotification logs", 3), ("parking_zones.json\nzone configuration", 23),
              ("uploads/violations/\nevidence images", 43),
              ("Model weights (loaded at start-up)\nyolov8s-seg.pt, plate_detector.pt,\nattribute_classifier.pt", 63)]
    for t, x in stores:
        box(ax, x, 6, 18 if x < 63 else 34, 12, t, fs=7)
    # API <-> database, routed round the left edge so it crosses no module
    ax.plot([25, 2.2, 2.2], [69, 69, 24], color=INK, lw=0.9)
    arrow(ax, 2.2, 24, 8, 18.3)
    ax.text(2.8, 50, "violations,\nowners", fontsize=6.8, style="italic", rotation=90, va="center")
    arrow(ax, 27, 36, 32, 18.3, "zones", dx=-2)
    arrow(ax, 76.2, 36, 52, 18.3, "evidence", dx=3)
    save(fig, "fig_r3_architecture.png")


def entity(ax, x, y, w, h, t):
    box(ax, x, y, w, h, t, fc="#f2f2f2", rounded=False, fs=8, bold=True)


def process(ax, cx, cy, r, t, fs=7.6):
    ax.add_patch(Ellipse((cx, cy), 2 * r, 1.35 * r, fc="white", ec=INK, lw=1.0))
    ax.text(cx, cy, t, ha="center", va="center", fontsize=fs, linespacing=1.2)


def store(ax, x, y, w, t):
    ax.plot([x, x + w], [y + 4, y + 4], color=INK, lw=1.0)
    ax.plot([x, x + w], [y, y], color=INK, lw=1.0)
    ax.plot([x, x], [y, y + 4], color=INK, lw=1.0)
    ax.text(x + 1, y + 2, t, va="center", fontsize=7.4)


def dfd0():
    fig, ax = canvas(11, 6)
    process(ax, 50, 50, 15, "0\nSmart Park\nParking Compliance\nSystem", fs=9)
    entity(ax, 3, 42, 18, 16, "Parking\nOperator")
    entity(ax, 79, 42, 18, 16, "Vehicle\nOwner")
    arrow(ax, 21, 55, 35.3, 55, "parking image, zone layout,\nowner records, review decisions", dy=7)
    arrow(ax, 35.3, 45, 21, 45, "annotated image, per-vehicle attributes,\nviolation log, analytics, status", dy=-7)
    arrow(ax, 64.7, 50, 79, 50, "violation e-mail\nwith evidence", dy=6)
    save(fig, "fig_r3_dfd0.png")


def path(ax, pts, label=None, at=0, dx=0, dy=1.6, ls="-", fs=6.8):
    """Orthogonal connector through pts; arrowhead on the last segment."""
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=INK, lw=0.9, ls=ls)
    arrow(ax, *pts[-2], *pts[-1], ls=ls)
    if label:
        (x1, y1), (x2, y2) = pts[at], pts[at + 1]
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=fs, ha="center", va="center",
                style="italic", bbox=dict(fc="white", ec="none", pad=0.4))


def dfd1():
    fig, ax = canvas(13, 8.5)
    r = 6.2
    P = {1: (25, 80, "1\nReceive and\nvalidate image"), 2: (42, 80, "2\nDetect\ntwo-wheelers"),
         3: (59, 80, "3\nRule-based\ncompliance"), 5: (76, 80, "5\nRead number\nplate"),
         6: (76, 52, "6\nStore violations\nand evidence"), 4: (59, 52, "4\nLearned attribute\nclassification"),
         7: (90, 28, "7\nNotify\nowner"), 8: (25, 28, "8\nDisplay and\nmanage results"),
         9: (8, 50, "9\nConfigure zones,\nmanage owners")}
    for k, (x, y, t) in P.items():
        process(ax, x, y, r, t, fs=6.8)
    entity(ax, 1, 75, 12, 10, "Parking\nOperator")
    entity(ax, 84, 4, 14, 9, "Vehicle\nOwner")
    store(ax, 49, 93, 17, "D1  Zone configuration")
    store(ax, 33, 60, 16, "D5  Model weights")
    store(ax, 62, 30, 17, "D2  Violations, logs")
    store(ax, 77, 64, 15, "D3  Registered owners")
    store(ax, 86, 93, 13, "D4  Evidence")
    e = r * 0.675                                # ellipse half-height
    arrow(ax, 13, 80, 25 - r, 80, "image", dy=2)
    arrow(ax, 25 + r, 80, 42 - r, 80, "image\narray", dy=3)
    arrow(ax, 42 + r, 80, 59 - r, 80, "boxes", dy=2)
    arrow(ax, 59 + r, 80, 76 - r, 80, "rule\nviolations", dy=3)
    path(ax, [(57.5, 93), (57.5, 80 + e)], "zones", dx=3.5, dy=0)
    path(ax, [(41, 64), (41, 80 - e)], "weights", dx=4, dy=0)
    path(ax, [(42, 80 - e), (42, 52), (59 - r, 52)], "boxes, masks", at=1, dy=1.8)
    arrow(ax, 59 + r, 52, 76 - r, 52, "position\nviolations", dy=3)
    arrow(ax, 76, 80 - e, 76, 52 + e, "violations,\nplate text", dx=-5.5, dy=0)
    path(ax, [(76 + r, 52), (95, 52), (95, 93)], "evidence\nimage", at=1, dx=0, dy=8)
    path(ax, [(78.5, 64), (78.5, 52 + e)], "UNREGISTERED\ncheck", at=0, dx=6.5, dy=1)
    path(ax, [(76, 52 - e), (76, 34)], "records", dx=-4, dy=0)
    path(ax, [(76 + r * 0.7, 52 - e * 0.8), (86, 41), (86, 28 + e * 0.75)], "valid plate", at=0, dx=3, dy=1.5)
    path(ax, [(90, 64), (90, 28 + e)], "e-mail\naddress", dx=0, dy=-4)
    path(ax, [(90 - r * 0.5, 28 - e * 0.8), (84, 22), (73, 22), (73, 30)], "notification log", at=1, dy=-1.8)
    arrow(ax, 91, 28 - e, 91, 13, "e-mail", dx=3.5, dy=0)
    path(ax, [(62, 31), (25 + r, 31), (25 + r * 0.5, 28 + e)], None)
    ax.text(45, 33, "violation records", fontsize=6.8, style="italic", ha="center")
    path(ax, [(25 - r * 0.6, 28 + e * 0.8), (16, 40), (11, 75)], "results, analytics,\nstatus", at=1, dx=6.5, dy=0)
    path(ax, [(4, 75), (4, 50 + e)], "zone shapes, owner\nrecords, decisions", dx=-0.5, dy=-6, ls="--")
    path(ax, [(8 + r * 0.6, 50 + e * 0.8), (16.5, 62), (16.5, 97), (49, 97)], "zones", at=2, ls="--")
    path(ax, [(8, 50 - e), (8, 14), (99, 14), (99, 66), (92, 66)], "owners", at=1, ls="--")
    save(fig, "fig_r3_dfd1.png")


def _unused_old_dfd1():
    fig, ax = canvas(12, 9)
    entity(ax, 1, 82, 13, 9, "Parking\nOperator")
    entity(ax, 86, 6, 13, 9, "Vehicle\nOwner")
    P = {1: (27, 86, "1\nReceive and\nvalidate image"), 2: (52, 86, "2\nDetect\ntwo-wheelers"),
         3: (37, 63, "3\nRule-based\ncompliance"), 4: (67, 63, "4\nLearned attribute\nclassification"),
         5: (24, 41, "5\nRead number\nplate"), 6: (52, 38, "6\nStore violations\nand evidence"),
         7: (80, 32, "7\nNotify\nowner"), 8: (24, 13, "8\nDisplay and\nmanage results"),
         9: (52, 13, "9\nConfigure zones,\nmanage owners")}
    for k, (x, y, t) in P.items():
        process(ax, x, y, 8, t, fs=7)
    store(ax, 80, 84, 18, "D5  Model weights")
    store(ax, 3, 60, 17, "D1  Zone configuration")
    store(ax, 66, 46, 15, "D2  Violations, logs")
    store(ax, 82, 54, 16, "D3  Registered owners")
    store(ax, 36, 24, 15, "D4  Evidence images")
    arrow(ax, 14, 87, 19, 87, "image", dy=2.5)
    arrow(ax, 35, 86, 44, 86, "image array", dy=2.5)
    arrow(ax, 80, 86, 60, 86, "weights", dy=2.5)
    arrow(ax, 48, 81, 40, 68.4, "boxes", dx=-3)
    arrow(ax, 56, 81, 64, 68.4, "boxes, masks", dx=4)
    arrow(ax, 20, 62, 29, 63, "zones", dy=2.5)
    arrow(ax, 31, 58, 26, 46.4, "rule violations", dx=-6)
    arrow(ax, 41, 58, 49, 43.4, "rule violations", dx=6, dy=1)
    arrow(ax, 64, 58, 57, 43.4, "position violations,\nattributes", dx=6)
    arrow(ax, 32, 41, 44, 39, "plate text", dy=2.5)
    arrow(ax, 60, 39, 66, 47, "records", dx=-2, dy=2)
    arrow(ax, 82, 56, 59, 40.5, "UNREGISTERED\ncheck", dx=-3, dy=3, style="<|-")
    arrow(ax, 50, 33, 46, 28, "image", dx=-3)
    arrow(ax, 72, 46, 78, 37.4, "plate, evidence", dx=7)
    arrow(ax, 88, 54, 84, 37.4, "e-mail address", dx=7)
    arrow(ax, 84, 27.6, 90, 15, "e-mail", dx=4)
    arrow(ax, 66, 46.5, 30, 17.5, "violation records", dx=6, dy=4)
    arrow(ax, 16, 13, 8, 82, "results, analytics,\nstatus", dx=-5, style="-|>")
    arrow(ax, 7.5, 82, 46, 15, "zone shapes, owner\nrecords, decisions", dx=-2, dy=-12, ls="--")
    arrow(ax, 46, 17, 13, 60, None, ls="--")
    arrow(ax, 60, 16, 90, 54, "owners", dx=4, ls="--")
    save(fig, "fig_r3_dfd1.png")


def usecase():
    fig, ax = canvas(11.5, 8.5)
    ax.add_patch(Rectangle((20, 3), 60, 94, fc="white", ec=INK, lw=1.0))
    ax.text(50, 94.5, "Smart Park System", ha="center", fontsize=9, fontweight="bold")

    def actor(x, y, name):
        ax.add_patch(Ellipse((x, y + 6), 3, 3.3, fc="white", ec=INK))
        ax.plot([x, x], [y + 4.3, y - 1], color=INK); ax.plot([x - 2.5, x + 2.5], [y + 2.5, y + 2.5], color=INK)
        ax.plot([x, x - 2], [y - 1, y - 5], color=INK); ax.plot([x, x + 2], [y - 1, y - 5], color=INK)
        ax.text(x, y - 8, name, ha="center", fontsize=8, fontweight="bold")

    def uc(x, y, t, w=22):
        ax.add_patch(Ellipse((x, y), w, 7.2, fc=PALE, ec=INK, lw=0.9))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.2, linespacing=1.15)
    actor(9, 55, "Parking\nOperator")
    actor(91, 30, "Vehicle\nOwner")
    left = [("Upload image and\ndetect violations", 82), ("Configure parking\nzones", 70), ("Calibrate expected\nangle", 58),
            ("Review, resolve or\ndismiss violations", 46), ("Manage owner\ndatabase", 34), ("View analytics and\nrepeat offenders", 22),
            ("View system\nstatus", 10)]
    for t, y in left:
        uc(36, y, t)
        ax.plot([11.5, 25], [55, y], color=INK, lw=0.7)
    right = [("Detect\ntwo-wheelers", 88), ("Classify per-vehicle\nattributes", 76), ("Check zone\nrules", 64),
             ("Read number\nplate", 52), ("Record violation\nand evidence", 40), ("Notify vehicle\nowner", 28)]
    for t, y in right:
        uc(65, y, t, w=20)
    def rel(y1, y2, lab, x1=47, x2=55):
        arrow(ax, x1, y1, x2, y2, lab, fs=6.2, ls="--")
    rel(82, 88, "«include»"); rel(82, 76, "«include»"); rel(82, 64, "«include»"); rel(80, 40, "«include»", x2=55.5)
    arrow(ax, 65, 55.6, 65, 60.4, "«extend»", fs=6.2, ls="--", dx=5)
    ax.text(73.5, 46.8, "when a rule\nviolation exists", fontsize=6, style="italic", color="#555555")
    arrow(ax, 65, 31.6, 65, 36.4, "«extend»", fs=6.2, ls="--", dx=5)
    ax.text(73.5, 34, "valid plate,\nregistered owner,\nSMTP configured", fontsize=6, style="italic", color="#555555")
    ax.plot([75, 88.5], [28, 30], color=INK, lw=0.7)
    save(fig, "fig_r3_usecase.png")


def classdiag():
    fig, ax = canvas(12.5, 9.5)

    def cls(x, y, w, name, attrs, methods, fc="white"):
        lines_a, lines_m = len(attrs), len(methods)
        h = 3.6 + 2.35 * (lines_a + lines_m) + 1.2
        ax.add_patch(Rectangle((x, y - h), w, h, fc=fc, ec=INK, lw=1.0))
        ax.text(x + w / 2, y - 1.8, name, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.plot([x, x + w], [y - 3.6, y - 3.6], color=INK, lw=0.8)
        yy = y - 5
        for a in attrs:
            ax.text(x + 0.8, yy, a, fontsize=6.6, va="center"); yy -= 2.35
        ax.plot([x, x + w], [yy + 1.2, yy + 1.2], color=INK, lw=0.8)
        yy -= 0.3
        for m in methods:
            ax.text(x + 0.8, yy, m, fontsize=6.6, va="center"); yy -= 2.35
        return (x, y - h, w, h)
    pipe = cls(34, 99, 32, "ParkingPipeline", ["vehicle_detector, plate_detector", "zone_manager, compliance_checker",
                                               "attribute_classifier, overnight_monitor"],
               ["+process_image(image, extract_plates)", "+process_video(path)", "-_extract_violation_plates()", "-_save_evidence()"])
    vd = cls(1, 76, 25, "VehicleDetector", ["model, is_custom"], ["+detect(image, conf)", "+detect_with_tracking()", "+annotate_image()"])
    cc = cls(28, 76, 23, "ComplianceChecker", ["zone_manager"], ["+check_all(detections)", "-_check_single_vehicle()",
                                                                  "-_check_vehicle_overlap()", "-_check_double_parking()", "-_check_blocking()"])
    ac = cls(53, 76, 24, "AttributeClassifier", ["attrs, heads, mean, std", "ACTIONABLE = {position}"],
             ["+predict(detections, shape)", "+summary()"], fc=PALE)
    pd = cls(79, 76, 20, "PlateDetector", ["plate_pattern"], ["+detect_and_read(crop)", "-_preprocess_plate()", "-_run_ocr()"])
    zm = cls(28, 46, 23, "ZoneManager", ["slots, entries, boundaries"], ["+load_zones()", "+compute_containment()",
                                                                          "+find_best_slot()", "+update_zones()"])
    feat = cls(53, 50, 24, "«module» instance_features", [], ["+instance_geometry(boxes, W, H)", "+mask_orientation(polygon)"], fc=PALE)
    om = cls(1, 52, 25, "OvernightMonitor", ["tracks"], ["+update(tracked)", "+get_duration_report()"])
    nm = cls(79, 57, 20, "NotificationManager", ["email_sender"], ["+notify_violation(v)"])
    es = cls(79, 41, 20, "EmailSender", ["smtp settings"], ["+send_violation_email()"])
    # ORM
    vo = cls(1, 24, 21, "VehicleOwner «table»", ["plate_number (unique)", "name, email, role"], [])
    vi = cls(33, 24, 24, "Violation «table»", ["violation_type, plate_number", "bbox, confidence, status", "image_path, notified"], [])
    nl = cls(68, 24, 22, "NotificationLog «table»", ["channel, recipient", "status, sent_at"], [])
    for b_ in (vd, cc, ac, pd):
        arrow(ax, 50, pipe[1], b_[0] + b_[2] / 2, 76, style="-|>")
    arrow(ax, cc[0] + cc[2] / 2, cc[1], zm[0] + zm[2] / 2, 46, style="-|>")
    arrow(ax, ac[0] + ac[2] / 2, ac[1], feat[0] + feat[2] / 2, 50, "uses", style="-|>", ls="--")
    ax.plot([pipe[0], 0.5, 0.5], [pipe[1] + 6, pipe[1] + 6, 54], color=INK, lw=0.9)
    arrow(ax, 0.5, 54, 3, 52, style="-|>")
    arrow(ax, nm[0] + nm[2] / 2, nm[1], es[0] + es[2] / 2, 41, style="-|>")
    arrow(ax, vi[0], vi[1] + vi[3] / 2, vo[0] + vo[2], vi[1] + vi[3] / 2, "owner_id  *..1", fs=6, dy=1.6)
    arrow(ax, nl[0], nl[1] + nl[3] / 2, vi[0] + vi[2], nl[1] + nl[3] / 2, "violation_id  *..1", fs=6, dy=1.6)
    ax.text(50, 1.5, "Solid arrows: composition or association. Highlighted: the learned stage. "
            "NotificationManager is invoked by the API layer after violations are stored.",
            ha="center", fontsize=6.8, style="italic", color="#444444")
    save(fig, "fig_r3_class.png")


def sequence():
    fig, ax = canvas(12.5, 9)
    parts = ["Operator", "Dashboard", "FastAPI\n/api/detect", "ParkingPipeline", "VehicleDetector",
             "ComplianceChecker", "Attribute\nClassifier", "PlateDetector", "Database /\nevidence store", "Notification\nManager"]
    xs = [6 + i * 9.9 for i in range(len(parts))]
    for x, p in zip(xs, parts):
        box(ax, x - 4.8, 92, 9.6, 6, p, fs=6.8, bold=True)
        ax.plot([x, x], [6, 92], color="#999999", lw=0.7, ls="--")
    steps = [
        (0, 1, "1 upload image"), (1, 2, "2 POST /api/detect"), (2, 3, "3 process_image()"),
        (3, 4, "4 detect(): boxes, masks"), (3, 5, "5 check_all() (zones)"), (3, 6, "6 predict(): attributes"),
        (3, 7, "7 read plates (rule violations)"), (3, 8, "8 save annotated evidence"),
        (3, 2, "9 detections, violations, attributes"), (2, 8, "10 store violations; UNREGISTERED check; commit"),
        (2, 9, "11 notify_violation() (valid plate)"), (2, 1, "12 JSON + annotated image; WebSocket broadcast"),
        (1, 0, "13 show results and per-vehicle cards"),
    ]
    y = 86
    for a, b_, t in steps:
        ret = b_ < a
        arrow(ax, xs[a], y, xs[b_], y, None, ls="--" if ret else "-")
        ax.text((xs[a] + xs[b_]) / 2, y + 1.6, t, ha="center", fontsize=6.6,
                bbox=dict(fc="white", ec="none", pad=0.3))
        y -= 6.2
    save(fig, "fig_r3_sequence.png")


def dataset_pipeline():
    """Dataset preparation and annotation workflow: what was done for the
    campus set (solid) and the reliability and release steps still to come
    (dashed), with the numbers each step produced."""
    fig, ax = canvas(11.5, 7.6)
    ax.set_ylim(10, 100)
    ax.text(27, 98, "Completed: campus set, release v1.0-pre", ha="center", fontsize=9, fontweight="bold")
    ax.text(78, 98, "Planned: reliability and release v1.0 / v1.1", ha="center", fontsize=9, fontweight="bold")
    done = [
        ("1  Capture", "100 photographs of one campus two-wheeler parking area\n"
                       "phone camera, 960 x 1280 px, session s01 (on or before 6 Sep 2026)"),
        ("2  CVAT project", "label two_wheeler (polygon) with attributes\n"
                            "angle_status, position_status, clutter_status, parking_status"),
        ("3  Instance geometry", "CVAT automatic annotation with yolov8n-seg\n"
                                 "1,114 polygons, not corrected by hand"),
        ("4  Attribute labelling", "every vehicle labelled by hand in CVAT\n"
                                   "single annotator, before a written rubric"),
        ("5  Export", "polygons (YOLO-seg) and attribute table, exported separately\n"
                      "joined by order within each image"),
        ("6  Integrity and provenance checks", "status = angle OR position OR clutter on 1,114 / 1,114\n"
                                               "join test AUC 0.018 (null 0.412, p = 0.0025); geometry traced to yolov8n-seg"),
        ("7  Permanent identifiers", "campusA_s01_img0042 / campusA_s01_img0042_obj007\n"
                                     "positional join resolved once; all later files join on IDs"),
        ("8  Release package v1.0-pre", "COCO per split + vehicle_attributes.csv keyed by instance_id\n"
                                        "folds, metadata, QC 21 / 25, checksums, datasheet"),
    ]
    y0, h, gap = 86, 8.4, 2.0
    for k, (title, body) in enumerate(done):
        y = y0 - k * (h + gap)
        box(ax, 2, y, 50, h, "", fc=PALE if k in (2, 3) else "white")
        ax.text(4, y + h - 2.0, title, fontsize=8, fontweight="bold", va="center")
        ax.text(4, y + 2.9, body, fontsize=6.9, va="center", linespacing=1.3)
        if k:
            arrow(ax, 27, y + h + gap, 27, y + h + 0.3)
    plan = [
        ("Rubric v1.0", "written definitions, parking envelope as the\nposition reference, 'unknown' value, reason codes"),
        ("Calibration round", "5 practice images, then freeze the rubric"),
        ("Double annotation", "25 stratified campus images, 281 vehicles\ntwo independent annotators, frozen outlines"),
        ("Agreement", "Cohen's kappa, Gwet's AC1, image-clustered CIs\n(script ready: inter_annotator_agreement.py)"),
        ("Adjudication", "third reviewer resolves every disagreement\ngold labels for the overlap set"),
        ("Governance and release", "institutional permission, face and plate redaction,\nlicence, then release v1.0"),
    ]
    h2, gap2 = 9.6, 3.6
    for k, (title, body) in enumerate(plan):
        y = y0 + h - h2 - k * (h2 + gap2)
        box(ax, 58, y, 40, h2, "", ls="--")
        ax.text(60, y + h2 - 2.1, title, fontsize=8, fontweight="bold", va="center")
        ax.text(60, y + 3.2, body, fontsize=6.9, va="center", linespacing=1.3)
        if k:
            arrow(ax, 78, y + h2 + gap2, 78, y + h2 + 0.3, ls="--")
    # the planned work re-labels the attributes of step 4 and feeds the package of step 8
    ax.plot([52.6, 55.5, 55.5], [y0 - 3 * (h + gap) + h / 2, y0 - 3 * (h + gap) + h / 2, y0 + h - 2.5 * h2 - 2 * gap2],
            color="#777777", lw=0.9, ls="--")
    arrow(ax, 55.5, y0 + h - 2.5 * h2 - 2 * gap2, 57.7, y0 + h - 2.5 * h2 - 2 * gap2, color="#777777", ls="--")
    ax.text(54.2, 52, "re-labels\nstep 4", fontsize=6.5, style="italic", ha="center", color="#555555", rotation=90)
    save(fig, "fig_dataset_pipeline.png")


if __name__ == "__main__":
    gantt()
    architecture(); dfd0(); dfd1(); usecase(); classdiag(); sequence()
    dataset_pipeline()
    print("wrote fig1_gantt_review3 and fig_r3_{architecture,dfd0,dfd1,usecase,class,sequence}.png to", OUT)

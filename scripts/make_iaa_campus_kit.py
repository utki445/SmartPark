"""
Smart Park — Builds the campus double-annotation kit (P0: annotation reliability).

Implements Section 8.1 of docs/data_collection/RAILWAY_DATA_GUIDELINES.md for
the existing campus data: 25 campus images are labelled again, independently,
by two annotators under rubric v1.0, so that the 1,114 campus labels get a
measured inter-annotator agreement. Five further images are set aside for the
calibration round (Section 7), and are never used in the agreement test.

Selection is fixed before anyone labels, and is stratified so that the
agreement set covers sparse, medium and dense images and contains vehicles of
the rare classes (an agreement statistic on a set with no 'outside' vehicles
would say nothing about position):

    density   = tertile of vehicles per image (low / medium / high)
    has_outside = image has at least one vehicle labelled 'outside'

The existing labels are used ONLY to stratify. They are not written into the
kit: both annotators start from 'unset' and never see the original labels.
The near-duplicate pair (img0022, img0030) is excluded from both sets.

Outputs
    data/iaa/campus_overlap_v1.json            selection, strata, seed (committed)
    dist/iaa_campus_kit_v1/
        README.md                              step-by-step instructions
        labels_cvat.json                       CVAT label configuration
        practice/images/*.jpg  + annotations_cvat11.xml
        agreement/images/*.jpg + annotations_cvat11.xml
        practice.zip, agreement.zip            ready to upload as CVAT task data

The annotation XML holds the frozen outlines with every attribute 'unset'. It
is uploaded into BOTH annotators' tasks ("Upload annotations", format
"CVAT 1.1"), so both label exactly the same vehicles.

Usage:
    python scripts/make_iaa_campus_kit.py
"""
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

BASE = Path(__file__).resolve().parent.parent
REL = BASE / "dist" / "two_wheeler_compliance_v1.0"
OUT_SEL = BASE / "data" / "iaa" / "campus_overlap_v1.json"
KIT = BASE / "dist" / "iaa_campus_kit_v1"
SEED = 42
N_AGREE, N_PRACTICE = 25, 5
EXCLUDE = {"campusA_s01_img0022", "campusA_s01_img0030"}   # near-duplicate pair

LABELS = [{
    "name": "two_wheeler", "type": "polygon",
    "attributes": [
        {"name": "angle_status", "input_type": "select", "mutable": False,
         "default_value": "unset", "values": ["unset", "proper", "wrong_angle", "unknown"]},
        {"name": "position_status", "input_type": "select", "mutable": False,
         "default_value": "unset", "values": ["unset", "inside", "outside", "unknown"]},
        {"name": "clutter_status", "input_type": "select", "mutable": False,
         "default_value": "unset", "values": ["unset", "no", "yes", "unknown"]},
        {"name": "uncertain", "input_type": "checkbox", "mutable": False,
         "default_value": "false", "values": ["false"]},
        {"name": "reason", "input_type": "select", "mutable": False,
         "default_value": "none", "values": ["none", "OCC", "BND", "SMALL", "AMB", "GEO", "OTHER"]},
    ],
}]


def load():
    coco = json.loads((REL / "annotations" / "instances_all.json").read_text(encoding="utf-8"))
    import csv
    attrs = {r["instance_id"]: r for r in csv.DictReader(
        (REL / "annotations" / "vehicle_attributes.csv").open(encoding="utf-8"))}
    images = {im["id"]: im for im in coco["images"]}
    per_image = defaultdict(list)
    for a in coco["annotations"]:
        per_image[images[a["image_id"]]["image_id_str"]].append(a)
    return images, per_image, attrs


def stratify(per_image, attrs):
    ids = sorted(i for i in per_image if i not in EXCLUDE)
    counts = np.array([len(per_image[i]) for i in ids])
    t1, t2 = np.percentile(counts, [100 / 3, 200 / 3])
    strata = {}
    for i, n in zip(ids, counts):
        dens = "low" if n <= t1 else ("medium" if n <= t2 else "high")
        out = any(attrs[a["instance_id"]]["position_status"] == "outside" for a in per_image[i])
        strata[i] = f"{dens}|{'outside' if out else 'no_outside'}"
    return strata, (float(t1), float(t2))


def allocate(strata, n, rng):
    """Proportional allocation, at least one image from every stratum."""
    groups = defaultdict(list)
    for i, s in sorted(strata.items()):
        groups[s].append(i)
    total = sum(len(v) for v in groups.values())
    quota = {s: max(1, round(n * len(v) / total)) for s, v in groups.items()}
    while sum(quota.values()) > n:                    # trim the largest quotas
        s = max(quota, key=lambda k: (quota[k], k))
        quota[s] -= 1
    while sum(quota.values()) < n:
        s = max(groups, key=lambda k: (len(groups[k]) - quota[k], k))
        quota[s] += 1
    chosen = []
    for s in sorted(groups):
        chosen += rng.sample(sorted(groups[s]), quota[s])
    return sorted(chosen), quota


def outline(seg):
    """Largest part of a COCO polygon as a CVAT points string."""
    parts = [np.asarray(p, float).reshape(-1, 2) for p in seg if len(p) >= 6]
    def area(p):
        x, y = p[:, 0], p[:, 1]
        return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    p = max(parts, key=area)
    return ";".join(f"{x:.2f},{y:.2f}" for x, y in p)


def write_set(name, ids, images_by_str, per_image):
    d = KIT / name
    (d / "images").mkdir(parents=True, exist_ok=True)
    rows = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
    for k, iid in enumerate(sorted(ids)):              # CVAT orders task frames by name
        im = images_by_str[iid]
        shutil.copyfile(REL / "images" / im["file_name"], d / "images" / im["file_name"])
        rows.append(f'  <image id="{k}" name={quoteattr(im["file_name"])} '
                    f'width="{im["width"]}" height="{im["height"]}">')
        for a in sorted(per_image[iid], key=lambda a: a["instance_id"]):
            rows.append(f'    <polygon label="two_wheeler" source="manual" occluded="0" '
                        f'points="{outline(a["segmentation"])}" z_order="0">')
            for attr, val in (("angle_status", "unset"), ("position_status", "unset"),
                              ("clutter_status", "unset"), ("uncertain", "false"), ("reason", "none")):
                rows.append(f'      <attribute name="{attr}">{val}</attribute>')
            rows.append("    </polygon>")
        rows.append("  </image>")
    rows.append("</annotations>")
    (d / "annotations_cvat11.xml").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with zipfile.ZipFile(KIT / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((d / "images").glob("*.jpg")):
            z.write(f, f.name)
    return sum(len(per_image[i]) for i in ids)


README = """# Campus double-annotation kit v1 (inter-annotator agreement)

This kit measures how reliably the three compliance attributes can be labelled
on the existing campus images. It follows Sections 6 to 8 of
`docs/data_collection/RAILWAY_DATA_GUIDELINES.md`; read those first.

| Set | Images | Vehicles | Purpose |
|---|---|---|---|
| `practice` | {np} | {vp} | Calibration round (Section 7). Never used in the agreement result. |
| `agreement` | {na} | {va} | Labelled independently by Annotator A and Annotator B. |

The images were chosen in advance (seed {seed}), stratified by density and by
whether an image contains vehicles outside the parking area, so that rare
classes are present. Do **not** look at the original campus labels.

## Steps

1. **Envelope.** For each agreement image, mark the permitted parking area on a
   copy of the image using fixed features only (wall, kerb, shed, paving edge),
   and write two or three sentences describing it (Section 6.2). Both
   annotators agree the envelopes before labelling. Save them as
   `envelopes/<image_id>.png` and `envelopes/envelopes.md`.
2. **CVAT project.** Create a project and paste `labels_cvat.json` into the Raw
   label constructor.
3. **Calibration.** Create one task per annotator from `practice.zip`, upload
   `practice/annotations_cvat11.xml` (Actions > Upload annotations > CVAT 1.1),
   label separately, then meet, compare, and tighten the rubric wording. Freeze
   it as rubric v1.0 with the date.
4. **Independent labelling.** Create two tasks from `agreement.zip`, one for A
   and one for B, and upload `agreement/annotations_cvat11.xml` into each. The
   outlines are frozen: do not edit them; flag a problem with `uncertain` +
   `GEO`. Set every attribute explicitly; `unset` is counted as missing.
   Do not discuss images until both have finished.
5. **Export** each task as "CVAT for images 1.1" and run:

       python scripts/inter_annotator_agreement.py --a A.xml --b B.xml --out data/iaa/campus_v1

6. **Adjudication.** A third person resolves every row of the disagreement CSV
   and records the final label and a one-line reason.

Expected effort, from the guide's estimate: 5 to 8 person-days in total.
"""


def main():
    images, per_image, attrs = load()
    by_str = {im["image_id_str"]: im for im in images.values()}
    strata, (t1, t2) = stratify(per_image, attrs)
    rng = random.Random(SEED)
    agree, quota = allocate(strata, N_AGREE, rng)
    rest = {i: s for i, s in strata.items() if i not in agree}
    practice, _ = allocate(rest, N_PRACTICE, rng)

    if KIT.exists():
        shutil.rmtree(KIT)
    KIT.mkdir(parents=True)
    va = write_set("agreement", agree, by_str, per_image)
    vp = write_set("practice", practice, by_str, per_image)
    (KIT / "labels_cvat.json").write_text(json.dumps(LABELS, indent=2), encoding="utf-8")
    (KIT / "README.md").write_text(README.format(np=len(practice), vp=vp, na=len(agree), va=va,
                                                 seed=SEED), encoding="utf-8")

    def prev(ids):
        v = [attrs[a["instance_id"]] for i in ids for a in per_image[i]]
        return {k: round(sum(r[k] == pos for r in v) / len(v), 3) for k, pos in
                (("angle_status", "wrong_angle"), ("position_status", "outside"), ("clutter_status", "yes"))}

    sel = {
        "version": "campus_overlap_v1", "seed": SEED,
        "rule": "stratified by vehicles-per-image tertile x any 'outside' vehicle; "
                "proportional allocation, at least one per stratum; near-duplicate pair excluded",
        "density_tertile_cuts": [t1, t2],
        "excluded": sorted(EXCLUDE),
        "agreement_images": agree, "agreement_vehicles": va, "agreement_quota": quota,
        "practice_images": practice, "practice_vehicles": vp,
        "prevalence_full_dataset": prev(list(per_image)),
        "prevalence_agreement_set": prev(agree),
        "note": "Existing labels used only for stratification; never shown to annotators.",
    }
    OUT_SEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_SEL.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(json.dumps({k: sel[k] for k in ("agreement_vehicles", "practice_vehicles", "agreement_quota",
                                            "prevalence_full_dataset", "prevalence_agreement_set")}, indent=1))
    print("kit:", KIT)


if __name__ == "__main__":
    main()

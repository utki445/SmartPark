# Annotation Handbook

## Which rules apply to which data

| Data | Geometry | Attributes | Rubric |
|---|---|---|---|
| `campusA_s01` (this release, 1,114 vehicles) | CVAT auto-annotation with `yolov8n-seg`, **not corrected** | one annotator | **none: labelled before any written rubric** |
| Future data (e.g. `railwayA_s01`) | model pre-fill, then **every outline corrected by hand** and frozen | two independent annotators on an overlap set, then adjudication | rubric v1.0 |

**The campus labels pre-date the rubric.** They were not made under it, and
must not be described as following it. Each row of
`annotations/vehicle_attributes.csv` records this in `rubric_version`
("none (pre-rubric)") and `attribute_source`.

## The rubric

The authoritative rubric is Section 6 of
`docs/data_collection/RAILWAY_DATA_GUIDELINES.md` in the project repository
(rubric version **v1.0-draft**, last revised 20 October 2026, which added an explicit `unknown` value, the parking envelope as the reference for position, and a visibility rule for angle). It becomes v1.0 when it
is frozen after the calibration round described in Section 7 of that document.
It is not copied here so that there is only one version of it.

In summary, it defines:

- **What to annotate**: every parked two-wheeler; not bicycles; not vehicles
  with a rider on them.
- **position_status**: inside / outside, judged against a written description
  of the permitted parking area for each location (written before labelling).
- **angle_status**: proper / wrong_angle, judged on the long axis as if seen
  from above, relative to the row; wrong if it differs by more than about 30
  degrees or lies across a row or aisle.
- **clutter_status**: yes if the vehicle blocks another from being wheeled out,
  is double-parked, touches or overlaps another vehicle, or narrows an aisle so
  a two-wheeler cannot pass. Density alone is not clutter.
- **parking_status** is never labelled; it is computed as violation iff
  wrong_angle OR outside OR clutter = yes.
- **Uncertainty flag** with reason codes OCC, BND, SMALL, AMB, GEO, OTHER.
- **Outlines** frozen before attribute labelling; annotators flag outline
  problems with GEO rather than editing.

Agreement is measured with `scripts/inter_annotator_agreement.py` (Cohen's
kappa, Gwet's AC1, image-clustered bootstrap intervals), against thresholds
fixed in Section 8.4 of the guidelines before any data exists.

## What this means for the campus labels

- The position reference ("inside" what?) was never written down for the
  campus site; `position_status` reflects the annotator's own judgement of
  the permitted area.
- The angle and clutter criteria above did not exist when the campus labels
  were made. They may or may not match what the annotator applied.
- The plan (Section 8.1 of the guidelines) double-labels 25 campus images
  under rubric v1.0. Only then will the campus labels have any measured
  agreement. Until then, treat them as one person's judgement.

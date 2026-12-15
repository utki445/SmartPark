# Experiment 2 — Geometric compliance baseline vs CVAT ground truth
### Attempted 2026-09-07 · **NOT COMPLETED — blocked, see below**

## Objective

Run the existing geometric compliance engine (`compliance/compliance_checker.py`)
on the CVAT-labelled images and compare its violation/proper decision against the
annotated `parking_status`.

## Outcome: the experiment could not be run fairly. No result was produced.

Nothing was estimated, simulated or assumed. This file records why, and what would
be needed to run it.

---

## Blocker 1 — No zone geometry exists for these images

The compliance engine evaluates every rule against operator-defined slot polygons.
The zone configuration currently in `config/parking_zones.json` was drawn on a
different photograph: its polygon extends to x = 1184, while every CVAT image is
960 x 1280. It cannot be applied.

## Blocker 2 — The 100 images are 99 different camera viewpoints

Zone polygons are only valid for the camera view they were drawn on. Measured by
correlation of 32x32 grayscale image signatures:

| Measure | Value |
|---|---|
| Mean pairwise correlation | 0.282 |
| Median pairwise correlation | 0.304 |
| Pairs above 0.95 (near-identical view) | **0 of 4,950** |
| Pairs above 0.80 | 1 of 4,950 |
| Approx. distinct viewpoints (greedy, corr > 0.80) | **99 of 100** |

The photographs were taken while walking along the parking area, each from a
different position and angle. Evaluating the engine would require roughly 99
separate hand-drawn zone configurations.

## Blocker 3 — There are no painted bay markings to trace

Inspection of the full-resolution images (e.g. `photo_41`, `photo_86`) shows
two-wheelers parked along a wall under sheds signed "FACULTY TWO WHEELERS".
The surface is unmarked paving; there are no painted bays.

This is the more fundamental problem. Even with unlimited effort, there is no
objective feature to trace. Any polygons drawn would be invented, and would
themselves determine the result — the experiment would measure the polygon
drawing, not the compliance engine.

---

## Blocker 4 — Structural mismatch: the engine has no rule for `clutter_status`

Independent of the zone problem, the engine cannot express one of the three
attributes that define the ground-truth label.

Ground truth: `violation` when `wrong_angle` OR `outside` OR `clutter = yes`.
The engine has rules for position and angle. It has no rule that measures
crowding of a vehicle's neighbourhood.

**Theoretical ceiling** — an engine with perfect zones and a perfect angle
measurement, but no clutter rule, computed directly from the 1,114 labels:

| Metric | Ceiling | Trivial "always violation" |
|---|---|---|
| Correct predictions | 843 / 1,114 | 837 / 1,114 |
| Accuracy | **0.7567** | 0.7513 |
| Macro-F1 | **0.7392** | 0.4290 |
| Balanced accuracy | 0.8381 | 0.5000 |

Per class at the ceiling: `violation` precision 1.000, recall 0.676, F1 0.807;
`proper` precision 0.505, recall 1.000, F1 0.672.
Confusion: TN 277, FP 0, FN 271, TP 566.

**All 271 unavoidable errors are the same case**: `angle = proper`,
`position = inside`, `clutter = yes` — vehicles that are correctly angled and
correctly positioned, and are violations *only* because of crowding.

This is arithmetic on the ground-truth labels, not a measured experimental
result. It is an upper bound the engine could never exceed on this dataset.

Note that the accuracy ceiling (0.7567) exceeds the trivial baseline (0.7513) by
only **+0.0054**. Macro-F1 is where the difference lies (+0.3102), which is a
further reason not to report accuracy as a headline for this task.

---

## What is needed to run Experiment 2 properly

Pick one. Option A is recommended.

**Option A — capture a small fixed-camera set (recommended).**
Photograph one parking area from a *single fixed position*, ideally one with
visible bay markings. 15–25 images is enough. Annotate them in CVAT with the
same four attributes, and draw the zone polygons once in the Zone Editor for
that view. The comparison then becomes valid and takes an afternoon.

**Option B — the operator draws parking-area boundaries for a subset.**
If a marked-bay location is unavailable, *the project owner* (not an automated
process) delineates the intended parking strip on, say, 20 of the existing
images. This tests the engine's position rule only. It is weaker than Option A
because the boundaries remain a judgement call, and that must be stated.

**Option C — restrict to a like-for-like sub-test.**
Compare only the engine's `OUT_OF_SLOT` output against `position_status`
(`outside` = 231 / 1,114 = 20.7%; trivial macro-F1 0.442). This avoids the
clutter mismatch of Blocker 4, but still requires zone geometry, so Blocker 2
and 3 remain.

## What must NOT be done

Drawing zone polygons around the vehicles already present would make almost
every vehicle "inside" by construction. That would produce a number, and the
number would be meaningless.

---

## Status

**Experiment 2 is NOT complete and must not be reported as a result.**
The blockers above are themselves a legitimate finding: they are direct evidence
for the per-camera configuration dependency identified in the literature review,
and they are worth reporting as such — but as a limitation of the geometric
approach, not as a measured comparison.

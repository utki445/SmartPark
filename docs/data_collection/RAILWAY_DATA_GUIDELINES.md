# Railway-Station Data Collection and Annotation Guidelines

**Project:** Smart Park — per-vehicle two-wheeler parking compliance
**Document version:** 1.1 (draft for agreement) · 20 October 2026 — adds `unknown`, the parking envelope, and the angle visibility rule
**Rubric version:** v1.0-draft — becomes v1.0 when frozen after the calibration round (Section 6)

## 1. Why we are doing this

This exercise answers three of the reviewer's submission-blocking points at once.

| Goal | What it gives the paper |
|---|---|
| A second site (railway-station parking) | Tests whether the method works beyond one campus session, instead of assuming it |
| Two people labelling the same images independently | Inter-annotator agreement: evidence that our three labels are reproducible human judgements |
| Photos from a few fixed positions | A direct, scored test of the zone-based baseline, which the paper currently can only bound |

Everything below exists to make those three results valid. Please read the whole document once before the first visit.

## 2. Before the first visit: permission and privacy

**Permission.** Do not photograph until permission is in hand.

- Obtain written permission from the station authority (Station Manager or Station Superintendent). If the parking lot is run by a contractor, inform the contractor as well.
- Inform the Railway Protection Force (RPF) post at the station that a permitted academic photography exercise is taking place.
- Carry college ID cards and a printed copy of the permission letter on every visit.
- A letter template is in Appendix A. Record the permission reference number and date in the metadata sheet.

**Where we may photograph.** Only the two-wheeler parking area. Never photograph platforms, tracks, staff, RPF personnel, CCTV equipment, entrances to restricted areas or any security installation. If anyone asks you to stop, stop immediately and leave politely.

**Privacy.**

- Do not photograph people deliberately. Wait for people to walk out of the frame.
- Do not take close-ups of faces or number plates.
- Turn **location tagging (GPS) off** in the camera settings before the visit.
- Raw images stay on the team's private drive only. Faces and number plates will be blurred before any image is published, and nothing is published without the institution's approval.

## 3. Camera and capture settings

Use **one phone for the whole exercise**, and record its model in the metadata sheet.

- Default camera app, main (1×) lens. No digital zoom, portrait mode, beauty mode or filters.
- Highest available resolution. **Portrait orientation**, to match the campus dataset.
- Stand at normal eye height (about 1.5 m) unless the instructions for a fixed spot say otherwise.
- Include the ground around the vehicles, and the edges of the parking area where visible: kerbs, painted lines, barricades, walls, signboards. Position labels are judged against these.
- **Do not delete, crop or edit any photo**, including bad ones. Which images are excluded is decided later by written criteria, not on the spot.

## 4. What to capture

Capture two sets on each visit.

### Set F — fixed positions (for the zone baseline)

1. Choose **3 to 5 fixed spots** that each overlook a clearly bounded part of the parking area. Prefer spots where bay lines, kerbs or barricades are visible.
2. Mark each spot so it can be found again exactly: stand at a pillar, a tile corner or a fixed railing, and note it in the metadata sheet. Name the spots F1, F2, F3 and so on.
3. Rest the phone on something fixed, or use a small tripod, so the framing is the same every time. Take a **reference photo** of each spot first, and keep the framing identical afterwards.
4. Revisit each spot at **three times of day** (morning, afternoon, evening) on **at least two different days**. Take **3 photos per spot per visit**, at least 10 minutes apart so the vehicles change.

Target: about 70 images (for example 4 spots × 3 times × 2 days × 3 photos).

### Set V — varied views (for generalisation)

1. Walk around the parking area and photograph from different distances, angles and heights, as was done on campus.
2. Prefer frames with **8 or more two-wheelers**. Include orderly rows, dense rows and messy areas. Do not choose only messy scenes.
3. Between consecutive photos, **move at least 2 metres or change the angle clearly**, so images are not near-duplicates.

Target: about 80 images.

**Total target: about 150 images.** More is fine; fewer than 100 weakens the result.

## 5. Metadata sheet

Keep one shared spreadsheet, filled in **on the day**. One row per photo.

| Column | Example | Notes |
|---|---|---|
| original_filename | IMG_20261022_101532.jpg | As saved by the phone |
| image_id | rly_s01_F2_0003 | Site, session, spot (or V), running number |
| set | F or V | |
| spot | F2 | Blank for set V |
| date | 2026-10-22 | |
| time_band | morning / afternoon / evening | Not the exact time |
| weather | sunny / overcast / rain | |
| device | Redmi Note 13 | Same for every row |
| photographer | initials | |
| notes | "barricade moved", "crowd at gate" | Anything unusual |

**Sessions.** Each separate day is a new session: s01, s02 and so on. The `image_id` never changes once assigned, and every label is attached to it.

## 6. Annotation rubric v1.0 (proposed; agree before labelling)

These definitions are **proposals**. Both annotators and the professor must agree on them in the calibration round below, before any real labelling starts. Once frozen, the rubric does not change until labelling is finished. If a change is unavoidable, the version number goes up and the affected images are noted.

### 6.1 What to annotate

- Annotate every **parked** two-wheeler: motorcycle, scooter, moped or electric scooter.
- Do not annotate bicycles, and do not annotate a vehicle with a rider sitting on it (it is not parked).
- If a vehicle is so occluded or distant that its attributes cannot be judged, still annotate it, and set `uncertain` with a reason code (Section 6.4).

### 6.2 The three attributes

**The parking envelope (the reference for position).** Before any labelling, for each location, the permitted parking area is fixed **once and independently of the vehicles**:

1. Mark its boundary on one reference photo of that location (draw on a printout or in any image editor), using only fixed features: painted lines, kerbs, barricades, walls, signboards, or the boundary the station or parking contractor states.
2. Write two or three sentences describing it, naming those features.
3. Both annotators agree it before labelling starts, and it is saved with the metadata.

`position_status` is judged against this envelope, never against where other vehicles happen to be parked.

Each attribute may also take the value **`unknown`** when the photo does not show enough to judge it. A poorly visible vehicle is not evidence of a violation: `unknown` is never counted as a violation, and an unknown attribute is excluded from training and evaluation for that attribute.

**position_status — inside / outside / unknown**

- **inside:** both wheels touch the ground within the parking envelope.
- **outside:** either wheel is clearly outside it, for example on a driveway, carriageway, footpath, entrance or exit, or in a marked no-parking area.
- **unknown:** the wheels, or the envelope boundary near the vehicle, cannot be seen (reason `OCC` or `BND`).

**angle_status — proper / wrong_angle / unknown**

- Judge only if the vehicle's long axis is visible: at least both wheels, or one wheel and the full length of the body. Otherwise **unknown** (reason `OCC`).
- Judge the vehicle's long axis (front wheel to rear wheel) **as if seen from above**, not as it appears in the photo's perspective.
- The row's direction is the direction of the majority of vehicles in the same row, within about 2 metres either side.
- **wrong_angle:** the axis differs from the direction of the row the vehicle belongs to by more than about **30 degrees**, or the vehicle lies across the row or across an aisle.
- A whole row parked at a slant is **proper**, because the judgement is relative to the row.
- A vehicle with no row: judge against bay lines, kerb or wall; if there is none, mark **proper** unless it lies across a path.
- Facing direction (front-in or back-in) does not matter.

**clutter_status — no / yes / unknown**

Clutter is an **obstruction or access** condition, not a density judgement. Mark **unknown** if the vehicle's surroundings are cut off by the photo edge or hidden. Mark **yes** if any of the following is true:

1. It blocks at least one other parked vehicle from being wheeled out without moving it.
2. It is parked in a second line, in front of or behind an existing row (double parking).
3. It touches, leans on or overlaps another vehicle.
4. It narrows an aisle or walkway so that a person wheeling a two-wheeler could not pass.

Dense parking alone is **not** clutter. The test is: could every neighbouring vehicle be wheeled straight out without moving this one?

**parking_status is not labelled.** It is computed automatically: a vehicle is a **violation** if its angle is wrong, its position is outside, or it is cluttered; **proper** if all three are known and none is a violation; otherwise **unknown**. This is the same policy as the campus dataset, which had no `unknown` value. Because it is computed, the overall status is never treated as an independently validated label.

### 6.3 Outlines

Outlines are created **once**, before the attribute labelling starts, so that both annotators label exactly the same vehicles:

1. Run CVAT auto-annotation to pre-fill outlines, then **correct every outline by hand**: fix wrong outlines, add missed vehicles, delete non-vehicles. Record the model used for pre-filling (Section 8.3 explains why).
2. Freeze the outlines.
3. Duplicate the task into two separate CVAT tasks, one per annotator, for the attribute labelling.

During attribute labelling, an annotator who believes an outline is wrong or a vehicle is missing should **not edit it**. Set `uncertain` with reason `GEO` and continue.

### 6.4 Uncertainty flag and reason codes

| Code | Meaning |
|---|---|
| OCC | Heavily occluded |
| BND | Parking-area boundary not visible or not decidable |
| SMALL | Too small or distant to judge reliably |
| AMB | Genuinely ambiguous under the rubric |
| GEO | Outline wrong, or a vehicle missing |
| OTHER | Anything else; write a short note |

Use `unknown` when the photo cannot support a judgement at all. Use the `uncertain` flag when a judgement is possible but borderline: then still choose the more likely value, and set the flag with a reason.

**Campus images in the agreement set.** The 25 campus images have no written envelope. Before they are labelled, mark an envelope on each of them in the same way, so position is judged against an explicit reference there too.

## 7. Calibration round (before real labelling)

1. Pick **5 practice images** that will **not** be used in the agreement test.
2. Both annotators label them separately with the draft rubric.
3. Meet, compare every disagreement, and tighten the rubric's wording wherever it caused one.
4. Freeze the wording as **rubric v1.0**, with the date. From this point the rubric does not change.

## 8. Independent labelling and agreement

### 8.1 Who labels what

| Role | Person |
|---|---|
| Annotator A | Teammate |
| Annotator B | Professor |
| Adjudicator | A third team member, or a consensus meeting of all three |

Images labelled **independently by both A and B**:

- **at least 30 railway images**, chosen before labelling to cover low, medium and high density and both sets F and V;
- **25 images from the existing campus dataset**, so the 1,114 existing campus labels get an agreement measurement too.

If time allows, double-label the whole railway set; more overlap gives tighter results. Images not double-labelled are labelled by Annotator A alone.

### 8.2 Rules for independence

- Each annotator works only in their own CVAT task, and must not open the other's.
- Do not discuss specific images until both have finished.
- **Set every attribute explicitly.** The CVAT configuration (Appendix C) starts each attribute as `unset`, so a forgotten field is detected rather than silently counted as a default.

### 8.3 What happens next

1. Each annotator exports their task as **"CVAT for images 1.1"** (XML) and sends the file.
2. We run `scripts/inter_annotator_agreement.py`, which reports per attribute: percentage agreement, Cohen's κ, Gwet's AC1 (more stable when one value is rare), and 95% confidence intervals that treat each image as one unit. It also writes a list of every disagreement.
3. The adjudicator resolves each disagreement and records the final label and a one-line reason. The adjudicated labels become the gold labels.

Because outlines are model-pre-filled and then corrected, detection scores on this set will measure agreement with the corrected outlines, and **the pre-filling model will be excluded from any detector comparison**. The paper will say so. This is the lesson from the campus dataset, whose outlines turned out to be generated entirely by `yolov8n-seg`.

### 8.4 How agreement will be interpreted (fixed now, before any data exists)

The reviewer asks us to fix these criteria before seeing results. Both κ and AC1 are always reported. The decision below uses **κ**, except for an attribute whose positive rate in the double-labelled set is below 15% or above 85%, where κ is known to be distorted and the decision uses **AC1**. The rule depends only on the positive rate, never on which statistic is higher.

| κ or AC1 | Decision |
|---|---|
| 0.61 or above | Attribute is reliable enough to train and evaluate on |
| 0.41 to 0.60 | Usable, reported with this caveat in the paper |
| 0.40 or below | Rubric must be revised and that attribute re-labelled before it is used |

## 9. Delivery and timeline

**Deliver to the shared drive:**

- all original photos, unedited, plus the metadata sheet;
- the written parking-area description for each location;
- the reference photo for each fixed spot;
- each annotator's CVAT XML export;
- the frozen rubric with its date.

**Proposed timeline:**

| By | Step |
|---|---|
| 20 Oct | Permission letter submitted; guidelines agreed |
| 28 Oct | Project review: implementation demonstration |
| 22 Oct – 2 Nov | Capture visits (at least two days) |
| 3 – 5 Nov | Outlines pre-filled and corrected; calibration round; rubric frozen |
| 6 – 15 Nov | Independent attribute labelling |
| by 20 Nov | Agreement computed; disagreements adjudicated |
| by 30 Nov | Experiments rerun on both sites; paper revised |
| December | Submission |

## Appendix A — Permission letter template

> To
> The Station Manager,
> [Station name] Railway Station, [City]
>
> **Subject:** Request for permission to photograph the two-wheeler parking area for an academic research project
>
> Respected Sir/Madam,
>
> We are B.Tech. students of the School of Computer Science and Engineering (SCOPE), [Institution name], working on a research project titled "Smart Park" under the supervision of Dr Goutam Majumder, Assistant Professor Sr. Grade 2. The project studies how computer vision can assess whether two-wheelers are parked properly.
>
> We request permission to photograph the two-wheeler parking area of [Station name] Railway Station on [dates], between [time] and [time]. The photographs will be used only for academic research. We will photograph the parked vehicles only, will not photograph platforms, staff or any restricted area, and will not photograph people deliberately. Faces and number plates will be blurred before any image is published, and the images will not be used for any commercial purpose.
>
> We will carry our college identity cards and a copy of this permission during every visit, and will follow any instructions given by station staff or the RPF.
>
> Thanking you,
>
> [Names, registration numbers, phone numbers]
>
> Forwarded by: Dr Goutam Majumder, [designation, department, institution]

## Appendix B — Exclusion criteria (applied after capture, not on the spot)

An image is excluded only if:

- it contains fewer than 3 annotatable two-wheelers;
- it is so blurred that wheel contact points cannot be seen for most vehicles;
- it shows a restricted area or an identifiable person in close-up that cannot be redacted.

Excluded images are listed with their reason; they are never silently deleted.

## Appendix C — CVAT label configuration

Paste this into the CVAT project's **Raw** label constructor.

```json
[
  {
    "name": "two_wheeler",
    "type": "polygon",
    "attributes": [
      {"name": "angle_status", "input_type": "select", "mutable": false,
       "default_value": "unset", "values": ["unset", "proper", "wrong_angle", "unknown"]},
      {"name": "position_status", "input_type": "select", "mutable": false,
       "default_value": "unset", "values": ["unset", "inside", "outside", "unknown"]},
      {"name": "clutter_status", "input_type": "select", "mutable": false,
       "default_value": "unset", "values": ["unset", "no", "yes", "unknown"]},
      {"name": "uncertain", "input_type": "checkbox", "mutable": false,
       "default_value": "false", "values": ["false"]},
      {"name": "reason", "input_type": "select", "mutable": false,
       "default_value": "none", "values": ["none", "OCC", "BND", "SMALL", "AMB", "GEO", "OTHER"]}
    ]
  }
]
```

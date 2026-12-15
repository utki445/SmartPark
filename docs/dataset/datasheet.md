# Datasheet: Two-Wheeler Parking Compliance Dataset v1.0.0-pre

Structured after Gebru et al., *Datasheets for Datasets* (Communications of the
ACM, 2021). Every answer below is limited to what is actually known; where
something was not recorded, it says so.

## 1. Motivation

**For what purpose was the dataset created?**
To develop and evaluate per-vehicle parking-compliance assessment for parked
two-wheelers: whether each vehicle is at a wrong angle, outside the permitted
area, or cluttering other vehicles. Existing parking datasets label occupancy
of car bays, not the compliance of individual two-wheelers in unmarked areas.

**Who created it, and on whose behalf?**
Utkarsh Persai, Devansh Rathore and Arka Jyoti Mahaptra, students of the School
of Computer Science and Engineering (SCOPE), supervised by Dr Goutam Majumder,
as part of a student research project (Smart Park).

**Who funded it?**
No funding has been declared for this dataset.

## 2. Composition

**What do the instances represent?**
Images of one campus two-wheeler parking area, and within them, individual
parked two-wheelers (motorcycles and scooters).

**How many instances are there?**
100 images; 1,114 annotated vehicles (4 to 17 per image, mean 11.1).

**What data does each instance consist of?**
- Image: JPEG, 960 x 1280 pixels, with an embedded Display P3 colour profile.
- Vehicle: an instance polygon (pixels, 16 to 232 vertices, median 95), its
  bounding box and area, and three binary attributes.

| Attribute | Values | Count (share) |
|---|---|---|
| `angle_status` | proper / wrong_angle | 737 / 377 (66.2% / 33.8%) |
| `position_status` | inside / outside | 883 / 231 (79.3% / 20.7%) |
| `clutter_status` | no / yes | 593 / 521 (53.2% / 46.8%) |
| `parking_status` (derived) | proper / violation | 277 / 837 (24.9% / 75.1%) |

`parking_status` is a violation if and only if the angle is wrong, the position
is outside, or clutter is yes. The value recorded in CVAT matches this rule on
all 1,114 rows; both the derived and recorded values are released.

**Is it a sample of a larger set?**
It is a convenience sample: 100 photographs from one parking area on one
occasion. It is not representative of other sites, times of day, weather,
seasons or camera heights.

**Is there a label or target?**
Yes, the three attributes, and the derived `parking_status`.

**Is any information missing?**
- Capture date, time and device were not recorded. The source files contain no
  EXIF metadata. The timestamps in the original filenames
  (`photo_N_2026-09-06_23-11-27.jpg`) cover all 100 images within five seconds
  (23:11:27 to 23:11:32), so they record when the files were saved or exported,
  not when the photographs were taken. The session is dated 2026-09-06 from
  these filenames; the photographs were taken on or before that date.
- The reference for `position_status` (the boundary of the permitted area) was
  not written down for this set.
- Some vehicles in the images may be unannotated: the outlines are model output
  and were not checked for missed vehicles (see Section 4).

**Are there relationships between instances?**
Vehicles in the same image share a viewpoint and illumination and are not
independent; evaluation must group by image. One pair of images is a near
duplicate (`campusA_s01_img0022` and `campusA_s01_img0030`, correlation 0.98
on a 32x32 grey-level signature); the remaining images are about 99 distinct
viewpoints.

**Are there recommended splits?**
`splits/repeated_group_cv_folds.json` reproduces exactly the image-grouped
five-fold cross-validation (seeds 42 to 51) used for every reported result.
`splits/canonical_split_v1.json` (70/10/20 images, seed 42, near-duplicates kept
together) is for future users and is not used by any reported result.

**Are there errors, sources of noise or redundancies?**
- Polygons are uncorrected model output (Section 4). 417 of 1,114 are not valid
  simple polygons: traced mask contours with one-pixel strands and pinch points
  where the outline touches or crosses itself. They are released unrepaired.
- Labels come from a single annotator, before any written rubric. No
  inter-annotator agreement has been measured, so the label noise rate is unknown.
- One near-duplicate image pair.

**Is the dataset self-contained?**
Yes. It does not depend on external resources.

**Does it contain confidential data, or data that identifies people?**
Possibly. The images were taken in a public area of the campus and may show
people, faces and vehicle number plates. **Faces and number plates have NOT been
redacted.** Number plates link vehicles to their registered owners. The access
terms therefore forbid identifying people or owners and publishing images in
which faces or plates are legible (`LICENSE_DATA.txt`).

**Does it identify sub-populations?**
No demographic or personal attributes are labelled.

## 3. Collection process

**How was the data acquired?**
Photographs taken by the project team at one campus two-wheeler parking area
(site `campusA`, session `s01`). The camera device was not recorded. The original camera files, if they exist, are not part of the
project data; the files used carry no EXIF metadata.

**What mechanisms or procedures were used?**
No written capture protocol existed for this set. Viewpoints vary freely
(only 1 of 4,950 image pairs is near-identical under a 32x32 grey-level
correlation heuristic; this does not measure camera pose). A written capture protocol now
exists for future sites (`docs/data_collection/RAILWAY_DATA_GUIDELINES.md`).

**Who was involved, and how were they compensated?**
The student authors, as part of their research project.

**Over what timeframe?**
Not recorded. The images are treated as one collection (session `s01`), taken
on or before 2026-09-06, the date in the filenames; those timestamps span five
seconds and are export times, not capture times (see Section 2).

**Were ethical review processes conducted?**
**No.** No ethics review has been carried out, and institutional permission to
photograph for, or publish, a dataset has not yet been obtained.

**Were the people in the images notified, or did they consent?**
No. People were not deliberately photographed, but no notice was given and no
consent was collected.

**Has an analysis of the potential impact on data subjects been conducted?**
Not yet. It is a precondition of public release.

## 4. Preprocessing, cleaning and labelling

**Geometry.** Instance polygons were produced by CVAT's automatic annotation
using the `yolov8n-seg` model, and **were not corrected by hand**. Evidence
(`data/cvat/annotation_provenance.json` in the project repository): `yolov8n-seg`
recovers all 1,114 instances with mean IoU 0.929, against 0.75 to 0.80 for other
YOLOv8 models; the polygons have 70 to 110 vertices on a 1/480 and 1/640 grid,
the signature of contour tracing over a raster mask. Consequently, detection
scores computed against these polygons measure agreement with `yolov8n-seg`,
not accuracy, and `yolov8n-seg` is excluded from detector comparisons.

**Attributes.** `angle_status`, `position_status` and `clutter_status` were set
by hand in CVAT by **a single annotator**, **before any written rubric existed**
(`rubric_version` = "none (pre-rubric)"). No second annotator labelled any image,
and **no inter-annotator agreement has been measured**. The position reference
was not formally defined for this set. The rubric written afterwards for new
data is described in `annotation_handbook.md`.

**Linking geometry and attributes.** CVAT exported polygons and attributes
separately with no shared key; polygon line k of an image's label file
corresponds to attribute row `object_id` k. This correspondence was checked
(equal counts in all 100 images; a within-image permutation test of labels
against independent geometry, AUC 0.018 against a null mean of 0.412,
p = 0.0025) and then resolved once, at export, into permanent `instance_id`
values. All released files join on `instance_id`.

**Image preprocessing.** None to pixel data. Metadata segments (EXIF, XMP,
IPTC, comments) are removed losslessly at export; none were present in any of
the 100 source files, so the released files are byte-identical to the sources.
The ICC colour profile is kept.

**Is the raw data saved?**
The CVAT export (`data/cvat/batch1`) is kept in the project repository;
`metadata/images.csv` records the SHA-256 of each original file.

## 5. Uses

**What has the dataset been used for?**
The experiments in the associated manuscript: attribute classification from
geometry and appearance features, end-to-end evaluation with detectors, and
controlled ablations. `reproducibility/experiment_manifest.json` lists every
result file, the script and command that produced it, and its hash.

**What should it not be used for?**
- Evaluating `yolov8n-seg`, or claiming detector accuracy, against its polygons.
- Claims of generalisation beyond one parking area and one session.
- Treating the labels as validated ground truth: they are single-annotator.
- Identifying, tracking or penalising individual people or vehicle owners.
- Redistribution elsewhere, commercial use, or publishing images in which faces
  or plates are legible (`LICENSE_DATA.txt`).

**Could the composition affect future uses?**
Labels reflect one person's unwritten judgement of angle, position and clutter
at one site. A model trained on them learns that judgement and that site.

## 6. Distribution

**Will the dataset be distributed?**
Yes. At the supervisor's request, version 1.0.0-pre is publicly accessible
through a Google Drive link ("anyone with the link") for review and
reproduction of the associated manuscript. Faces and number plates are not
redacted in this version.

**Licence.** No open licence has been granted. Access terms (`LICENSE_DATA.txt`)
permit research use with citation and forbid identifying people or vehicle
owners, publishing images in which faces or plates are legible, redistribution
and commercial use. Removal requests go to the supervisor. An open licence
would not clear the privacy rights of the people and owners shown, so one will
be chosen only for a redacted version, after institutional permission.

**Export controls or other restrictions?** None known.

## 7. Maintenance

**Who maintains it?** The authors, under the supervision of Dr Goutam Majumder
(SCOPE).

**Will it be updated?** Yes. Planned: face and plate redaction, institutional
permission and a licence (1.0.0); double annotation of 25 campus images under
rubric v1.0 with agreement statistics; a railway-station site (`railwayA`)
labelled under rubric v1.0 with hand-corrected outlines (1.1.0). Changes are
recorded in `CHANGELOG.md`.

**Will older versions remain available?** Identifiers are permanent: an
`image_id` or `instance_id` is never reassigned to different content. Each
version is fixed by `checksums.sha256`.

**How can others contribute or report errors?** Contact the supervisor.

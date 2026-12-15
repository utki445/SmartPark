# Changelog

All notable changes to this dataset. Versions follow semantic versioning:
MAJOR for changes to existing labels, geometry or identifiers; MINOR for added
images, sites or annotation layers; PATCH for documentation and packaging.

## [1.0.0-pre] — 2026-10-20 (pre-release, not for public distribution)

First packaging of the campus data as a versioned research object.

### Added
- Permanent identifiers `campusA_s01_imgNNNN` and `campusA_s01_imgNNNN_objMMM`
  (`scripts/dataset_ids.py`). The positional CVAT correspondence (label line k
  of an image corresponds to attribute row object_id k) is resolved once, at
  export; every released file joins on `instance_id`.
- COCO instance-segmentation file, and a per-instance attribute table with
  explicit `geometry_source`, `attribute_source` and `rubric_version` columns.
- The exact repeated grouped CV folds used by the paper, and a canonical
  70/10/20 split for future users (not used by the paper).
- Per-image metadata with SHA-256 of original and released files, an automated
  QC report, a reproducibility manifest, a datasheet and an annotation handbook.

### Changed relative to the working copy (`data/cvat/batch1`)
- Images renamed to `<image_id>.jpg`. Metadata segments (EXIF, XMP, IPTC,
  comments) are removed losslessly; none were present in the sources, so the
  released bytes are identical to the originals.
- Labels, polygons and image pixels are unchanged.

### Known issues, not fixed in this version
- Polygons are uncorrected `yolov8n-seg` output; 417 are not valid simple polygons.
- Single annotator, no written rubric, no agreement measurement.
- Faces and number plates not redacted; rights and ethics clearance pending.
- One near-duplicate image pair.

### Planned for 1.0.0
- Redaction of faces and number plates, institutional permission, and a licence.
- Double annotation of 25 campus images under rubric v1.0, with agreement statistics.

### Planned for 1.1.0
- Railway-station site (`railwayA`), labelled under rubric v1.0 with
  hand-corrected outlines.

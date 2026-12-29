# Site B (railway parking) evaluation

Status: 27 December 2026. Detection carries over from Site A (campus) to Site B; the attribute classifiers do not.

Site B was used only for testing. The classifiers were fitted on Site A and applied unchanged. Site B photographs and per-vehicle labels are not in this repository, because the photographs show number plates and location stamps. Only totals are published here. The photographs are available through [Google Drive](https://drive.google.com/drive/folders/1k6bIKG-O9hNoq3PAgdVzEFxZj2aA_pt_?usp=sharing); the labels are held back until the inter-annotator agreement study is complete.

## Data

| | Site A | Site B |
|---|---|---|
| Photographs | 100 | 135 |
| Annotated two-wheelers | 1,114 | 1,267 |
| Wrong angle / outside / clutter | 377 / 231 / 521 | 7 / 5 / 10 |
| Any violation | 837 | 12 |
| Unknown labels (angle / position / clutter) | none | 226 / 246 / 225 |

All 12 Site B violations carry the annotator's "uncertain" flag, and some show the same vehicle in more than one photograph. Unknown labels are excluded for the attribute concerned.

## Detection (confidence 0.25, IoU 0.5, image size 640)

| Detector | Site A P / R / F1 | Site B P / R / F1 |
|---|---|---|
| YOLOv8n-seg | excluded (likely source of the Site A polygons) | 0.686 / 0.622 / 0.653 |
| **YOLOv8s-seg (paper)** | 0.753 / 0.806 / 0.779 | 0.715 / 0.751 / 0.732 |
| YOLOv8m-seg | 0.739 / 0.768 / 0.753 | 0.856 / 0.810 / 0.832 |
| YOLO11n-seg | 0.824 / 0.763 / 0.793 | 0.772 / 0.628 / 0.693 |
| YOLO11s-seg | 0.758 / 0.800 / 0.779 | 0.768 / 0.795 / 0.781 |

YOLO11s-seg minus YOLOv8s-seg, paired image bootstrap: Site A F1 95% interval -0.015 to +0.016; Site B +0.032 to +0.065. The reference polygons are model-generated at both sites (Site A: most likely YOLOv8n-seg; Site B: reported as YOLO11x-seg), so scores measure agreement with those polygons and each site may favour one model family.

## Attributes (macro-F1, YOLOv8s-seg)

| Attribute | Site A cross-validated | Site A model on Site B | Always "no violation", Site B | Within Site B | Both sites in training, tested on Site B |
|---|---|---|---|---|---|
| Angle | 0.594 | 0.496 | 0.499 | 0.502 | 0.496 |
| Position | 0.787 | 0.078 | 0.499 | 0.520 | 0.487 |
| Clutter | 0.586 | 0.066 | 0.498 | 0.503 | 0.495 |

False-alarm rates of the Site A model at Site B: angle 1.0%, position 92.0%, clutter 93.6%. With 3 to 7 detected positives per attribute, Site B recall and within-site scores are not reliable estimates.

## Why the classifiers do not transfer

1. **Camera distance.** The median vehicle box covers 7.9% of a Site B photograph and 1.3% of a Site A photograph.
2. **Label meaning.** Every Site A "outside" vehicle lies within 14 px of the left or right photograph edge. At the same relative distance, 285 Site B vehicles are labelled "inside".

Dropping the area feature, or standardising with Site B feature statistics, reduces the position and clutter false alarms but does not beat the "no violation" baseline. Training on both sites lowers Site A macro-F1 (angle 0.368, position 0.727, clutter 0.366). These checks are exploratory.

## Reproduce

Needs the Site B files in `data/siteB_raw/` (photographs on Google Drive, labels not yet released) and the weights in the repository root.

```bash
python scripts/siteb_detect.py --site A --weights yolov8s-seg.pt   # repeat for site B and each detector
python scripts/eval_site_b.py
python scripts/siteb_detector_compare.py
python scripts/siteb_pooled_training.py
```

Outputs in `data/cvat/`: `siteB_results.json`, `siteB_results_table.csv`, `siteB_detector_compare.json`, `siteB_pooled_training.json`.

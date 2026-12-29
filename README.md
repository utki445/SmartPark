# Smart Park — Per-Vehicle Two-Wheeler Parking Compliance

Code, results and reproduction instructions for the manuscript

> **Per-Vehicle Two-Wheeler Parking Compliance from Instance and Neighbourhood Geometry: Dataset, Baselines and Failure Analysis**
> Utkarsh Persai, Devansh Rathore, Arka Jyoti Mahaptra — supervised by Dr Goutam Majumder, School of Computer Science and Engineering (SCOPE).

Smart Park judges every parked two-wheeler in a photograph individually — is it outside the parking area, at a wrong angle to its row, or cluttered — from the geometry of the vehicle and its neighbours, without parking zones drawn for each camera. It also includes a working web system (FastAPI + dashboard) that records violations with evidence, links them to registered owners and sends e-mail notices.

| | |
|---|---|
| Paper (PDF) | [`docs/SmartPark_Research_Report.pdf`](docs/SmartPark_Research_Report.pdf), LaTeX source in [`docs/latex/`](docs/latex/) |
| Dataset, Site A (campus, 100 photographs) | **Google Drive:** https://drive.google.com/drive/folders/1WbY3kKKIbo8pGFjNygVi4Q9R7WBrFYAU |
| Dataset, Site B (railway parking, 135 photographs) | **Google Drive, access on request:** https://drive.google.com/drive/folders/1k6bIKG-O9hNoq3PAgdVzEFxZj2aA_pt_ |
| Complete package (dataset + original CVAT export + all models + results, one zip) and model files | **GitHub Release:** https://github.com/utki445/SmartPark/releases/tag/v1.0.0-pre |
| Dataset documentation | [`docs/dataset/`](docs/dataset/) — datasheet, annotation handbook, access terms |

---

## 1. What is in this repository

```
api/            FastAPI service (REST + WebSocket) and dashboard hosting
compliance/     zone rules, learned attribute classifier, instance/neighbour features
detection/      YOLOv8 vehicle detector, plate detector + EasyOCR
database/       SQLAlchemy models (SQLite)
notification/   e-mail notices (SMTP)
dashboard/      single-page web dashboard (HTML, CSS, JS, Chart.js)
config/         settings (all thresholds), zone configuration
scripts/        every experiment, figure and package build (see Section 4)
tests/          unit and API tests
data/cvat/      result files behind every table + annotations (labels, attributes, manifest)
data/iaa/       pre-registered selection for the inter-annotator agreement study
docs/           paper, dataset documentation, literature search log, figures
```

The 100 photographs and the model weights are **not** in this repository; get them from the Release or Google Drive (Section 2).

## 2. Get the data and models

Download `SmartPark_Dataset_v1.0.0-pre.zip` (≈ 217 MB) from the [GitHub Release](https://github.com/utki445/SmartPark/releases/tag/v1.0.0-pre) and verify it. The same dataset files can be browsed individually on [Google Drive](https://drive.google.com/drive/folders/1WbY3kKKIbo8pGFjNygVi4Q9R7WBrFYAU).

```bash
# Windows PowerShell
Get-FileHash SmartPark_Dataset_v1.0.0-pre.zip -Algorithm SHA256
# expected: 12b94cdfb3c42f6c27daeda85f4b990476e6155ee7b42c9a6de6507becc66c03
```

Then place its contents in the repository:

| From the zip | To |
|---|---|
| `original_cvat_export/images/*` | `data/cvat/batch1/images/` |
| `models/attribute_classifier.pt`, `models/plate_detector.pt` | `data/models/` |
| `models/vehicle_detector_finetuned.pt` | `data/models/vehicle_detector.pt` |
| `models/yolov8s-seg.pt`, `models/yolov8m.pt`, `models/yolov8n-seg.pt` | repository root |

The `two_wheeler_compliance_v1.0/` folder in the zip is the dataset release itself (COCO annotations, attribute table keyed by permanent `instance_id`, the 10×5 image-grouped folds, metadata, checksums, datasheet). `results/` duplicates `data/cvat/` for convenience.

### Site B photographs

The 135 photographs of the second site are in a separate [Google Drive folder](https://drive.google.com/drive/folders/1k6bIKG-O9hNoq3PAgdVzEFxZj2aA_pt_) as `SmartPark_SiteB_images_v1.0.zip` (≈ 462 MB). Access is on request, because number plates are legible and some photographs carry a printed location and time stamp: open the link, choose **Request access**, and state your name, institution and purpose. The same access terms apply.

SHA-256: `755ca03cdd2a6934b72c4f230e6bcd7e48058f7b7581f0afc7dab2fc3a578055`

Extract the zip into `data/siteB_raw/`. The per-vehicle Site B labels are held back until the inter-annotator agreement study is complete, so the evaluation in Section 4 cannot be rerun from the photographs alone. Totals are in [`docs/SITE_B_EVALUATION.md`](docs/SITE_B_EVALUATION.md).

**Access terms:** research use with citation; no open licence; faces and number plates are **not** redacted — do not attempt to identify people or vehicle owners, and do not publish images in which faces or plates are legible. See `docs/dataset/LICENSE_DATA.txt`.

## 3. Install

Tested on Windows 11, Python 3.14, CPU only (Intel Core i5-13420H, 16 GB).

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
pip install requests reportlab # literature search and PDF tooling only
```

Exact versions used for the paper: `environment.yml` and `requirements.lock` (also in the zip under `two_wheeler_compliance_v1.0/reproducibility/`). Key versions: PyTorch 2.13 (CPU), Ultralytics 8.4.126, OpenCV 5.0, EasyOCR 1.7.2, FastAPI 0.141.1, SQLAlchemy 2.0.52.

## 4. Reproduce the results

Every classifier is seeded (seed 42; repeats use seeds 42–51), so each script reproduces its reported values exactly. Each script writes the JSON/CSV shown; the committed copies in `data/cvat/` are the ones the paper quotes.

**Check that the paper quotes the result files verbatim (no data needed):**

```bash
python scripts/paper_numbers.py --check
# 66/66 table rows and key figures found verbatim in main.tex
```

**Regenerate each result (needs the data and models from Section 2):**

| Paper result | Command | Output |
|---|---|---|
| §3.2, Table 4 (dataset checks) | `python scripts/dataset_checks.py` | `data/cvat/dataset_checks.json` |
| §3.3 (annotation provenance) | `python scripts/annotation_provenance.py` | `data/cvat/annotation_provenance.json` |
| Table 8 (rule-set ceiling) | `python scripts/derive_geometric_ceiling.py` | `data/cvat/geometric_ceiling.json` |
| Tables 9–10 (feature ablation, 10×5 CV, nested) | `python scripts/eval_feature_ablation_repeated.py` | `data/cvat/feature_ablation_repeated.json`, `feature_ablation_predictions.csv` |
| Table 11 (configuration 1) | `python scripts/eval_end_to_end.py --model stock` | `data/cvat/endtoend_stock_conf0.25.json` |
| Table 12 (geometry sources) | `python scripts/eval_end_to_end.py --model gt` and `python scripts/train_attribute_probe.py --features geom` | `data/cvat/control_gt_boxes.json`, `probe_geom_m1.6.json` |
| Table 13 (system level, all 1,114 vehicles) | `python scripts/eval_system_level.py --weights yolov8s-seg.pt --seg --repeats 10` | `data/cvat/system_level.json`, per-vehicle `system_level_records.csv` |
| Tables 14–15, thinning curve (controlled ablation) | `python scripts/eval_controlled_ablation.py --no-seg` | `data/cvat/controlled_ablation.json` |
| Table 16 (orientation sources) | `python scripts/eval_seg_orientation.py --weights yolov8s-seg.pt` | `data/cvat/seg_orientation.json` |
| Table 17 (detectors) | `python scripts/eval_end_to_end.py --model stock` / `--model custom`, plus the Table 16 command | `data/cvat/endtoend_*.json` |
| §3.9 (processing time) | `python scripts/measure_latency.py` | `data/cvat/latency.json` |
| Figures 1–6 | `python scripts/make_report_figures.py`, `python scripts/make_project_figures.py` | `docs/figures/` |
| Dataset package and QC | `python scripts/export_release.py` then `python scripts/verify_release.py` | `dist/two_wheeler_compliance_v1.0/` |
| Literature search (§2) | `set LITSEARCH_MAILTO=you@example.com` then `python scripts/literature_search.py` | `docs/literature/` |
| Served attribute model | `python scripts/train_attribute_model.py --weights yolov8s-seg.pt --seg` | `data/models/attribute_classifier.pt` |

**Results added after the manuscript build (December 2026):**

| Result | Command | Output |
|---|---|---|
| Site B external test, YOLOv8 and YOLO11 ([summary](docs/SITE_B_EVALUATION.md)) | `python scripts/siteb_detect.py`, then `python scripts/eval_site_b.py` | `data/cvat/siteB_results.json`, `siteB_results_table.csv` |
| YOLO11s-seg against YOLOv8s-seg | `python scripts/siteb_detector_compare.py` | `data/cvat/siteB_detector_compare.json` |
| Training on both sites (exploratory) | `python scripts/siteb_pooled_training.py` | `data/cvat/siteB_pooled_training.json` |
| Feature groups B1–B7 | `python scripts/eval_feature_groups.py` | `data/cvat/feature_groups.json`, `feature_groups_table.csv` |
| Controlled ablation after the sparse-scene neighbour fix | `python scripts/eval_controlled_ablation.py --no-seg` | `data/cvat/controlled_ablation_after_fix.json` |

In short: detection carries over to the second site (F1 0.779 at Site A, 0.732 at Site B), but the attribute classifiers do not. The current code produces the after-fix ablation values; `controlled_ablation.json` holds the earlier values quoted in the manuscript PDF.

Table 7 (failure modes of the zone engine) records observations made during development; they are in the commit messages of the original development history and are not regenerated by a script.

**Known limitation (also stated in the paper):** in configuration 2 the orientation feature is the minimum-area-rectangle angle modulo 90°, which does not distinguish perpendicular orientations. The polygon feature ablation (Tables 9–10) uses the long-axis angle and is unaffected.

## 5. Run the tests

```bash
python -m unittest discover -s tests -v
```

28 tests: zone geometry, rule engine, instance features, the learned stage, plate format, dataset IDs, and the API end to end on a campus image (the API tests need the data and models).

## 6. Run the system

```bash
copy .env.example .env         # then edit if you want e-mail (Section 7)
python -m uvicorn api.main:app --port 8000
```

Open http://localhost:8000. On Windows, `start_demo.bat` starts the server and a local mail server together and opens the dashboard and the inbox; `stop_demo.bat` stops them.

Pages: **Detect Violations** (upload, numbered detections, per-vehicle position/angle/clutter with confidences, plate crops, confirm-and-notify), **Violation Log**, **Zone Editor** (optional bays, automatic angle calibration), **Owner Database**, **Analytics**. Only `position_status` raises a violation automatically; angle and clutter are shown for information.

## 7. E-mail

`scripts/local_mail_server.py` is a local SMTP server (port 1025) with an inbox page at http://localhost:8025, so notices never reach real people during testing. Owners whose address ends in `.local` are delivered there. For Gmail, set in `.env`: `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, `SMTP_SECURITY=starttls`, `SMTP_USER=<address>`, `SMTP_PASSWORD=<16-letter app password>`. Never commit `.env`.

## 8. Citation

```bibtex
@misc{persai2026smartpark,
  title  = {Per-Vehicle Two-Wheeler Parking Compliance from Instance and Neighbourhood Geometry: Dataset, Baselines and Failure Analysis},
  author = {Persai, Utkarsh and Rathore, Devansh and Mahaptra, Arka Jyoti},
  year   = {2026},
  note   = {Manuscript and dataset v1.0.0-pre. School of Computer Science and Engineering (SCOPE). Supervisor: Dr Goutam Majumder}
}
```

## 9. Contact

Dr Goutam Majumder, School of Computer Science and Engineering (SCOPE) — including requests to remove an image.

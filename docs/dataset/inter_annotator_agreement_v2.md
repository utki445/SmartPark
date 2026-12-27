# Inter-annotator agreement for SmartPark · Two-site rating kit v2

This guide describes the proposed two-site attribute study. It contains no measured agreement results. Two reviewers rate the same marked vehicles independently. The study measures reproducibility of attribute judgements on fixed targets. It does not measure how often reviewers detect the same vehicles or how accurately they draw outlines.

## 1. Confirm the study version before scoring

The [registered campus selection](../../data/iaa/campus_overlap_v1.json) uses a stratified sample of 281 assessment and 59 practice records. The offline two-site kit uses a different selection. Its Site A sample contains 280 assessment and 50 practice records. The identifiers differ too.

Record the chosen protocol, date, rubric version, reason for any change, who has already seen labels and whether rating or analysis has begun. If reporting the registered campus analysis, use its original selection. Report the two-site study separately and disclose deviations. Never present the v2 sample as the registered sample or combine estimates from the two designs.

| Kit v2 phase | Site A photos | A records | Site B photos | B records | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| Practice | 5 | 50 | 5 | 39 | Calibration only |
| Primary | 25 | 280 | 25 | 228 | Site-specific agreement |
| Supplement | 0 | 0 | 10 | 116 | Separate descriptive check |

Each reviewer completes 89 practice records and 624 independent records. The primary sample contains 508 records. The independent interface mixes the primary and supplementary records.

For the primary sample, the coordinator sorted the original filenames within each site, excluded the known near-duplicate pair 0022 and 0030 at Site A and shuffled each list separately with Python `random.Random(42)`. The first 25 photos per site form the primary set. The extra Site B set deliberately enriches rare cases using previous labels. Practice uses the next five eligible photographs per site after excluding the other sets. Preserve the private selection manifest. Never pool the enriched records with the primary sample.

## 2. Set up separate workspaces

1. The coordinator gives R1 and R2 separate copies of the offline kit's `Rate.html` (or `Rate_v2.html`), the adjacent `Photos_A` folder, the same final Site B JPEGs and the same written instructions.
2. Keep the files outside the Git checkout. Keep the selection manifest, existing ratings, CVAT overlays and model predictions away from reviewers. Record any previous exposure. A reviewer running inference should leave predictions unopened until both ratings are locked.
3. Extract the kit, open the HTML locally in Chrome or Edge, select R1 or R2 and choose **Load Site B folder**. Select `Site_B_Final_135`. Check target alignment on each site during practice.
4. If reference polygons or IDs have changed, reconcile the version with the coordinator before continuing. Both reviewers must see identical targets.

## 3. Calibrate on practice photographs

Select **Practice**. Rate the 89 targets separately. Save each progress file. Discuss disagreements on practice cases only. Agree on a dated rubric and freeze it before independent work. The [annotation handbook](annotation_handbook.md) describes the historical campus data and other annotation procedures. Keep differences between those procedures and this rerating exercise explicit.

| Field | Judgement |
| --- | --- |
| Angle | Compare the vehicle axis with its row, treating opposite facing directions as equivalent. Use visible guides if needed. Select `wrong_angle` for a deviation clearly greater than approximately 30° or a vehicle crossing the row. Otherwise select `proper` if assessable. |
| Position | Use the intended parking area and visible wheel contacts. Select `inside` when both are inside or `outside` when either is clearly beyond the boundary. The edge of the photograph is never sufficient evidence. Straight alignment alone does not establish position. |
| Clutter | Select `yes` for visible obstruction, double parking, contact or inadequate clearance to leave. Select `no` when clearance appears adequate. Density or apparent overlap in a flat image alone is insufficient. |

Use `unknown` separately for each attribute with insufficient evidence. For example, a vehicle can have a clear orientation and an uncertain position. A blank field is incomplete.

## 4. Rate independently

1. Select **Independent ratings**. Work alone without discussing individual examples or comparing progress files.
2. Locate the yellow target in the full scene. Complete Angle, Position, Clutter and Flag. Use `none` when no issue applies. Notes are optional.
3. Flag a bicycle or rider with `bicycle` or `rider`. Flag two records apparently marking the same vehicle within one photo as `possible_duplicate`. Two distinct overlapping vehicles alone do not indicate duplication. If a box covers two vehicles with no identifiable target, choose `unclear_target` and mark the affected attributes unknown. Keep each record and document extra issues in notes.
4. Click **Next**. Version 2 checks required fields and returns to unanswered records in the current photograph before advancing. Different IDs may look similar.
5. Use **Save progress** regularly and before closing. For a later session, select the same rater ID, load the Site B folder again and choose **Resume JSON** with your latest checkpoint.
6. At 624 completed records choose **Export completed study CSV**. Send only your own file, `R1_ratings.csv` or `R2_ratings.csv`, privately to the coordinator.

## 5. Score before discussing differences

The coordinator locks both original CSVs, checks that each contains exactly one entry per expected ID and runs the offline kit's scorer in a private working directory. Keep `study.csv`, both CSVs and `analyse.py` together. Use Python 3.9 or later.

```sh
python analyse.py
```

- `agreement.csv` contains estimates by site, sample and attribute.
- `cross_tabs.csv` contains the paired category counts. Check the marginal counts and unknown frequencies for both reviewers.
- `review_after_scoring.csv` lists disagreements and flagged records. Keep this file private.

The v2 primary analysis uses observed agreement and unweighted Cohen's kappa across three categories, including unknown. The secondary analysis uses pairs known to both reviewers and reports binary agreement, kappa and positive and negative agreement. Report the paired denominator for each attribute. Report an undefined coefficient as unavailable.

For each primary site, the kit resamples photographs with replacement 2,000 times using seed 42, retaining their vehicle records together. It reports percentile 95% intervals when at least 1,900 replicates are defined. Report valid replicate counts and flag sparse categories. Dependence between different views of the same scene may remain. The supplementary analysis is descriptive.

### Choosing the correct script

The offline kit's `analyse.py` accepts the two named CSVs with text labels. The repository's [binary analysis](../../scripts/agreement_analysis.py) expects long-form site files with 0, 1 or U and reports binary kappa and Gwet's AC1. The [CVAT comparison](../../scripts/inter_annotator_agreement.py) pairs XML exports by geometry. These workflows have different inputs and estimands. Keep the scoring method fixed and identify it in the paper.

## 6. Adjudicate and report

After scoring, discuss disagreements and record each resolution and reason in a separate version. Preserve both independent submissions. Check the historical Site A image-edge association separately. Rerating agreement alone cannot establish the validity of earlier labels. Recompute affected results after any changes to the reference data.

Publish only reviewed aggregate statistics and methods. Keep photos, target lists, per-vehicle ratings, JSON checkpoints, notes and adjudication logs outside this public repository. Respect the [dataset access terms](LICENSE_DATA.txt).

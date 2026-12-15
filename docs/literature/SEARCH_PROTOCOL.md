# Literature search protocol (gap claims G1 and G3)

This search tests the absence claims G1 and G3 in Table 3 of `docs/latex/main.tex`.
Everything below describes what `scripts/literature_search.py` and the screening actually did.

## Files

| File | Content |
|---|---|
| `scripts/literature_search.py` | Runs the queries, snowballing, de-duplication and keyword pre-filter. Merges the manual decisions. `--screen-only` re-runs screening offline from the saved log. |
| `search_log.json` | Run date. For each query: exact string, field, filters, sort, top-N, per-query UTC time, hit count, the OpenAlex interpretation of the query, and every retrieved record (id, DOI, title, year, venue, type, abstract). |
| `candidates.csv` | The 548 de-duplicated records, with the sources that returned each one. |
| `manual_screening.csv` | The screener's decision and reason for every record that the keyword pre-filter did not exclude, keyed by DOI or OpenAlex id. |
| `screening.csv` | A decision (`include`/`exclude`), the stage that made it (`keyword-prefilter`/`manual`) and a one-line reason for every one of the 548 records. |

## Databases and run date

- **OpenAlex** works API (`https://api.openalex.org/works`), using the `title_and_abstract.search` filter with boolean queries, `publication_year:2020-2026`, sorted by `relevance_score:desc`. The top 50 results per query were kept.
- **CrossRef** works API (`https://api.crossref.org/works`), using `query.bibliographic` (keywords only, because CrossRef has no boolean operators), `from-pub-date:2020-01-01,until-pub-date:2026-12-31`, sorted by relevance. The top 25 results per query were kept. CrossRef "hit counts" are the number of works that match *any* query term (0.5 to 3.4 million), so they do not measure relevance and are recorded only for completeness.
- **Run date:** 2026-10-20 (UTC 08:54–08:55). Both APIs were called with a `mailto` contact address (the polite pool; set `LITSEARCH_MAILTO` to re-run). A re-run will return somewhat different counts as the indexes change.

## Query families (exact strings)

| ID | Family | OpenAlex `title_and_abstract.search` (hits, 2020–2026) | CrossRef `query.bibliographic` |
|---|---|---|---|
| F1 | Two-wheeler parking violation/compliance | `(motorcycle OR motorbike OR "two-wheeler" OR scooter) AND parking AND (violation OR illegal OR improper OR compliance OR orientation OR angle)` (186) | `motorcycle two-wheeler parking violation detection` |
| F2 | Illegal/improper parking detection, CV | `("illegal parking" OR "improper parking" OR "parking violation" OR "wrong parking" OR "double parking" OR "parking violations") AND (camera OR video OR image OR vision OR YOLO OR "deep learning")` (191) | `illegal parking detection computer vision deep learning` |
| F3 | Per-vehicle compliance / parking behaviour from images | `parking AND (compliance OR "parking rule" OR "parking rules" OR "parking behavior" OR "parking behaviour" OR misaligned OR misparked) AND (camera OR video OR image OR vision OR "deep learning")` (97) | `parking compliance vehicle camera deep learning` |
| F4 | Automatic parking-space/slot discovery | `("parking space" OR "parking slot" OR "parking spot" OR "parking stall") AND (automatic OR unsupervised OR discovery OR "manual annotation" OR "manual labeling" OR "manually defined") AND (camera OR video OR image OR vision)` (234) | `automatic parking space detection without manual annotation camera` |
| F5 | Parking datasets/benchmarks | `(PKLot OR CNRPark OR "CNRPark-EXT" OR "parking dataset" OR "parking lot dataset" OR "parking benchmark" OR "parking image dataset")` (213) | `parking lot image dataset benchmark PKLot CNRPark` |
| F6 | Vehicle orientation in parking scenes | `(orientation OR "heading angle" OR "oriented bounding box" OR "rotated bounding box" OR yaw OR "vehicle angle") AND ("parked vehicle" OR "parked vehicles" OR "parking lot" OR "parking space" OR "parked motorcycles" OR "parked cars")` (166) | `parked vehicle orientation estimation oriented bounding box parking lot` |

## Citation snowballing (OpenAlex)

| Seed | OpenAlex id | Backward (`referenced_works`; listed / resolved) | Forward (`cites:` filter) |
|---|---|---|---|
| Bakri et al. 2026, doi:10.46604/peti.2026.16020 | see `search_log.json` | 28 / 28 | 0 |
| Makmur et al. 2025, doi:10.46604/aiti.2024.14075 | see `search_log.json` | 26 / 26 | 3 |
| Sharma et al. 2023, doi:10.3390/s23135843 | see `search_log.json` | 34 / 33 | 76 |

Backward references were collected without a year filter. Rule E1 then excludes the ones published before 2020. Snowballing was done for one round only, and only from these three seeds.

## Eligibility criteria (fixed before screening)

**Include** a record only if it meets all of I1, I2 and at least one of I3a–I3d.

- **I1.** It is vision-based: it analyses camera, video, aerial or satellite imagery.
- **I2.** It concerns parked vehicles observed by monitoring infrastructure (a fixed, mobile-patrol, dash, drone or satellite camera), not the ego vehicle parking itself.
- **I3a.** It detects parking violations or compliance for vehicles or events.
- **I3b.** It introduces a parking image dataset or benchmark.
- **I3c.** It locates parking spaces or slots automatically, which removes manual space configuration.
- **I3d.** It estimates the orientation of parked vehicles.

**Keyword pre-filter** (automatic, in the script, applied in this order):

- **E1.** Publication year is outside 2020–2026. This applies only to snowballed references.
- **E2.** The title and abstract contain no `parking`, `parked` or `car park` term.
- **E3.** An abstract exists but contains no vision term (camera, image, video, vision, CCTV, YOLO, CNN, segmentation, aerial, drone, UAV, satellite, etc.).
- **E4.** The title names ego-vehicle parking: surround/around view, AVM, valet parking, parking assist, path or trajectory planning, parallel parking, autonomous vehicle, or automatic parking system.

The E2, E3 and E4 lists were inspected by the screener. E4 was first applied to title and abstract, and then restricted to titles only after inspection showed that it excluded relevant monitoring papers.

**Manual exclusion reasons** (every remaining record):

- **X1.** Not image-based.
- **X2.** Not about monitoring parked vehicles.
- **X3.** Occupancy or vacancy classification, or counting, on predefined spaces only.
- **X4.** Ego-vehicle parking.
- **X5.** Prediction or modelling from non-image or aggregate data.
- **X6.** Plate recognition, face recognition or access control only.
- **X7.** Not a research article (peer-review record, software release, repository mirror).
- **X8.** Title only, and the title gives no indication of any I3 criterion.

**Screening procedure.** One author screened titles and abstracts. Abstracts came from the OpenAlex `abstract_inverted_index` or from CrossRef. Where no abstract was indexed (39 of the manually screened records), the decision was made on the title alone and the reason says so. Full texts were not screened. No second screener was used, and no agreement was measured.

## PRISMA-style flow

```
Records identified
  OpenAlex queries (6 x top 50)                300   (total OpenAlex hits 1,087)
  CrossRef queries (6 x top 25)                150
  Backward snowballing (3 seeds)                87
  Forward snowballing (3 seeds)                 79
  ------------------------------------------------
  Total                                        616
Duplicates removed                              68
Unique records                                 548
Excluded by keyword pre-filter                 257   (E1 24, E2 160, E3 54, E4 19)
Screened manually (title/abstract)             291   (39 on title only)
Excluded at manual screening                   209   (X3 80, X2 60, X5 19, X4 18, X1 16, X6 10, X7 5, X8 1)
Included                                        82   (I3a 48, I3c 23, I3b 9, I3d 2; 22 on title only;
                                                      5 already cited in the paper)
```

The five included works already cited in the paper are Bakri, Makmur and Sharma, which match by DOI, and de Almeida et al. and Grbić & Koch. For the last two the search retrieved the peer-reviewed versions: IEEE SMC 2023, doi:10.1109/SMC53992.2023.10394316, and *Expert Syst. Appl.* 2023, doi:10.1016/j.eswa.2023.120147. These have the same titles and authors as the arXiv preprints the paper cites. Consider citing the published versions instead. The cited systematic review (doi:10.3389/frai.2026.1854166) was retrieved but excluded as X3, because it reviews occupancy detection.

## Check of G1 and G3 against the 82 included studies (title/abstract evidence only)

**G1** says that no public two-wheeler parking benchmark jointly annotates each vehicle for angle, position and clutter. **No included study contradicts it.** The closest records are:

- **DRASHTI-HaOBB** (Zenodo dataset, doi:10.5281/zenodo.18278988). It is public, includes motorcycles, and has per-vehicle "Oriented Bounding Box (OBB) and Heading-angle for Vehicles". However, it is an oriented-detection dataset with no position or clutter labels and no compliance labels.
- **MetaPKLot** (doi:10.1007/s00521-026-12398-0). It is public with per-spot occupancy labels, masks and vehicle ids, but covers cars and has no angle, position or clutter labels.
- **Illegal-parking datasets.** The Multi-Task Driving Perception dataset (doi:10.1109/iv55156.2024.10588798) is described as "available publicly". The T-ITS 2022 in-vehicle dataset (doi:10.1109/tits.2022.3180225) has 7 categories. Both cover cars with a legal/illegal or offence type, not the three attributes.
- **The dual-view suspicious-illegal-parking dataset** (doi:10.5281/zenodo.20402726). Its own description says it "should not be interpreted as a complete legal/illegal parking classification dataset".

**G3** says that no evaluated study predicts these three per-vehicle attributes from vehicle and neighbourhood geometry without a manually configured parking ROI. **No included study contradicts it as worded.** However, several car-domain studies make per-vehicle legality decisions without a hand-drawn ROI, and the Table 3 evidence column does not mention them:

- Peng et al. (T-ITS 2022) use in-vehicle cameras and multiple offence types, with labelling aimed at "a better correlation of a vehicle and its parking type".
- Liu et al. (Expert Syst. 2026) state that "core tasks for illegal parking judgement are object detection and parking line segmentation". The parking lines are segmented, not drawn by hand.
- Tsai and Zhou (IEEE Access 2026, doi:10.1109/access.2026.3690972) compute "the car-to-red-line distance to generate illegal parking pseudo-labels".
- Tang et al. (2024, doi:10.1145/3691016.3691066) "classify the tires and determine whether the vehicle is illegally parked".

Two two-wheeler studies are relevant:

- Fatkhurrohman et al. (2026) use neighbour-gap geometry among parked motorcycles, which enables "adaptive slot estimation without relying on physical parking markers". Their output is slot counts, not compliance.
- The title of the two-wheeler ICoICT 2026 paper (doi:10.1109/icoict71118.2026.11664779) states that it is "ROI-Based", which is consistent with G3.

Two caveats apply. Eleven included violation papers were judged on title only, and no full texts were read.

**Suggested wording consequence.** The G3 evidence column should say that ROI-free per-vehicle illegal-parking detection exists for cars, through learned line or marking segmentation and mobile cameras. The untested part is the specific three-attribute, two-wheeler, neighbourhood-geometry formulation.

## Included studies not yet cited that a reviewer would most expect (metadata verified against CrossRef, 2026-10-20)

1. X. Peng, R. Song, Q. Cao, Y. Li, D. Cui, X. Jia, Z. Lin, and G.-B. Huang, "Real-time illegal parking detection algorithm in urban environments," *IEEE Trans. Intell. Transp. Syst.*, vol. 23, no. 11, pp. 20572–20587, Nov. 2022, doi: 10.1109/TITS.2022.3180225.
   *Relation to this paper:* per-vehicle illegal-parking decisions with multiple offence types from in-vehicle cameras, without a configured ROI (cars).
2. L.-C. Kuo and H.-Y. Lin, "Illegal parking detection based on multi-task driving perception," in *Proc. IEEE Intell. Vehicles Symp. (IV)*, Jeju Island, Korea, 2024, pp. 1865–1870, doi: 10.1109/IV55156.2024.10588798.
   *Relation to this paper:* a public illegal-parking dataset and code, and scene-perception-based legality decisions (cars). Relevant to G1 and G3.
3. P. Lisboa de Almeida, J. H. Alves, L. M. Kujavski, P. L. Alves, and L. E. Oliveira, "MetaPKLot – new challenges and protocols for vision-based parking lot management," *Neural Comput. Appl.*, vol. 38, no. 17, art. no. 704, 2026, doi: 10.1007/s00521-026-12398-0.
   *Relation to this paper:* the largest harmonised public parking benchmark, with a parking-spot-extraction task. It is the dataset-side comparison for G1 and an ROI-removal reference alongside \cite{almeida}.
4. S. Liu, Y. Shi, Y. Xie, and N. Shi, "Adaptive multi-task YOLO for intelligent transportation: Roadside illegal parking detection and parking-line segmentation," *Expert Syst.*, vol. 43, no. 11, art. no. e70425, 2026, doi: 10.1111/exsy.70425.
   *Relation to this paper:* parking geometry is learned (parking-line segmentation) rather than drawn, and is used for per-vehicle legality decisions. This is the closest counterpoint to the ROI argument in G3.
5. B. Fatkhurrohman, R. M. Hibban, K. L. Fajar, A. Novianty, U. A. Ahmad, and W. P. Tresna, "Motorcycle parking slot estimation in unmarked environments using YOLOv8n and empirically calibrated dynamic gap analysis," in *Proc. Int. Conf. Current Res. Artif. Intell. Data Sci. (ICCRAIDS)*, Banyumas, Indonesia, 2026, pp. 1–6, doi: 10.1109/ICCRAIDS67816.2026.11519679.
   *Relation to this paper:* two-wheeler parking from one fixed camera, using inter-vehicle gap geometry without markings. It is the nearest neighbour to this paper's neighbourhood-geometry features, but it estimates free slots rather than compliance.

The runner-up is C.-Y. Tsai and Y.-Q. Zhou, "Dashcam-based illegal parking detection using two-stage pseudo-labeling and end-to-end deep learning framework," *IEEE Access*, vol. 14, pp. 69183–69196, 2026, doi: 10.1109/ACCESS.2026.3690972. Its metadata was also verified against CrossRef.

## Draft paragraph for Section 2 (literature review)

> To bound the absence claims in Table~\ref{tab:gaps}, we ran a scripted, reproducible search on 20 October 2026. Six query families covered two-wheeler parking violations, illegal or improper parking detection, parking compliance from images, automatic parking-space discovery, parking image datasets, and vehicle orientation in parking scenes. They were run as boolean title-and-abstract queries in OpenAlex (top 50 records each) and as keyword queries in CrossRef (top 25 each), restricted to 2020--2026. We added one round of backward and forward citation snowballing through OpenAlex from \cite{bakri}, \cite{makmur} and \cite{sharma}. The 616 retrieved records reduced to 548 after de-duplication. A keyword pre-filter removed 257 records. One author screened the remaining 291 by title and abstract, or by title alone where no abstract was indexed, against written criteria: vision-based monitoring of parked vehicles that addresses violations or compliance, introduces a parking dataset, discovers parking spaces automatically, or estimates vehicle orientation. This left 82 studies. Full texts were not systematically screened, so the gaps are stated relative to this search. Query strings, logs and per-record decisions are released with the code.

"""
Smart Park — Inter-annotator agreement for Table 8 (one row per site x attribute).

Follows the supervisor's "Inter-annotator agreement study" instructions:
  * input: siteA_independent_ratings.csv / siteB_independent_ratings.csv, each with
    site_id,image_id,instance_id,rater_id,angle,position,clutter,rubric_version,unknown_reason
    (one row per vehicle and observer; values 0, 1 or U; raters R1 and R2)
  * per attribute, only pairs where both ratings are 0/1 are eligible; pairs
    containing U, missing ratings and exclusions are counted separately
  * paired counts n00 n01 n10 n11 (first digit R1, second R2)
  * observed agreement = 100 (n00 + n11) / N
  * unweighted Cohen's kappa and Gwet's AC1 (two raters, binary)
  * 95% intervals: resample PHOTOGRAPHS with replacement within the site,
    keeping all paired vehicles and repeated photographs, 2,000 draws, seed 42;
    2.5th and 97.5th percentiles, valid-draw counts reported
  * undefined coefficients are reported as unavailable with the reason

Usage:
    python scripts/agreement_analysis.py siteA_independent_ratings.csv [siteB_independent_ratings.csv]
        [--out agreement_results.csv] [--draws 2000] [--seed 42]
Pure Python + NumPy; no other statistics package is used.
"""
import argparse
import csv
import platform
import sys
from collections import Counter, defaultdict

import numpy as np

ATTRS = [("angle", "Angular misalignment"), ("position", "Positional nonconformity"), ("clutter", "Local clutter")]


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    seen = Counter((r["site_id"], r["image_id"], r["instance_id"], r["rater_id"]) for r in rows)
    dup = [k for k, v in seen.items() if v > 1]
    if dup:
        sys.exit(f"{path}: duplicated site/image/vehicle/rater rows, e.g. {dup[:3]}")
    bad = {r["rater_id"] for r in rows} - {"R1", "R2"}
    if bad:
        sys.exit(f"{path}: unexpected rater ids {bad}")
    by = defaultdict(dict)
    for r in rows:
        by[(r["site_id"], r["image_id"], r["instance_id"])][r["rater_id"]] = r
    return by


def coefficients(n00, n01, n10, n11):
    N = n00 + n01 + n10 + n11
    if N == 0:
        return None, None, None, "no eligible pairs"
    po = (n00 + n11) / N
    p1r1, p1r2 = (n10 + n11) / N, (n01 + n11) / N          # R1 / R2 rate of 1
    pe_k = p1r1 * p1r2 + (1 - p1r1) * (1 - p1r2)
    kappa = None if abs(1 - pe_k) < 1e-12 else (po - pe_k) / (1 - pe_k)
    pi = (p1r1 + p1r2) / 2
    pe_g = 2 * pi * (1 - pi)
    ac1 = None if abs(1 - pe_g) < 1e-12 else (po - pe_g) / (1 - pe_g)
    why = None if kappa is not None else "kappa undefined: both raters gave one identical category throughout (p_e = 1)"
    return po, kappa, ac1, why


def pairs_for(by, attr):
    out, n_u, n_missing = [], 0, 0
    for (site, img, inst), rr in by.items():
        if "R1" not in rr or "R2" not in rr:
            n_missing += 1; continue
        a, b = rr["R1"][attr].strip().upper(), rr["R2"][attr].strip().upper()
        if a == "" or b == "":
            n_missing += 1
        elif a == "U" or b == "U":
            n_u += 1
        elif a in "01" and b in "01":
            out.append((img, int(a), int(b)))
        else:
            sys.exit(f"invalid rating {a!r}/{b!r} for {site}/{img}/{inst}")
    return out, n_u, n_missing


def counts(p):
    c = Counter((a, b) for _, a, b in p)
    return c[(0, 0)], c[(0, 1)], c[(1, 0)], c[(1, 1)]


def main(a):
    rng_seed = a.seed
    results = []
    for path in a.files:
        by = load(path)
        site = next(iter(by))[0]
        for attr, label in ATTRS:
            p, n_u, n_missing = pairs_for(by, attr)
            n00, n01, n10, n11 = counts(p)
            po, k, ac1, why = coefficients(n00, n01, n10, n11)
            byimg = defaultdict(list)
            for t in p:
                byimg[t[0]].append(t)
            imgs = sorted(byimg)
            rng = np.random.RandomState(rng_seed)
            bp, bk, ba = [], [], []
            for _ in range(a.draws):
                pick = [imgs[i] for i in rng.randint(0, len(imgs), len(imgs))] if imgs else []
                q = [t for g in pick for t in byimg[g]]
                r = coefficients(*counts(q))
                if r[0] is not None: bp.append(r[0])
                if r[1] is not None: bk.append(r[1])
                if r[2] is not None: ba.append(r[2])

            def ci(v):
                return (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)) if v else ("", "")
            results.append(dict(
                site=site, attribute=label, pairs=len(p), n00=n00, n01=n01, n10=n10, n11=n11,
                disagreements=n01 + n10, pairs_with_U=n_u, pairs_missing=n_missing, photographs=len(imgs),
                agreement_pct=round(100 * po, 2) if po is not None else "",
                agreement_ci_low=round(100 * ci(bp)[0], 2) if bp else "", agreement_ci_high=round(100 * ci(bp)[1], 2) if bp else "",
                kappa=round(k, 4) if k is not None else "unavailable",
                kappa_ci_low=ci(bk)[0], kappa_ci_high=ci(bk)[1], kappa_valid_draws=len(bk),
                ac1=round(ac1, 4) if ac1 is not None else "unavailable",
                ac1_ci_low=ci(ba)[0], ac1_ci_high=ci(ba)[1], ac1_valid_draws=len(ba),
                note=why or "", draws=a.draws, seed=rng_seed,
                software=f"agreement_analysis.py; Python {platform.python_version()}; NumPy {np.__version__}"))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    for r in results:
        print(f"{r['site']} {r['attribute']:<26} pairs {r['pairs']:>4}  agree {r['agreement_pct']}%  "
              f"kappa {r['kappa']} [{r['kappa_ci_low']}, {r['kappa_ci_high']}]  AC1 {r['ac1']} [{r['ac1_ci_low']}, {r['ac1_ci_high']}]")
    print(f"saved {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="agreement_results.csv")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())

"""
Smart Park — Inter-annotator agreement between two independent CVAT exports.

Implements the protocol in docs/data_collection/RAILWAY_DATA_GUIDELINES.md
(Section 8). Each annotator exports their task as "CVAT for images 1.1" XML.
Instances are paired across the two exports by polygon IoU (Hungarian
assignment, IoU >= 0.5), so the script works whether the outlines were
duplicated from one frozen task, as the guidelines prescribe, or drawn
independently.

Reported per attribute (angle_status, position_status, clutter_status, and the
derived parking_status):
  * observed agreement, Cohen's kappa and Gwet's AC1;
  * 95% confidence intervals from an image-clustered bootstrap, because
    vehicles in one image are not independent;
  * the pre-registered decision statistic and decision band (Section 8.4):
    kappa, except when the positive rate is below 15% or above 85%, where AC1
    is used. The rule depends only on prevalence, never on which is higher.

Also reported: instances only one annotator has, attributes left "unset",
uncertainty-flag rates and reason codes, and polygon IoU between paired
outlines. Every disagreement is written to a CSV for adjudication.

Usage:
    python scripts/inter_annotator_agreement.py --a annotatorA.xml --b annotatorB.xml \
        --out data/iaa/railway_s01
    python scripts/inter_annotator_agreement.py --selftest
"""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

ATTRS = {
    "angle_status": ("proper", "wrong_angle"),
    "position_status": ("inside", "outside"),
    "clutter_status": ("no", "yes"),
}
UNSET = "unset"
UNKNOWN = "unknown"          # rubric v1.1: the photo cannot support a judgement
MATCH_IOU = 0.5
RARE = (0.15, 0.85)            # prevalence band outside which AC1 decides
BANDS = ((0.61, "reliable: train and evaluate on it"),
         (0.41, "usable: report with caveat"),
         (-1.0, "revise rubric and re-label before use"))


# ── parsing ───────────────────────────────────────────────────────────

def parse_cvat(path):
    """{image_name: [instance dict]} from a CVAT for images 1.1 export."""
    images = {}
    for img in ET.parse(path).getroot().iter("image"):
        inst = []
        for shape in img:
            if shape.tag not in ("polygon", "box"):
                continue
            if shape.tag == "polygon":
                pts = [tuple(map(float, p.split(","))) for p in shape.get("points").split(";")]
                geom = Polygon(pts)
            else:
                geom = box(float(shape.get("xtl")), float(shape.get("ytl")),
                           float(shape.get("xbr")), float(shape.get("ybr")))
            if not geom.is_valid:
                geom = make_valid(geom)
            attrs = {a.get("name"): (a.text or "").strip() for a in shape.findall("attribute")}
            inst.append(dict(id=shape.get("id") or str(len(inst)), label=shape.get("label"),
                             geom=geom, attrs=attrs))
        images[img.get("name")] = inst
    return images


def derived_status(attrs):
    """violation if any attribute is a violation; proper only if all three are
    known and none is; otherwise unknown (or unset if a field was left blank)."""
    vals = {a: attrs.get(a, UNSET) for a in ATTRS}
    if any(v in (UNSET, "") for v in vals.values()):
        return UNSET
    if any(vals[a] == pos for a, (_, pos) in ATTRS.items()):
        return "violation"
    if UNKNOWN in vals.values():
        return UNKNOWN
    return "proper"


# ── statistics ────────────────────────────────────────────────────────

def kappa_ac1(a, b):
    """Observed agreement, Cohen's kappa and Gwet's AC1 for two binary raters."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n = len(a)
    if n == 0:
        return dict(n=0, agreement=np.nan, kappa=np.nan, ac1=np.nan, prevalence=np.nan)
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe_k = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe_k) / (1 - pe_k) if pe_k < 1 else np.nan
    pi = (pa + pb) / 2
    pe_g = 2 * pi * (1 - pi)
    ac1 = (po - pe_g) / (1 - pe_g) if pe_g < 1 else np.nan
    return dict(n=n, agreement=po, kappa=float(kappa), ac1=float(ac1), prevalence=float(pi))


def bootstrap(pairs_by_image, reps, seed):
    """Image-clustered bootstrap CIs for agreement, kappa and AC1."""
    imgs = list(pairs_by_image)
    rng = np.random.RandomState(seed)
    draws = {k: [] for k in ("agreement", "kappa", "ac1")}
    for _ in range(reps):
        pick = rng.randint(0, len(imgs), len(imgs))
        a = [x for i in pick for x in pairs_by_image[imgs[i]][0]]
        b = [x for i in pick for x in pairs_by_image[imgs[i]][1]]
        s = kappa_ac1(a, b)
        for k in draws:
            if not np.isnan(s[k]):
                draws[k].append(s[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [np.nan, np.nan]
            for k, v in draws.items()}


def decide(stats):
    use_ac1 = not (RARE[0] <= stats["prevalence"] <= RARE[1])
    stat_name = "ac1" if use_ac1 else "kappa"
    value = stats[stat_name]
    band = next(label for lo, label in BANDS if value >= lo)
    return dict(decision_statistic=stat_name, decision_value=value, decision=band)


# ── matching ──────────────────────────────────────────────────────────

def iou(g1, g2):
    inter = g1.intersection(g2).area
    union = g1.union(g2).area
    return inter / union if union > 0 else 0.0


def pair_instances(ia, ib):
    """Hungarian assignment on polygon IoU; pairs below MATCH_IOU are rejected."""
    if not ia or not ib:
        return [], list(range(len(ia))), list(range(len(ib)))
    M = np.array([[iou(x["geom"], y["geom"]) for y in ib] for x in ia])
    r, c = linear_sum_assignment(-M)
    pairs = [(i, j, float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= MATCH_IOU]
    ua = sorted(set(range(len(ia))) - {p[0] for p in pairs})
    ub = sorted(set(range(len(ib))) - {p[1] for p in pairs})
    return pairs, ua, ub


# ── main analysis ─────────────────────────────────────────────────────

def analyse(xml_a, xml_b, out_dir, reps=2000, seed=42):
    A, B = parse_cvat(xml_a), parse_cvat(xml_b)
    common = sorted(set(A) & set(B))
    out = dict(images_a=len(A), images_b=len(B), images_compared=len(common),
               images_only_in_one=sorted(set(A) ^ set(B)))

    paired, only_a, only_b, ious = [], [], [], []
    for name in common:
        pairs, ua, ub = pair_instances(A[name], B[name])
        for i, j, v in pairs:
            paired.append((name, A[name][i], B[name][j]))
            ious.append(v)
        only_a += [(name, A[name][i]["id"]) for i in ua]
        only_b += [(name, B[name][j]["id"]) for j in ub]
    out["instances"] = dict(paired=len(paired), only_in_a=len(only_a), only_in_b=len(only_b),
                            only_in_a_list=only_a, only_in_b_list=only_b)
    out["polygon_iou"] = (dict(mean=float(np.mean(ious)), median=float(np.median(ious)),
                               p10=float(np.percentile(ious, 10))) if ious else None)

    rows, results = [], {}
    targets = dict(ATTRS, parking_status=("proper", "violation"))
    for attr, (_, pos) in targets.items():
        get = derived_status if attr == "parking_status" else (lambda at, k=attr: at.get(k, UNSET))
        by_img, unset_a, unset_b = {}, 0, 0
        unk = dict(a=0, b=0, both=0, one_only=0)
        for name, x, y in paired:
            va, vb = get(x["attrs"]), get(y["attrs"])
            unset_a += va in (UNSET, ""); unset_b += vb in (UNSET, "")
            if va in (UNSET, "") or vb in (UNSET, ""):
                continue
            if UNKNOWN in (va, vb):
                unk["a"] += va == UNKNOWN; unk["b"] += vb == UNKNOWN
                unk["both"] += va == vb == UNKNOWN
                if va != vb:      # one annotator could judge it, the other could not
                    unk["one_only"] += 1
                    rows.append(dict(image=name, attribute=attr, id_a=x["id"], id_b=y["id"],
                                     label_a=va, label_b=vb,
                                     uncertain_a=x["attrs"].get("uncertain", ""),
                                     reason_a=x["attrs"].get("reason", ""),
                                     uncertain_b=y["attrs"].get("uncertain", ""),
                                     reason_b=y["attrs"].get("reason", ""),
                                     adjudicated_label="", adjudication_reason=""))
                continue
            by_img.setdefault(name, ([], []))
            by_img[name][0].append(va == pos); by_img[name][1].append(vb == pos)
            if va != vb:
                rows.append(dict(image=name, attribute=attr, id_a=x["id"], id_b=y["id"],
                                 label_a=va, label_b=vb,
                                 uncertain_a=x["attrs"].get("uncertain", ""),
                                 reason_a=x["attrs"].get("reason", ""),
                                 uncertain_b=y["attrs"].get("uncertain", ""),
                                 reason_b=y["attrs"].get("reason", ""),
                                 adjudicated_label="", adjudication_reason=""))
        a = [v for p in by_img.values() for v in p[0]]
        b = [v for p in by_img.values() for v in p[1]]
        s = kappa_ac1(a, b)
        s["ci95"] = bootstrap(by_img, reps, seed) if by_img else None
        s.update(unset_a=unset_a, unset_b=unset_b, unknown=unk,
                 unknown_note="pairs with an unknown are excluded from kappa/AC1 and counted here")
        if s["n"]:
            s.update(decide(s))
        results[attr] = s
    out["attributes"] = results

    def flag_rate(side):
        vals = [(p[side]["attrs"].get("uncertain", "false").lower() == "true",
                 p[side]["attrs"].get("reason", "none")) for p in paired]
        reasons = {}
        for f, r in vals:
            if f:
                reasons[r] = reasons.get(r, 0) + 1
        return dict(rate=float(np.mean([f for f, _ in vals])) if vals else np.nan, reasons=reasons)
    out["uncertain"] = dict(a=flag_rate(1), b=flag_rate(2))
    out["protocol"] = dict(match_iou=MATCH_IOU, bootstrap_reps=reps, seed=seed,
                           decision_rule="kappa; AC1 when prevalence < 0.15 or > 0.85",
                           bands=[[lo, label] for lo, label in BANDS])

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "iaa_summary.json").write_text(json.dumps(out, indent=2, default=float))
    with open(out_dir / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["image", "attribute", "id_a", "id_b", "label_a", "label_b", "uncertain_a", "reason_a",
                  "uncertain_b", "reason_b", "adjudicated_label", "adjudication_reason"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    report(out)
    print(f"\nwrote {out_dir / 'iaa_summary.json'} and {out_dir / 'disagreements.csv'} ({len(rows)} rows)")
    return out


def report(out):
    i = out["instances"]
    print(f"images compared {out['images_compared']}   paired instances {i['paired']}   "
          f"only in A {i['only_in_a']}   only in B {i['only_in_b']}")
    if out["polygon_iou"]:
        p = out["polygon_iou"]
        print(f"polygon IoU of paired outlines: mean {p['mean']:.3f}  median {p['median']:.3f}  p10 {p['p10']:.3f}")
    print(f"\n{'attribute':<18}{'n':>5}{'prev':>7}{'agree':>8}{'kappa':>8}{'  95% CI':<17}{'AC1':>7}{'  95% CI':<17} decision")
    for attr, s in out["attributes"].items():
        if not s["n"]:
            print(f"{attr:<18}  no pairs with both labels set"); continue
        ck, ca = s["ci95"]["kappa"], s["ci95"]["ac1"]
        print(f"{attr:<18}{s['n']:>5}{s['prevalence']:>7.2f}{s['agreement']:>8.3f}{s['kappa']:>8.3f}"
              f"  [{ck[0]:.3f}, {ck[1]:.3f}]{s['ac1']:>7.3f}  [{ca[0]:.3f}, {ca[1]:.3f}]  "
              f"{s['decision_statistic']} -> {s['decision']}")
        if s["unset_a"] or s["unset_b"]:
            print(f"{'':<18}  WARNING: unset labels  A {s['unset_a']}  B {s['unset_b']} (excluded)")
        u = s["unknown"]
        if u["a"] or u["b"]:
            print(f"{'':<18}  unknown: A {u['a']}  B {u['b']}  both {u['both']}  "
                  f"only one annotator {u['one_only']} (excluded; listed for adjudication)")


# ── self-test ─────────────────────────────────────────────────────────

def selftest():
    """Check the statistics against hand-computed values, then run the whole
    pipeline on two synthetic exports built from the campus labels."""
    # 2x2 table [[20, 5], [10, 15]]: po 0.70, kappa 0.40, AC1 0.4059 (hand-computed).
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    s = kappa_ac1(a, b)
    assert abs(s["agreement"] - 0.70) < 1e-9, s
    assert abs(s["kappa"] - 0.40) < 1e-9, s
    assert abs(s["ac1"] - 0.205 / 0.505) < 1e-9, s
    assert kappa_ac1([1, 0, 1], [1, 0, 1])["kappa"] == 1.0
    print("statistics: hand-computed values reproduced")
    ok = dict(angle_status="proper", position_status="inside", clutter_status="no")
    assert derived_status(ok) == "proper"
    assert derived_status({**ok, "clutter_status": "yes"}) == "violation"
    assert derived_status({**ok, "angle_status": UNKNOWN}) == UNKNOWN
    assert derived_status({**ok, "angle_status": UNKNOWN, "position_status": "outside"}) == "violation"
    assert derived_status({**ok, "clutter_status": UNSET}) == UNSET
    print("derived status: violation / proper / unknown rule verified")

    import io, tempfile
    base = Path(__file__).resolve().parent.parent / "data" / "cvat" / "batch1"
    rows = list(csv.DictReader(io.open(base / "manifest.csv", encoding="utf-8-sig")))
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    names = sorted(by)[:25]
    rng = np.random.RandomState(0)
    flip = {"angle_status": 0.15, "position_status": 0.05, "clutter_status": 0.10}
    UNKNOWN_RATE = 0.03

    def write(path, perturb):
        root = ET.Element("annotations")
        for k, name in enumerate(names):
            im = ET.SubElement(root, "image", id=str(k), name=name, width="960", height="1280")
            lines = (base / "labels" / (Path(name).stem + ".txt")).read_text().splitlines()
            for oid, (r, line) in enumerate(zip(by[name], lines)):
                xy = np.array(line.split()[1:], float).reshape(-1, 2) * [960, 1280]
                if perturb:
                    xy = xy + rng.normal(0, 2.0, xy.shape)
                pg = ET.SubElement(im, "polygon", id=str(oid), label="two_wheeler",
                                   points=";".join(f"{x:.2f},{y:.2f}" for x, y in xy))
                for attr, (neg, pos) in ATTRS.items():
                    v = r[attr]
                    if perturb and rng.rand() < flip[attr]:
                        v = pos if v == neg else neg
                    elif perturb and rng.rand() < UNKNOWN_RATE:
                        v = UNKNOWN
                    ET.SubElement(pg, "attribute", name=attr).text = v
                ET.SubElement(pg, "attribute", name="uncertain").text = "false"
                ET.SubElement(pg, "attribute", name="reason").text = "none"
        ET.ElementTree(root).write(path)

    with tempfile.TemporaryDirectory() as td:
        pa, pb = Path(td) / "a.xml", Path(td) / "b.xml"
        write(pa, False); write(pb, True)
        out = analyse(pa, pb, Path(td) / "out", reps=300)
    n_inst = sum(len(by[n]) for n in names)
    assert out["instances"]["paired"] == n_inst, (out["instances"]["paired"], n_inst)
    for attr, rate in flip.items():
        agree = out["attributes"][attr]["agreement"]
        assert abs((1 - agree) - rate) < 0.06, (attr, agree, rate)
        u = out["attributes"][attr]["unknown"]
        assert u["b"] > 0 and u["a"] == 0 and u["one_only"] == u["b"], (attr, u)
    print(f"\nselftest passed: {n_inst} instances paired; disagreement rates match the injected flips; "
          f"injected unknowns counted and excluded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help="annotator A export (CVAT for images 1.1 XML)")
    ap.add_argument("--b", help="annotator B export")
    ap.add_argument("--out", default="data/iaa/out")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.a and a.b:
        analyse(a.a, a.b, a.out, a.reps, a.seed)
    else:
        ap.error("give --a and --b, or --selftest")

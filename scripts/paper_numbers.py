"""
Smart Park — Generate the paper's result-table rows from the result files, and
check that docs/latex/main.tex quotes them exactly.

Every number in Tables 4 and 7-14 of the manuscript is derived here from the
JSON written by the experiment scripts, in the exact LaTeX the manuscript
uses. Two modes:

    python scripts/paper_numbers.py            # print every row, for pasting
    python scripts/paper_numbers.py --check    # fail if any row is not in main.tex

--check also verifies a list of key figures quoted in running text (abstract,
discussion, conclusion), so a re-run that changes a result cannot leave a stale
number anywhere it is quoted.
"""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
D = BASE / "data" / "cvat"
TEX = BASE / "docs" / "latex" / "main.tex"
ATTRS = ["clutter_status", "position_status", "angle_status"]


def J(name):
    return json.loads((D / name).read_text())


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def ci(c, f=f3):
    return f"{f(c[0])}--{f(c[1])}"


def attr(a):
    return "\\attr{" + a.replace("_", "\\_") + "}"


def rows():
    out = {}

    # Table: label distribution
    d = J("dataset_checks.json")["label_distribution"]
    out["labels"] = [f"{attr(a)} & {d[a]['positive']} & {d[a]['count']} & {100 * d[a]['share']:.1f}\\% \\\\"
                     for a in ("parking_status", "angle_status", "position_status", "clutter_status")]

    # Table: geometric ceiling
    g = J("geometric_ceiling.json")
    c, t = g["ceiling_perfect_zones_no_clutter_rule"], g["trivial_baseline"]
    out["ceiling"] = [
        f"Correct predictions & {c['correct']} / 1,114 & {t['correct']} / 1,114 \\\\",
        f"Accuracy & {f4(c['accuracy'])} & {f4(t['accuracy'])} \\\\",
        f"Macro-F1 & {f4(c['macro_f1'])} & {f4(t['macro_f1'])} \\\\",
        f"Balanced accuracy & {f4(c['balanced_acc'])} & {f4(t['balanced_acc'])} \\\\",
    ]

    # Table: repeated, nested feature ablation (annotated geometry)
    r = J("feature_ablation_repeated.json")
    out["ablation"] = []
    for a in ATTRS:
        fam = r["attributes"][a]["families"]
        cells = [f"{f3(fam[k]['macro_f1'])} ({ci(fam[k]['macro_f1_ci95'])})"
                 for k in ("cnn", "geom", "cnn+geom", "nested")]
        out["ablation"].append(f"{attr(a)} & " + " & ".join(cells) +
                               f" & {f3(r['attributes'][a]['trivial_macro_f1'])} \\\\")
    pd_ = r["parking_status_derived"]
    cells = [f"{f3(pd_[k]['macro_f1'])} ({ci(pd_[k]['macro_f1_ci95'])})"
             for k in ("cnn", "geom", "cnn+geom", "nested")]
    out["ablation"].append(f"{attr('parking_status')} (derived) & " + " & ".join(cells) +
                           f" & {f3(r['parking_status_trivial_macro_f1'])} \\\\")
    out["ablation_diffs"] = []
    for a in ATTRS:
        pdiff = r["attributes"][a]["paired_differences"]
        for k in ("geom - cnn", "cnn+geom - cnn", "cnn+geom - geom"):
            v = pdiff[k]
            out["ablation_diffs"].append(f"{attr(a)} & {k.replace('cnn', 'appearance').replace('geom', 'geometry').replace('appearance+geometry', 'combined')}"
                                         f" & {v['difference']:+.3f} & {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} \\\\")

    # Table: configuration 1 conditional vs annotated nested reference
    e = J("endtoend_stock_conf0.25.json")
    out["config1"] = []
    for a in ("position_status", "clutter_status", "angle_status"):
        m, tr = e["attributes"][a]["macro_f1"], e["attributes"][a]["trivial_macro_f1"]
        ub = r["attributes"][a]["families"]["nested"]["macro_f1"]
        out["config1"].append(f"{attr(a)} & {f3(m)} & {f3(ub)} & {f3(tr)} & {m - tr:+.3f} \\\\")
    m, tr = e["parking_status_derived"]["macro_f1"], e["parking_status_derived"]["trivial_macro_f1"]
    out["config1"].append(f"{attr('parking_status')} (derived) & {f3(m)} & {f3(pd_['nested']['macro_f1'])}"
                          f" & {f3(tr)} & {m - tr:+.3f} \\\\")

    # Table: uncontrolled geometry-source comparison
    pg = J("probe_geom_m1.6.json")["results"]
    gb = J("control_gt_boxes.json")["attributes"]
    out["uncontrolled"] = [f"{attr(a)} & {f3(pg[a]['macro_f1'])} & {f3(gb[a]['macro_f1'])} & "
                           f"{f3(e['attributes'][a]['macro_f1'])} \\\\" for a in ATTRS]

    # Table: system level
    s = J("system_level.json")
    ov, oc = s["overall_violation_all_gt"], s["overall_violation_conditional"]
    out["system"] = [
        f"Derived violation macro-F1 & {f4(oc['macro_f1'])} & {f4(ov['macro_f1'])} ({ci(ov['macro_f1_ci95'], f4)}) & --- \\\\",
        f"Derived violation recall & {f4(oc['recall'])} & {f4(ov['recall'])} ({ci(ov['recall_ci95'], f4)}) & --- \\\\",
    ]
    for a in ("position_status", "angle_status", "clutter_status"):
        x = s["attributes"][a]
        out["system"].append(f"{attr(a)} & {f4(x['conditional_macro_f1'])} ({ci(x['conditional_macro_f1_ci95'], f4)})"
                             f" & effective recall {f4(x['effective_recall_all_gt'])}"
                             f" & {x['positives_matched']}/{x['positives_all_gt']} \\\\")
    cov = s["coverage"]
    out["system"].append(f"Vehicles receiving any decision & --- & {cov['matched']} of {cov['ground_truth']} "
                         f"({100 * cov['coverage']:.1f}\\%) & --- \\\\")

    # Table: controlled ablation
    ca = J("controlled_ablation.json")
    lab = {"complete": "A. Complete annotated geometry", "jitter": "B. Localisation noise only",
           "missing": "C. The detector's own misses removed", "real": "D. Real detector output"}
    order = ("angle_status", "position_status", "clutter_status")
    out["causal"] = []
    for k, name in lab.items():
        cc = ca["conditions"][k]
        out["causal"].append(name + " & " + " & ".join(
            f"{f4(cc[a]['macro_f1'])} ({ci(cc[a]['ci95'])})" for a in order) + " \\\\")
    for k, name in (("jitter", "Localisation (A$\\rightarrow$B)"), ("missing", "Missing neighbours (A$\\rightarrow$C)"),
                    ("real", "Combined, real detector (A$\\rightarrow$D)")):
        dd = ca["differences_from_A"][k]
        out["causal"].append(name + " & " + " & ".join(
            f"${dd[a]['difference']:+.4f}$ (${dd[a]['ci95'][0]:+.3f}$ to ${dd[a]['ci95'][1]:+.3f}$)" for a in order) + " \\\\")
    rr = ca["same_size_random_removal"]
    out["random_removal"] = [f"{attr(a)} & {f4(ca['conditions']['missing'][a]['macro_f1'])} & {f4(rr[a]['mean'])} "
                             f"({ci(rr[a]['range95'], f4)}) & {f4(rr[a]['fraction_of_random_at_or_below_detector_misses'])} \\\\"
                             for a in order]

    # Table: detectors (configuration 1 candidates, then YOLOv8s-seg)
    cu = J("endtoend_custom_conf0.25.json")
    so = J("seg_orientation.json")
    out["detectors"] = []
    for thr in ("0.5", "0.3"):
        for name, src in (("Stock YOLOv8m (COCO)", e), ("Fine-tuned (two\\_wheeler)", cu)):
            dd = src["detection"][f"iou{thr}"]
            out["detectors"].append(f"{name} & {float(thr):.2f} & {f3(dd['precision'])} & {f3(dd['recall'])} & "
                                    f"{f3(dd['f1'])} & {dd['tp'] + dd['fp']:,} \\\\")
    sd = so["detection"]
    f1 = 2 * sd["precision"] * sd["recall"] / (sd["precision"] + sd["recall"])
    out["detectors"].append(f"YOLOv8s-seg (COCO) & 0.50 & {f3(sd['precision'])} & {f3(sd['recall'])} & {f3(f1)} & "
                            f"{sd['tp'] + sd['fp']:,} \\\\")

    # Table: orientation arms
    arms = (("box", "Box aspect-ratio proxy"), ("mask", "Predicted mask (YOLOv8s-seg)"),
            ("both", "Mask and box proxy"), ("gt_polygon", "Annotated polygon (label-consistent upper bound)"))
    out["orientation"] = [f"{name} & " + " & ".join(f3(so["arms"][k][a]["macro_f1"]) for a in order) + " \\\\"
                          for k, name in arms]
    return out


def key_figures():
    """Figures quoted in running text, as the exact strings that must appear."""
    s = J("system_level.json")
    ca = J("controlled_ablation.json")
    so = J("seg_orientation.json")
    r = J("feature_ablation_repeated.json")
    pos = s["attributes"]["position_status"]
    share = ca["clutter_share_of_A_to_D"]
    rr = ca["same_size_random_removal"]["clutter_status"]
    drop_rand = ca["conditions"]["complete"]["clutter_status"]["macro_f1"] - rr["mean"]
    drop_miss = -ca["differences_from_A"]["missing"]["clutter_status"]["difference"]
    geo = r["attributes"]["clutter_status"]["families"]
    return {
        "position conditional": f3(pos["conditional_macro_f1"]),
        "position CI": ci(pos["conditional_macro_f1_ci95"]),
        "position effective recall": f3(pos["effective_recall_all_gt"]),
        "violation macro-F1 all vehicles": f3(s["overall_violation_all_gt"]["macro_f1"]),
        "angle conditional": f3(s["attributes"]["angle_status"]["conditional_macro_f1"]),
        "clutter conditional": f3(s["attributes"]["clutter_status"]["conditional_macro_f1"]),
        "missing-neighbour share": f"{round(100 * share['missing neighbours (A->C)'])}\\%",
        "localisation share": f"{round(100 * share['localisation (A->B)'])}\\%",
        "detector misses vs random (ratio)": f"{drop_miss / drop_rand:.1f}",
        "mask angle": f3(so["arms"]["mask"]["angle_status"]["macro_f1"]),
        "box angle": f3(so["arms"]["box"]["angle_status"]["macro_f1"]),
        "clutter geometry (annotated)": f3(geo["geom"]["macro_f1"]),
        "clutter appearance (annotated)": f3(geo["cnn"]["macro_f1"]),
    }


def main(a):
    out = rows()
    if a.emit:
        d = Path(a.emit); d.mkdir(parents=True, exist_ok=True)
        for k, v in out.items():
            (d / f"rows_{k}.tex").write_text("\n".join(v) + "\n", encoding="utf-8")
        print(f"wrote {len(out)} row files to {d}")
        return
    if not a.check:
        for k, v in out.items():
            print(f"% --- {k}")
            print("\n".join(v))
        print("\n% --- key figures quoted in text")
        for k, v in key_figures().items():
            print(f"%   {k}: {v}")
        return
    tex = TEX.read_text(encoding="utf-8")
    bad = [(k, row) for k, v in out.items() for row in v if row not in tex]
    bad += [(f"text: {k}", v) for k, v in key_figures().items() if v not in tex]
    total = sum(len(v) for v in out.values()) + len(key_figures())
    for k, row in bad:
        print(f"MISSING [{k}] {row}")
    print(f"{total - len(bad)}/{total} table rows and key figures found verbatim in main.tex")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--emit", metavar="DIR", help="write each table's rows to DIR/rows_<table>.tex")
    main(ap.parse_args())

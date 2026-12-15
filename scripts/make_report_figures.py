"""
Smart Park — Regenerates the report's method flowchart and result figures.

Every plotted value is read from the committed result artefacts in data/cvat,
so a figure cannot drift from the tables that report the same numbers.
Figure titles are deliberately omitted; numbering and captions live in the
report, where they can be renumbered without redrawing.

    fig_method.png   method flowchart (Section 3)
    fig_results.png  per-attribute macro-F1, conditional vs upper bound vs trivial
    fig_control.png  control experiment isolating the clutter degradation

Usage:
    python scripts/make_report_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "cvat"
OUT = BASE / "docs" / "figures"

GREY, BLUE, ORANGE, GREEN = "#b3b3b3", "#2c5f8a", "#e08a3c", "#5b8c5a"
ATTRS = ["position_status", "clutter_status", "angle_status"]


def load(name):
    return json.loads((DATA / name).read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", color="#bbbbbb")
    ax.set_axisbelow(True)


def upper_bound():
    """Annotated-geometry reference per attribute: the nested-selection result of
    the repeated ablation, where the feature family is chosen inside each
    training fold. (Picking the best family on the scoring folds, as an earlier
    version did, is optimistically biased.)"""
    r = load("feature_ablation_repeated.json")
    out = {a: r["attributes"][a]["families"]["nested"]["macro_f1"] for a in ATTRS}
    out["parking_status_derived"] = r["parking_status_derived"]["nested"]["macro_f1"]
    return out


def fig_results():
    e2e = load("endtoend_stock_conf0.25.json")
    ub = upper_bound()
    names = ATTRS + ["parking_status_derived"]
    triv = [e2e["attributes"][a]["trivial_macro_f1"] for a in ATTRS] + \
           [e2e["parking_status_derived"]["trivial_macro_f1"]]
    endv = [e2e["attributes"][a]["macro_f1"] for a in ATTRS] + \
           [e2e["parking_status_derived"]["macro_f1"]]
    upv = [ub[a] for a in names]

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    w = 0.26
    for off, vals, col, lab in ((-w, triv, GREY, "Trivial majority-class baseline"),
                                (0, endv, BLUE, "Conditional (matched detections)"),
                                (w, upv, ORANGE, "Annotated geometry (nested selection)")):
        bars = ax.bar([i + off for i in range(len(names))], vals, w, color=col,
                      edgecolor="black", linewidth=0.7, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("_derived", "\n(derived)") for n in names])
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 1.02)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_results.png", bbox_inches="tight"); plt.close(fig)


def fig_control():
    poly = load("probe_geom_m1.6.json")["results"]["clutter_status"]["macro_f1"]
    gtb = load("control_gt_boxes.json")
    e2e = load("endtoend_stock_conf0.25.json")
    det = e2e["attributes"]["clutter_status"]["macro_f1"]
    rec = e2e["detection"]["iou0.5"]["recall"]
    vals = [poly, gtb["attributes"]["clutter_status"]["macro_f1"], det]
    labels = ["GT polygons\n(complete)", "GT boxes\n(complete)",
              f"Detector boxes\n({rec*100:.0f}% recall)"]
    triv = gtb["attributes"]["clutter_status"]["trivial_macro_f1"]

    fig, ax = plt.subplots(figsize=(7, 4.0), dpi=200)
    bars = ax.bar(range(3), vals, 0.5, color=[ORANGE, ORANGE, BLUE],
                  edgecolor="black", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", fontsize=10, fontweight="bold")
    ax.axhline(triv, color="grey", linestyle="--", linewidth=1.2)
    ax.text(0.5, triv + 0.02, f"trivial baseline {triv:.3f}", fontsize=8, color="#555555", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_ylabel("clutter_status macro-F1"); ax.set_ylim(0, 1.05)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_control.png", bbox_inches="tight"); plt.close(fig)


def fig_method():
    fig, ax = plt.subplots(figsize=(8.2, 6.6), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec="black", bold=False, fs=8.2):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def diamond(x, y, w, h, text):
        ax.add_patch(plt.Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                                 fc="#fff4e0", ec="black", lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, linespacing=1.3)

    def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black"))
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=7.5,
                    style="italic", ha="center")

    X = 38
    box(X, 95, 44, 6, "Input image  I  (960 × 1280, no zone configuration)", fc="#eef3f8")
    box(X, 83, 44, 8, "Vehicle detection: YOLOv8m, COCO bicycle + motorcycle\n"
                      "confidence ≥ 0.25  →  boxes  B = {b₁ … bₙ}")
    diamond(X, 68, 36, 12, "Evaluation only:\nmatch bᵢ to ground truth\nIoU ≥ 0.5 ?")
    box(86, 68, 22, 8, "Missed / spurious\nexcluded from training", fc="#f2f2f2", fs=7.5)
    box(X, 52, 44, 9, "Per-instance geometry  xᵢ ∈ ℝ¹⁴\nshape · position · neighbour distance ·\n"
                      "local density (r = 0.10, 0.15, 0.20) · relative orientation")
    box(X, 39, 44, 6, "Standardise features (zero mean, unit variance)")
    for i, (a, xx) in enumerate((("angle", 14), ("position", 38), ("clutter", 62))):
        box(xx, 26, 21, 7, f"Logistic regression\n{a}_status", fc="#eef3f8", fs=7.8)
        arrow(X, 36, xx, 29.7)
    box(X, 12, 50, 8, "Derived status (not learned):\n"
                      "violation  ⇔  wrong_angle ∨ outside ∨ clutter", fc="#fdf0e2", bold=False)
    for xx in (14, 38, 62):
        arrow(xx, 22.4, X + (xx - X) * 0.4, 16.2)
    box(X, 2.5, 50, 4.5, "Output per vehicle: three attributes + compliance status", fc="#eef3f8", fs=7.8)

    arrow(X, 92, X, 87.2)
    arrow(X, 78.8, X, 74.2)
    arrow(X + 18, 68, 74.6, 68, "no", 0, 1.2)
    arrow(X, 62, X, 56.7, "yes", 3, 0)
    arrow(X, 47.4, X, 42.2)
    arrow(X, 7.9, X, 4.9)

    box(88, 39, 22, 22, "5-fold cross-\nvalidation grouped\nby image\n(seed 42)\n\n"
                        "class weight\nw₊ = N₋ / N₊", fc="#f2f2f2", fs=7.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig_method.png", bbox_inches="tight"); plt.close(fig)


def fig_design():
    """Research design: which experiment answers which objective."""
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", fs=7.8, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec="black", lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.3,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black"))

    box(50, 94, 62, 7, "Annotated dataset: 100 images, 1,114 two-wheeler instances\n"
                       "polygons + angle / position / clutter labels (CVAT)", fc="#eef3f8")
    arrow(50, 90, 50, 86.5)
    box(50, 83, 62, 6, "Integrity checks: derived-status rule, label-to-instance join, viewpoints")
    for x in (17, 50, 83):
        arrow(50, 79.8, x, 74.5)

    cols = (
        (17, "#fdf0e2", "Geometric baseline\n(zone-based rules)",
         "Failure modes recorded\nduring development\n\nCeiling derived from\nlabels (perfect zones)",
         "O1  Characterise failure\nof zone-based rules"),
        (50, "#eef3f8", "Learned per-vehicle\nclassifiers",
         "Feature ablation on\nannotated instances:\nappearance / geometry /\ncombined",
         "O3  Which features\ncarry each attribute"),
        (83, "#eef3f8", "Detector output\n(stock vs fine-tuned)",
         "Detection P / R / F1\n\nAttributes, all vehicles\n\nControlled ablation",
         "O2, O4, O5  System-level\nperformance; detector\nchoice; cause of loss"),
    )
    for x, fc, head, exp, obj in cols:
        box(x, 70, 27, 7, head, fc=fc, bold=True)
        arrow(x, 66.2, x, 61.5)
        box(x, 51, 27, 18, exp)
        arrow(x, 41.7, x, 37.5)
        box(x, 32, 27, 9, obj, fc="#f2f2f2")
        arrow(x, 27.2, 50 + (x - 50) * 0.5, 17.5)
    box(50, 13, 62, 7, "Objective-wise evaluation (Section 4.7) and comparison with the state of the art (Section 5)",
        fc="#fdf0e2")

    fig.tight_layout()
    fig.savefig(OUT / "fig_design.png", bbox_inches="tight"); plt.close(fig)


def fig_architecture():
    """Copy of the Project-I architecture figure without its baked-in title,
    so the paper's own caption carries the figure number."""
    import numpy as np
    from PIL import Image
    im = Image.open(OUT / "fig2_architecture.png").convert("RGB")
    ink = (np.asarray(im).min(axis=2) < 200).any(axis=1)
    r = 0
    while not ink[r]:          # leading blank rows
        r += 1
    while ink[r]:              # title band
        r += 1
    while not ink[r]:          # gap below the title
        r += 1
    im.crop((0, max(0, r - 12), im.width, im.height)).save(OUT / "fig_architecture.png")


PAPER_FIGS = ("fig_design.png", "fig_method.png", "fig_architecture.png",
              "fig_results.png", "fig_control.png")


def sync_latex():
    """Mirror the paper's figures into the self-contained LaTeX folder.

    Flattened to RGB on white: pdflatex re-encodes every alpha channel as a
    separate soft mask, which is slow enough to exceed Overleaf's free-plan
    compile limit.
    """
    from PIL import Image
    dst = BASE / "docs" / "latex" / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    for f in PAPER_FIGS:
        im = Image.open(OUT / f)
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.convert("RGBA").getchannel("A"))
            im = bg
        im.save(dst / f, optimize=True)


if __name__ == "__main__":
    fig_design(); fig_method(); fig_results(); fig_control(); fig_architecture()
    sync_latex()
    print("wrote", ", ".join(PAPER_FIGS), "to", OUT, "and docs/latex/figures")

# Plots for the report/slides from the CSVs written by eval/score.py and eval/score_bfcl.py.
#
#   python eval/score.py      results/preds-*.jsonl --csv results/xlam_table.csv
#   python eval/score_bfcl.py results/bfcl-*.jsonl  --csv results/bfcl_table.csv
#   python eval/plot.py --xlam results/xlam_table.csv --bfcl results/bfcl_table.csv --out results/plots
#
# Writes (PNG, 200 dpi):
#   xlam_metrics.png    one panel per metric, one bar per model
#   xlam_errors.png     error-category counts per model (heatmap, counts written in cells)
#   bfcl_categories.png one panel per BFCL category
#   accuracy_vs_latency.png  exact match vs. mean latency per example (models that logged latency)
#   accuracy_vs_cost.png     exact match vs. API cost per example (API models with --price_in/out)
# Each model keeps the same color in every figure (order = row order in the xLAM CSV).
# pip install matplotlib

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
ERRORS = ["invalid_json", "bad_format", "missed_call", "extra_call", "wrong_tool",
          "missing_arg", "extra_arg", "wrong_type", "wrong_value"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})


def read_csv(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for k, v in r.items():
            if k != "model":
                try:
                    r[k] = float(v) if v != "" else None
                except ValueError:
                    pass
    return rows


def bar_panels(rows, metrics, titles, colors, path, suptitle):
    models = [r["model"] for r in rows]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 0.45 * len(models) + 1.2),
                             sharey=True, squeeze=False)
    for ax, m, title in zip(axes[0], metrics, titles):
        vals = [(r.get(m) or 0) * 100 for r in rows]
        y = range(len(models))
        ax.barh(y, vals, height=0.62, color=[colors[x] for x in models], edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + 1.5, yi, f"{v:.1f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 50, 100])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.invert_yaxis()
    axes[0][0].set_yticks(range(len(models)), models)
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def error_heatmap(rows, path):
    models = [r["model"] for r in rows]
    cats = [e for e in ERRORS if any((r.get("err_" + e) or 0) > 0 for r in rows)]
    if not cats:
        return
    data = [[int(r.get("err_" + e) or 0) for e in cats] for r in rows]
    vmax = max(max(row) for row in data) or 1
    fig, ax = plt.subplots(figsize=(0.95 * len(cats) + 2, 0.45 * len(models) + 1.4))
    ax.imshow(data, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(cats)), [c.replace("_", " ") for c in cats], rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("xLAM test: wrong examples by primary error category (count)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def scatter(rows, xkey, xlabel, colors, path):
    pts = [r for r in rows if r.get(xkey) is not None and r.get("exact_norm") is not None]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for r in pts:
        ax.scatter(r[xkey], r["exact_norm"] * 100, s=64, color=colors[r["model"]],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(r["model"], (r[xkey], r["exact_norm"] * 100), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("exact match (%)")
    ax.set_ylim(0, 100)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Accuracy vs. cost (xLAM test)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlam", help="CSV from eval/score.py --csv")
    ap.add_argument("--bfcl", help="CSV from eval/score_bfcl.py --csv")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    xlam = read_csv(a.xlam) if a.xlam else []
    bfcl = read_csv(a.bfcl) if a.bfcl else []
    names = list(dict.fromkeys([r["model"] for r in xlam] + [r["model"] for r in bfcl]))
    if len(names) > len(SERIES):
        print(f"note: {len(names)} models but {len(SERIES)} colors; extra models are gray")
    colors = {m: SERIES[i] if i < len(SERIES) else MUTED for i, m in enumerate(names)}

    if xlam:
        bar_panels(xlam, ["valid_json", "tool_acc", "args_given_tools", "exact_norm"],
                   ["Valid JSON", "Correct tools", "Args | correct tools", "Exact match"],
                   colors, os.path.join(a.out, "xlam_metrics.png"), "xLAM held-out test (%)")
        error_heatmap(xlam, os.path.join(a.out, "xlam_errors.png"))
        scatter(xlam, "mean_latency_s", "mean latency per example (s, log)", colors,
                os.path.join(a.out, "accuracy_vs_latency.png"))
        scatter(xlam, "cost_usd_per_example", "API cost per example (USD, log)", colors,
                os.path.join(a.out, "accuracy_vs_cost.png"))
    if bfcl:
        cats = [c for c in ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
                if any(r.get(c + "_acc") is not None for r in bfcl)]
        bar_panels(bfcl, [c + "_acc" for c in cats], [c.replace("_", " ") for c in cats],
                   colors, os.path.join(a.out, "bfcl_categories.png"), "BFCL v3 AST accuracy (%)")

"""Render open-loop arrivals from the Dec 14 W&B round 2 (vTSFM commit 5710108).

Data: figures/data/wandb-round2-arrivals.csv, copied from the round 2 phase A
report (engines fastapi and vtsfm-whole, workload W3: four Chiller 6 cases at
B1/C2048/H96, seeded Poisson arrivals). req/s is the median of three rounds;
p99 is pooled over the rounds.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#191919", "#666666", "#E6E6E6"
ENGINES = {"fastapi": ("FastAPI wrapper", "#f47230"), "vtsfm": ("vTSFM, four fused slots", "#257de0")}
MARKERS = {10: "o", 20: "s", 40: "^", 80: "D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def main():
    rows = list(csv.DictReader(open(ROOT / "data" / "wandb-round2-arrivals.csv")))
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 5.4), sharey=True)
    figure.subplots_adjust(left=.08, right=.975, top=.80, bottom=.27, wspace=.12)
    for axis, model in zip(axes, ("TimesFM", "Toto", "Moirai")):
        for engine, (_, color) in ENGINES.items():
            points = sorted((r for r in rows if r["model"] == model and r["engine"] == engine),
                            key=lambda r: int(r["offered_req_s"]))
            xs = [float(r["completed_req_s"]) for r in points]
            ys = [float(r["p99_ms"]) for r in points]
            axis.plot(xs, ys, color=color, linewidth=2)
            for r, x, y in zip(points, xs, ys):
                axis.plot(x, y, marker=MARKERS[int(r["offered_req_s"])], markersize=8,
                          markerfacecolor="white", markeredgecolor=color, markeredgewidth=2)
        axis.axhline(500, color=INK, linestyle="--", linewidth=1)
        axis.set_yscale("log")
        axis.set_xlim(left=0)
        axis.set_title(model, fontsize=15, weight="bold", loc="left", color=INK)
        axis.grid(True, color=GRID, linewidth=.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
    axes[0].set_ylabel("p99 latency from arrival (ms, log)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    figure.supxlabel("Completed throughput (requests/s)", y=.17, fontsize=12, color=MUTED)
    figure.text(.08, .95, "Open-loop arrivals, final code (W&B round 2, commit 5710108)", fontsize=17, weight="bold", va="top")
    figure.text(.08, .885, "A100 FP32  ·  Chiller 6, one series, 2,048 observations, 96 steps  ·  10/20/40/80 req/s offered",
                fontsize=11.5, color=MUTED, va="top")
    handles = [Line2D([], [], color=c, linewidth=2.6, label=l) for l, c in ENGINES.values()]
    handles.append(Line2D([], [], color=INK, linestyle="--", label="500 ms p99 target"))
    handles += [Line2D([], [], color=INK, marker=m, markerfacecolor="white", linestyle="none", label=f"{r} req/s")
                for r, m in MARKERS.items()]
    figure.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .06), ncol=7, frameon=False, fontsize=10.5)
    figure.savefig(ROOT / "14-round2-arrivals.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(ROOT / "14-round2-arrivals.png", dpi=165, facecolor="white")


if __name__ == "__main__":
    main()

"""Draw docs/img/results_mae.png, the results chart of the README.

Numbers: results/multi_action_8axis.md, section 0 (3-seed calibrated effect MAE across eight held-out axes,
programs of 1 to 4 actions).

  python scripts/make_readme_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AXES = ["Held-out\nseed", "New\nprograms", "Held-out\nstage", "Held-out\nsize", "New\nfamily",
        "Settings\n(interp.)", "Settings\n(extrap.)", "New\nmethod"]
SERIES = [  # name, colour, MAE per axis in the order of AXES, mean over the 8 axes
    ("ForkCast (3-seed, cal.)", "#257de0", [0.071, 0.042, 0.137, 0.140, 0.320, 0.019, 0.134, 0.130], 0.124),
    ("ForkCast-Open (3-seed, cal.)", "#00b894", [0.074, 0.051, 0.133, 0.143, 0.310, 0.026, 0.137, 0.137], 0.126),
    ("Tabular ensemble (cal.)", "#636e72", [0.074, 0.044, 0.146, 0.142, 0.308, 0.026, 0.137, 0.140], 0.127),
    ("TabPFN-3.5 (raw)", "#f47230", [0.070, 0.048, 0.158, 0.213, 0.358, 0.024, 0.184, 0.321], 0.172),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def main(out=Path(__file__).resolve().parent.parent / "docs" / "img" / "results_mae.png"):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(11.4, 4.7), dpi=200)
    x = np.arange(len(AXES))
    w = 0.20
    offsets = (-1.5, -0.5, 0.5, 1.5)
    for off, (name, colour, vals, mean) in zip(offsets, SERIES):
        ax.bar(x + off * w, vals, w, color=colour, edgecolor="white", linewidth=1.2,
               label=f"{name}  (mean {mean:.3f})", zorder=3)
    ax.set_xticks(x, AXES)
    ax.set_ylabel("Effect MAE (nats/token)")
    ax.set_ylim(0, 0.40)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="both", length=0)
    ax.set_title("Error of the predicted change in held-out C4 loss, 1 to 4 actions (3-seed mean, lower is better)",
                 loc="left", fontsize=12, color=TEXT, pad=44)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False,
              fontsize=10.2, handlelength=1.2, columnspacing=1.8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()

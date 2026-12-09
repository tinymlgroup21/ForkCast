"""Draw docs/img/results_mae.png, the results chart of the README.

Numbers: results/multi_action_8axis.md, section 1 (effect MAE in parentheses, programs of 1 to 4 actions, seed 0).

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
    ("ForkCast (ens-w)", "#257de0", [0.071, 0.046, 0.153, 0.141, 0.290, 0.024, 0.220, 0.251], 0.150),
    ("TabPFN-3.5", "#f47230", [0.070, 0.048, 0.158, 0.213, 0.358, 0.024, 0.184, 0.321], 0.172),
    ("Best tabular ensemble", "#00b894", [0.070, 0.048, 0.151, 0.172, 0.287, 0.038, 0.180, 0.290], 0.155),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def main(out=Path(__file__).resolve().parent.parent / "docs" / "img" / "results_mae.png"):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
    x = np.arange(len(AXES))
    w = 0.26
    for i, (name, colour, vals, mean) in enumerate(SERIES):
        ax.bar(x + (i - 1) * w, vals, w, color=colour, edgecolor="white", linewidth=1.5,
               label=f"{name}  (mean {mean:.3f})", zorder=3)
    ax.set_xticks(x, AXES)
    ax.set_ylabel("Effect MAE (nats/token)")
    ax.set_ylim(0, 0.4)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="both", length=0)
    ax.set_title("Error of the predicted change in held-out C4 loss, programs of 1 to 4 actions (lower is better)",
                 loc="left", fontsize=12, color=TEXT, pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=10.5, handlelength=1.2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()

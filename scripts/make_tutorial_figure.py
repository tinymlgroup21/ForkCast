"""Draw docs/img/metrics_example.png: four recipes that reach the same compression target (50% sparse + 4-bit), their
forecast and measured effects, and the four scores ForkCast is judged by. The numbers are a made-up example, not results.

  python scripts/make_tutorial_figure.py
"""
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLANS = [  # name, measured effect, forecast effect (change in held-out loss, nats/token)
    ("Recipe A: SparseGPT, LoRA, GPTQ", 0.10, 0.12),
    ("Recipe B: Wanda, LoRA, GPTQ", 0.20, 0.35),
    ("Recipe C: SparseGPT, GPTQ (default)", 0.50, 0.30),
    ("Recipe D: Wanda, RTN", 0.80, 0.78),
]
MEASURED, FORECAST = "#6a6a6a", "#257de0"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def scores():
    pairs = list(combinations(PLANS, 2))
    right = sum((a[1] - b[1]) * (a[2] - b[2]) > 0 for a, b in pairs)
    tau = (right - (len(pairs) - right)) / len(pairs)
    mae = sum(abs(m - f) for _, m, f in PLANS) / len(PLANS)
    pick = min(PLANS, key=lambda p: p[2])
    best = min(PLANS, key=lambda p: p[1])
    return right, len(pairs), tau, mae, pick, best


def main(out=Path(__file__).resolve().parent.parent / "docs" / "img" / "metrics_example.png"):
    right, n, tau, mae, pick, best = scores()
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT})
    fig = plt.figure(figsize=(12, 4.2), dpi=200)
    ax = fig.add_axes([0.27, 0.17, 0.43, 0.66])
    ys = list(range(len(PLANS)))[::-1]
    for y, (name, m, f) in zip(ys, PLANS):
        ax.plot([m, f], [y, y], color="#c9c9c9", linewidth=2, zorder=1)
        ax.scatter([m], [y], s=90, color=MEASURED, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([f], [y], s=90, color=FORECAST, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"off by {abs(f - m):.2f}", (max(m, f), y), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=TEXT2)
    ax.set_yticks(ys, [p[0] for p in PLANS])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(PLANS) - 0.4)
    ax.set_xlabel("Change in held-out loss (nats/token, lower is better)", color=TEXT2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0)
    ax.scatter([], [], s=90, color=MEASURED, label="measured (after running it)")
    ax.scatter([], [], s=90, color=FORECAST, label="ForkCast forecast (before running it)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, handletextpad=0.3, fontsize=10)
    fig.text(0.02, 0.93, "One checkpoint, one target (50% sparse + 4-bit), four recipes", fontsize=13, weight="bold")

    lines = [
        ("Kendall τ (ranking)", f"{right} of {n} pairs in the right order\nτ = ({right} − {n - right}) / {n} = {tau:+.2f}"),
        ("Top-1 (choice)", f"ForkCast picks {pick[0].split(':')[0]}, the true best"),
        ("Regret", f"cost of the pick over the true best: {pick[1] - best[1]:.2f}"),
        ("Effect MAE (error)", f"mean of the four gaps: {mae:.3f}"),
    ]
    for y, (head, body) in zip((0.83, 0.58, 0.40, 0.22), lines):
        fig.text(0.74, y, head, fontsize=11, weight="bold", va="top")
        fig.text(0.74, y - 0.065, body, fontsize=10, color=TEXT2, va="top", linespacing=1.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()

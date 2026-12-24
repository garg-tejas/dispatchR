"""Draw docs/training-run.png from results/training_log_analysis.json.

    python scripts/analyze_training_log.py   # refresh the data
    python scripts/plot_training_log.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def main() -> None:
    report = json.loads((ROOT / "results" / "training_log_analysis.json").read_text())
    parts = report["run_split_into_tenths"]
    x = list(range(1, len(parts) + 1))

    def series(key, scale=1.0):
        return [p[key] * scale for p in parts]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), dpi=140)

    ax = axes[0]
    for key, color, label in (
        ("already_assigned_dispatch_rate", ORANGE, "To a call that already has a unit"),
        ("invalid_dispatch_rate", BLUE, "To a busy unit or missing call"),
    ):
        y = series(key, 100)
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=label)
        first_offset = (9, -5) if color == ORANGE else (9, 0)
        ax.annotate(f"{y[0]:.1f}%", (x[0], y[0]), textcoords="offset points", xytext=first_offset, color=INK, fontsize=9)
        ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), textcoords="offset points", xytext=(0, 8), ha="center", color=INK, fontsize=9)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.set_title("Wasted dispatches, share of all actions", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    for ax, key, sem, title, limits in (
        (axes[1], "mean_reward", "mean_reward_sem", "Mean episode reward", (0.6, 1.0)),
        (axes[2], "mean_loss", "mean_loss_sem", "GRPO loss", (-0.1, 0.1)),
    ):
        y, half = series(key), series(sem, 1.96)
        ax.fill_between(x, [a - b for a, b in zip(y, half)], [a + b for a, b in zip(y, half)], color=BLUE, alpha=0.12, lw=0)
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        ax.set_ylim(*limits)
        ax.set_title(f"{title}, with 95% interval", loc="left")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xlabel("Tenth of the training run", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    fig.tight_layout(w_pad=2.5)
    output = ROOT / "docs" / "training-run.png"
    fig.savefig(output, facecolor="white")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

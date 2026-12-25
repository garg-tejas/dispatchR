#!/usr/bin/env python3
"""Plot DispatchR training curves from a saved metrics.json.

Reads the metrics.json written by train_trl_grpo.py and generates a
multi-panel figure covering reward curves, loss, action rates, fatalities,
reward groups without signal, and curriculum phases.

Usage:
    # Single run:
    python scripts/plot_training.py --metrics outputs/trl_grpo/metrics.json

    # Compare two runs (before vs after, or two different configs):
    python scripts/plot_training.py \\
        --metrics outputs/run_a/metrics.json \\
        --compare outputs/run_b/metrics.json \\
        --labels "Baseline" "With curriculum"

    # Quick reward-only view:
    python scripts/plot_training.py --metrics outputs/metrics.json --quick
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.training_tracker import TrainingPlotter

# ── Style constants ────────────────────────────────────────────────────────────

BG_DARK    = "#0F172A"
BG_PANEL   = "#1E293B"
GRID_COLOR = "#334155"
TEXT_COLOR = "white"

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_metrics(path: str) -> Dict:
    with open(path) as fh:
        return json.load(fh)


def _moving_avg(data: List[float], window: int) -> List[float]:
    ma = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        ma.append(float(np.mean(data[start:i + 1])))
    return ma


def _ax_style(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.grid(color=GRID_COLOR, linewidth=0.4, alpha=0.6)


# ── Comparison plot ────────────────────────────────────────────────────────────

def plot_compare(
    metrics_a: Dict,
    metrics_b: Dict,
    output: str,
    label_a: str,
    label_b: str,
) -> None:
    """Side-by-side comparison of two runs: reward curves, loss, action rates."""

    rec_a, rew_a = metrics_a["batch_records"], metrics_a["rewards"]
    rec_b, rew_b = metrics_b["batch_records"], metrics_b["rewards"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor=BG_DARK)
    fig.suptitle(
        f"Training Comparison  ·  {label_a}  vs  {label_b}",
        color=TEXT_COLOR, fontsize=14, fontweight="bold",
    )

    ca, cb = "#22C55E", "#3B82F6"  # green / blue

    # ── 1. Episode reward curves ──────────────────────────────────────────────
    ax = axes[0][0]
    _ax_style(ax)
    for rew, col, lbl in [(rew_a, ca, label_a), (rew_b, cb, label_b)]:
        idx = range(len(rew))
        ax.scatter(idx, rew, s=5, alpha=0.25, color=col)
        ax.plot(idx, _moving_avg(rew, 10), color=col, lw=2.0, label=f"{lbl} MA-10")
    ax.axhline(0, color=TEXT_COLOR, lw=0.4, alpha=0.3)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("Episode Rewards")
    ax.legend(fontsize=8, facecolor=BG_PANEL, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # ── 2. Batch mean reward ──────────────────────────────────────────────────
    ax = axes[0][1]
    _ax_style(ax)
    for rec, col, lbl in [(rec_a, ca, label_a), (rec_b, cb, label_b)]:
        bs = [r["batch"] + 1 for r in rec]
        ax.plot(bs, [r["mean_reward"] for r in rec], color=col, lw=1.8, label=lbl)
        ax.fill_between(
            bs,
            [r["min_reward"] for r in rec],
            [r["max_reward"] for r in rec],
            color=col, alpha=0.07,
        )
    ax.axhline(0, color=TEXT_COLOR, lw=0.4, alpha=0.3)
    ax.set_xlabel("Batch")
    ax.set_ylabel("Mean Reward")
    ax.set_title("Batch Mean Reward")
    ax.legend(fontsize=8, facecolor=BG_PANEL, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # ── 3. Loss ───────────────────────────────────────────────────────────────
    ax = axes[1][0]
    _ax_style(ax)
    for rec, col, lbl in [(rec_a, ca, label_a), (rec_b, cb, label_b)]:
        ax.plot([r["batch"] + 1 for r in rec], [r["loss"] for r in rec],
                color=col, lw=1.5, marker="o", markersize=2, alpha=0.9, label=lbl)
    ax.set_xlabel("Batch")
    ax.set_ylabel("GRPO Loss")
    ax.set_title("Policy Loss")
    ax.legend(fontsize=8, facecolor=BG_PANEL, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # ── 4. Valid action rate + fatalities ────────────────────────────────────
    ax = axes[1][1]
    _ax_style(ax)
    ax2 = ax.twinx()
    ax2.tick_params(colors=TEXT_COLOR, labelsize=8)
    for rec, col, lbl in [(rec_a, ca, label_a), (rec_b, cb, label_b)]:
        bs = [r["batch"] + 1 for r in rec]
        ax.plot(bs, [r["valid_action_rate"] for r in rec],
                color=col, lw=1.8, label=f"{lbl} valid")
        ax2.plot(bs, _moving_avg([r["fatality_count"] for r in rec], 5),
                 color=col, lw=1.2, ls="--", alpha=0.7)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Batch")
    ax.set_ylabel("Valid Action Rate")
    ax2.set_ylabel("Fatalities (MA-5)", color="#94A3B8")
    ax.set_title("Valid Actions  &  Fatalities (dashed)")
    ax.legend(fontsize=8, facecolor=BG_PANEL, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    plt.tight_layout(pad=2.0)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=150, facecolor=BG_DARK, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {output}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DispatchR training curves from metrics.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--metrics", required=True,
                        help="Path to metrics.json (primary run)")
    parser.add_argument("--compare", default=None,
                        help="Path to a second metrics.json to compare against")
    parser.add_argument("--labels", nargs=2, default=["Run A", "Run B"],
                        metavar=("LABEL_A", "LABEL_B"),
                        help="Labels for the two runs when using --compare")
    parser.add_argument("--output", default=None,
                        help="Output PNG path (default: same dir as --metrics)")
    parser.add_argument("--quick", action="store_true",
                        help="2-panel quick view instead of full 6-panel plot")
    args = parser.parse_args()

    m = load_metrics(args.metrics)

    summary = m["summary"]
    print("\nRun summary")
    print(f"  model:    {m['config']['model'].split('/')[-1]}")
    print(f"  episodes: {summary['total_episodes']}")
    print(f"  batches:  {summary['total_batches']}")
    print(f"  mean_reward:  {summary['mean_reward']:.4f}")
    print(f"  best_reward:  {summary['best_reward']:.4f}")
    print(f"  final_loss:   {summary['final_loss']:.4f}")

    metrics_dir = Path(args.metrics).parent
    if args.compare:
        out = args.output or str(metrics_dir / "comparison.png")
        plot_compare(m, load_metrics(args.compare), out, *args.labels)
        return
    plotter = TrainingPlotter(m["batch_records"], m["rewards"], str(metrics_dir))
    if args.quick:
        plotter.generate_simple_plot(args.output)
    else:
        plotter.generate(args.output)


if __name__ == "__main__":
    main()

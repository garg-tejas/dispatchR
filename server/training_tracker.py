"""Training progress tracking and visualization for DispatchR GRPO.

Provides real-time console reporting and post-training plots.
"""

import csv
import json
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np


class TrainingTracker:
    """Collects and stores training metrics per batch."""

    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.records: List[Dict[str, Any]] = []

        # Per-episode rewards (flattened across all batches)
        self.episode_rewards: List[float] = []

        self.reward_window = deque(maxlen=10)
        self.loss_window = deque(maxlen=10)

        self.start_time = time.time()

        self.csv_path = os.path.join(output_dir, "metrics.csv")
        self._init_csv()

    def _init_csv(self):
        headers = [
            "batch", "total_episodes", "difficulty", "zero_variance_rate",
            "mean_reward", "std_reward", "min_reward", "max_reward", "median_reward",
            "loss", "batch_time_s", "total_time_s",
            "valid_action_rate", "invalid_action_rate", "hold_rate", "dispatch_rate",
            "avg_response_time", "fatality_count", "calls_missed",
            "reward_ma_5", "reward_ma_10", "loss_ma_5", "loss_ma_10",
            "best_reward", "episodes_since_improvement",
        ]
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log_batch(
        self,
        batch_idx: int,
        rewards: List[float],
        loss: Optional[float],
        zero_variance_rate: float,
        difficulty: str,
        batch_time: float,
        env_metrics_list: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Log metrics for one training batch.

        Args:
            batch_idx: Zero-based batch index.
            rewards: List of episode rewards for this batch.
            loss: GRPO loss value (None if skipped).
            zero_variance_rate: Share of reward groups whose completions all scored the same.
            difficulty: Current curriculum difficulty.
            batch_time: Time spent on this batch in seconds.
            env_metrics_list: One dict per episode with action rates and outcomes.

        Returns:
            The recorded metrics dict.
        """
        rewards_arr = np.array(rewards)
        mean_reward = float(np.mean(rewards_arr))
        std_reward = float(np.std(rewards_arr))
        min_reward = float(np.min(rewards_arr))
        max_reward = float(np.max(rewards_arr))
        median_reward = float(np.median(rewards_arr))

        self.reward_window.append(mean_reward)
        if loss is not None:
            self.loss_window.append(loss)

        def _avg(key: str) -> float:
            vals = [m.get(key, 0.0) for m in env_metrics_list if m.get(key) is not None]
            return float(np.mean(vals)) if vals else 0.0

        def _sum_int(key: str) -> int:
            vals = [m.get(key, 0) for m in env_metrics_list if m.get(key) is not None]
            return int(np.sum(vals)) if vals else 0

        self.episode_rewards.extend(float(r) for r in rewards)
        total_episodes = len(self.episode_rewards)

        reward_ma_5 = float(np.mean(list(self.reward_window)[-5:])) if len(self.reward_window) >= 5 else mean_reward
        reward_ma_10 = float(np.mean(self.reward_window))
        loss_ma_5 = float(np.mean(list(self.loss_window)[-5:])) if len(self.loss_window) >= 5 else (loss or 0.0)
        loss_ma_10 = float(np.mean(self.loss_window)) if self.loss_window else (loss or 0.0)

        best_so_far = max(self.episode_rewards)
        episodes_since_improvement = total_episodes - 1 - self.episode_rewards.index(best_so_far)

        record = {
            "batch": batch_idx,
            "total_episodes": total_episodes,
            "difficulty": difficulty,
            "zero_variance_rate": zero_variance_rate,
            "mean_reward": mean_reward,
            "std_reward": std_reward,
            "min_reward": min_reward,
            "max_reward": max_reward,
            "median_reward": median_reward,
            "loss": loss if loss is not None else 0.0,
            "batch_time_s": round(batch_time, 2),
            "total_time_s": round(time.time() - self.start_time, 2),
            "valid_action_rate": _avg("valid_action_rate"),
            "invalid_action_rate": _avg("invalid_action_rate"),
            "hold_rate": _avg("hold_rate"),
            "dispatch_rate": _avg("dispatch_rate"),
            "avg_response_time": _avg("avg_response_time"),
            "fatality_count": _sum_int("fatality_count"),
            "calls_missed": _sum_int("calls_missed"),
            "reward_ma_5": reward_ma_5,
            "reward_ma_10": reward_ma_10,
            "loss_ma_5": loss_ma_5,
            "loss_ma_10": loss_ma_10,
            "best_reward": best_so_far,
            "episodes_since_improvement": episodes_since_improvement,
        }
        self.records.append(record)

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                record["batch"], record["total_episodes"], record["difficulty"], round(record["zero_variance_rate"], 3),
                round(record["mean_reward"], 4), round(record["std_reward"], 4),
                round(record["min_reward"], 4), round(record["max_reward"], 4), round(record["median_reward"], 4),
                round(record["loss"], 4), record["batch_time_s"], record["total_time_s"],
                round(record["valid_action_rate"], 3), round(record["invalid_action_rate"], 3),
                round(record["hold_rate"], 3), round(record["dispatch_rate"], 3),
                round(record["avg_response_time"], 2), record["fatality_count"], record["calls_missed"],
                round(record["reward_ma_5"], 4), round(record["reward_ma_10"], 4),
                round(record["loss_ma_5"], 4), round(record["loss_ma_10"], 4),
                round(record["best_reward"], 4), record["episodes_since_improvement"],
            ])

        return record

    def save_json(self, config: Dict[str, Any]) -> None:
        """Write metrics.json, the input of scripts/plot_training.py."""
        with open(os.path.join(self.output_dir, "metrics.json"), "w") as f:
            json.dump({
                "rewards": self.episode_rewards,
                "batch_records": self.records,
                "summary": self.get_summary(),
                "config": config,
            }, f)

    def get_summary(self) -> Dict[str, Any]:
        """Return overall training summary."""
        if not self.episode_rewards:
            return {}
        rewards_arr = np.array(self.episode_rewards)
        return {
            "total_episodes": len(self.episode_rewards),
            "total_batches": len(self.records),
            "mean_reward": float(np.mean(rewards_arr)),
            "std_reward": float(np.std(rewards_arr)),
            "min_reward": float(np.min(rewards_arr)),
            "max_reward": float(np.max(rewards_arr)),
            "median_reward": float(np.median(rewards_arr)),
            "best_reward": float(np.max(rewards_arr)),
            "final_loss": self.records[-1]["loss"] if self.records else 0.0,
            "total_time_s": round(time.time() - self.start_time, 2),
        }


class ConsoleReporter:
    """Pretty-print training progress to the console."""

    @staticmethod
    def print_batch_report(record: Dict[str, Any], num_batches: int):
        """Print a formatted progress line for one batch."""
        done = record["batch"] + 1
        total_time = record["total_time_s"]
        eta_str = "---"
        if done > 1:
            eta_s = total_time / done * (num_batches - done)
            eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60)}s"

        print(f"\n  BATCH {done}/{num_batches}  |  Episodes: {record['total_episodes']}  |  Difficulty: {record['difficulty']:>8}  |  ETA: {eta_str}")
        print("  " + "-" * 96)
        print(f"  Reward    mean={record['mean_reward']:+.4f}  std={record['std_reward']:.4f}  min={record['min_reward']:+.4f}  max={record['max_reward']:+.4f}  median={record['median_reward']:+.4f}")
        print(f"  Moving    MA5={record['reward_ma_5']:+.4f}  MA10={record['reward_ma_10']:+.4f}  BEST={record['best_reward']:+.4f}  (last improved {record['episodes_since_improvement']} eps ago)")
        print(f"  Loss      {record['loss']:+.4f}  (MA5={record['loss_ma_5']:+.4f}  MA10={record['loss_ma_10']:+.4f})")
        print(f"  Signal    zero-variance groups={record['zero_variance_rate']:.0%}")
        print(f"  Actions   valid={record['valid_action_rate']:.1%}  dispatch={record['dispatch_rate']:.1%}  hold={record['hold_rate']:.1%}  invalid={record['invalid_action_rate']:.1%}")
        print(f"  Outcomes  fatalities={record['fatality_count']}  missed={record['calls_missed']}  response_time={record['avg_response_time']:.1f}min")
        print(f"  Timing    batch={record['batch_time_s']:.1f}s  total={total_time // 60:.0f}m{total_time % 60:.0f}s")

    @staticmethod
    def print_final_summary(summary: Dict[str, Any]):
        print("\n" + "=" * 100)
        print("TRAINING COMPLETE")
        print("=" * 100)
        print(f"  Total episodes:     {summary['total_episodes']}")
        print(f"  Total batches:      {summary['total_batches']}")
        print(f"  Mean reward:        {summary['mean_reward']:+.4f}")
        print(f"  Std reward:         {summary['std_reward']:.4f}")
        print(f"  Best reward:        {summary['best_reward']:+.4f}")
        print(f"  Median reward:      {summary['median_reward']:+.4f}")
        print(f"  Final loss:         {summary['final_loss']:.4f}")
        print(f"  Total time:         {summary['total_time_s'] // 60:.0f}m{summary['total_time_s'] % 60:.0f}s")
        print("=" * 100)


class TrainingPlotter:
    """Generate training progress plots from the records of a TrainingTracker."""

    def __init__(self, records: List[Dict[str, Any]], episode_rewards: List[float], output_dir: str):
        self.records = records
        self.episode_rewards = episode_rewards
        self.output_dir = output_dir

    def generate(self, output_path: Optional[str] = None) -> str:
        """Generate a 6-panel training progress figure.

        Returns:
            Path to the saved PNG file.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[WARN] matplotlib not available — skipping plot generation")
            return ""

        if not self.records:
            print("[WARN] No training records to plot")
            return ""

        records = self.records
        episode_rewards = self.episode_rewards
        episode_indices = range(len(episode_rewards))

        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
        fig.patch.set_facecolor("#0F172A")
        for ax in axes.flat:
            ax.set_facecolor("#1E293B")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.title.set_color("white")

        c_reward = "#22C55E"
        c_loss = "#EF4444"
        c_ma5 = "#F59E0B"
        c_ma10 = "#3B82F6"
        c_dispatch = "#06B6D4"
        c_fatality = "#DC2626"
        c_valid = "#10B981"

        batches = [r["batch"] + 1 for r in records]

        # ── Panel 1: Episode Rewards ──
        ax = axes[0, 0]
        if episode_rewards:
            ax.scatter(episode_indices, episode_rewards, s=8, alpha=0.4, color=c_reward, label="Episode reward")
            # Moving average line
            window = 10
            if len(episode_rewards) >= window:
                ma = []
                for i in range(len(episode_rewards)):
                    start = max(0, i - window + 1)
                    ma.append(np.mean(episode_rewards[start : i + 1]))
                ax.plot(episode_indices, ma, color=c_ma10, linewidth=1.5, label=f"MA{window}")
            ax.axhline(y=0.0, color="white", linestyle="--", alpha=0.3, linewidth=0.8)
            ax.set_xlabel("Episode")
            ax.set_ylabel("Reward")
            ax.set_title("Episode Rewards")
            ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="white")

        # ── Panel 2: Batch Mean Reward + Loss ──
        ax = axes[0, 1]
        ax2 = ax.twinx()
        ax2.tick_params(colors="white")
        ax2.yaxis.label.set_color("white")

        mean_rewards = [r["mean_reward"] for r in records]
        losses = [r["loss"] for r in records]  # GRPO loss can be negative

        ax.plot(batches, mean_rewards, color=c_reward, linewidth=1.5, label="Mean reward")
        if len(records) >= 5:
            ax.plot(batches, [r["reward_ma_5"] for r in records], color=c_ma5, linewidth=1.2, linestyle="--", label="MA5")
        ax.axhline(y=0.0, color="white", linestyle="--", alpha=0.3, linewidth=0.8)
        ax2.plot(batches, losses, color=c_loss, linewidth=1.5, marker="o", markersize=3, label="Loss")
        ax.set_xlabel("Batch")
        ax.set_ylabel("Reward", color=c_reward)
        ax2.set_ylabel("Loss", color=c_loss)
        ax.set_title("Batch Mean Reward & Loss")
        ax.legend(loc="upper left", facecolor="#1E293B", edgecolor="#334155", labelcolor="white")
        ax2.legend(loc="upper right", facecolor="#1E293B", edgecolor="#334155", labelcolor="white")

        # ── Panel 3: Valid Action Rate ──
        ax = axes[1, 0]
        valid_rates = [r["valid_action_rate"] for r in records]
        ax.plot(batches, valid_rates, color=c_valid, linewidth=1.5)
        ax.fill_between(batches, valid_rates, alpha=0.2, color=c_valid)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Batch")
        ax.set_ylabel("Valid Action Rate")
        ax.set_title("Valid Action Rate")

        # ── Panel 4: Dispatch Rate ──
        ax = axes[1, 1]
        dispatch_rates = [r["dispatch_rate"] for r in records]
        hold_rates = [r["hold_rate"] for r in records]
        invalid_rates = [r["invalid_action_rate"] for r in records]
        ax.plot(batches, dispatch_rates, color=c_dispatch, linewidth=1.5, label="Dispatch")
        ax.plot(batches, hold_rates, color="#6B7280", linewidth=1.5, label="Hold")
        ax.plot(batches, invalid_rates, color=c_fatality, linewidth=1.5, label="Invalid")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Batch")
        ax.set_ylabel("Action Rate")
        ax.set_title("Action Type Distribution")
        ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="white")

        # ── Panel 5: Fatality Count per Batch ──
        ax = axes[2, 0]
        fatalities = [r["fatality_count"] for r in records]
        ax.bar(batches, fatalities, color=c_fatality, alpha=0.7, width=0.8)
        ax.set_xlabel("Batch")
        ax.set_ylabel("Fatalities")
        ax.set_title("Fatalities per Batch")

        # ── Panel 6: Training Signal & Difficulty ──
        ax = axes[2, 1]
        ax.plot(
            batches, [r["zero_variance_rate"] for r in records],
            color="#8B5CF6", linewidth=1.5, label="Zero-variance groups",
        )
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Batch")
        ax.set_ylabel("Groups with no signal", color="#8B5CF6")
        ax.set_title("Training Signal & Curriculum")

        diff_colors = {"warmup": "#10B981", "learning": "#3B82F6", "advanced": "#F59E0B", "expert": "#EF4444"}
        labelled = set()
        for batch, record in zip(batches, records):
            phase = record["difficulty"]
            ax.axvspan(batch - 0.5, batch + 0.5, alpha=0.2, linewidth=0, color=diff_colors[phase],
                       label=None if phase in labelled else phase.title())
            labelled.add(phase)

        ax.legend(loc="upper right", facecolor="#1E293B", edgecolor="#334155", labelcolor="white")

        plt.tight_layout(pad=2.0)
        plt.subplots_adjust(top=0.95)
        fig.suptitle("DispatchR GRPO Training Progress", color="white", fontsize=16, fontweight="bold")

        if output_path is None:
            output_path = os.path.join(self.output_dir, "training_progress.png")
        plt.savefig(output_path, dpi=150, facecolor="#0F172A", bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] Saved training progress plot to {output_path}")
        return output_path

    def generate_simple_plot(self, output_path: Optional[str] = None) -> str:
        """Generate a minimal 2-panel plot (reward + loss only) for quick checks."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return ""

        if not self.records:
            return ""

        records = self.records
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor("white")

        batches = [r["batch"] + 1 for r in records]

        # Reward
        ax = axes[0]
        ax.plot(batches, [r["mean_reward"] for r in records], color="#22C55E", linewidth=1.5)
        ax.axhline(y=0.0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Batch")
        ax.set_ylabel("Mean Reward")
        ax.set_title("Reward Curve")

        # Loss
        ax = axes[1]
        ax.plot(batches, [r["loss"] for r in records], color="#EF4444", linewidth=1.5, marker="o", markersize=3)
        ax.set_xlabel("Batch")
        ax.set_ylabel("GRPO Loss")
        ax.set_title("Loss Curve")

        plt.tight_layout()
        if output_path is None:
            output_path = os.path.join(self.output_dir, "training_curves.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] Saved curves to {output_path}")
        return output_path

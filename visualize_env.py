"""Render a DispatchR episode as an animated MP4 (or GIF) using matplotlib.

Two input modes:

  episode.json  (from export_episode.py — richest data, recommended for demos)
    python visualize_env.py --input episode.json --output demo.mp4

  trajectory.jsonl  (from inference.py --trajectory-file)
    python visualize_env.py --jsonl trajectory.jsonl --output demo.gif
    python visualize_env.py --jsonl trajectory.jsonl --episode 2 --output ep2.gif

    List available episodes:
    python visualize_env.py --jsonl trajectory.jsonl --list-episodes

Requires: matplotlib
For MP4: ffmpeg must be installed.
For GIF: no extra deps needed.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from server.city_graph import CityGraph
from server.constants import HOSPITALS, NODE_ZONES

matplotlib.use("Agg")

# ───────────────────────────────────────────────────────────────
# Visual Constants
# ───────────────────────────────────────────────────────────────

ZONE_COLORS = {
    "downtown": "#2563EB",
    "highway": "#F59E0B",
    "hills": "#10B981",
    "industrial": "#64748B",
    "suburbs": "#8B5CF6",
}

CALL_COLORS = {
    "cardiac": "#DC2626",
    "trauma": "#EA580C",
    "fire": "#D97706",
    "false_alarm": "#6B7280",
}

UNIT_COLORS = {
    "idle": "#06B6D4",
    "en_route": "#FFFFFF",
    "on_scene": "#22C55E",
    "returning": "#0891B2",
    "out_of_service": "#EF4444",
}

# Manual layout: clusters by zone for readability
NODE_POSITIONS = {
    0: (2, 18), 1: (5, 19), 2: (5, 16), 3: (2, 15),
    4: (18, 18), 5: (21, 19), 6: (21, 16), 7: (18, 15),
    8: (2, 10), 9: (5, 11), 10: (5, 8), 11: (2, 7),
    12: (18, 10), 13: (21, 11), 14: (21, 8), 15: (18, 7),
    16: (10, 2), 17: (13, 3), 18: (13, 0), 19: (10, -1),
}

# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────


def lerp(a, b, t):
    return a + (b - a) * t


# ───────────────────────────────────────────────────────────────
# Renderer
# ───────────────────────────────────────────────────────────────


class EpisodeRenderer:
    def __init__(self, episode_data: List[Dict], output_path: str, fps: int = 30, frames_per_step: int = 5):
        self.episode = episode_data
        self.output = output_path
        self.fps = fps
        self.frames_per_step = frames_per_step  # lower = faster render
        self.G = CityGraph().graph
        self.fig, self.ax = plt.subplots(figsize=(14.8, 11), dpi=120)
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.fig.patch.set_facecolor("#0F172A")
        self.unit_positions = self._compute_positions()

    def _compute_positions(self) -> Dict[Tuple[int, int], List[Tuple[float, float]]]:
        """(unit id, step) -> one position per animation frame of that step.

        The log holds the last node a unit passed, and a road takes several
        minutes. So a unit covers the way to its next node evenly over all the
        steps it spends at the same node.
        """
        positions = {}
        by_step = [{u["unit_id"]: u for u in state["units"]} for state in self.episode]
        for uid in {uid for units in by_step for uid in units}:
            step = 0
            while step < len(by_step):
                unit = by_step[step].get(uid)
                if unit is None:  # mutual aid that has not arrived yet
                    step += 1
                    continue
                end = step + 1
                path = [unit["location"]]
                if unit["status"] == "en_route":
                    while end < len(by_step) and (by_step[end][uid]["status"], by_step[end][uid]["location"]) == (
                        "en_route", unit["location"]
                    ):
                        end += 1
                    if end < len(by_step):
                        path += by_step[end - 1][uid]["path_remaining"]
                        reached = by_step[end][uid]["location"]
                        path = path[: path.index(reached) + 1] if reached in path else path[:1]
                frames = (end - step) * self.frames_per_step
                for i in range(frames):
                    at = i / frames * (len(path) - 1)
                    (x0, y0), (x1, y1) = (NODE_POSITIONS[path[min(int(at) + k, len(path) - 1)]] for k in (0, 1))
                    positions.setdefault((uid, step + i // self.frames_per_step), []).append(
                        (lerp(x0, x1, at % 1), lerp(y0, y1, at % 1))
                    )
                step = end
        return positions

    def render(self, writer: str, dpi: int):
        total_frames = len(self.episode) * self.frames_per_step
        ani = animation.FuncAnimation(
            self.fig,
            self._draw_frame,
            frames=total_frames,
            interval=1000 / self.fps,
            blit=False,
        )
        Path(self.output).parent.mkdir(parents=True, exist_ok=True)
        ani.save(self.output, writer=writer, fps=self.fps, dpi=dpi)
        print(f"Saved animation to {self.output}")

    def _draw_frame(self, frame):
        self.ax.clear()
        self.ax.set_facecolor("#0F172A")
        self.ax.set_xlim(-1, 36)
        self.ax.set_ylim(-3, 24.5)
        self.ax.axis("off")

        step_idx, sub_frame = divmod(frame, self.frames_per_step)
        sub_t = sub_frame / self.frames_per_step
        state = self.episode[step_idx]

        # ── Draw edges ──
        for u, v, data in self.G.edges(data=True):
            x0, y0 = NODE_POSITIONS[u]
            x1, y1 = NODE_POSITIONS[v]
            # Check if this edge is mentioned in traffic alerts (bridge collapse)
            is_broken = any(f"edge {u}-{v}:" in a or f"edge {v}-{u}:" in a for a in state["traffic_alerts"])
            if is_broken:
                self.ax.plot([x0, x1], [y0, y1], color="#EF4444", linewidth=4, alpha=0.8, zorder=1)
                self.ax.plot([x0, x1], [y0, y1], color="#0F172A", linewidth=2, alpha=1.0, zorder=1, linestyle="--")
            else:
                self.ax.plot([x0, x1], [y0, y1], color="#334155", linewidth=2, alpha=0.6, zorder=1)

        # ── Draw nodes ──
        for n in range(20):
            x, y = NODE_POSITIONS[n]
            zone = NODE_ZONES[n]
            color = ZONE_COLORS[zone]
            # Node circle
            circle = Circle((x, y), 0.6, color=color, alpha=0.3, zorder=2)
            self.ax.add_patch(circle)
            circle2 = Circle((x, y), 0.4, color=color, alpha=0.8, zorder=2)
            self.ax.add_patch(circle2)
            # Node label
            self.ax.text(x, y, str(n), ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=3)

        # ── Draw hospitals ──
        for hospital in HOSPITALS.values():
            x, y = NODE_POSITIONS[hospital["node"]]
            self.ax.text(x, y + 1.2, "+", ha="center", va="center", fontsize=16, color="#EC4899", fontweight="bold", zorder=4)

        # ── Draw calls (pulsing rings) ──
        active_calls = [c for c in state["calls"] if not c["resolved"]]
        for call in active_calls:
            x, y = NODE_POSITIONS[call["location"]]
            ctype = call["reported_type"]
            color = CALL_COLORS.get(ctype, "#6B7280")
            panic = call.get("panic_modifier", 1.0)
            freq = 1.0 + panic * 2.0  # 1-3 Hz
            # Draw 3 concentric rings
            for ring in range(3):
                phase = (sub_t * freq + ring * 0.33) % 1.0
                radius = 0.8 + phase * 2.5
                alpha = 0.6 * (1.0 - phase)
                circle = Circle((x, y), radius, color=color, alpha=alpha, fill=False, linewidth=2, zorder=2)
                self.ax.add_patch(circle)
            # Ghost indicator
            if call.get("is_ghost"):
                self.ax.text(x, y - 1.2, "GHOST", ha="center", va="center", fontsize=7, color="#9333EA", alpha=0.8, zorder=4)
            # False alarm indicator
            elif call.get("is_false_alarm"):
                self.ax.text(x, y - 1.2, "FA", ha="center", va="center", fontsize=7, color="#6B7280", alpha=0.8, zorder=4)

        # ── Draw resolved calls (fading) ──
        resolved_calls = [c for c in state["calls"] if c["resolved"]]
        for call in resolved_calls:
            x, y = NODE_POSITIONS[call["location"]]
            fatality = call.get("fatality", False)
            marker = "X" if fatality else "✓"
            color = "#EF4444" if fatality else "#22C55E"
            self.ax.text(x + 0.8, y + 0.8, marker, ha="center", va="center", fontsize=12, color=color, alpha=0.5, zorder=4)

        # ── Draw units ──
        for unit in state["units"]:
            uid = unit["unit_id"]
            ux, uy = self.unit_positions[uid, step_idx][sub_frame]
            status = unit["status"]
            color = UNIT_COLORS.get(status, "#FFFFFF")
            # Trail (last 8 positions)
            trail_positions = []
            for back in range(1, 9):
                back_step, back_sub = divmod(max(0, frame - back), self.frames_per_step)
                if (uid, back_step) in self.unit_positions:
                    trail_positions.append(self.unit_positions[uid, back_step][back_sub])
            for i, (px, py) in enumerate(trail_positions):
                alpha = 0.15 * (1 - i / len(trail_positions))
                self.ax.scatter(px, py, s=30, c=color, alpha=alpha, zorder=3, marker="s")
            # Unit body
            self.ax.scatter(ux, uy, s=200, c=color, zorder=5, marker="s", edgecolors="white", linewidths=1.5)
            # Unit label
            self.ax.text(ux, uy, str(uid), ha="center", va="center", fontsize=8, color="black", fontweight="bold", zorder=6)
            # Call assignment indicator
            if unit.get("current_call") is not None:
                self.ax.plot([ux, ux + 0.5], [uy + 0.5, uy + 1.0], color="white", linewidth=1, alpha=0.7, zorder=4)

        # ── Zone labels ──
        zone_centers = {
            "downtown": (3.5, 21.2),
            "highway": (19.5, 21.2),
            "hills": (3.5, 13),
            "industrial": (19.5, 13),
            "suburbs": (11.5, 5),
        }
        for zone, (zx, zy) in zone_centers.items():
            self.ax.text(zx, zy, zone.title(), ha="center", va="center", fontsize=10, color=ZONE_COLORS[zone], alpha=0.9, fontweight="bold", zorder=0)

        # ── UI Overlay ──
        # Top bar background
        rect = Rectangle((-1, 22.3), 37, 2.2, color="#1E293B", alpha=0.9, zorder=10)
        self.ax.add_patch(rect)
        # Title
        self.ax.text(1, 23.5, "DispatchR", ha="left", va="center", fontsize=16, color="white", fontweight="bold", zorder=11)
        # Step counter
        self.ax.text(12, 23.5, f"Step {state['step']}/{state['max_steps']}", ha="center", va="center", fontsize=14, color="#94A3B8", zorder=11)
        # Reward
        reward = state["reward"]
        reward_text = f"{reward:.3f}" if reward is not None else "---"
        reward_color = "#22C55E" if reward and reward > 0.6 else "#F59E0B" if reward and reward > 0.3 else "#EF4444"
        self.ax.text(35, 23.5, f"Reward: {reward_text}", ha="right", va="center", fontsize=14, color=reward_color, fontweight="bold", zorder=11)

        # Active calls panel (right side)
        panel_x = 24
        self.ax.text(panel_x, 20, "ACTIVE CALLS", ha="left", va="center", fontsize=10, color="#EF4444", fontweight="bold", zorder=11)
        for i, call in enumerate(active_calls[:6]):
            y = 18.5 - i * 1.2
            ctype = call["reported_type"]
            tone = call["caller_tone"]
            elapsed = call["time_elapsed"]
            ccolor = CALL_COLORS.get(ctype, "#6B7280")
            self.ax.text(panel_x, y, f"● Call {call['call_id']}: {ctype.upper()} @ N{call['location']}", ha="left", va="center", fontsize=8, color=ccolor, zorder=11)
            self.ax.text(panel_x + 8, y, f"{elapsed}min ({tone})", ha="left", va="center", fontsize=7, color="#94A3B8", zorder=11)

        # Unit status panel (bottom left)
        self.ax.text(24, 10.5, "UNITS", ha="left", va="center", fontsize=10, color="#06B6D4", fontweight="bold", zorder=11)
        for i, unit in enumerate(state["units"]):
            y = 9.4 - i * 0.9
            status = unit["status"]
            ucolor = UNIT_COLORS.get(status, "#FFFFFF")
            call_info = f" -> Call {unit['current_call']}" if unit.get("current_call") is not None else ""
            self.ax.text(24, y, f"U{unit['unit_id']}: ", ha="left", va="center", fontsize=8, color="#94A3B8", zorder=11)
            self.ax.text(25.5, y, f"{status.upper()}{call_info}", ha="left", va="center", fontsize=8, color=ucolor, zorder=11)

        # Recent events banner (center, ephemeral)
        events = state.get("recent_events", [])
        if events:
            event_text = events[-1][:50]
            self.ax.text(12, -2, event_text, ha="center", va="center", fontsize=9, color="#F59E0B", alpha=0.8, zorder=11, style="italic")

        # Hospital status (bottom right)
        self.ax.text(24, 1.2, "HOSPITALS", ha="left", va="center", fontsize=10, color="#EC4899", fontweight="bold", zorder=11)
        for i, h in enumerate(state.get("hospital_statuses", [])):
            y = 0.1 - i * 0.9
            status = h["reported_status"]
            hcolor = "#22C55E" if status == "accepting" else "#EF4444"
            self.ax.text(24, y, f"H{h['hospital_id']}: ", ha="left", va="center", fontsize=8, color="#94A3B8", zorder=11)
            self.ax.text(25.5, y, status.upper(), ha="left", va="center", fontsize=8, color=hcolor, zorder=11)


# ───────────────────────────────────────────────────────────────
# JSONL trajectory → episode format converter
# ───────────────────────────────────────────────────────────────

_TONE_PANIC = {"calm": 0.6, "agitated": 1.0, "screaming": 1.5}


def jsonl_to_episode(path: str, episode_idx: int) -> List[Dict]:
    """Convert a trajectory JSONL file to the episode format expected by EpisodeRenderer.

    The JSONL format has one line per env step:
        {"episode": 0, "step": 0, "reward": 0.72, "obs": {...}}

    The episode format needs per-step dicts with keys:
        step, max_steps, reward, units, calls, traffic_alerts,
        hospital_statuses, recent_events

    Path-remaining is inferred via Dijkstra between consecutive observed locations.
    Resolved calls are detected as calls that disappear from one step to the next.
    """
    # Load all steps for the requested episode
    raw_steps: List[Dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("episode", 0) == episode_idx and d.get("obs"):
                raw_steps.append(d)
    raw_steps.sort(key=lambda x: x.get("step", 0))

    if not raw_steps:
        return []

    episode_reward = raw_steps[-1].get("reward", 0.0)

    # Track which calls were seen so we can mark resolved ones
    prev_call_ids: set = set()
    resolved_calls: List[Dict] = []

    city = CityGraph()
    episode: List[Dict] = []
    for i, raw in enumerate(raw_steps):
        obs = raw.get("obs", {})
        next_obs = raw_steps[i + 1].get("obs", {}) if i + 1 < len(raw_steps) else {}

        # Build next-step location lookup for path inference
        next_unit_loc: Dict[int, int] = {
            u["unit_id"]: u["last_known_location"]
            for u in next_obs.get("unit_statuses", [])
        }

        # ── Units ──
        units = []
        for u in obs.get("unit_statuses", []):
            uid      = u["unit_id"]
            curr_loc = u["last_known_location"]
            status   = u.get("last_known_status", "idle")
            next_loc = next_unit_loc.get(uid, curr_loc)

            # Infer path_remaining only when actually moving
            path_remaining: List[int] = []
            if status == "en_route" and next_loc != curr_loc:
                path_remaining = city.path(curr_loc, next_loc)[1:]

            units.append({
                "unit_id":       uid,
                "location":      curr_loc,
                "status":        status,
                "current_call":  u.get("current_call"),
                "path_remaining": path_remaining,
            })

        # ── Calls ──
        current_call_ids = {c["call_id"] for c in obs.get("active_calls", [])}

        # Any call seen last step but absent now → resolved (outcome unknown from obs)
        for cid in prev_call_ids - current_call_ids:
            # Find the call data from the previous step
            prev_raw = raw_steps[i - 1].get("obs", {}) if i > 0 else {}
            for pc in prev_raw.get("active_calls", []):
                if pc["call_id"] == cid:
                    resolved_calls.append({**pc, "resolved": True, "fatality": False})
                    break

        prev_call_ids = current_call_ids

        calls = [
            {
                "call_id":       c["call_id"],
                "location":      c["location"],
                "reported_type": c.get("reported_type", "trauma"),
                "caller_tone":   c.get("caller_tone", "agitated"),
                "panic_modifier": _TONE_PANIC.get(c.get("caller_tone", "agitated"), 1.0),
                "time_elapsed":  c.get("time_elapsed", 0),
                "assigned_unit": c.get("assigned_unit"),
                "is_ghost":      c.get("is_ghost", False),
                "is_false_alarm": c.get("is_false_alarm", False),
                "resolved":      False,
                "fatality":      False,
            }
            for c in obs.get("active_calls", [])
        ] + [dict(rc) for rc in resolved_calls]

        episode.append({
            "step":             obs.get("step_number", raw.get("step", i)),
            "max_steps":        obs.get("max_steps", 80),
            "reward":           episode_reward,
            "units":            units,
            "calls":            calls,
            "traffic_alerts":   obs.get("traffic_alerts", []),
            "hospital_statuses": obs.get("hospital_statuses", []),
            "recent_events":    obs.get("recent_events", []),
        })

    return episode


def list_jsonl_episodes(path: str) -> List[int]:
    eps: set = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                eps.add(json.loads(line).get("episode", 0))
            except json.JSONDecodeError:
                pass
    return sorted(eps)


# ───────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Animate a DispatchR episode",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Input sources (one required)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input",
                     help="Episode JSON from export_episode.py (richest data)")
    src.add_argument("--jsonl",
                     help="Trajectory JSONL from inference.py")

    parser.add_argument("--episode", type=int, default=None,
                        help="Episode number (--jsonl mode only, default: the first one in the file)")
    parser.add_argument("--list-episodes", action="store_true",
                        help="Print available episode indices and exit (--jsonl mode only)")
    parser.add_argument("--output", default=None,
                        help="Output file path. Extension decides format: .mp4 (needs ffmpeg) "
                             "or .gif (default when using --jsonl)")
    parser.add_argument("--fps", type=int, default=None,
                        help="Frames per second (default: 30 for MP4, 8 for GIF)")
    parser.add_argument("--frames-per-step", type=int, default=5,
                        help="Interpolation frames per env step (default: 5)")
    args = parser.parse_args()

    # ── JSONL mode ──
    if args.jsonl:
        if args.list_episodes:
            print(f"Episodes in {args.jsonl}: {list_jsonl_episodes(args.jsonl)}")
            return

        episode_idx = args.episode
        if episode_idx is None:
            episode_idx = min(list_jsonl_episodes(args.jsonl), default=0)
        print(f"Converting episode {episode_idx} from {args.jsonl} …")
        episode_data = jsonl_to_episode(args.jsonl, episode_idx)
        if not episode_data:
            print(f"ERROR: no steps found for episode {episode_idx}. "
                  f"Use --list-episodes to see available episodes.")
            return
        output   = args.output or "city_animation.gif"
        fps      = args.fps or 8
        fps_step = args.frames_per_step

    # ── episode.json mode ──
    else:
        with open(args.input) as f:
            episode_data = json.load(f)

        output   = args.output or "dispatchr_demo.mp4"
        fps      = args.fps or 30
        fps_step = args.frames_per_step

    print(f"Loaded {len(episode_data)} steps")
    renderer = EpisodeRenderer(episode_data, output, fps, fps_step)

    if output.lower().endswith(".gif"):
        renderer.render(writer="pillow", dpi=60)
    else:
        renderer.render(writer="ffmpeg", dpi=120)


if __name__ == "__main__":
    main()

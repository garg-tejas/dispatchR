---
title: DispatchR Environment Server
emoji: 🚑
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
tags:
  - openenv
  - emergency-response
  - resource-allocation
  - long-horizon
---

# DispatchR

[![tests](https://github.com/garg-tejas/dispatchR/actions/workflows/ci.yml/badge.svg)](https://github.com/garg-tejas/dispatchR/actions/workflows/ci.yml)

**DispatchR** — where **R**einforcement Learning meets emergency **R**esponse. Training AI dispatchers to make life-or-death decisions under uncertainty, radio silence, and chaos.

**An emergency-dispatch environment for training LLM agents with reinforcement learning, and a worked case study in finding and closing reward exploits.**

One agent runs six emergency units across a 20-node city for an 80-minute shift. Callers mislead, radios go silent, bridges collapse, and every patient has a deadline the agent cannot see. Built for the Meta PyTorch OpenEnv Hackathon (India, April 2026), then audited and hardened.

**Status:** 150+ tests passing in CI, up from 47. Training pipeline validated on L4. Ready for HF Hub Jobs.

**Links:** [Hugging Face Space](https://huggingface.co/spaces/ggtejas/dispatcher) · [Trained adapter and logs](https://huggingface.co/ggtejas/dispatchr-grpo) · [Project writeup](BLOG.md) · [Training curves](docs/training-run.png) · [Episode replay viewer](replay.html)

![A greedy dispatcher playing one expert-difficulty shift](docs/greedy-expert-episode.gif)

*A real expert-level episode (seed 100000) played by the greedy baseline, which loses one patient out of 12 real calls. Red roads are the bridge collapse.*

## Highlights

- **A partially observable simulator.** Hidden severity, noisy callers, ghost calls, radio silence and city events, served over HTTP and WebSocket through [OpenEnv](https://github.com/meta-pytorch/OpenEnv).
- **A reward that was hackable, and the evidence.** In the hackathon version, a policy that let *every* patient die still scored **+0.60**. It now scores **-1.64**.
- **Measured baselines.** Three policies and three exploits, 300 seeds each at four difficulties, with 95% confidence intervals and one command to reproduce.
- **An audited training run.** All 10,800 logged actions of the published GRPO run were replayed, and every reward matched. Invalid dispatches fell from **30.5% to 3.1%**. The same replay shows what the model did *not* learn.

## What it is

DispatchR simulates an 80-minute shift for an emergency dispatch commander in a 20-node city. The agent must:

- Dispatch 6 units to cardiac, trauma, and fire emergencies
- Deal with radio delays (statuses lag 2-3 steps behind reality)
- Verify ghost calls (simulating AI-generated false emergencies)
- Respond to city events (bridge collapse, heatwave, hospital divert, unit breakdown)
- Maintain coverage across 5 zones so no area is left uncovered

The environment is a **partially observable Markov decision process (POMDP)** with hidden severity modifiers, noisy caller tones, and dynamic traffic conditions.

## Case study: the reward paid for letting patients die

The hackathon environment gave small bonuses for "useful" actions. Benchmarking a few deliberately useless policies showed the bonuses outweighed the patients. Results at `learning` difficulty over 300 seeds:

| Policy | Reward before | Deaths before | Reward after | Deaths after |
| --- | ---: | ---: | ---: | ---: |
| Greedy: nearest idle unit, most urgent call | 0.76 ± 0.04 | 1.19 | **0.98 ± 0.01** | **0.16** |
| Random unit to random waiting call | 1.06 ± 0.05 | 0.52 | 0.39 ± 0.03 | 2.04 |
| Verify one call forever, dispatch nobody | **0.60 ± 0.01** | **4.53 (all)** | -1.64 ± 0.01 | 4.51 (all) |
| Greedy, padding idle time with repeat verifies | **1.42 ± 0.03** | 1.22 | 0.63 ± 0.02 | 0.16 |
| Do nothing | -1.01 ± 0.01 | 4.50 (all) | -0.92 ± 0.01 | 4.51 (all) |

The simulator and the reward both changed, so compare the *ordering* within each version rather than the raw scores across them.

Three things were wrong:

1. **Bonuses could be farmed.** Repeat verifies, repeat dispatches and even unknown action names earned reward. Now only the first dispatch to a call pays, and repeats and unknown actions are invalid.
2. **Random beat greedy because of a movement bug.** A unit dispatched to a call at its own location never arrived. Greedy picks the closest unit, so it hit the bug most. Fixing that one bug in the old code is enough to put greedy back in front, 1.41 to 1.19 ([ablation](scripts/ablate_arrival_bug.py)).
3. **The clock measured the wrong thing.** Crossing any road took one minute, and patients could "die" while a unit was already treating them. Travel now takes the road's time, and the clock stops on arrival.

The rule is now enforced by tests: ten policies that never reach a patient must score below zero, and padding a good policy with junk actions must lower its score. See [`tests/test_reward_exploits.py`](tests/test_reward_exploits.py) and [`tests/test_simulator_regressions.py`](tests/test_simulator_regressions.py).

## Baselines

Reward and deaths per episode on the current environment, 300 seeds, mean ± 95% CI:

| Difficulty | Real calls | Hold: reward | Random: reward | Greedy: reward | Greedy: deaths |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 3.00 | -0.66 ± 0.00 | 0.48 ± 0.02 | **1.00 ± 0.01** | 0.05 ± 0.03 |
| learning | 4.51 | -0.92 ± 0.01 | 0.39 ± 0.03 | **0.98 ± 0.01** | 0.16 ± 0.05 |
| advanced | 6.48 | -1.22 ± 0.02 | 0.32 ± 0.03 | **0.96 ± 0.02** | 0.37 ± 0.07 |
| expert | 8.64 | -1.56 ± 0.03 | 0.21 ± 0.03 | **0.89 ± 0.03** | 0.96 ± 0.12 |

Greedy is a strong baseline on the easier levels. The room for a learned policy is at `expert`, where it still loses about one patient per shift.

```bash
python eval.py                    # current environment
python eval.py --commit 3a5be73   # the environment before the fixes
```

Raw results: [`results/baselines.json`](results/baselines.json) and [`results/baselines_3a5be73.json`](results/baselines_3a5be73.json).

## What the trained model learned

During the hackathon we fine-tuned Qwen3-4B with a LoRA adapter and GRPO ([adapter and logs](https://huggingface.co/ggtejas/dispatchr-grpo)). **That run used the environment before the fixes above, so its numbers do not describe the current one.** The model has not been retrained yet.

[`scripts/analyze_training_log.py`](scripts/analyze_training_log.py) replays the public log in the original environment:

| | First tenth of run | Last tenth of run |
| --- | ---: | ---: |
| Dispatches to a busy unit or missing call | 30.5% | **3.1%** |
| Dispatches to a call that already had a unit | 38.9% | 68.7% |
| Mean episode reward (± standard error) | 0.768 ± 0.012 | 0.793 ± 0.012 |

- **It learned the rules.** Impossible dispatches nearly disappeared.
- **It did not clearly learn better dispatching.** Reward barely moved. The growing habit was sending units to calls already being handled, which the old environment accepted as valid.
- **The setup explains much of this.** Only 6.3% of training prompts had both a waiting call and an idle unit. In 84% of reward groups all completions scored the same, which gives GRPO no gradient.

![Dispatch errors, reward and loss over the published training run](docs/training-run.png)

*Drawn from the public logs by [`scripts/plot_training_log.py`](scripts/plot_training_log.py).*

The trainer now samples real decision points, logs the zero-variance rate on every batch, and treats those extra dispatches as invalid.

## How it works

```mermaid
flowchart LR
    A[LLM or scripted agent] -- JSON action --> S[OpenEnv server<br/>HTTP + WebSocket]
    S --> E[Dispatcher environment]
    E --> U[Units and radio]
    E --> C[Calls and callers]
    E --> R[Road network]
    E --> V[City events and hospitals]
    E --> W[Reward]
    E -- partial observation --> A
```

| The agent sees | The truth |
| --- | --- |
| Last reported unit status | 10% chance per update that a radio goes silent for 2 to 3 minutes |
| Caller tone: calm, agitated, screaming | Severity, blurred by temperament and neighbourhood bias |
| Reported call type | 10 to 20% of calls are false alarms and up to 10% are ghosts, above `warmup` |
| A noisy `verify` result, once per call | Whether the call is real |
| Accident alerts | A bridge collapse triples travel time on two crossings |

| Feature | Description |
| --- | --- |
| **20-node city** | 5 zones (Downtown, Highway, Hills, Industrial, Suburbs) with Dijkstra shortest-path routing |
| **6 units** | State machine: idle → en_route → on_scene → returning |
| **Radio delay** | 10% chance status updates lag 2-3 steps. `last_update_step` shows how old a status is |
| **Caller panic bias** | A hidden panic modifier distorts how severe a call sounds. A calm voice can mask a cardiac emergency |
| **False alarms** | 10-20% of calls above `warmup`, with no deadline and no penalty for ignoring them |
| **Ghost calls** | Simulated deepfake emergencies (0-10%). `verify` returns a noisy confidence |
| **City events** | Bridge collapse (reroutes traffic), hospital divert, heatwave (2x cardiac weight), unit breakdown |
| **Hospital capacity** | Hidden true capacity; the reported status is noisy |
| **Adversarial designer** | A weakness tracker biases call types and locations toward past failures when an environment is reused across episodes |
| **Adaptive curriculum** | Escalates from Warmup (3 calls, no events) to Expert (12 calls, 40% event rate), and steps back down when performance drops. Controllable via CLI in training |
| **LLM-friendly prompts** | The Active Calls section shows `(none)` when empty; the system prompt includes inline examples and conciseness rules to reduce rambling |

**Actions:** `dispatch`, `reroute`, `verify`, `stage`, `divert`, `request_mutual_aid`, `log`, `hold`.

**Reward**, paid at the end of the shift:

```
0.5 * response  +  0.3 * (1 - 0.5 * deaths)  +  0.2 * coverage  +  shaping
```

- **Response:** undisrupted travel time from the nearest home station, divided by the actual wait. Capped at 1, and 0 for a death.
- **Coverage:** average share of zones that an *idle* unit can fully reach within 10 minutes.
- **Shaping:** +0.02 for the first dispatch to a call, -0.02 for an invalid action, -0.01 for stalling while a caller waits and a unit is idle.

### Reward-hacking safeguards

| Safeguard | How it works |
| --- | --- |
| **Invalid action penalty** | Every invalid action costs -0.02, including repeat verifies, double dispatches and unparseable model output |
| **Idle penalty** | Holding costs -0.01 per step, but only while a caller waits and a unit is idle. Waiting with nothing to do is free |
| **One bonus per call** | Only the first dispatch to a call earns the +0.02 |
| **Time-averaged coverage** | Coverage is measured on every step, so clustering units and spreading them at the end does not work |
| **Reference uses home stations** | Response times are compared with travel from the units' start positions, so scattering units cannot make the reference look worse |
| **Bridge collapse updates the graph** | `CityGraph` recomputes all shortest paths, and units already on the way take the new fastest route |
| **Radio delay is visible** | `last_update_step` shows when a status was last confirmed, not the current step |
| **Ghost calls are detectable** | `verify` returns high confidence for 80% of real calls but only 40% of ghosts and false alarms |

Each subsystem draws from its own random stream, so one seed produces the same calls whatever the agent does. Policies are compared on identical shifts.

### Hackathon themes

DispatchR maps to **three themes simultaneously**, maximizing the innovation score:

- **Primary, Theme #2: (Super) Long-Horizon Planning & Instruction Following.** 80-step episodes with sparse end-of-episode rewards. Early dispatch mistakes compound: a unit sent to a low-priority call is unavailable when a cardiac emergency arrives. The agent must plan across the full shift, decompose it into sub-goals (coverage maintenance, triage, event response) and recover from early errors.
- **Secondary, Theme #3.1: World Modeling (Professional Tasks).** Delayed radio updates, hidden severity, ghost calls, dynamic traffic and noisy hospital capacity reward an agent that keeps a persistent belief about the true state. A memoryless greedy policy copes at the easier levels but loses about one patient per shift at `expert`.
- **Tertiary, Theme #4: Self-Improvement (Adaptive Curriculum).** Performance-gated difficulty from Warmup (3 calls, 0% false alarms) to Expert (12 calls, 20% false alarms, 40% event rate). By default it escalates when mean batch reward stays above 0.65. The environment gets harder as the agent improves, so training does not plateau on easy scenarios.

### OpenEnv compliance

- `reset(difficulty)` → initial observation
- `step(action)` → next observation, with the reward at episode end
- `state` → `State(episode_id, step_count)`
- `get_ground_truth()` → full episode metrics for analysis (in Python, not over the API)

Deploy to Hugging Face Spaces with `openenv push`.

After each episode, `get_ground_truth()` exposes outcome metrics that let judges, or anyone else, verify that improvement is real and not just reward hacking. For the episode in the animation above:

```json
{
  "real_calls": 12,
  "fatality_count": 1,
  "calls_missed": 0,
  "avg_response_time": 4.083,
  "response_score": 0.703,
  "coverage_score": 0.805,
  "valid_action_rate": 0.15,
  "invalid_action_rate": 0.0,
  "hold_rate": 0.85,
  "dispatch_rate": 0.15
}
```

### Project layout

```
dispatchR/
├── train_trl_grpo.py       # TRL-native GRPO training, with an Unsloth path for 24GB GPUs
├── eval.py                 # Baselines and exploits with confidence intervals
├── eval_llm.py             # Same evaluation for an LLM or LoRA adapter (vLLM)
├── inference.py            # Run a trained checkpoint (supports Unsloth loading)
├── demo.py                 # Terminal demo
├── diagnose.py             # Per-episode breakdown: reward, fatalities, actions, events
├── export_episode.py       # Export a greedy episode to JSON
├── visualize_env.py        # Render an episode as MP4 or GIF
├── replay.html             # Browser replay viewer
├── client.py, models.py    # OpenEnv WebSocket client and typed schemas
├── results/                # Benchmark, ablation and log-analysis output
├── scripts/                # HF Jobs launcher, log analysis, ablation, plots
├── server/
│   ├── app.py, openenv_adapter.py   # FastAPI + WebSocket OpenEnv server
│   ├── dispatcher_environment.py    # Core env: reset, step, scoring
│   ├── grpo_env_wrapper.py          # LLM wrapper: action parser and metrics
│   ├── training_tracker.py          # Progress reports, CSV and plots
│   ├── city_graph.py                # Road network and Dijkstra routing
│   ├── call_generator.py            # Arrivals, panic, false alarms, ghosts
│   ├── unit_model.py                # Unit state machine and radio buffer
│   ├── traffic_model.py             # Active accidents and alerts
│   ├── hospital_model.py            # Hidden capacity, noisy divert signals
│   ├── event_scheduler.py           # City events
│   ├── adversarial_designer.py      # Weakness tracker and dynamic bias
│   ├── curriculum.py                # Escalates and de-escalates difficulty
│   ├── reward.py                    # Three-component episode reward
│   └── constants.py                 # Deadlines, topology, unit configs
└── tests/                  # Units, regressions, exploits, server end to end
```

## Quick start

```bash
git clone https://github.com/garg-tejas/dispatchR.git && cd dispatchR
uv sync --extra dev
source .venv/bin/activate

python -m pytest tests/ -q
python demo.py --episodes 1 --difficulty expert --delay 0.3   # watch greedy handle a shift
python diagnose.py --episodes 10 --agent greedy                 # per-episode breakdown
```

Run the server:

```bash
uvicorn server.app:app --port 7860
curl -X POST localhost:7860/reset -H 'Content-Type: application/json' -d '{"seed": 7, "difficulty": "expert"}'
```

HTTP calls are stateless in OpenEnv. Use the WebSocket client in [`client.py`](client.py) to play a full episode.

Render an episode (needs `uv sync --extra viz` if you skipped `dev`):

```bash
python export_episode.py --difficulty expert --seed 100000 --output episode.json
python visualize_env.py --input episode.json --output episode.gif
```

You can also open `replay.html` in a browser and drop `episode.json` onto it.

## Training

Needs Python 3.10+ and a CUDA GPU (tested on L4 24GB and A100 80GB).

```bash
uv venv --allow-existing && source .venv/bin/activate
uv pip install -e ".[train]" vllm   # or skip vllm and pass --no-vllm
python train_trl_grpo.py --model Qwen/Qwen3-4B --max-steps 500 --num-generations 4 --curriculum
```

Each prompt is one decision inside a shift. The model picks an action, greedy plays out the rest, and the full-shift reward comes back. This is one step of policy improvement over greedy, not end-to-end multi-step RL.

**Why TRL-native?** It is the maintained path in this repo, its trajectory-cache dataset samples decisions from inside each shift, and vLLM handles fast grouped rollouts on HF Jobs.

| Flag | Purpose |
| --- | --- |
| `--num-generations 4` | Recommended minimum GRPO group size for non-zero within-group variance |
| `--curriculum`, `--curriculum-threshold` | Performance-gated difficulty |
| `--n-seeds`, `--steps-per-seed` | Cached shifts, and decision points sampled from each |
| `--trajectory-file` | Saves every completion as JSONL for auditing |
| `--push-to-hub --hub-model-id you/model` | Pushes checkpoints to the HF Hub automatically |

**Progress tracking.** Each batch prints reward statistics, moving averages, action rates, fatalities and ETA. `metrics.csv`, `metrics.jsonl` and `metrics.json` update live in the output directory. At the end it saves `training_progress.png` (6-panel dashboard) and `training_curves.png` (reward and loss). `scripts/plot_training.py` redraws them from `metrics.json` at any time, or compares two runs.

What to watch:

- **Mean reward:** compare it with greedy at the same difficulty, because greedy finishes each rollout.
- **Zero-variance groups:** should stay low. These groups teach nothing.
- **Invalid rate and fatalities:** should trend down.
- **Loss:** should be non-zero. GRPO loss hovers around zero, so a flat line is normal.

### Hugging Face Jobs

Serverless GPU compute, no Spaces needed, pay-as-you-go.

```bash
curl -LsSf https://hf.co/cli/install.sh | bash
hf auth login
export HF_TOKEN=hf_...   # sent to the job as a secret
python scripts/launch_hf_job.py --flavor l40sx1 --max-steps 200 --hub-model-id you/dispatchr-grpo
python scripts/launch_hf_job.py --flavor a100-large --max-steps 200 --hub-model-id you/dispatchr-grpo   # faster
python scripts/launch_hf_job.py --flavor l4x1 --use-unsloth --max-steps 200 --hub-model-id you/dispatchr-grpo   # 24GB
hf jobs list
hf jobs logs <job-id>
```

| Flavor | GPU | VRAM | $/hr (April 2026) | Best for |
| --- | --- | --- | --- | --- |
| `l4x1` | L4 | 24 GB | $0.80 | 4B model, budget runs, pilot testing |
| `a100-large` | A100 | 80 GB | $2.50 | 14B model, max performance, final runs |

- L4 is better price/performance for 4B models (our Unsloth runs cost ~$8-10 for 200 episodes).
- A100 is required for 14B models (L4 OOMs at ~30GB loaded). It is ~1.5-2× faster per batch but costs 3.1× more, so it is only worth it for 14B.
- Budget math: $60 of credit is 75 hours on L4 or 24 hours on A100.

### 24GB GPUs: the Unsloth path

```bash
uv venv --allow-existing && source .venv/bin/activate
uv pip install -e ".[train]" unsloth
python train_trl_grpo.py --use-unsloth --load-in-4bit --model unsloth/Qwen3-4B-Thinking-2507-bnb-4bit --max-steps 200 --curriculum
```

This path uses batched `transformers.generate()` instead of vLLM, because vLLM's KV cache conflicts with training memory on 24GB. Unsloth kernels mitigate the speed penalty. `--use-unsloth` also imports `unsloth` before `transformers`, which its kernel optimizations need.

It replaces the two hand-written GRPO loops the hackathon produced, which had epsilon-greedy exploration and curriculum support. Our Unsloth loop took ~15-20 minutes per batch of 8 episodes on L4, or 6-8 hours for 200 episodes.

## Evaluating a model

On the held-out seeds used for the baselines, for a base model or an adapter:

```bash
python eval_llm.py --model Qwen/Qwen3-4B --adapter outputs/trl_grpo/final --difficulty expert --episodes 300
```

Run a checkpoint and save its episodes for a before/after comparison (add `--use-unsloth --load-in-4bit` for faster loading):

```bash
python inference.py --model-path ./outputs/trl_grpo/final --episodes 3 --trajectory-file after.jsonl
```

## Limitations

- No model has been trained on the corrected environment yet.
- Fire calls tie up units for 5 steps, against 3 for cardiac and trauma. This is intended, but it shrinks the effective fleet in fire-heavy episodes.
- The model occasionally echoes the prompt instead of choosing an action. The explicit examples in the prompt reduce this, and it now counts as an invalid action.
- Hospital status is reported but does not affect patient outcomes.
- The city, deadlines and call rates are hand-designed, not fitted to real dispatch data.
- The [hosted Space](https://huggingface.co/spaces/ggtejas/dispatcher) still runs the hackathon version until it is redeployed.

## Team

Built by **TorchBearers** at the Meta PyTorch OpenEnv Hackathon, April 25-26, 2026: [Harsh Vardhan](https://github.com/the-harsh-vardhan), [Siddharth Kumar](https://github.com/S1ddharth-Kumar) and [Tejas Garg](https://github.com/garg-tejas). The story of the build is in [BLOG.md](BLOG.md).

- **Models:** Qwen3-4B with LoRA for the published TRL adapter; unsloth/Qwen3-4B-Thinking-2507-bnb-4bit (thinking-enabled, pre-quantized) for the Unsloth path
- **GPUs:** Lightning AI L4 (24GB VRAM) and HF Hub Jobs

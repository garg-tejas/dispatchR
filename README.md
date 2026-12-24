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

**An emergency-dispatch environment for training LLM agents with reinforcement learning, and a worked case study in finding and closing reward exploits.**

One agent runs six emergency units across a 20-node city for an 80-minute shift. Callers mislead, radios go silent, bridges collapse, and every patient has a deadline the agent cannot see. Built for the Meta PyTorch OpenEnv Hackathon (India, April 2026), then audited and hardened.

![A greedy dispatcher playing one expert-difficulty shift](docs/greedy-expert-episode.gif)

*A real expert-level episode (seed 100000) played by the greedy baseline, which loses one patient out of 12 real calls. Red roads are the bridge collapse.*

## Highlights

- **A partially observable simulator.** Hidden severity, noisy callers, ghost calls, radio silence and city events, served over HTTP and WebSocket through [OpenEnv](https://github.com/meta-pytorch/OpenEnv).
- **A reward that was hackable, and the evidence.** In the hackathon version, a policy that let *every* patient die still scored **+0.60**. It now scores **-1.64**.
- **Measured baselines.** Three policies and three exploits, 300 seeds each at four difficulties, with 95% confidence intervals and one command to reproduce.
- **An audited training run.** All 10,800 logged actions of the published GRPO run were replayed, and every reward matched. Invalid dispatches fell from **30.5% to 3.1%**. The same replay shows what the model did *not* learn.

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

**Actions:** `dispatch`, `reroute`, `verify`, `stage`, `divert`, `request_mutual_aid`, `log`, `hold`.

**Reward**, paid at the end of the shift:

```
0.5 * response  +  0.3 * (1 - 0.5 * deaths)  +  0.2 * coverage  +  shaping
```

- **Response:** undisrupted travel time from the nearest home station, divided by the actual wait. Capped at 1, and 0 for a death.
- **Coverage:** average share of zones that an *idle* unit can fully reach within 10 minutes.
- **Shaping:** +0.02 for the first dispatch to a call, -0.02 for an invalid action, -0.01 for stalling while a caller waits and a unit is idle.

Each subsystem draws from its own random stream, so one seed produces the same calls whatever the agent does. Policies are compared on identical shifts.

## Quick start

```bash
git clone https://github.com/garg-tejas/dispatchR.git && cd dispatchR
pip install -e ".[dev]"

python -m pytest tests/ -q
python demo.py --episodes 1 --difficulty expert --delay 0.3
```

Run the server:

```bash
uvicorn server.app:app --port 7860
curl -X POST localhost:7860/reset -H 'Content-Type: application/json' -d '{"seed": 7, "difficulty": "expert"}'
```

HTTP calls are stateless in OpenEnv. Use the WebSocket client in [`client.py`](client.py) to play a full episode.

Render an episode (needs `pip install -e ".[viz]"`):

```bash
python export_episode.py --difficulty expert --seed 100000 --output episode.json
python visualize_env.py --input episode.json --output episode.gif
```

You can also open `replay.html` in a browser and drop `episode.json` onto it.

## Training

```bash
pip install -e ".[train]" vllm      # or skip vllm and pass --no-vllm
python train_trl_grpo.py --model Qwen/Qwen3-4B --max-steps 500 --num-generations 4
```

Each prompt is one decision inside a shift. The model picks an action, greedy plays out the rest, and the full-shift reward comes back. This is one step of policy improvement over greedy, not end-to-end multi-step RL.

Evaluate a base model or an adapter on the held-out seeds used for the baselines:

```bash
python eval_llm.py --model Qwen/Qwen3-4B --adapter outputs/trl_grpo/final --difficulty expert --episodes 300
```

`scripts/launch_hf_job.py` runs training on Hugging Face Jobs. Earlier trainers from the hackathon are in [`legacy/`](legacy).

## Limitations

- No model has been trained on the corrected environment yet.
- Hospital status is reported but does not affect patient outcomes.
- The city, deadlines and call rates are hand-designed, not fitted to real dispatch data.
- The [hosted Space](https://huggingface.co/spaces/ggtejas/dispatcher) still runs the hackathon version until it is redeployed.

## Team

Built by **TorchBearers** at the Meta PyTorch OpenEnv Hackathon, April 25-26, 2026: [Harsh Vardhan](https://github.com/the-harsh-vardhan), [Siddharth Kumar](https://github.com/S1ddharth-Kumar) and [Tejas Garg](https://github.com/garg-tejas). The story of the build is in [BLOG.md](BLOG.md).

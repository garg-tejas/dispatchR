<div align="center" style="max-width: 900px; margin: auto;">

# DispatchR
### Training an RL Agent for Emergency Dispatch Under Uncertainty

<p><i>What happens when an AI has to make decisions where every mistake costs a life?</i></p>

</div>

---

## Introduction

Emergency dispatch is not a clean optimization problem.

Information is incomplete. Signals are unreliable. The situation changes while decisions are being made.

We wanted to build an environment where an agent has to deal with all of this at once, not just react, but reason.

That is how **DispatchR** came together.

---

## The Scenario

It is 2:47 AM.

Three calls come in at the same time.

- A cardiac emergency downtown, the caller is panicking
- A fire on the highway, a unit was already sent, but the radio has gone silent
- A calm call from the suburbs, "my husband feels unwell"

You have limited units. Some are busy. Some might not be where you think they are.

And you do not know which call is actually critical.

---

## What We Built

DispatchR is a reinforcement learning environment for emergency dispatch.

Instead of a static task, the agent operates inside a dynamic system:

- Multiple simultaneous calls
- Limited resources
- Hidden severity
- Delayed information
- City-wide disruptions
- Misleading signals such as fake emergency calls

The goal is simple: respond effectively without causing fatalities.

---

## The Environment

<p align="center">
  <img src="docs/greedy-expert-episode.gif" width="650"/>
</p>

<p align="center"><i>20-node city divided into operational zones. The greedy baseline plays one expert shift.</i></p>

### Why this is hard

- Calls arrive randomly
- True severity is hidden
- Unit positions may be outdated
- Events change travel conditions and increase routing pressure

The agent does not have perfect information about the world state.

---

## Episode Structure

<p align="center">
  <img src="images/episode-lifecycle.png" width="650"/>
</p>

Each episode runs for 80 steps.

At every step:
- Calls arrive
- Units move
- Events trigger
- The agent acts

The main episode score is computed at the end.

---

## Action Space

The agent can:

- **Dispatch** units
- **Reroute** in-flight units
- **Stage** for coverage
- **Verify** suspicious calls
- **Divert** returning units
- **Request support**
- **Log** a note
- **Hold**

Each decision affects future outcomes.

---

## Reward Design

We optimize for:

- **Response quality (50%)**
- **Fatalities (30%)**
- **Coverage (20%)**

Most of the reward signal comes from the final episode outcome.

Small shaping terms discourage invalid actions and leaving a caller waiting while a unit is idle.

---

## Reward Hacking: What We Got Wrong

Agents will exploit any shortcut they find. We thought we had closed them. An audit after the hackathon showed we had not.

A policy that verified the same call forever and never dispatched anyone scored +0.60 at the learning level, while every patient died. Bonuses meant to encourage useful actions could be collected on every step.

| Exploit | Fix |
|---------|-----|
| Verifying the same call again and again | One verification per call, no bonus |
| Sending more units to a call already handled | Counted as an invalid action |
| Made-up action names | Counted as an invalid action |
| Diverting a unit mid-call to "resolve" it remotely | Only units that have cleared a scene can divert |

The same policy now scores -1.64, and tests keep it that way. The README has the full before-and-after table.

---

## Training

We trained using **GRPO (Group Relative Policy Optimization)**.

Setup:
- Qwen3-4B
- LoRA fine-tuning
- One decision per prompt, with a greedy policy playing out the rest of the shift

The start of a shift is an empty city with nothing to decide, so prompts were sampled from random points inside each shift.

---

## Difficulty Levels

| Phase     | Calls per episode | False alarms | Ghost calls | Chance of a city event |
|-----------|-------------------|--------------|-------------|------------------------|
| Warmup    | 3                 | 0%           | 0%          | 0%                     |
| Learning  | 5                 | 10%          | 0%          | 10%                    |
| Advanced  | 8                 | 15%          | 5%          | 25%                    |
| Expert    | 12                | 20%          | 10%         | 40%                    |

The plan was to move the model up these levels as it improved. The published run stayed at the learning level throughout.

---

## What the Model Learned

We replayed all 10,800 actions in the published training log in the environment it was trained on.

- **It learned the rules.** Dispatches to busy units or missing calls fell from 30.5% of actions in the first tenth of the run to 3.1% in the last.
- **It did not clearly learn better dispatching.** Mean reward went from 0.768 to 0.793, within noise.
- **It picked up a bad habit.** Dispatches to calls that already had a unit rose from 38.9% to 68.7%. The old environment treated them as valid.

These numbers describe the environment before the fixes. The model has not been retrained since.

---

## Why This Matters

This environment introduces:

- Partial observability
- Long-horizon planning
- Misleading signals
- Real-world uncertainty

These are not toy constraints. They are the kinds of pressures that make coordination problems hard in practice.

---

## Technical Overview

- Custom RL environment
- GRPO-based training
- Hugging Face integration
- Simulation-first design

---

## What's Next

- Retraining on the corrected environment and evaluating on held-out seeds
- Stronger replay and analysis tooling on top of the existing episode export and visualization pipeline
- Multi-agent coordination
- Real-world data integration
- Larger environments

---

## Final Thoughts

The most useful thing we built was not the agent. It was an environment we could interrogate: replay a log, run a deliberately bad policy, and find out whether the score means what we think it means.

---

## References

- TRL documentation for `GRPOTrainer`
- Sutton and Barto, *Reinforcement Learning: An Introduction*
- Qwen model documentation
- OpenEnv hackathon materials

---

## Acknowledgements

Built during the Meta PyTorch OpenEnv Hackathon.


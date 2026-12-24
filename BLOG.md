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
- Adversarial signals like fake emergency calls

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

```mermaid
flowchart LR
    A[Response 50%] --> S[Weighted score]
    B[Fatalities 30%] --> S
    C[Coverage 20%] --> S
    S --> R[Episode reward]
    D[Small shaping terms] --> R
```

We optimize for:

- **Response quality (50%)**
- **Fatalities (30%)**
- **Coverage (20%)**

Most of the reward signal comes from the final episode outcome.

We also use small shaping terms during rollout to discourage obviously bad behavior, such as invalid actions or holding when urgent calls are waiting. That makes early training less degenerate without changing the main objective.

---

## Preventing Reward Hacking

Agents will exploit any shortcut they find.

We had to prevent:

| Bad Strategy       | Why it fails |
|--------------------|--------------|
| Holding forever    | Penalized by idle cost and weak final outcomes |
| Clustering units   | Coverage drops across zones |
| Chasing fake calls | No response benefit, plus opportunity cost |

<p align="center">
  <img src="images/reward-hacking.png" width="650"/>
</p>

### What we missed the first time

We thought that covered it. An audit after the hackathon showed it did not.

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

<p align="center">
  <img src="images/training-loop.png" width="650"/>
</p>

<p align="center"><i>The loop in our hand-written GRPO trainers, now in legacy/</i></p>

We trained using **GRPO (Group Relative Policy Optimization)**.

Setup:
- Qwen3-4B
- LoRA fine-tuning
- Epsilon-greedy exploration in the hand-written trainers
- One decision per prompt, with a greedy policy playing out the rest of the shift

Early challenge: the model did nothing.
Exploration was necessary to start learning. In the TRL trainer, the start of a shift is an empty city with nothing to decide, so we also sampled prompts from random points inside each shift.

---

## Curriculum Learning

Training the agent directly on the hardest scenarios did not work.

With too many calls, false alarms, and disruptions early on, the agent failed to learn anything meaningful. It either hesitated or made random decisions without improving.

To address this, we introduced **curriculum learning**, gradually increasing difficulty as the agent improves.

---

### How It Works

We divide training into phases:

| Phase     | Calls per episode | False alarms | Ghost calls | Chance of a city event | Complexity |
|-----------|-------------------|--------------|-------------|------------------------|------------|
| Warmup    | 3                 | 0%           | 0%          | 0%                     | Very low   |
| Learning  | 5                 | 10%          | 0%          | 10%                    | Medium     |
| Advanced  | 8                 | 15%          | 5%          | 25%                    | High       |
| Expert    | 12                | 20%          | 10%         | 40%                    | Very high  |

---

### Progression Logic

- If the agent performs well, move to a harder phase
- If performance drops, reduce difficulty
- This creates a feedback loop between learning and environment complexity

---

### Why This Matters

Starting at full difficulty, the agent faces too much randomness early.

With curriculum learning, the aim is that:

- The agent first learns basic dispatch
- Then learns prioritization
- Then adapts to uncertainty and disruptions

The adapter we published was trained at the Learning level throughout: in that version of the TRL trainer the curriculum switch did not take effect. It works now, and a test checks that the prompts really change phase. A full curriculum run is the next experiment.

---

### Intuition

> Learn to walk before you run.

Instead of solving the hardest problem immediately, the agent builds capability step by step.

---

## Learning Progress

<p align="center">
  <img src="docs/training-run.png" width="800"/>
</p>

We replayed all 10,800 actions in the published training log in the environment it was trained on.

- **It learned the rules.** Dispatches to busy units or missing calls fell from 30.5% of actions in the first tenth of the run to 3.1% in the last.
- **It did not clearly learn better dispatching.** Mean reward went from 0.768 to 0.793, within noise.
- **It picked up a bad habit.** Dispatches to calls that already had a unit rose from 38.9% to 68.7%. The old environment treated them as valid.

These numbers describe the environment before the fixes. The model has not been retrained since.

---

## Behavior Shift

One of the clearest signs of learning was not a single dramatic episode. It was a repeated change in behavior across evaluation runs.

Instead of publishing raw traces, we summarize the pattern we saw:

| Situation | Early behavior | Later behavior |
|-----------|----------------|----------------|
| Multiple calls arrive together | Hesitates or holds too long | Commits earlier to the highest-priority case |
| Critical vs nearby low-priority case | Overweights proximity | Prioritizes severity more reliably |
| Coverage after dispatch | Leaves zones thin | Preserves reserve coverage more often |
| Suspicious or noisy signals | Reacts too literally | Handles ambiguity more cautiously |

The progression over the hackathon:

- Early: hesitation, missed calls
- Mid: correct dispatch, better coverage
- Later: more consistent prioritization under pressure

The agent begins to handle uncertainty instead of reacting blindly.

This section is intentionally presented as a qualitative summary of what we saw while working on the project, not a measurement. The published log cannot confirm it: across 10,800 logged steps there was never a choice between waiting calls of different priority, and the model almost never held when it could dispatch.

---

## Why This Matters

This environment introduces:

- Partial observability
- Long-horizon planning
- Adversarial signals
- Real-world uncertainty

These are not toy constraints. They are the kinds of pressures that make coordination problems hard in practice.

---

## Technical Overview

<p align="center">
  <img src="images/system-architecture.png" width="650"/>
</p>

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

The most interesting part was not just what we programmed.

It was what the training setup started to encourage:

- More decisive prioritization
- Better handling of uncertainty
- Less obviously wasteful behavior

The first two are our own reading. The third we can measure: impossible dispatches fell from 30.5% to 3.1%, although redundant ones rose.

That is the real point of the project. Not that the agent is solved, but that the environment is rich enough to expose whether useful behavior is emerging at all. We can replay a log, run a deliberately bad policy, and find out whether the score means what we think it means.

---

## References

- TRL documentation for `GRPOTrainer`
- Sutton and Barto, *Reinforcement Learning: An Introduction*
- Qwen model documentation
- OpenEnv hackathon materials

---

## Acknowledgements

Built during the Meta PyTorch OpenEnv Hackathon.


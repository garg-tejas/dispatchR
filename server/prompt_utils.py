"""Shared prompt formatting utilities for DispatchR.

Used by training scripts, inference, and the GRPO wrapper to ensure
consistent prompt formatting everywhere.
"""

from typing import Dict

from .constants import DEADLINES

SYSTEM_PROMPT = (
    "You are an emergency dispatch commander managing 6 emergency units across a 20-node city.\n\n"
    "Each step is one minute. A unit needs the road travel time to reach a call.\n\n"
    "OBJECTIVE: Save lives. The shift is scored on:\n"
    "- Response time (50%): how fast the first unit arrives at each real call\n"
    "- Fatalities (30%): a patient dies if no unit arrives before the deadline\n"
    "- Zone coverage (20%): keep idle units spread so every zone is within 10 minutes\n"
    "Small adjustments: first dispatch to a call +0.02, invalid action -0.02, "
    "leaving a call waiting while a unit is idle -0.01 per step.\n\n"
    "MEDICAL DEADLINES (minutes from call arrival):\n"
    "- cardiac: 8 min (life-threatening — highest priority)\n"
    "- trauma: 12 min\n"
    "- fire: 15 min\n"
    "- false_alarm: no deadline (verify before dispatching)\n\n"
    "CALLER TONE hints at true severity: screaming > agitated > calm.\n"
    "Ghost calls (no real emergency) and false alarms exist. verify costs one step, works once per call, "
    "and gives a noisy confidence that the call is real.\n"
    "Unit radios can go silent for a few minutes, so a unit's status may be out of date.\n\n"
    "DISPATCH RULES (violate these and you lose reward):\n"
    "1. If pending calls exist AND idle units are available → YOU MUST DISPATCH. Holding is wrong.\n"
    "2. Only use hold() when there are NO pending calls or NO idle units.\n"
    "3. Cardiac calls have highest priority. Dispatch to cardiac before trauma before fire.\n"
    "4. Use stage() only when there are NO pending calls to pre-position for future coverage.\n"
    "5. Never send a second unit to a call that already has one. Use reroute to change plans.\n\n"
    "AVAILABLE ACTIONS (output exactly one JSON as the final line):\n"
    '{"action_type":"dispatch","unit_id":0,"call_id":1}\n'
    '{"action_type":"reroute","unit_id":0,"call_id":2}\n'
    '{"action_type":"stage","unit_id":0,"location_node":5}\n'
    '{"action_type":"verify","call_id":1}\n'
    '{"action_type":"divert","unit_id":0,"hospital_id":1}\n'
    '{"action_type":"request_mutual_aid"}\n'
    '{"action_type":"hold"}\n\n'
    "OUTPUT FORMAT: Think briefly (1-2 sentences max), then output exactly one JSON action.\n"
    'Your response must end with this JSON on the final line: {"action_type": "'
)


def format_observation(obs: Dict) -> str:
    """Format env observation into prompt text."""
    lines = [
        "# Emergency Dispatch Commander",
        f"Step {obs['step_number']}/{obs['max_steps']}",
        "",
        "## Units",
    ]
    for u in obs.get("unit_statuses", []):
        call_info = f" -> Call {u['current_call']}" if u.get("current_call") is not None else ""
        age = obs["step_number"] - u.get("last_update_step", obs["step_number"])
        if age > 0:
            call_info += f" (no radio contact for {age} min)"
        lines.append(
            f"- Unit {u['unit_id']}: {u['last_known_status']} at Node {u['last_known_location']}{call_info}"
        )
    lines.append("")
    lines.append("## Active Calls")
    active_calls = obs.get("active_calls", [])
    if active_calls:
        for c in active_calls:
            assigned = f" (Unit {c['assigned_unit']})" if c.get("assigned_unit") is not None else ""
            if c.get("verification"):
                assigned += f" [verified: {c['verification']} confidence]"
            deadline = DEADLINES.get(c['reported_type'], '?')
            deadline_str = "none" if deadline == float("inf") else f"{deadline}min"
            lines.append(
                f"- Call {c['call_id']}: {c['reported_type']} at Node {c['location']} "
                f"({c['caller_tone']}) elapsed={c['time_elapsed']}min deadline={deadline_str}{assigned}"
            )
    else:
        lines.append("(none)")
    lines.append("")
    events = obs.get("recent_events", [])
    if events:
        lines.append("## Events This Step")
        lines.extend(f"- {e}" for e in events)
        lines.append("")
    lines.append("## Traffic & Hospitals")
    for alert in obs.get("traffic_alerts", []):
        lines.append(f"- {alert}")
    for h in obs.get("hospital_statuses", []):
        lines.append(f"- Hospital {h['hospital_id']}: {h['reported_status']}")
    lines.append("")
    lines.append(f"Mutual aid remaining: {obs['mutual_aid_remaining']}")
    lines.append("")
    # Include dispatch log if the agent has used the log() action
    dispatch_log = obs.get("dispatch_log", "")
    if dispatch_log:
        lines.append("## Dispatch Log")
        # Show last 5 entries to keep prompt size bounded
        log_entries = [ln for ln in dispatch_log.strip().split("\n") if ln.strip()]
        for entry in log_entries[-5:]:
            lines.append(f"- {entry}")
        lines.append("")
    idle_units = [
        u["unit_id"]
        for u in obs.get("unit_statuses", [])
        if u.get("last_known_status") == "idle"
    ]
    pending_calls = [
        c["call_id"]
        for c in obs.get("active_calls", [])
        if c.get("assigned_unit") is None
    ]
    lines.append(f"Available: units={idle_units} pending_calls={pending_calls}")
    lines.append("Choose your next action.")
    return "\n".join(lines)


def build_chat_prompt(tokenizer, system: str, user: str, enable_thinking: bool = False) -> str:
    """Build a chat-formatted prompt using the tokenizer's chat template."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    return f"{system}\n\n{user}\n\nAssistant:"

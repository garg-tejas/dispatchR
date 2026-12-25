"""Dispatcher environment: core reset/step loop for DispatchR."""

from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np

from openenv.core.env_server.types import State

from .adversarial_designer import AdversarialCityDesigner
from .call_generator import CallGenerator
from .city_graph import CityGraph
from .constants import (
    COVERAGE_THRESHOLD,
    CURRICULUM_PHASES,
    DEFAULT_UNITS,
    MAX_STEPS,
    MUTUAL_AID_BUDGET,
    NODE_ZONES,
    RADIO_DELAY_PROB,
)
from .curriculum import CurriculumController
from .event_scheduler import EventScheduler
from .hospital_model import HospitalModel
from .log_manager import LogManager
from .reward import RewardComputer
from .traffic_model import TrafficModel
from .unit_model import RadioDelayBuffer, Unit


# Per-step shaping. Only the first dispatch to a call earns anything, so there is
# no action an agent can repeat to farm reward.
DISPATCH_BONUS = 0.02
INVALID_PENALTY = 0.02
STALL_PENALTY = 0.01


class DispatcherEnvironment:
    """Emergency dispatch simulator with hidden state. One step is one minute."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.city_graph = CityGraph()
        self.traffic_model = TrafficModel()
        self.call_generator = CallGenerator(rng=self.rng)
        self.hospital_model = HospitalModel(rng=self.rng)
        self.event_scheduler = EventScheduler(rng=self.rng)
        self.log_manager = LogManager()
        self.radio_buffer = RadioDelayBuffer(delay_prob=RADIO_DELAY_PROB, min_delay=2, max_delay=3, rng=self.rng)

        self.units: List[Unit] = []
        self.mutual_aid_used = 0
        self._mutual_aid_arrivals: List[Dict[str, Any]] = []  # countdowns for incoming aid units
        self.step_count = 0
        self.difficulty = "warmup"
        self._next_call_step = 1
        self._episode_ended = False
        self.adversarial_designer = AdversarialCityDesigner(rng=self.rng)
        self.curriculum = CurriculumController()
        self._use_internal_curriculum = True  # Set False when CLI manages curriculum

        # Radio delay: track last known status per unit (unit_id -> status dict)
        self._last_known_statuses: Dict[int, Dict[str, Any]] = {}

        # Unit reports held back while a unit's radio is silent
        self._held_events: Dict[int, List[str]] = {}

        # Sum of per-step coverage fractions
        self._coverage_total = 0.0
        self.last_result: Dict[str, Any] = {}

        # Step-level validity tracking (anti-hacking / action quality)
        self._valid_action_count = 0
        self._invalid_action_count = 0
        self._hold_count = 0
        self._dispatch_count = 0

        # Shaping accumulated over the episode, paid out with the final reward
        self._step_reward_accumulator = 0.0

        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._split_streams()

    def reseed(self, seed: int) -> None:
        """Reseed every sub-component for deterministic replay."""
        self.rng = np.random.default_rng(seed)
        self._split_streams()
        # Past failures bias new calls, which would make a seed depend on history
        self.adversarial_designer.reset()

    def _confirm_status(self, unit: Unit) -> None:
        """Record what dispatch knows about a unit right now."""
        self._last_known_statuses[unit.unit_id] = {
            **unit.get_observable_status(), "confirmed_at_step": self.step_count
        }

    def _split_streams(self) -> None:
        """Give each subsystem its own random stream.

        With one shared stream, any action that consumed a random number changed
        which calls arrived later. Separate streams keep the incoming calls
        identical for a given seed, so policies can be compared like for like.
        """
        (
            self.rng,
            self.call_generator.rng,
            self.call_generator.verify_rng,
            self.hospital_model.rng,
            self.event_scheduler.rng,
            self.radio_buffer.rng,
            self.adversarial_designer.rng,
            self._unit_rng,
        ) = self.rng.spawn(8)

    def reset(self, difficulty: str = "warmup") -> Dict[str, Any]:
        """Reset environment for a new episode."""
        # Use curriculum-controlled difficulty if not explicitly overridden
        if difficulty == "curriculum":
            difficulty = self.curriculum.phase
        if difficulty not in CURRICULUM_PHASES:
            raise ValueError(f"Unknown difficulty {difficulty!r}; choose from {list(CURRICULUM_PHASES)}")
        self.difficulty = difficulty
        self.step_count = 0
        self.mutual_aid_used = 0
        self._mutual_aid_arrivals.clear()
        self._episode_ended = False
        self._last_known_statuses.clear()
        self._state = State(episode_id=str(uuid4()), step_count=0)

        # Reset subsystems
        self.city_graph.reset()
        self.units = [Unit(**u) for u in DEFAULT_UNITS]
        self.call_generator.reset(difficulty)
        self.hospital_model.reset()
        self.log_manager.reset()
        self.radio_buffer.reset()
        self.traffic_model.clear_accidents()

        # Configure call generator from curriculum
        phase = CURRICULUM_PHASES[difficulty]
        self.call_generator.configure(
            false_alarm_rate=phase["false_alarm_rate"],
            panic_range=phase["panic_range"],
            ghost_rate=phase["ghost_rate"],
            calls_per_shift=phase["calls_per_shift"],
        )

        # Randomize caller bias per zone per episode
        # (sorted: set order of strings changes between Python processes)
        zones = sorted(set(NODE_ZONES.values()))
        self.call_generator.caller_bias_by_zone = {
            z: float(self.rng.uniform(0.7, 1.3)) for z in zones
        }

        # Configure events from curriculum
        self.event_scheduler.reset(event_prob=phase["event_prob"])

        # Schedule first call
        self._next_call_step = self.call_generator.next_call_time(0)

        self._held_events.clear()
        self._coverage_total = 0.0
        self.last_result = {}

        # Reset validity tracking
        self._valid_action_count = 0
        self._invalid_action_count = 0
        self._hold_count = 0
        self._dispatch_count = 0

        # Reset per-step reward accumulator
        self._step_reward_accumulator = 0.0

        # Seed last known statuses with initial unit states
        for u in self.units:
            self._confirm_status(u)

        # Initial observation
        return self._build_observation(reward=0.0)

    def set_full_visibility(self, enabled: bool = True) -> None:
        """Turn radio delay off (or back on). The setting survives ``reset()``."""
        if enabled:
            self.radio_buffer.delay_prob = 0.0
            for u in self.units:
                self._confirm_status(u)
        else:
            self.radio_buffer.delay_prob = RADIO_DELAY_PROB

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one dispatch step."""
        if self._episode_ended:
            return self._build_observation(reward=None, done=True)

        events: List[str] = []

        self.step_count += 1
        self._state.step_count = self.step_count

        action_type = action.get("action_type")
        action_events, valid = self._process_action(action)
        events.extend(action_events)
        if not valid:
            self._invalid_action_count += 1
        elif action_type == "hold":
            self._hold_count += 1
        else:
            self._valid_action_count += 1
            if action_type == "dispatch":
                self._dispatch_count += 1

        # Advance units
        for unit in self.units:
            call_id = unit.current_call
            before = unit.status
            unit_events = unit.tick(self.city_graph, self._unit_rng)
            if before == "en_route" and unit.status == "on_scene":
                self.call_generator.mark_arrived(call_id, self.step_count)
            elif before == "on_scene" and unit.status == "returning":
                self.call_generator.resolve_call(call_id, self.step_count)
            self.radio_buffer.submit(self.step_count, unit.get_observable_status())
            # A silent unit cannot report events either
            held = self._held_events.setdefault(unit.unit_id, [])
            held.extend(unit_events)
            if not self.radio_buffer.is_silent(unit.unit_id, self.step_count):
                events.extend(held)
                held.clear()

        # Release delayed radio updates -> update last known statuses
        released = self.radio_buffer.release(self.step_count)
        for status in released:
            self._last_known_statuses[status["unit_id"]] = status

        # Advance calls
        call_events = self.call_generator.tick(self.step_count)
        events.extend(call_events)

        # Generate new calls if due
        if self.step_count >= self._next_call_step:
            bias = self.adversarial_designer.get_bias()
            call = self.call_generator.generate_call(self.step_count, self.city_graph.nodes(), adversarial_bias=bias)
            events.append(f"New call: {call['reported_type']} at Node {call['location']}. Caller: {call['caller_tone']}.")
            self._next_call_step = self.call_generator.next_call_time(self.step_count)

        # Check city events
        event_alerts = self.event_scheduler.check(self.step_count)
        if event_alerts:
            events.extend(event_alerts)
            active_event = self.event_scheduler.get_active_event(self.step_count)
            if active_event:
                event_effects = self.event_scheduler.apply_event(
                    active_event["name"],
                    self.units,
                    self.traffic_model,
                    self.hospital_model,
                    self.call_generator,
                    self.city_graph,
                )
                events.extend(event_effects)

        # Process mutual aid arrivals
        new_arrivals = []
        for aid in self._mutual_aid_arrivals:
            aid["arrival_step"] -= 1
            if aid["arrival_step"] <= 0:
                new_unit = Unit(**aid["unit_config"])
                self.units.append(new_unit)
                self._confirm_status(new_unit)
                events.append(f"Mutual aid Unit {new_unit.unit_id} arrived and is idle")
            else:
                new_arrivals.append(aid)
        self._mutual_aid_arrivals = new_arrivals

        # A patient dies if no unit has arrived by the deadline. time_elapsed
        # stops at arrival, so time spent on scene does not count.
        for call in self.call_generator.active_calls:
            if call["time_elapsed"] > call["effective_deadline"]:
                call["fatality"] = True

        self._coverage_total += self._compute_coverage()

        # Check episode end
        done = False
        reward = None
        if self.step_count >= MAX_STEPS:
            done = True
            self._episode_ended = True
            gt = self.get_ground_truth()
            result = RewardComputer(self.city_graph).compute_episode_reward(
                calls=gt["calls"],
                station_nodes=[u["location"] for u in DEFAULT_UNITS],
                coverage_score=gt["coverage_score"],
            )
            result["shaping"] = self._step_reward_accumulator
            reward = result["total_reward"] = result["episode_reward"] + self._step_reward_accumulator
            self.last_result = result

            # Update curriculum and adversarial designer
            # Skip internal curriculum when training script manages difficulty externally
            if self._use_internal_curriculum:
                self.curriculum.record_reward(reward)
                self.curriculum.update_phase()
            active_event = self.event_scheduler.triggered_event
            event_name = active_event["name"] if active_event else None
            # Tag calls with zones for adversarial tracking
            for call in gt["calls"]:
                call["zone"] = NODE_ZONES.get(call["location"], "unknown")
            self.adversarial_designer.record_episode(
                calls=gt["calls"],
                fatalities=result["fatalities"],
                event_name=event_name,
            )

        obs = self._build_observation(reward=reward, done=done, events=events)
        return obs

    def _process_action(self, action: Dict[str, Any]) -> Tuple[List[str], bool]:
        """Apply an action. Returns (events, was the action valid)."""
        action_type = action.get("action_type")
        handler = {
            "dispatch": self._do_dispatch,
            "reroute": self._do_reroute,
            "verify": self._do_verify,
            "stage": self._do_stage,
            "request_mutual_aid": self._do_mutual_aid,
            "divert": self._do_divert,
            "log": self._do_log,
            "hold": lambda _: ("Hold. No action taken.", True),
        }.get(action_type if isinstance(action_type, str) else None)
        if handler is None:
            message, valid = f"Invalid action type: {action_type!r}", False
        else:
            message, valid = handler(action)

        if not valid:
            self._step_reward_accumulator -= INVALID_PENALTY
        elif action_type in ("hold", "log", "stage", "divert") and self._can_dispatch():
            # Anything that leaves a caller waiting while a unit sits idle is stalling
            self._step_reward_accumulator -= STALL_PENALTY
        return [message], valid

    def _can_dispatch(self) -> bool:
        """True if the agent can see both an idle unit and an unassigned call."""
        waiting = any(c["assigned_unit"] is None for c in self.call_generator.get_active())
        return waiting and any(
            s["last_known_status"] == "idle" for s in self._last_known_statuses.values()
        )

    def _do_dispatch(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        uid, cid = action.get("unit_id"), action.get("call_id")
        unit, call = self._get_unit(uid), self._get_call(cid)
        if not unit or not call or not unit.is_available():
            return f"Invalid dispatch: unit {uid} or call {cid} unavailable", False
        if call["assigned_unit"] is not None:
            return f"Invalid dispatch: call {cid} already has unit {call['assigned_unit']}", False
        unit.dispatch(cid, call["location"], self.city_graph.path(unit.location, call["location"]), call_type=call["call_type"])
        call["assigned_unit"] = uid
        if not call["dispatch_rewarded"]:
            call["dispatch_rewarded"] = True
            self._step_reward_accumulator += DISPATCH_BONUS
        return f"Dispatched Unit {uid} to Call {cid}", True

    def _do_reroute(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        uid, cid = action.get("unit_id"), action.get("call_id")
        unit, call = self._get_unit(uid), self._get_call(cid)
        if not unit or not call or unit.status != "en_route":
            return f"Invalid reroute: unit {uid} not en_route or call {cid} unavailable", False
        if call["assigned_unit"] is not None:
            return f"Invalid reroute: call {cid} already has unit {call['assigned_unit']}", False
        self.call_generator.release_unit(uid)  # the old call goes back to pending
        unit.reroute(cid, call["location"], self.city_graph.path(unit.location, call["location"]), call_type=call["call_type"])
        call["assigned_unit"] = uid
        return f"Rerouted Unit {uid} to Call {cid}", True

    def _do_verify(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        cid = action.get("call_id")
        call = self._get_call(cid)
        if not call:
            return f"Invalid verify: call {cid} not found", False
        if call["verification"] is not None:
            return f"Invalid verify: call {cid} already verified", False
        return f"Verified Call {cid}: {self.call_generator.verify_call(cid)} confidence", True

    def _do_stage(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        uid, loc = action.get("unit_id"), action.get("location_node")
        unit = self._get_unit(uid)
        if not unit or not unit.is_available() or loc not in self.city_graph.nodes():
            return f"Invalid stage: unit {uid} unavailable or invalid location {loc}", False
        unit.stage(loc, self.city_graph.path(unit.location, loc))
        return f"Staged Unit {uid} to Node {loc}", True

    def _do_mutual_aid(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        if self.mutual_aid_used >= MUTUAL_AID_BUDGET:
            return "Invalid mutual aid request: budget exhausted", False
        self.mutual_aid_used += 1
        # Count units still on the way, so two requests in a row get different ids
        uid = max(u.unit_id for u in self.units) + len(self._mutual_aid_arrivals) + 1
        self._mutual_aid_arrivals.append({
            "arrival_step": 6,
            "unit_config": {"unit_id": uid, "location": 0, "speed": 1.0, "reliability": 0.90},
        })
        return f"Mutual aid requested. External Unit {uid} arriving in 6 steps.", True

    def _do_divert(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        uid, hid = action.get("unit_id"), action.get("hospital_id")
        unit, hospital = self._get_unit(uid), self.hospital_model.get_hospital(hid)
        if not unit or not hospital or unit.status != "returning":
            return f"Invalid divert: unit {uid} has not cleared a scene, or unknown hospital {hid}", False
        unit.stage(hospital.location, self.city_graph.path(unit.location, hospital.location))
        return f"Diverted Unit {uid} to Hospital {hid} ({hospital.name})", True

    def _do_log(self, action: Dict[str, Any]) -> Tuple[str, bool]:
        note = action.get("note")
        if not note or not isinstance(note, str):
            return "Invalid log: empty note", False
        self.log_manager.append(note)
        return f"Log: {note[:50]}", True

    def _get_unit(self, unit_id: Optional[int]) -> Optional[Unit]:
        if unit_id is None:
            return None
        for u in self.units:
            if u.unit_id == unit_id:
                return u
        return None

    def _get_call(self, call_id: Optional[int]) -> Optional[Dict[str, Any]]:
        if call_id is None:
            return None
        for c in self.call_generator.get_active():
            if c["call_id"] == call_id:
                return c
        return None

    def _build_observation(self, reward: Optional[float] = None, done: bool = False, events: Optional[List[str]] = None) -> Dict[str, Any]:
        """Build agent observation using last known statuses (radio delay applied)."""
        events = events or []

        unit_statuses = []
        for u in self.units:
            known = self._last_known_statuses[u.unit_id]
            unit_statuses.append({
                "unit_id": known["unit_id"],
                "last_known_location": known["last_known_location"],
                "last_known_status": known["last_known_status"],
                "current_call": known["current_call"],
                "last_update_step": known["confirmed_at_step"],
            })

        obs = {
            "unit_statuses": unit_statuses,
            "active_calls": self.call_generator.get_summary(),
            "traffic_alerts": self.traffic_model.get_alerts(),
            "hospital_statuses": self.hospital_model.get_statuses(),
            "recent_events": events,
            "mutual_aid_remaining": MUTUAL_AID_BUDGET - self.mutual_aid_used,
            "step_number": self.step_count,
            "max_steps": MAX_STEPS,
            "dispatch_log": self.log_manager.get_log(),
            "done": done,
            "reward": reward,
        }
        return obs

    @property
    def state(self) -> State:
        return self._state

    def _compute_coverage(self) -> float:
        """Fraction of zones with an idle unit within COVERAGE_THRESHOLD minutes.

        Only idle units count: a unit working another call cannot respond.
        """
        idle = [u.location for u in self.units if u.is_available()]
        zones: Dict[str, List[int]] = {}
        for node, zone in NODE_ZONES.items():
            zones.setdefault(zone, []).append(node)
        covered = sum(
            any(max(self.city_graph.travel_time(loc, n) for n in nodes) <= COVERAGE_THRESHOLD for loc in idle)
            for nodes in zones.values()
        )
        return covered / len(zones)

    def get_ground_truth(self) -> Dict[str, Any]:
        """Hidden state and outcome metrics, for scoring and analysis."""
        fields = (
            "call_id", "location", "call_type", "effective_deadline", "severity_modifier",
            "panic_modifier", "caller_tone", "is_false_alarm", "is_ghost", "time_elapsed",
            "time_received", "time_arrived", "assigned_unit", "resolved", "fatality",
        )
        calls = [
            {k: c[k] for k in fields}
            for c in self.call_generator.active_calls + self.call_generator.resolved_calls
        ]
        real = [c for c in calls if not c["is_false_alarm"] and not c["is_ghost"]]
        waits = [c["time_arrived"] - c["time_received"] for c in real if c["time_arrived"] is not None]
        total_actions = max(1, self._valid_action_count + self._invalid_action_count + self._hold_count)

        return {
            "calls": calls,
            "unit_reliability": {u.unit_id: u.reliability for u in self.units},
            "caller_bias_by_zone": self.call_generator.caller_bias_by_zone,
            "hospital_capacity": {hid: h.capacity for hid, h in self.hospital_model.hospitals.items()},
            "city_event": self.event_scheduler.triggered_event,
            "real_calls": len(real),
            "fatality_count": sum(c["fatality"] for c in real),
            "calls_missed": sum(c["fatality"] and c["time_arrived"] is None for c in real),
            "avg_response_time": sum(waits) / len(waits) if waits else 0.0,
            # Set once the episode has been scored
            "response_score": self.last_result.get("response_score"),
            "coverage_score": self._coverage_total / max(1, self.step_count),
            "valid_action_rate": self._valid_action_count / total_actions,
            "invalid_action_rate": self._invalid_action_count / total_actions,
            "hold_rate": self._hold_count / total_actions,
            "dispatch_rate": self._dispatch_count / total_actions,
        }

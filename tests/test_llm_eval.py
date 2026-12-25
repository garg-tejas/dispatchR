"""Run the LLM evaluation loop with a scripted stand-in for the model."""

import importlib.util
import re
import types

import pytest

pytest.importorskip("transformers")

spec = importlib.util.spec_from_file_location("eval_llm", "eval_llm.py")
eval_llm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_llm)


class FakeLLM:
    """Dispatches the first available unit to the first pending call, from the prompt text."""

    def generate(self, prompts, params, lora_request=None):
        out = []
        for prompt in prompts:
            units, calls = re.search(r"units=\[(.*?)\] pending_calls=\[(.*?)\]", prompt).groups()
            text = '{"action_type":"hold"}'
            if units and calls:
                text = '{"action_type":"dispatch","unit_id":%s,"call_id":%s}' % (
                    units.split(",")[0], calls.split(",")[0])
            out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)]))
        return out


def _evaluate(llm, monkeypatch, episodes):
    monkeypatch.setattr(eval_llm, "SamplingParams", lambda **kw: kw)
    tokenizer = types.SimpleNamespace(chat_template=None)
    return eval_llm.run_baseline_batched(
        llm, tokenizer, episodes=episodes, batch_size=4, max_completion_length=8, difficulty="learning"
    )


def test_full_episode_evaluation(monkeypatch):
    result = _evaluate(FakeLLM(), monkeypatch, episodes=6)
    assert result["summary"]["total_actions"] == 6 * 80
    assert result["summary"]["total_parse_failures"] == 0
    assert result["episodes"][0]["seed"] == 100_000
    assert result["summary"]["reward"]["mean"] > 0


@pytest.mark.parametrize("text,parse_failures", [("no idea", 1.0), ('{"action_type": ["dispatch"]}', 0.0)])
def test_garbage_is_counted_once(monkeypatch, text, parse_failures):
    llm = types.SimpleNamespace(generate=lambda prompts, *_, **__: [
        types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)]) for _ in prompts])
    result = _evaluate(llm, monkeypatch, episodes=2)
    assert result["summary"]["parse_failure_rate"] == parse_failures
    assert result["summary"]["invalid_rate"]["mean"] == 1.0

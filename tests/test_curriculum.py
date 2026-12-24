"""The curriculum must change the prompts the trainer sees, not just a label."""

import pytest

from server.curriculum import CurriculumController


def test_controller_moves_both_ways():
    c = CurriculumController(escalate_threshold=0.65, history_window=4)
    for _ in range(2):
        c.record_reward(0.7)
    assert c.update_phase() == "learning"
    for _ in range(2):
        c.record_reward(0.1)
    assert c.update_phase() == "warmup"


def test_dataset_follows_the_current_phase():
    pytest.importorskip("trl")
    from datasets import Dataset

    from train_trl_grpo import CurriculumDataset

    built = []

    def build(difficulty):
        built.append(difficulty)
        return Dataset.from_list([{"difficulty": difficulty, "seed": i} for i in range(5)])

    curriculum = CurriculumDataset(CurriculumController(escalate_threshold=0.65, history_window=4), build)
    assert curriculum.dataset[[0, 4]]["difficulty"] == ["warmup", "warmup"]
    assert not curriculum.record(0.9)
    assert curriculum.record(0.9)
    assert curriculum.dataset[[0, 4]]["difficulty"] == ["learning", "learning"]
    assert built == ["warmup", "learning"]

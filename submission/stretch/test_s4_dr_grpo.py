"""Tests and hand-calculated examples comparing Dr. GRPO with GRPO and DAPO."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.s4_dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_hand_calculation():
    # Group 1: [1.0, 0.0, 0.0, 1.0] -> mean 0.5 -> [0.5, -0.5, -0.5, 0.5]
    # Group 2: [1.0, 1.0, 1.0, 1.0] -> mean 1.0 -> [0.0, 0.0, 0.0, 0.0]
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert dr_grpo_advantages(rewards, 4) == pytest.approx(
        [0.5, -0.5, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
    )
    none_scaled, _ = group_advantages(rewards, 4, scale="none")
    assert dr_grpo_advantages(rewards, 4) == pytest.approx(none_scaled)


def test_dr_grpo_loss_vs_grpo_and_dapo():
    # Hand calculation with B = 2 completions, max_len = 4:
    # Completion 0 (1 kept token): loss = -1.0 -> per-seq mean = -1.0
    # Completion 1 (3 kept tokens): losses = [1.0, 1.0, 1.0] -> per-seq mean = 1.0
    # GRPO   = (-1.0 + 1.0) / 2 = 0.0
    # DAPO   = (-1.0 + 3.0) / (1 + 3) = 0.5
    # DrGRPO = (-1.0 + 3.0) / (2 * 4) = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0, 99.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)

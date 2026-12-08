"""Bonus S4: Dr. GRPO objective variant (unnormalized group advantages + constant length normalization)."""

import math


def _is_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO unnormalized advantages: A_i = r_i - mean(group).

    Removes group-std scaling bias from vanilla GRPO so easy/hard questions are not
    over-weighted relative to medium-difficulty questions.
    """
    if not isinstance(rewards, list) or not all(_is_finite(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers.")
    if type(G) is not int or G <= 0 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards).")
    if not rewards:
        return []
    advs: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        advs.extend(r - mean_g for r in group)
    return advs


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Aggregate masked token losses using Dr. GRPO's constant (B * max_len) divisor."""
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len must be a positive int.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length.")
    if not per_token:
        return 0.0
    total_loss = 0.0
    for pt_row, m_row in zip(per_token, mask, strict=True):
        if not isinstance(pt_row, list) or not isinstance(m_row, list) or len(pt_row) != len(m_row):
            raise ValueError("Row length mismatch.")
        for loss_val, m_val in zip(pt_row, m_row, strict=True):
            if not _is_finite(loss_val):
                raise ValueError("Token loss must be finite.")
            if type(m_val) is not int or m_val not in (0, 1):
                raise ValueError("Mask values must be 0 or 1.")
            if m_val == 1:
                total_loss += float(loss_val)
    return float(total_loss / (len(per_token) * max_len))

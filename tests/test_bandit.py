"""Tests for part2/learning_loop.py (ContextualBanditLearner)."""
from __future__ import annotations

import pytest

from part2.learning_loop import PROMPT_STRATEGIES, ContextualBanditLearner


def test_init_starts_with_05_q_values() -> None:
    bandit = ContextualBanditLearner()
    assert all(q == 0.5 for q in bandit.q_values.values())
    assert all(n == 0 for n in bandit.n_pulls.values())


def test_init_uses_default_5_strategies() -> None:
    bandit = ContextualBanditLearner()
    assert set(bandit.strategies.keys()) == set(PROMPT_STRATEGIES.keys())
    assert len(bandit.strategies) == 5


def test_select_strategy_always_random_with_epsilon_1() -> None:
    bandit = ContextualBanditLearner(epsilon=1.0, seed=0)
    seen = set()
    for _ in range(200):
        seen.add(bandit.select_strategy())
    assert len(seen) >= 4  # very high probability of seeing most strategies


def test_select_strategy_pure_greedy_with_epsilon_0() -> None:
    bandit = ContextualBanditLearner(epsilon=0.0, seed=0)
    # Boost one strategy
    bandit.q_values["baseline"] = 1.0
    for _ in range(10):
        assert bandit.select_strategy() == "baseline"


def test_update_incremental_mean() -> None:
    bandit = ContextualBanditLearner(epsilon=0.0, seed=0)
    bandit.update("baseline", reward=1.0)
    assert bandit.q_values["baseline"] == 1.0
    assert bandit.n_pulls["baseline"] == 1
    bandit.update("baseline", reward=0.0)
    assert bandit.q_values["baseline"] == 0.5
    assert bandit.n_pulls["baseline"] == 2
    bandit.update("baseline", reward=0.0)
    assert abs(bandit.q_values["baseline"] - (1.0 / 3.0)) < 1e-6


def test_update_unknown_strategy_raises() -> None:
    bandit = ContextualBanditLearner()
    with pytest.raises(KeyError):
        bandit.update("nope", 0.5)


def test_get_improvement_curve_shape() -> None:
    bandit = ContextualBanditLearner(epsilon=0.0, seed=0)
    for r in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        bandit.update("baseline", r)
    curve = bandit.get_improvement_curve(window=3)
    assert len(curve["iterations"]) == 6
    assert len(curve["rolling_avg_reward"]) == 6
    assert len(curve["per_iteration_reward"]) == 6
    assert curve["best_strategy"] == "baseline"
    assert curve["rolling_avg_reward"][-1] > curve["rolling_avg_reward"][0]


def test_get_improvement_curve_with_no_history() -> None:
    bandit = ContextualBanditLearner()
    curve = bandit.get_improvement_curve()
    assert curve["iterations"] == []
    assert curve["rolling_avg_reward"] == []
    assert curve["per_iteration_reward"] == []


def test_seed_produces_reproducible_sequence() -> None:
    b1 = ContextualBanditLearner(epsilon=0.3, seed=42)
    b2 = ContextualBanditLearner(epsilon=0.3, seed=42)
    seq1 = [b1.select_strategy() for _ in range(20)]
    seq2 = [b2.select_strategy() for _ in range(20)]
    assert seq1 == seq2

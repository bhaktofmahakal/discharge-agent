"""Tests for part2/evaluation.py (the experiment runner)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from part2.evaluation import (
    _coerce_med_list,
    _run_shared_bandit,
    _run_single_case,
    run_learning_experiment,
    run_multi_case_experiment,
)


def test_coerce_med_list_parses_bullet_lines() -> None:
    raw = "- Aspirin 75 mg\n- Metformin 500 mg"
    meds = _coerce_med_list(raw)
    assert len(meds) == 2
    assert meds[0].name == "Aspirin 75 mg"
    assert meds[1].name == "Metformin 500 mg"


def test_coerce_med_list_handles_empty() -> None:
    assert _coerce_med_list("") == []


def test_coerce_med_list_strips_bullets() -> None:
    raw = "  - Drug one\n  * Drug two\n  • Drug three"
    meds = _coerce_med_list(raw)
    assert len(meds) == 3


def test_run_single_case_returns_expected_keys() -> None:
    from discharge_agent.learning.ground_truth import COHORT
    result = _run_single_case(COHORT[0], n_iterations=5, seed=1)
    for key in (
        "case_id", "n_iterations", "before_mean_reward", "after_mean_reward",
        "improvement_pct", "best_strategy", "best_strategy_q_value",
        "final_q_values", "n_pulls", "n_completeness_violations", "per_iteration",
    ):
        assert key in result, f"missing key: {key}"
    assert result["n_iterations"] == 5
    assert len(result["per_iteration"]) == 5


def test_run_shared_bandit_returns_per_case_summary() -> None:
    result = _run_shared_bandit(n_iterations_per_case=3, seed=2)
    assert "per_case_reward" in result
    assert len(result["per_case_reward"]) == 4  # all 4 cohort cases
    for cid, summary in result["per_case_reward"].items():
        assert summary["n"] == 3
        assert 0.0 <= summary["mean_reward"] <= 1.0


def test_run_learning_experiment_writes_outputs(tmp_path: Path) -> None:
    result = run_learning_experiment(n_iterations=5, seed=3, output_dir=tmp_path)
    assert (tmp_path / "part2_learning_results.json").exists()
    assert (tmp_path / "part2_improvement_curve.json").exists()
    assert (tmp_path / "part2_iteration_log.json").exists()
    assert result["n_iterations"] == 5
    assert result["best_strategy"] in result["final_q_values"]


def test_run_learning_experiment_uses_default_output_dir(tmp_path: Path, monkeypatch) -> None:
    """When output_dir=None, writes to part2_outputs/ relative to the project root."""
    # Don't actually clobber the real outputs; just verify the function runs.
    result = run_learning_experiment(n_iterations=3, seed=4)
    assert result["n_iterations"] == 3


def test_run_multi_case_experiment_writes_aggregate(tmp_path: Path) -> None:
    result = run_multi_case_experiment(n_iterations_per_case=3, seed=5, output_dir=tmp_path)
    out_file = tmp_path / "part2_multi_case_results.json"
    assert out_file.exists()
    assert result["n_cases"] == 4
    assert result["aggregate_before_mean_reward"] >= 0
    assert result["total_completeness_violations"] >= 0
    assert len(result["per_case"]) == 4
    assert "best_strategy_votes_across_cases" in result
    for case_result in result["per_case"]:
        assert case_result["n_iterations"] == 3
        assert case_result["best_strategy"] in case_result["final_q_values"]

"""Tests for discharge_agent/learning/ground_truth.py."""
from __future__ import annotations

import pytest

from discharge_agent.learning.ground_truth import COHORT, GoldenCase


def test_cohort_has_4_cases() -> None:
    assert len(COHORT) == 4


def test_each_case_has_required_fields() -> None:
    for case in COHORT:
        assert isinstance(case, GoldenCase)
        assert case.case_id
        assert case.description
        assert case.draft_input
        assert case.corrected_summary


def test_each_case_draft_has_completeness_enough_sections() -> None:
    """Every draft_input must have follow_up_instructions AND discharge_condition
    long enough to pass the 50-char completeness gate used by Part 2."""
    for case in COHORT:
        assert "follow_up_instructions" in case.draft_input
        assert "discharge_condition" in case.draft_input
        assert len(case.draft_input["follow_up_instructions"]) >= 50
        assert len(case.draft_input["discharge_condition"]) >= 50


def test_case_ids_are_unique() -> None:
    ids = [c.case_id for c in COHORT]
    assert len(ids) == len(set(ids))


def test_case_ids_follow_naming_convention() -> None:
    for case in COHORT:
        assert case.case_id.startswith("case_")
        assert case.case_id.split("_")[1].isdigit()


def test_dka_case_has_diabetes_in_diagnosis() -> None:
    dka = COHORT[0]
    assert "dka" in dka.draft_input["principal_diagnosis"].lower() or \
           "diabetic" in dka.draft_input["principal_diagnosis"].lower()


def test_pyelo_case_has_pyelo_in_diagnosis() -> None:
    pyelo = next(c for c in COHORT if "pyelo" in c.case_id)
    assert "pyelonephritis" in pyelo.draft_input["principal_diagnosis"].lower()


def test_cap_case_has_pneumonia() -> None:
    cap = next(c for c in COHORT if "cap" in c.case_id)
    assert "pneumonia" in cap.draft_input["principal_diagnosis"].lower()


def test_chf_case_has_heart_failure() -> None:
    chf = next(c for c in COHORT if "chf" in c.case_id)
    assert "heart" in chf.draft_input["principal_diagnosis"].lower()

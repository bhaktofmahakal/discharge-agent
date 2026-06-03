"""Tests for part2/reward_signal.py."""
from __future__ import annotations

import pytest

from discharge_agent.models.clinical_data import ExtractedPatientData, Medication
from discharge_agent.models.discharge_summary import (
    MISSING_SENTINEL,
    DischargeSummary,
    DischargeSummarySection,
)
from part2.reward_signal import (
    MIN_COMPLETE_LENGTH,
    MISSING_SENTINEL_TOKEN,
    SECTIONS,
    calculate_edit_distance_reward,
    is_complete_enough,
)


def _summary(contents: dict[str, str]) -> DischargeSummary:
    def section(text: str) -> DischargeSummarySection:
        return DischargeSummarySection(
            content=text or MISSING_SENTINEL,
            is_complete=bool(text) and MISSING_SENTINEL not in text,
        )
    return DischargeSummary(
        patient_demographics=section(contents.get("patient_demographics", "")),
        admission_discharge_dates=section(contents.get("admission_discharge_dates", "")),
        principal_diagnosis=section(contents.get("principal_diagnosis", "")),
        secondary_diagnoses=section(contents.get("secondary_diagnoses", "")),
        hospital_course=section(contents.get("hospital_course", "")),
        procedures=section(contents.get("procedures", "")),
        discharge_medications=section(contents.get("discharge_medications", "")),
        allergies=section(contents.get("allergies", "")),
        follow_up_instructions=section(contents.get("follow_up_instructions", "")),
        pending_results=section(contents.get("pending_results", "")),
        discharge_condition=section(contents.get("discharge_condition", "")),
    )


def test_identical_drafts_get_reward_1() -> None:
    s = _summary({"hospital_course": "patient improved and discharged",
                  "discharge_medications": "metformin"})
    info = calculate_edit_distance_reward(s, s)
    assert info["overall_reward"] == 1.0
    assert all(score == 1.0 for score in info["section_scores"].values())


def test_completely_different_drafts_get_lower_reward() -> None:
    draft = _summary({"hospital_course": "abc"})
    edited = _summary({"hospital_course": "completely different text here"})
    info = calculate_edit_distance_reward(draft, edited)
    assert info["overall_reward"] < 1.0


def test_weights_sum_to_1() -> None:
    s = _summary({"hospital_course": "x", "discharge_medications": "y"})
    info = calculate_edit_distance_reward(s, s)
    total = sum(info["weights"].values())
    assert abs(total - 1.0) < 1e-9


def test_hospital_course_has_highest_weight() -> None:
    s = _summary({})
    info = calculate_edit_distance_reward(s, s)
    assert info["weights"]["hospital_course"] == 0.30
    assert info["weights"]["discharge_medications"] == 0.25


def test_sections_list_contains_all_required() -> None:
    expected = {
        "patient_demographics", "principal_diagnosis", "secondary_diagnoses",
        "hospital_course", "discharge_medications", "follow_up_instructions",
        "pending_results", "discharge_condition",
    }
    assert set(SECTIONS) == expected


def test_is_complete_enough_passes_for_full_summary() -> None:
    long_text = "x" * (MIN_COMPLETE_LENGTH + 10)
    s = _summary({
        "patient_demographics": long_text,
        "principal_diagnosis": long_text,
        "secondary_diagnoses": long_text,
        "hospital_course": long_text,
        "discharge_medications": long_text,
        "follow_up_instructions": long_text,
        "pending_results": long_text,
        "discharge_condition": long_text,
    })
    assert is_complete_enough(s, SECTIONS) is True


def test_is_complete_enough_fails_for_short_section() -> None:
    long_text = "x" * (MIN_COMPLETE_LENGTH + 10)
    s = _summary({
        "patient_demographics": long_text,
        "principal_diagnosis": "too short",
        "secondary_diagnoses": long_text,
        "hospital_course": long_text,
        "discharge_medications": long_text,
        "follow_up_instructions": long_text,
        "pending_results": long_text,
        "discharge_condition": long_text,
    })
    assert is_complete_enough(s, SECTIONS) is False


def test_is_complete_enough_fails_for_missing_sentinel() -> None:
    long_text = "x" * (MIN_COMPLETE_LENGTH + 10)
    s = _summary({
        "patient_demographics": long_text,
        "principal_diagnosis": f"{MISSING_SENTINEL_TOKEN} something",
        "secondary_diagnoses": long_text,
        "hospital_course": long_text,
        "discharge_medications": long_text,
        "follow_up_instructions": long_text,
        "pending_results": long_text,
        "discharge_condition": long_text,
    })
    assert is_complete_enough(s, SECTIONS) is False


def test_is_complete_enough_fails_for_unknown_section() -> None:
    """If a required section doesn't exist on the model, return False."""
    assert is_complete_enough(_summary({}), ["nope_section"]) is False


def test_min_complete_length_constant_is_50() -> None:
    assert MIN_COMPLETE_LENGTH == 50

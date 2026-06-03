"""Tests for part2/simulated_reviewer.py."""
from __future__ import annotations

import pytest

from discharge_agent.models.clinical_data import ExtractedPatientData
from discharge_agent.models.discharge_summary import (
    MISSING_SENTINEL,
    DischargeSummary,
    DischargeSummarySection,
)
from part2.simulated_reviewer import (
    DRUG_ABBREVIATIONS,
    SimulatedDoctorReviewer,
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


def _extracted(weight: str = "68") -> ExtractedPatientData:
    return ExtractedPatientData(
        patient_name=None, age=None, gender=None, weight_kg=weight,
    )


def test_review_expand_drug_names() -> None:
    draft = _summary({
        "discharge_medications": "PAN 40mg OD and PCM PRN",
    })
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert "Pantoprazole" in edited.discharge_medications.content
    assert "Paracetamol" in edited.discharge_medications.content


def test_review_does_not_expand_when_section_is_missing() -> None:
    draft = _summary({"discharge_medications": ""})
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    # Should not raise; should still be MISSING
    assert MISSING_SENTINEL in edited.discharge_medications.content or edited.discharge_medications.content == ""


def test_review_adds_discharge_weight() -> None:
    draft = _summary({"patient_demographics": "54-year-old male"})
    edited = SimulatedDoctorReviewer().review(draft, _extracted(weight="68"))
    assert "Discharge weight: 68 kg" in edited.patient_demographics.content


def test_review_does_not_duplicate_discharge_weight() -> None:
    draft = _summary({
        "patient_demographics": "54-year-old male\nDischarge weight: 68 kg"
    })
    edited = SimulatedDoctorReviewer().review(draft, _extracted(weight="68"))
    assert edited.patient_demographics.content.count("Discharge weight: 68 kg") == 1


def test_review_adds_urgent_followup_to_pending() -> None:
    draft = _summary({"pending_results": "Blood culture pending"})
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert "URGENT FOLLOW-UP" in edited.pending_results.content


def test_review_does_not_double_urgent_followup() -> None:
    draft = _summary({"pending_results": "URGENT FOLLOW-UP: blood culture"})
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert edited.pending_results.content.count("URGENT FOLLOW-UP") == 1


def test_review_adds_t2dm_advice_when_diabetes_in_diagnosis() -> None:
    draft = _summary({
        "principal_diagnosis": "Diabetic ketoacidosis",
        "follow_up_instructions": "See GP in 1 week",
    })
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert "HbA1c" in edited.follow_up_instructions.content
    assert "fasting" in edited.follow_up_instructions.content.lower()


def test_review_does_not_add_t2dm_advice_when_no_diabetes() -> None:
    draft = _summary({
        "principal_diagnosis": "Pneumonia",
        "follow_up_instructions": "See GP in 1 week",
    })
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert "HbA1c" not in edited.follow_up_instructions.content


def test_review_standardizes_diagnosis_format() -> None:
    draft = _summary({"principal_diagnosis": "DKA - precipitated by UTI"})
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert edited.principal_diagnosis.content.startswith("1. ")


def test_review_does_not_double_number_diagnosis() -> None:
    draft = _summary({"principal_diagnosis": "1. DKA - precipitated by UTI"})
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert edited.principal_diagnosis.content == "1. DKA - precipitated by UTI"


def test_drug_abbreviations_dict_has_expected_keys() -> None:
    assert "PAN" in DRUG_ABBREVIATIONS
    assert "PCM" in DRUG_ABBREVIATIONS
    assert "METF" in DRUG_ABBREVIATIONS
    assert "INS" in DRUG_ABBREVIATIONS


def test_review_is_idempotent_on_a_draft_that_already_follows_policy() -> None:
    """Running review on an already-policy-compliant draft should not change it much."""
    draft = _summary({
        "patient_demographics": "54-year-old male\nDischarge weight: 68 kg",
        "principal_diagnosis": "1. DKA - precipitated by UTI",
        "discharge_medications": "Pantoprazole 40mg IV OD",
        "hospital_course": "Patient improved on antibiotics and IV fluids.",
        "follow_up_instructions": "See GP. Monitor fasting glucose and HbA1c in 3 months.",
    })
    edited = SimulatedDoctorReviewer().review(draft, _extracted())
    assert "1. " in edited.principal_diagnosis.content
    assert "Pantoprazole" in edited.discharge_medications.content
    assert "Discharge weight: 68 kg" in edited.patient_demographics.content

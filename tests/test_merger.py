"""Tests for discharge_agent/tools/merger.py.

Covers:
  - scalar-field priority routing (demographics -> admission_note first)
  - scalar-field priority routing (discharge_date -> discharge_summary first)
  - lab dedup (same test+date, same value -> kept once)
  - lab dedup (same test+date, different value -> ConflictRecord)
  - diagnosis conflict detection (different values -> ConflictRecord)
  - diagnosis subset detection (DKA vs diabetic ketoacidosis -> no conflict)
  - medication routing (admission vs discharge vs inpatient)
  - medication dedup (same name+dose+route+frequency)
  - no fabrication: missing fields stay None
  - empty input list -> all None
  - non-dict entries in input list are ignored
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    LabResult,
    Medication,
)
from discharge_agent.tools.merger import (
    DEMOGRAPHIC_PRIORITY,
    DISCHARGE_SUMMARY_PRIORITY,
    _agreement_key,
    _dedupe_medications,
    _dedupe_strings,
    _is_subset_candidate,
    _normalise_scalar,
    merge_extractions,
)


def test_agreement_key_lowercases_and_collapses_whitespace() -> None:
    assert _agreement_key("DKA   ") == "dka"
    assert _agreement_key("  Type  2  Diabetes ") == "type 2 diabetes"
    assert _agreement_key("") == ""


def test_normalise_scalar_strips_and_returns_none_for_empty() -> None:
    assert _normalise_scalar("  hello  ") == "hello"
    assert _normalise_scalar("") is None
    assert _normalise_scalar("   ") is None
    assert _normalise_scalar(None) is None
    assert _normalise_scalar(42) == "42"


def test_is_subset_candidate_token_subset() -> None:
    # Whitespace-token subset, not stemming. Trailing punctuation stays
    # attached to the token, so we use clean strings.
    assert _is_subset_candidate("DKA", "DKA resolved") is True
    assert _is_subset_candidate("pneumonia RLL", "pneumonia") is True
    assert _is_subset_candidate("pneumonia", "cellulitis") is False
    assert _is_subset_candidate("", "anything") is False
    # DKA vs "diabetic ketoacidosis" -- different tokens, NOT a subset
    assert _is_subset_candidate("DKA", "diabetic ketoacidosis") is False
    assert _is_subset_candidate("diabetic ketoacidosis", "DKA") is False


def test_dedupe_medications_keeps_unique_keys() -> None:
    m1 = Medication(
        name="Metformin", dose="500 mg", route="PO", frequency="BD",
        duration=None, indication="T2DM", source_document="a.pdf",
    )
    m2 = Medication(
        name="metformin", dose="500 mg", route="PO", frequency="BD",
        duration=None, indication="T2DM", source_document="b.pdf",
    )
    m3 = Medication(
        name="Metformin", dose="1000 mg", route="PO", frequency="BD",
        duration=None, indication="T2DM", source_document="c.pdf",
    )
    out = _dedupe_medications([m1, m2, m3])
    assert len(out) == 2
    assert out[0].dose == "500 mg"
    assert out[1].dose == "1000 mg"


def test_dedupe_strings_keeps_unique() -> None:
    assert _dedupe_strings(["A", " a ", "A", "B"]) == ["A", "B"]
    assert _dedupe_strings(["", "  ", "real"]) == ["real"]


def test_merge_empty_list_returns_empty_extracted_data() -> None:
    merged, conflicts = merge_extractions([])
    assert isinstance(merged, ExtractedPatientData)
    assert merged.patient_name is None
    assert merged.admission_date is None
    assert merged.discharge_medications == []
    assert merged.lab_results == []
    assert conflicts == []


def test_merge_ignores_non_dict_entries() -> None:
    raw = [
        "not a dict",
        None,
        42,
        {"source_filename": "ok.pdf", "document_type": "admission_note", "patient_name": "Real"},
    ]
    merged, _conflicts = merge_extractions(raw)  # type: ignore[arg-type]
    assert merged.patient_name == "Real"


def test_demographic_priority_routes_admission_note_first(
    synthetic_dka_extraction: Dict[str, Any],
    synthetic_discharge_extraction: Dict[str, Any],
) -> None:
    raw = [synthetic_discharge_extraction, synthetic_dka_extraction]
    merged, _ = merge_extractions(raw)
    assert merged.patient_name == "John Doe"
    assert merged.admission_date == "2026-02-26"
    assert merged.discharge_date == "2026-03-03"


def test_demographic_priority_prefers_admission_note_over_nursing(
) -> None:
    raw = [
        {
            "source_filename": "nursing.pdf",
            "document_type": "nursing_note",
            "patient_name": "FromNursing",
        },
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "patient_name": "FromAdmission",
        },
    ]
    merged, _ = merge_extractions(raw)
    assert merged.patient_name == "FromAdmission"


def test_discharge_date_priority_prefers_discharge_summary(
) -> None:
    raw = [
        {
            "source_filename": "progress.pdf",
            "document_type": "progress_note",
            "discharge_date": "2026-04-01",
        },
        {
            "source_filename": "summary.pdf",
            "document_type": "discharge_summary",
            "discharge_date": "2026-03-03",
        },
    ]
    merged, _ = merge_extractions(raw)
    assert merged.discharge_date == "2026-03-03"


def test_diagnosis_subset_no_conflict() -> None:
    # Same word appears in both -- subset detection should suppress the conflict.
    # (Note: function works on whitespace tokens, so trailing commas stay
    # attached; we use clean strings here.)
    raw = [
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "provisional_diagnosis": "Pneumonia right lower lobe",
        },
        {
            "source_filename": "discharge.pdf",
            "document_type": "discharge_summary",
            "final_diagnosis": "Pneumonia right lower lobe with hypoxia",
        },
    ]
    _merged, conflicts = merge_extractions(raw)
    assert all(c.field != "diagnosis" for c in conflicts)


def test_diagnosis_true_conflict_raises_conflict_record() -> None:
    raw = [
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "provisional_diagnosis": "Diabetic ketoacidosis",
        },
        {
            "source_filename": "discharge.pdf",
            "document_type": "discharge_summary",
            "final_diagnosis": "Bilateral Pyelonephritis",
        },
    ]
    _merged, conflicts = merge_extractions(raw)
    diagnosis_conflicts = [c for c in conflicts if c.field == "diagnosis"]
    assert len(diagnosis_conflicts) >= 1
    c = diagnosis_conflicts[0]
    assert c.field == "diagnosis"
    assert "Pyelonephritis" in c.value_a or "Pyelonephritis" in c.value_b
    assert c.resolution == "flagged_for_clinician"


def test_discharge_date_conflict_between_two_sources(
    synthetic_two_discharge_dates: List[Dict[str, Any]],
) -> None:
    _merged, conflicts = merge_extractions(synthetic_two_discharge_dates)
    date_conflicts = [c for c in conflicts if c.field == "discharge_date"]
    assert len(date_conflicts) == 1
    c = date_conflicts[0]
    assert c.value_a == "02/03/2026"
    assert c.value_b == "03/03/2026"
    assert "02_03_2026" in c.source_a
    assert "03_03_2026" in c.source_b


def test_lab_dedup_same_value_keeps_one() -> None:
    raw = [
        {
            "source_filename": "lab_a.pdf",
            "document_type": "lab_report",
            "lab_results": [
                {
                    "test": "Hemoglobin",
                    "value": "12.5",
                    "unit": "g/dL",
                    "date": "2026-02-27",
                    "status": "final",
                }
            ],
        },
        {
            "source_filename": "lab_b.pdf",
            "document_type": "lab_report",
            "lab_results": [
                {
                    "test": "Hemoglobin",
                    "value": "12.5",
                    "unit": "g/dL",
                    "date": "2026-02-27",
                    "status": "final",
                }
            ],
        },
    ]
    merged, conflicts = merge_extractions(raw)
    assert len(merged.lab_results) == 1
    assert conflicts == []


def test_lab_dedup_different_value_raises_conflict() -> None:
    raw = [
        {
            "source_filename": "lab_a.pdf",
            "document_type": "lab_report",
            "lab_results": [
                {
                    "test": "Creatinine",
                    "value": "1.0",
                    "unit": "mg/dL",
                    "date": "2026-02-27",
                    "status": "final",
                }
            ],
        },
        {
            "source_filename": "lab_b.pdf",
            "document_type": "lab_report",
            "lab_results": [
                {
                    "test": "Creatinine",
                    "value": "1.4",
                    "unit": "mg/dL",
                    "date": "2026-02-27",
                    "status": "final",
                }
            ],
        },
    ]
    merged, conflicts = merge_extractions(raw)
    assert len(merged.lab_results) == 1
    assert len([c for c in conflicts if c.field == "lab_result:Creatinine"]) == 1


def test_medication_routing_by_document_type() -> None:
    raw = [
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "medications": [
                {"name": "Metformin", "dose": "500 mg", "indication": "T2DM"}
            ],
        },
        {
            "source_filename": "discharge.pdf",
            "document_type": "discharge_summary",
            "medications": [
                {"name": "Insulin glargine", "dose": "10 U", "indication": "T1DM"}
            ],
        },
        {
            "source_filename": "drugchart.pdf",
            "document_type": "drug_chart",
            "medications": [
                {"name": "Ceftriaxone", "dose": "1 g", "indication": "UTI"}
            ],
        },
    ]
    merged, _ = merge_extractions(raw)
    names_by_bucket = {
        "admission": {m.name for m in merged.admission_medications},
        "discharge": {m.name for m in merged.discharge_medications},
        "inpatient": {m.name for m in merged.inpatient_medications},
    }
    assert "Metformin" in names_by_bucket["admission"]
    assert "Insulin glargine" in names_by_bucket["discharge"]
    assert "Ceftriaxone" in names_by_bucket["inpatient"]


def test_explicit_field_name_overrides_document_type() -> None:
    """If the LLM extracts an 'admission_medications' key on a non-admission document, that wins."""
    raw = [
        {
            "source_filename": "nurse.pdf",
            "document_type": "nursing_note",
            "admission_medications": [
                {"name": "Aspirin", "dose": "75 mg", "indication": "CAD"}
            ],
        },
    ]
    merged, _ = merge_extractions(raw)
    assert any(m.name == "Aspirin" for m in merged.admission_medications)


def test_no_fabrication_missing_field_stays_none() -> None:
    raw = [
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "patient_name": "John",
        }
    ]
    merged, _ = merge_extractions(raw)
    assert merged.patient_name == "John"
    assert merged.age is None
    assert merged.discharge_date is None
    assert merged.allergies is None
    assert merged.final_diagnosis is None


def test_procedures_collected_from_all_documents() -> None:
    raw = [
        {
            "source_filename": "op_note.pdf",
            "document_type": "procedure_chart",
            "procedures": ["appendectomy", "central line placement"],
        },
        {
            "source_filename": "discharge.pdf",
            "document_type": "discharge_summary",
            "procedures": ["appendectomy"],
        },
    ]
    merged, _ = merge_extractions(raw)
    assert "appendectomy" in merged.procedures
    assert "central line placement" in merged.procedures
    assert len(merged.procedures) == 2


def test_pending_labs_appear_in_pending_results() -> None:
    raw = [
        {
            "source_filename": "lab.pdf",
            "document_type": "lab_report",
            "lab_results": [
                {
                    "test": "Blood culture",
                    "value": "pending",
                    "date": "2026-02-27",
                    "status": "pending",
                }
            ],
        }
    ]
    merged, _ = merge_extractions(raw)
    assert any("Blood culture" in p for p in merged.pending_results)


def test_priority_lists_include_unknown_as_last() -> None:
    assert DEMOGRAPHIC_PRIORITY[0] == "admission_note"
    assert DEMOGRAPHIC_PRIORITY[-1] == "unknown"
    assert DISCHARGE_SUMMARY_PRIORITY[0] == "discharge_summary"
    assert DISCHARGE_SUMMARY_PRIORITY[-1] == "unknown"


def test_merge_extractions_returns_correct_tuple_shape() -> None:
    raw = [{"source_filename": "x.pdf", "document_type": "lab_report"}]
    out = merge_extractions(raw)
    assert isinstance(out, tuple)
    assert len(out) == 2
    assert isinstance(out[0], ExtractedPatientData)
    assert isinstance(out[1], list)

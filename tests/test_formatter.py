"""Tests for discharge_agent/output/formatter.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    Flag,
    MedReconciliationItem,
    Medication,
)
from discharge_agent.models.discharge_summary import (
    DischargeSummary,
    DischargeSummarySection,
    MISSING_SENTINEL,
)
from discharge_agent.output.formatter import DischargeSummaryFormatter


def _make_summary(
    with_content: bool = True,
    with_flags: list | None = None,
    with_conflicts: list | None = None,
    with_meds: list | None = None,
) -> DischargeSummary:
    def section(text: str) -> DischargeSummarySection:
        return DischargeSummarySection(
            content=text,
            is_complete=bool(text) and MISSING_SENTINEL not in text,
        )
    content = "Sample content" if with_content else ""
    return DischargeSummary(
        patient_demographics=section(content),
        admission_discharge_dates=section(content),
        principal_diagnosis=section(content),
        secondary_diagnoses=section(content),
        hospital_course=section(content),
        procedures=section(content),
        discharge_medications=section(content),
        allergies=section(content),
        follow_up_instructions=section(content),
        pending_results=section(content),
        discharge_condition=section(content),
        flags=with_flags or [],
        conflicts_detected=with_conflicts or [],
        medication_reconciliation=with_meds or [],
        source_documents=["a.pdf", "b.pdf"],
        agent_steps_taken=11,
        generated_at="2026-06-04T00:00:00",
        disclaimer="DRAFT for clinician review.",
        clinician_review_required=True,
    )


def test_section_headers_dict_has_eleven_entries() -> None:
    assert len(DischargeSummaryFormatter.SECTION_HEADERS) == 11


def test_format_as_markdown_has_all_sections() -> None:
    summary = _make_summary()
    md = DischargeSummaryFormatter().format_as_markdown(summary, "patient_2")
    for header in DischargeSummaryFormatter.SECTION_HEADERS.values():
        assert header in md
    # Section 12 (med reconciliation) appears
    assert "12. Medication Reconciliation" in md


def test_format_as_markdown_shows_draft_warning() -> None:
    summary = _make_summary()
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    assert "DRAFT" in md
    assert "CLINICIAN" in md.upper() or "clinician" in md


def test_format_as_markdown_shows_missing_sentinel() -> None:
    summary = _make_summary(with_content=False)
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    assert MISSING_SENTINEL in md


def test_format_as_markdown_renders_flags_severity_sorted() -> None:
    flags = [
        Flag(field="z", severity="info", reason="info reason", action_required="do z"),
        Flag(field="a", severity="critical", reason="critical reason", action_required="do a"),
        Flag(field="m", severity="warning", reason="warning reason", action_required="do m"),
    ]
    summary = _make_summary(with_flags=flags)
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    crit_idx = md.find("critical")
    warn_idx = md.find("warning")
    info_idx = md.find("info")
    # Critical < warning < info in render order
    assert crit_idx < warn_idx < info_idx


def test_format_as_markdown_renders_conflicts() -> None:
    conflicts = [
        ConflictRecord(
            field="discharge_date",
            value_a="02/03/2026",
            source_a="doctor.pdf",
            value_b="03/03/2026",
            source_b="nursing.pdf",
        )
    ]
    summary = _make_summary(with_conflicts=conflicts)
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    assert "discharge_date" in md
    assert "02/03/2026" in md
    assert "03/03/2026" in md


def test_format_as_markdown_renders_med_reconciliation_table() -> None:
    items = [
        MedReconciliationItem(
            medication_name="Metformin",
            change_type="unchanged",
            admission_entry=Medication(
                name="Metformin", dose="500 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM", source_document="a.pdf",
            ),
            discharge_entry=Medication(
                name="Metformin", dose="500 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM", source_document="b.pdf",
            ),
            documented_reason="T2DM",
            flag_for_review=False,
            flag_reason=None,
        )
    ]
    summary = _make_summary(with_meds=items)
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    assert "Metformin" in md
    assert "unchanged" in md


def test_format_as_markdown_no_meds_placeholder() -> None:
    summary = _make_summary(with_meds=[])
    md = DischargeSummaryFormatter().format_as_markdown(summary, "p2")
    assert "No medications to reconcile" in md


def test_save_writes_both_files(tmp_path: Path) -> None:
    summary = _make_summary()
    md_path, json_path = DischargeSummaryFormatter().save(summary, "p2", str(tmp_path))
    assert md_path.exists()
    assert json_path.exists()
    assert md_path.suffix == ".md"
    assert json_path.suffix == ".json"
    assert json.loads(json_path.read_text())["clinician_review_required"] is True

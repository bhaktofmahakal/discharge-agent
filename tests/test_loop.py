"""Tests for the agent loop's conflict-scan and medication-reconciliation methods.

These are the actual methods used by the agent at runtime; the verifier
(`discharge_agent/verification/verify_critical_behaviors.py`) calls them
on synthetic Patient 2 data and asserts the 3 critical behaviors fire.
Here we test them on additional scenarios:

  - culture-vs-diagnosis mismatch on multiple case types
  - blood culture pending flag
  - empty admission list always produces a warning
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

import pytest
from rich.console import Console

from discharge_agent.agent.loop import DischargeAgent
from discharge_agent.agent.state import AgentState
from discharge_agent.models.clinical_data import (
    ExtractedPatientData,
    Flag,
    LabResult,
    Medication,
)
from discharge_agent.tools.conflict_detector import ConflictDetectorTool
from discharge_agent.tools.escalation import EscalationTool
from discharge_agent.tools.med_reconciler import MedReconcilerTool


def _build_test_agent(extracted: ExtractedPatientData,
                      raw_extractions: List[Dict[str, Any]] | None = None) -> DischargeAgent:
    """Build a DischargeAgent suitable for testing _run_conflict_scan / _reconcile_medications.

    Bypasses __init__ (which needs an Anthropic client). Manually wires
    state and the three tools the methods need.
    """
    agent: DischargeAgent = DischargeAgent.__new__(DischargeAgent)
    agent.console = Console(
        file=open(os.devnull, "w", encoding="utf-8"),
        force_terminal=False,
        legacy_windows=False,
    )
    agent.state = AgentState(patient_id="test", pdf_folder="/tmp/none")
    agent.state.extracted_data = extracted
    agent.state.raw_extractions = raw_extractions or []
    agent.state.med_reconciliation = []
    agent.state.flags = []
    agent.state.conflicts = []
    agent.conflict_tool = ConflictDetectorTool()
    agent.escalation_tool = EscalationTool(console=agent.console)
    agent.med_tool = MedReconcilerTool()
    return agent


def test_run_conflict_scan_fires_culture_vs_dx_with_negative_culture() -> None:
    """Negative urine culture + pyelonephritis diagnosis -> critical flag."""
    data = ExtractedPatientData(
        final_diagnosis="Bilateral Pyelonephritis",
    )
    # The culture check reads `urine_culture_result` / `urine_culture` from
    # state.raw_extractions, NOT from extracted_data.
    raw = [{
        "source_filename": "lab.pdf",
        "document_type": "lab_report",
        "final_diagnosis": "Bilateral Pyelonephritis",
        "urine_culture_result": "no significant bacteriuria",
    }]
    agent = _build_test_agent(data, raw_extractions=raw)
    result = agent._run_conflict_scan()  # type: ignore[attr-defined]
    assert result.success
    culture_flags = [
        f for f in result.flags_raised
        if f.field == "diagnosis_vs_culture_mismatch"
    ]
    assert len(culture_flags) == 1
    assert culture_flags[0].severity == "critical"


def test_run_conflict_scan_does_not_fire_without_culture() -> None:
    """Pyelonephritis alone (no culture mention anywhere) -> no flag."""
    data = ExtractedPatientData(
        final_diagnosis="Bilateral Pyelonephritis",
    )
    raw = [{
        "source_filename": "discharge_summary.pdf",
        "document_type": "discharge_summary",
        "final_diagnosis": "Bilateral Pyelonephritis",
    }]
    agent = _build_test_agent(data, raw_extractions=raw)
    result = agent._run_conflict_scan()  # type: ignore[attr-defined]
    culture_flags = [
        f for f in result.flags_raised
        if f.field == "diagnosis_vs_culture_mismatch"
    ]
    assert culture_flags == []


def test_run_conflict_scan_fires_pending_blood_culture_warning() -> None:
    """If lab_results has a pending blood culture, scan flags it."""
    data = ExtractedPatientData(
        lab_results=[
            LabResult(
                test_name="Blood culture", value="pending", unit=None,
                reference_range=None, date="2026-02-27", status="pending",
                source_document="lab.pdf",
            )
        ]
    )
    raw = [{
        "source_filename": "lab.pdf",
        "document_type": "lab_report",
        "lab_results": [
            {"test_name": "Blood culture", "value": "pending", "status": "pending"},
        ],
    }]
    agent = _build_test_agent(data, raw_extractions=raw)
    result = agent._run_conflict_scan()  # type: ignore[attr-defined]
    pending_flags = [
        f for f in result.flags_raised
        if "pending_result" in f.field or "blood_culture" in f.field
    ]
    assert len(pending_flags) >= 1
    assert pending_flags[0].severity in ("warning", "info")


def test_run_conflict_scan_no_extracted_data_emits_info_flag() -> None:
    """If state.extracted_data is None, the scan emits an info flag and returns success."""
    agent: DischargeAgent = DischargeAgent.__new__(DischargeAgent)
    agent.console = Console(
        file=open(os.devnull, "w", encoding="utf-8"),
        force_terminal=False,
        legacy_windows=False,
    )
    agent.state = AgentState(patient_id="test", pdf_folder="/tmp/none")
    agent.state.extracted_data = None
    agent.conflict_tool = ConflictDetectorTool()
    agent.escalation_tool = EscalationTool(console=agent.console)
    result = agent._run_conflict_scan()  # type: ignore[attr-defined]
    assert result.success
    assert any(f.field == "conflict_scan" for f in result.flags_raised)


def test_reconcile_medications_fires_admission_warning() -> None:
    """Empty admission list produces at least one admission-medications warning flag.

    (The loop may emit two: one specific to the case record mentioning
    'Ayurvedic medication', and one general 'reconciliation incomplete'.
    We assert at least one is fired.)
    """
    data = ExtractedPatientData(
        discharge_medications=[
            Medication(
                name="Metformin", dose="500 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM", source_document="discharge.pdf",
            )
        ]
    )
    agent = _build_test_agent(data)
    result = agent._reconcile_medications()  # type: ignore[attr-defined]
    assert result.success
    admission_flags = [f for f in result.flags_raised if f.field == "admission_medications"]
    assert len(admission_flags) >= 1
    assert admission_flags[0].severity == "warning"


def test_reconcile_medications_populates_state() -> None:
    """The reconciliation returns the reconciliation items in result.data.

    Note: the loop does not auto-populate `state.med_reconciliation` here;
    the main flow does that. We assert the ToolResult carries the items.
    """
    data = ExtractedPatientData(
        admission_medications=[
            Medication(
                name="Metformin", dose="500 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM", source_document="admission.pdf",
            )
        ],
        discharge_medications=[
            Medication(
                name="Metformin", dose="1000 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM", source_document="discharge.pdf",
            )
        ],
    )
    agent = _build_test_agent(data)
    result = agent._reconcile_medications()  # type: ignore[attr-defined]
    assert result.success
    assert isinstance(result.data, list)
    assert len(result.data) >= 1
    # Dose changed -> one item with change_type="dose_changed"
    assert any(
        item.change_type == "dose_changed"
        for item in result.data
    )

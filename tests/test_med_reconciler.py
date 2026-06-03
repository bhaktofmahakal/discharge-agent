"""Tests for discharge_agent/tools/med_reconciler.py."""
from __future__ import annotations

from typing import List

import pytest

from discharge_agent.models.clinical_data import Medication
from discharge_agent.tools.med_reconciler import MedReconcilerTool


def _med(name: str, dose: str = "500 mg", route: str = "PO", freq: str = "BD",
         indication: str | None = "T2DM", source: str = "discharge.pdf") -> Medication:
    return Medication(
        name=name, dose=dose, route=route, frequency=freq,
        duration=None, indication=indication, source_document=source,
    )


def test_reconcile_unchanged_medication() -> None:
    tool = MedReconcilerTool()
    admission = [_med("Metformin", source="admission.pdf")]
    discharge = [_med("Metformin", source="discharge.pdf")]
    result = tool.reconcile(admission, [], discharge)
    assert result.success
    items = result.data
    assert len(items) == 1
    assert items[0].change_type == "unchanged"
    assert items[0].flag_for_review is False


def test_reconcile_new_discharge_medication_with_indication_not_flagged() -> None:
    tool = MedReconcilerTool()
    admission = [_med("Metformin", source="admission.pdf")]
    discharge = [
        _med("Metformin", source="discharge.pdf"),
        _med("Lantus", "10 U", "SC", "HS", indication="T1DM", source="discharge.pdf"),
    ]
    result = tool.reconcile(admission, [], discharge)
    assert result.success
    items = {item.medication_name: item for item in result.data}
    assert items["Lantus"].change_type == "new"
    assert items["Lantus"].flag_for_review is False
    assert items["Lantus"].documented_reason == "T1DM"


def test_reconcile_new_discharge_medication_without_indication_flagged() -> None:
    tool = MedReconcilerTool()
    discharge = [_med("Lantus", "10 U", "SC", "HS", indication=None)]
    result = tool.reconcile([], [], discharge)
    assert result.success
    items = result.data
    assert items[0].change_type == "new"
    assert items[0].flag_for_review is True
    assert "indication" in (items[0].flag_reason or "").lower()


def test_reconcile_dose_change_detected() -> None:
    tool = MedReconcilerTool()
    admission = [_med("Metformin", dose="500 mg", source="admission.pdf")]
    discharge = [_med("Metformin", dose="1000 mg", source="discharge.pdf")]
    result = tool.reconcile(admission, [], discharge)
    assert result.success
    items = result.data
    assert len(items) == 1
    assert items[0].change_type == "dose_changed"


def test_reconcile_stopped_admission_medication_flagged() -> None:
    tool = MedReconcilerTool()
    admission = [_med("Amlodipine", source="admission.pdf")]
    discharge = []
    result = tool.reconcile(admission, [], discharge)
    assert result.success
    items = result.data
    assert len(items) == 1
    assert items[0].change_type == "stopped"
    assert items[0].flag_for_review is True


def test_reconcile_stopped_med_with_stop_reason_not_flagged() -> None:
    tool = MedReconcilerTool()
    admission = [_med("Amlodipine", source="admission.pdf")]
    inpatient = [
        Medication(
            name="Amlodipine", dose="5 mg", route="PO", frequency="OD",
            duration=None, indication="BP improved, held for hypotension",
            source_document="drugchart.pdf",
        )
    ]
    discharge = []
    result = tool.reconcile(admission, inpatient, discharge)
    assert result.success
    items = result.data
    assert items[0].change_type == "stopped"
    assert items[0].flag_for_review is False


def test_reconcile_empty_admission_list_raises_warning() -> None:
    tool = MedReconcilerTool()
    discharge = [_med("Metformin", source="discharge.pdf")]
    result = tool.reconcile([], [], discharge)
    assert result.success
    admission_flags = [f for f in result.flags_raised if f.field == "admission_medications"]
    assert len(admission_flags) == 1
    assert admission_flags[0].severity == "warning"


def test_reconcile_handles_unknown_source_admission() -> None:
    """Admission list with all-unknown sources should also trigger the warning."""
    tool = MedReconcilerTool()
    discharge = [_med("Metformin", source="discharge.pdf")]
    admission = [_med("Metformin", source="unknown source")]
    result = tool.reconcile(admission, [], discharge)
    assert result.success
    admission_flags = [f for f in result.flags_raised if f.field == "admission_medications"]
    assert len(admission_flags) == 1


def test_normalize_name_collapses_whitespace_and_case() -> None:
    tool = MedReconcilerTool()
    assert tool._normalize_name("  METFORMIN   HCL  ") == "metformin hcl"
    assert tool._normalize_name("Lantus") == "lantus"

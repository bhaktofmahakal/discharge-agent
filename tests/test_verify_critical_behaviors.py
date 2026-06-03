"""Tests for discharge_agent/verification/verify_critical_behaviors.py.

The verifier script is a real, runnable program -- it produces a JSON
report. These tests exercise both the script's behavior and the
underlying 3 critical-behavior assertions it makes.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_fixtures_have_expected_keys() -> None:
    from discharge_agent.verification.patient_2_fixtures import (
        PATIENT_2_SYNTHETIC_EXTRACTIONS,
    )
    assert isinstance(PATIENT_2_SYNTHETIC_EXTRACTIONS, list)
    assert len(PATIENT_2_SYNTHETIC_EXTRACTIONS) >= 5
    for doc in PATIENT_2_SYNTHETIC_EXTRACTIONS:
        assert "source_filename" in doc
        assert "document_type" in doc


def test_verifier_runs_and_writes_report(tmp_path: Path) -> None:
    """Run the verifier end-to-end. It should exit 0 and write a JSON report."""
    env_overrides = {
        "PYTHONPATH": str(PROJECT_ROOT),
    }
    out_dir = PROJECT_ROOT / "verification_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "critical_behavior_verification.json"
    if report.exists():
        report.unlink()

    result = subprocess.run(
        [sys.executable, "-B", "-m",
         "discharge_agent.verification.verify_critical_behaviors"],
        cwd=str(PROJECT_ROOT),
        env={**__import__("os").environ, **env_overrides},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, f"verifier exited {result.returncode}\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
    assert report.exists()
    payload = json.loads(report.read_text())
    assert payload["exit_code"] == 0
    assert payload["failures"] == []
    behaviors = payload["behaviors"]
    # All three must fire
    assert behaviors["a_culture_vs_diagnosis"]["fired"] is True
    assert behaviors["b_missing_ayurvedic_admission_meds"]["fired"] is True
    assert behaviors["c_discharge_date_conflict"]["fired"] is True


def test_discharge_date_conflict_value_pair() -> None:
    from discharge_agent.verification.patient_2_fixtures import PATIENT_2_SYNTHETIC_EXTRACTIONS
    from discharge_agent.tools.merger import merge_extractions
    data, conflicts = merge_extractions(PATIENT_2_SYNTHETIC_EXTRACTIONS)
    date_conflict = next((c for c in conflicts if c.field == "discharge_date"), None)
    assert date_conflict is not None
    assert date_conflict.value_a == "02/03/2026"
    assert date_conflict.value_b == "03/03/2026"


def test_culture_vs_diagnosis_conflict_emitted_by_merger() -> None:
    from discharge_agent.verification.patient_2_fixtures import PATIENT_2_SYNTHETIC_EXTRACTIONS
    from discharge_agent.tools.merger import merge_extractions
    _data, conflicts = merge_extractions(PATIENT_2_SYNTHETIC_EXTRACTIONS)
    dx_conflict = next((c for c in conflicts if c.field == "diagnosis"), None)
    assert dx_conflict is not None
    assert "Pyelonephritis" in dx_conflict.value_a or "Pyelonephritis" in dx_conflict.value_b


def test_ayurvedic_warning_fires_with_empty_admission() -> None:
    from discharge_agent.models.clinical_data import Medication
    from discharge_agent.tools.med_reconciler import MedReconcilerTool
    tool = MedReconcilerTool()
    result = tool.reconcile(
        admission_meds=[],
        inpatient_meds=[],
        discharge_meds=[
            Medication(
                name="Metformin", dose="500 mg", route="PO", frequency="BD",
                duration=None, indication="T2DM",
                source_document="discharge.pdf",
            )
        ],
    )
    flags = [f for f in result.flags_raised if f.field == "admission_medications"]
    assert len(flags) == 1
    assert flags[0].severity == "warning"

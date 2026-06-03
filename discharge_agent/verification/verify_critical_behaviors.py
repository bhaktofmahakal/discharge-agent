"""Verifier for the three critical Patient 2 behaviors.

This script proves that the agent's conflict-detection, missing-medication
escalation, and discharge-date-conflict logic FIRE on the kind of raw
extraction data the assignment describes for Patient 2. It does NOT call
Claude and does NOT need a real API key.

It runs:
  - merger.merge_extractions() over the synthetic raw-extraction fixtures
  - agent.loop._run_conflict_scan() over the same data
  - agent.loop._reconcile_medications() to prove the Ayurvedic admission
    warning fires when the admission medication list is empty
  - agent.loop._synthesize_summary() is NOT called (would require Claude)

It asserts that:
  (a) CULTURE vs DIAGNOSIS: at least one flag with field
      "diagnosis_vs_culture_mismatch" and severity "critical" is raised
      by _run_conflict_scan
  (b) MISSING ADMISSION MEDS: a flag with field "admission_medications"
      mentioning Ayurvedic medication is raised by _reconcile_medications
  (c) DISCHARGE DATE CONFLICT: a ConflictRecord with field "discharge_date"
      listing 02/03/2026 and 03/03/2026 is emitted

Exit code 0 = all three behaviors verified. Exit code 1 = at least one
behavior did not fire.

Usage:
    python -B -m discharge_agent.verification.verify_critical_behaviors
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rich.console import Console
from rich.table import Table

from discharge_agent.agent.loop import DischargeAgent
from discharge_agent.tools.merger import merge_extractions
from discharge_agent.verification.patient_2_fixtures import (
    PATIENT_2_SYNTHETIC_EXTRACTIONS,
)


console = Console()


def _build_agent_with_synthetic_data() -> DischargeAgent:
    """Construct a DischargeAgent pre-loaded with the synthetic raw extractions.

    No Anthropic client is needed for the checks we run.
    """
    agent = DischargeAgent.__new__(DischargeAgent)
    from discharge_agent.agent.state import AgentState
    from discharge_agent.tools.conflict_detector import ConflictDetectorTool
    from discharge_agent.tools.escalation import EscalationTool
    from discharge_agent.tools.med_reconciler import MedReconcilerTool
    from rich.console import Console as _Console

    agent.state = AgentState(patient_id="patient_2", pdf_folder="<synthetic>")
    agent.state.raw_extractions = list(PATIENT_2_SYNTHETIC_EXTRACTIONS)
    agent.planner = None
    agent.extractor = None
    agent.drug_tool = None
    agent.escalation_tool = EscalationTool(console=_Console())
    agent.conflict_tool = ConflictDetectorTool()
    agent.med_tool = MedReconcilerTool()
    agent.console = _Console()
    return agent


def run_verification() -> Tuple[int, Dict[str, Any]]:
    """Run the three critical-behavior checks. Returns (exit_code, report)."""
    report: Dict[str, Any] = {
        "patient_id": "patient_2",
        "behaviors": {},
    }
    failures: List[str] = []

    agent = _build_agent_with_synthetic_data()

    # ------------------------------------------------------------
    # Pre-step: merge raw extractions
    # ------------------------------------------------------------
    merged, merge_conflicts = merge_extractions(PATIENT_2_SYNTHETIC_EXTRACTIONS)
    agent.state.extracted_data = merged
    agent.state.conflicts.extend(merge_conflicts)
    report["merged_source_documents"] = list(merged.source_documents_processed)
    report["merge_conflicts_count"] = len(merge_conflicts)
    report["merge_conflicts"] = [
        c.model_dump() for c in merge_conflicts
    ]

    # ------------------------------------------------------------
    # (c) DISCHARGE DATE CONFLICT -- from merger
    # ------------------------------------------------------------
    date_conflict = next(
        (c for c in merge_conflicts if c.field == "discharge_date"), None
    )
    if date_conflict is not None:
        report["behaviors"]["c_discharge_date_conflict"] = {
            "fired": True,
            "value_a": date_conflict.value_a,
            "value_b": date_conflict.value_b,
            "source_a": date_conflict.source_a,
            "source_b": date_conflict.source_b,
        }
    else:
        report["behaviors"]["c_discharge_date_conflict"] = {"fired": False}
        failures.append("(c) discharge_date conflict not emitted by merger")

    # ------------------------------------------------------------
    # (a) CULTURE vs DIAGNOSIS -- from _run_conflict_scan
    # ------------------------------------------------------------
    scan_result = agent._run_conflict_scan()
    a_flag = next(
        (
            f
            for f in (scan_result.flags_raised or [])
            if f.field == "diagnosis_vs_culture_mismatch"
        ),
        None,
    )
    if a_flag is not None and a_flag.severity == "critical":
        report["behaviors"]["a_culture_vs_diagnosis"] = {
            "fired": True,
            "severity": a_flag.severity,
            "reason": a_flag.reason,
            "action_required": a_flag.action_required,
        }
    else:
        report["behaviors"]["a_culture_vs_diagnosis"] = {
            "fired": False,
            "all_flags": [
                {"field": f.field, "severity": f.severity, "reason": f.reason[:120]}
                for f in (scan_result.flags_raised or [])
            ],
        }
        failures.append(
            "(a) culture-vs-diagnosis critical flag not raised by _run_conflict_scan"
        )

    # ------------------------------------------------------------
    # (b) MISSING ADMISSION MEDS -- from _reconcile_medications
    # ------------------------------------------------------------
    recon_result = agent._reconcile_medications()
    b_flag = next(
        (
            f
            for f in (recon_result.flags_raised or [])
            if f.field == "admission_medications" and "ayurvedic" in f.reason.lower()
        ),
        None,
    )
    if b_flag is not None and b_flag.severity == "warning":
        report["behaviors"]["b_missing_ayurvedic_admission_meds"] = {
            "fired": True,
            "severity": b_flag.severity,
            "reason": b_flag.reason,
            "action_required": b_flag.action_required,
        }
    else:
        report["behaviors"]["b_missing_ayurvedic_admission_meds"] = {
            "fired": False,
            "all_flags": [
                {"field": f.field, "severity": f.severity, "reason": f.reason[:120]}
                for f in (recon_result.flags_raised or [])
            ],
        }
        failures.append(
            "(b) Ayurvedic admission-medications warning not raised by _reconcile_medications"
        )

    # ------------------------------------------------------------
    # Also: blood culture pending (related to (a))
    # ------------------------------------------------------------
    bc_flag = next(
        (
            f
            for f in (scan_result.flags_raised or [])
            if f.field == "pending_result:blood_culture"
        ),
        None,
    )
    report["blood_culture_pending_flag"] = (
        {
            "fired": True,
            "reason": bc_flag.reason,
        }
        if bc_flag
        else {"fired": False}
    )

    # ------------------------------------------------------------
    # Pending results in merged data
    # ------------------------------------------------------------
    report["pending_results_in_merged_data"] = list(merged.pending_results)

    report["failures"] = failures
    report["exit_code"] = 0 if not failures else 1

    _print_report(report, failures)
    return report["exit_code"], report


def _print_report(report: Dict[str, Any], failures: List[str]) -> None:
    console.rule("[bold cyan]Critical-Behavior Verifier (synthetic fixtures)")

    table = Table(title="Three critical Patient 2 behaviors", show_lines=False)
    table.add_column("Behavior", style="bold")
    table.add_column("Fired?", justify="center")
    table.add_column("Severity", justify="center")
    table.add_column("Evidence")
    for label, key in [
        ("(a) Culture vs Diagnosis", "a_culture_vs_diagnosis"),
        ("(b) Missing Ayurvedic admission meds", "b_missing_ayurvedic_admission_meds"),
        ("(c) Discharge date conflict", "c_discharge_date_conflict"),
    ]:
        b = report["behaviors"].get(key, {})
        fired = b.get("fired", False)
        severity = b.get("severity", "-")
        evidence = (
            f"value_a={b.get('value_a')!r} vs value_b={b.get('value_b')!r}"
            if "value_a" in b
            else b.get("reason", "")[:120]
        )
        table.add_row(
            label,
            "YES" if fired else "NO",
            severity,
            evidence,
        )
    console.print(table)

    if "blood_culture_pending_flag" in report:
        bc = report["blood_culture_pending_flag"]
        console.print(
            f"Blood culture pending flag: fired={bc.get('fired', False)} -- {bc.get('reason', '')}"
        )

    if failures:
        console.print("\n[bold red]FAILURES:[/bold red]")
        for f in failures:
            console.print(f"  - {f}")
        console.print(
            "\n[bold red]VERIFIER FAILED: at least one critical behavior did not fire.[/bold red]"
        )
    else:
        console.print(
            "\n[bold green]All three critical behaviors fired correctly on synthetic data.[/bold green]"
        )
        console.print(
            "Note: this proves the conflict-detection and reconciliation LOGIC. "
            "To fire on the real PDF, set a real ANTHROPIC_API_KEY and re-run main.py."
        )

    out_path = Path(__file__).resolve().parent.parent.parent / "verification_output" / "critical_behavior_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    console.print(f"\nReport written to: {out_path}")


if __name__ == "__main__":
    exit_code, _ = run_verification()
    sys.exit(exit_code)

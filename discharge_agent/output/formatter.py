"""Format DischargeSummary drafts as Markdown and JSON, persist to disk."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from discharge_agent.models.discharge_summary import DischargeSummary


_SEVERITY_RANK = {"critical": 0, "warning": 1, "info": 2}
_SEVERITY_ICON = {"critical": "\U0001F534", "warning": "\U0001F7E1", "info": "\U0001F535"}


class DischargeSummaryFormatter:
    SECTION_HEADERS = {
        "patient_demographics": "1. Patient Demographics",
        "admission_discharge_dates": "2. Admission & Discharge Dates",
        "principal_diagnosis": "3. Principal Diagnosis",
        "secondary_diagnoses": "4. Secondary Diagnoses",
        "hospital_course": "5. Hospital Course",
        "procedures": "6. Procedures Performed",
        "discharge_medications": "7. Discharge Medications",
        "allergies": "8. Allergies",
        "follow_up_instructions": "9. Follow-Up Instructions",
        "pending_results": "10. Pending Results",
        "discharge_condition": "11. Discharge Condition",
    }

    def format_as_markdown(self, summary: DischargeSummary, patient_id: str) -> str:
        lines = []
        lines.append("# DISCHARGE SUMMARY DRAFT")
        lines.append(f"## {summary.disclaimer}")
        lines.append("")
        lines.append(f"**Patient ID:** {patient_id}")
        lines.append(f"**Generated:** {summary.generated_at or 'not set'}")
        lines.append(f"**Agent Steps:** {summary.agent_steps_taken}")
        if summary.source_documents:
            lines.append(f"**Source Documents:** {', '.join(summary.source_documents)}")
        lines.append("")

        for field, header in self.SECTION_HEADERS.items():
            section = getattr(summary, field)
            lines.append(f"### {header}")
            lines.append("")
            lines.append(section.content or "[MISSING \u2014 requires clinician input]")
            if not section.is_complete:
                for mf in section.missing_fields or []:
                    lines.append(f"> \U0001F532 **Missing:** {mf}")
            for f in section.flags or []:
                lines.append(f"> **Note:** {f}")
            lines.append("")

        lines.append("### 12. Medication Reconciliation")
        lines.append("")
        if not summary.medication_reconciliation:
            lines.append("_No medications to reconcile._")
            lines.append("")
        else:
            lines.append("| Medication | Change | Reason | Review Required |")
            lines.append("|---|---|---|---|")
            for item in summary.medication_reconciliation:
                review = "\u2705 YES \u2014 needs clinician review" if item.flag_for_review else "\u2014"
                reason = item.documented_reason or "[MISSING]"
                lines.append(
                    f"| {item.medication_name} | {item.change_type} | {reason} | {review} |"
                )
            lines.append("")

        if summary.conflicts_detected:
            lines.append("### \u26a0  Conflicts Detected")
            lines.append("")
            for c in summary.conflicts_detected:
                lines.append(
                    f"- **{c.field}**: `{c.value_a}` (from {c.source_a}) "
                    f"vs `{c.value_b}` (from {c.source_b})"
                )
            lines.append("")

        if summary.flags:
            lines.append("### \U0001F6A8 Clinical Flags Requiring Attention")
            lines.append("")
            for flag in sorted(
                summary.flags,
                key=lambda f: (_SEVERITY_RANK.get(f.severity, 99), f.field),
            ):
                icon = _SEVERITY_ICON.get(flag.severity, "\u2022")
                lines.append(
                    f"- {icon} **{flag.field}** ({flag.severity.upper()}): {flag.reason}"
                )
                lines.append(f"  - *Action required:* {flag.action_required}")
            lines.append("")

        return "\n".join(lines)

    def save(
        self,
        summary: DischargeSummary,
        patient_id: str,
        output_dir: str,
    ) -> Tuple[Path, Path]:
        os.makedirs(output_dir, exist_ok=True)
        md_path = Path(output_dir) / f"{patient_id}_discharge_summary.md"
        json_path = Path(output_dir) / f"{patient_id}_discharge_summary.json"
        md_path.write_text(
            self.format_as_markdown(summary, patient_id), encoding="utf-8"
        )
        json_path.write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        return md_path, json_path


def write_discharge_summary_markdown(
    summary: DischargeSummary, output_path: Path
) -> None:
    """Backwards-compatible free function for callers that don't use the class."""
    formatter = DischargeSummaryFormatter()
    patient_id = "patient"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        formatter.format_as_markdown(summary, patient_id), encoding="utf-8"
    )


def write_discharge_summary_json(
    summary: DischargeSummary, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def write_trace_json(trace, output_path: Path) -> None:
    import json
    from datetime import datetime

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_steps": len(trace or []),
        "generated_at": datetime.utcnow().isoformat(),
        "steps": list(trace or []),
    }
    output_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_trace_markdown(trace, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Agent Step Trace", ""]
    if not trace:
        lines.append("_(no steps recorded)_")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return
    for entry in trace:
        lines.append(
            f"## Step {entry.get('step', '?')}: `{entry.get('tool_or_action', 'unknown')}`"
        )
        lines.append(f"- **Timestamp:** {entry.get('timestamp', '')}")
        lines.append(f"- **Reasoning:** {entry.get('reasoning', '')}")
        lines.append(f"- **Result:** {entry.get('result', '')}")
        lines.append(f"- **Next decision:** {entry.get('next_decision', '')}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")

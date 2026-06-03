"""Rule-based clinical conflict detection tool."""

from __future__ import annotations

from typing import Dict, List, Tuple

from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    Flag,
)
from discharge_agent.output.trace import trace_emitter
from discharge_agent.tools import ToolResult


class ConflictDetectorTool:
    """Detect explicit conflicts and raise clinician-review flags."""

    tool_name = "ConflictDetectorTool"

    def detect_conflict(
        self,
        field: str,
        value_a: str,
        source_a: str,
        value_b: str,
        source_b: str,
    ) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "detect_conflict",
            {
                "field": field,
                "value_a": value_a,
                "source_a": source_a,
                "value_b": value_b,
                "source_b": source_b,
            },
        )

        try:
            conflict = ConflictRecord(
                field=field,
                value_a=value_a,
                source_a=source_a,
                value_b=value_b,
                source_b=source_b,
            )
            description = (
                f"Conflict in '{field}': '{value_a}' (from {source_a}) vs "
                f"'{value_b}' (from {source_b})"
            )
            flag = Flag(
                field=field,
                severity="warning",
                reason=description,
                action_required="Clinician must resolve before finalization",
            )
            result = ToolResult(success=True, data=conflict, flags_raised=[flag])
        except Exception as exc:
            result = ToolResult(success=False, data=None, error=str(exc))

        trace_emitter.log_tool_result(
            self.tool_name,
            "detect_conflict",
            result.success,
            result.data,
            result.error,
        )
        return result

    def scan_for_conflicts(self, extracted_data: ExtractedPatientData) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "scan_for_conflicts",
            {"source_documents": extracted_data.source_documents_processed},
        )

        try:
            conflicts: List[ConflictRecord] = []
            flags: List[Flag] = []

            diagnosis_flag = self._check_diagnosis_difference(extracted_data)
            if diagnosis_flag is not None:
                flags.append(diagnosis_flag)

            lab_conflicts = self._check_lab_conflicts(extracted_data)
            for conflict_result in lab_conflicts:
                if conflict_result.success:
                    conflicts.append(conflict_result.data)
                    flags.extend(conflict_result.flags_raised)

            result = ToolResult(success=True, data=conflicts, flags_raised=flags)
        except Exception as exc:
            result = ToolResult(success=False, data=[], error=str(exc))

        trace_emitter.log_tool_result(
            self.tool_name,
            "scan_for_conflicts",
            result.success,
            result.data,
            result.error,
        )
        return result

    @staticmethod
    def _check_diagnosis_difference(
        extracted_data: ExtractedPatientData,
    ) -> Flag | None:
        provisional = extracted_data.provisional_diagnosis
        final = extracted_data.final_diagnosis
        if provisional and final and provisional.strip().lower() != final.strip().lower():
            return Flag(
                field="diagnosis",
                severity="warning",
                reason=(
                    "Final diagnosis differs from provisional diagnosis: "
                    f"'{provisional}' vs '{final}'. This may be expected but requires review."
                ),
                action_required="Clinician must verify diagnosis evolution before finalization",
            )
        return None

    def _check_lab_conflicts(
        self, extracted_data: ExtractedPatientData
    ) -> List[ToolResult]:
        seen: Dict[Tuple[str, str | None], Tuple[str, str]] = {}
        conflicts: List[ToolResult] = []

        for lab in extracted_data.lab_results:
            key = (lab.test_name.strip().lower(), lab.date)
            value = lab.value.strip()
            source = lab.source_document

            if key in seen:
                previous_value, previous_source = seen[key]
                if previous_value != value:
                    conflicts.append(
                        self.detect_conflict(
                            field=f"lab_result:{lab.test_name}",
                            value_a=previous_value,
                            source_a=previous_source,
                            value_b=value,
                            source_b=source,
                        )
                    )
            else:
                seen[key] = (value, source)

        return conflicts


if __name__ == "__main__":
    from discharge_agent.models.clinical_data import LabResult

    tool = ConflictDetectorTool()
    print(tool.detect_conflict("discharge_date", "02/03/2026", "doctor note", "03/03/2026", "nursing note"))
    sample = ExtractedPatientData(
        provisional_diagnosis="DKA",
        final_diagnosis="B/L Pyelonephritis",
        lab_results=[
            LabResult(
                test_name="Creatinine",
                value="1.0",
                unit="mg/dL",
                reference_range=None,
                date="26/02/2026",
                status="final",
                source_document="lab_a.pdf",
            ),
            LabResult(
                test_name="Creatinine",
                value="1.4",
                unit="mg/dL",
                reference_range=None,
                date="26/02/2026",
                status="final",
                source_document="lab_b.pdf",
            ),
        ],
    )
    print(tool.scan_for_conflicts(sample))

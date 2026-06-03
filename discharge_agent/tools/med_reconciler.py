"""Medication reconciliation tool."""

from __future__ import annotations

from typing import Dict, List

from discharge_agent.models.clinical_data import Flag, MedReconciliationItem, Medication
from discharge_agent.output.trace import trace_emitter
from discharge_agent.tools import ToolResult


class MedReconcilerTool:
    """Rule-based admission-to-discharge medication reconciliation."""

    tool_name = "MedReconcilerTool"

    def reconcile(
        self,
        admission_meds: List[Medication],
        inpatient_meds: List[Medication],
        discharge_meds: List[Medication],
    ) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "reconcile",
            {
                "admission_meds": [med.model_dump() for med in admission_meds],
                "inpatient_meds": [med.model_dump() for med in inpatient_meds],
                "discharge_meds": [med.model_dump() for med in discharge_meds],
            },
        )

        try:
            admission_by_name = self._index_by_name(admission_meds)
            discharge_by_name = self._index_by_name(discharge_meds)

            items: List[MedReconciliationItem] = []
            flags: List[Flag] = []

            admission_sources_unknown = not admission_meds or all(
                self._is_unknown_source(med.source_document) for med in admission_meds
            )
            if admission_sources_unknown:
                flags.append(
                    Flag(
                        field="admission_medications",
                        severity="warning",
                        reason="No admission medication list found. Reconciliation incomplete.",
                        action_required=(
                            "Clinician must manually review all pre-admission medications."
                        ),
                    )
                )

            for med_name, discharge_med in discharge_by_name.items():
                admission_med = admission_by_name.get(med_name)
                if admission_med is None:
                    flag_for_review = not bool(discharge_med.indication)
                    item = MedReconciliationItem(
                        medication_name=discharge_med.name,
                        change_type="new",
                        admission_entry=None,
                        discharge_entry=discharge_med,
                        documented_reason=discharge_med.indication,
                        flag_for_review=flag_for_review,
                        flag_reason=(
                            "New discharge medication without documented indication"
                            if flag_for_review
                            else None
                        ),
                    )
                elif self._dose_or_route_changed(admission_med, discharge_med):
                    item = MedReconciliationItem(
                        medication_name=discharge_med.name,
                        change_type="dose_changed",
                        admission_entry=admission_med,
                        discharge_entry=discharge_med,
                        documented_reason=discharge_med.indication,
                        flag_for_review=False,
                        flag_reason=None,
                    )
                else:
                    item = MedReconciliationItem(
                        medication_name=discharge_med.name,
                        change_type="unchanged",
                        admission_entry=admission_med,
                        discharge_entry=discharge_med,
                        documented_reason=discharge_med.indication,
                        flag_for_review=False,
                        flag_reason=None,
                    )

                if item.flag_for_review:
                    flags.append(self._flag_for_item(item))
                items.append(item)

            for med_name, admission_med in admission_by_name.items():
                if med_name in discharge_by_name:
                    continue

                documented_reason = self._find_stop_reason(admission_med, inpatient_meds)
                flag_for_review = documented_reason is None
                item = MedReconciliationItem(
                    medication_name=admission_med.name,
                    change_type="stopped",
                    admission_entry=admission_med,
                    discharge_entry=None,
                    documented_reason=documented_reason,
                    flag_for_review=flag_for_review,
                    flag_reason=(
                        "Admission medication absent from discharge list without documented reason"
                        if flag_for_review
                        else None
                    ),
                )
                if item.flag_for_review:
                    flags.append(self._flag_for_item(item))
                items.append(item)

            result = ToolResult(success=True, data=items, flags_raised=flags)
        except Exception as exc:
            result = ToolResult(success=False, data=[], error=str(exc))

        trace_emitter.log_tool_result(
            self.tool_name,
            "reconcile",
            result.success,
            result.data,
            result.error,
        )
        return result

    @staticmethod
    def _normalize_name(name: str) -> str:
        return " ".join(str(name).lower().strip().split())

    def _index_by_name(self, medications: List[Medication]) -> Dict[str, Medication]:
        return {self._normalize_name(med.name): med for med in medications}

    @staticmethod
    def _normalize_optional(value: str | None) -> str:
        return " ".join((value or "").lower().strip().split())

    def _dose_or_route_changed(
        self, admission_med: Medication, discharge_med: Medication
    ) -> bool:
        return (
            self._normalize_optional(admission_med.dose)
            != self._normalize_optional(discharge_med.dose)
            or self._normalize_optional(admission_med.route)
            != self._normalize_optional(discharge_med.route)
        )

    @staticmethod
    def _is_unknown_source(source_document: str) -> bool:
        return source_document.strip().lower() in {"", "unknown", "unknown source"}

    def _find_stop_reason(
        self, admission_med: Medication, inpatient_meds: List[Medication]
    ) -> str | None:
        normalized_name = self._normalize_name(admission_med.name)
        for inpatient_med in inpatient_meds:
            if self._normalize_name(inpatient_med.name) == normalized_name:
                return inpatient_med.indication
        return None

    @staticmethod
    def _flag_for_item(item: MedReconciliationItem) -> Flag:
        return Flag(
            field=f"medication_reconciliation:{item.medication_name}",
            severity="warning",
            reason=item.flag_reason or "Medication reconciliation item requires review",
            action_required="Clinician must verify medication reconciliation before finalization",
        )


if __name__ == "__main__":
    tool = MedReconcilerTool()
    admission = [
        Medication(
            name="Metformin",
            dose="500 mg",
            route="PO",
            frequency="BD",
            duration=None,
            indication="T2DM",
            source_document="admission.pdf",
        )
    ]
    discharge = [
        Medication(
            name="Metformin",
            dose="1000 mg",
            route="PO",
            frequency="BD",
            duration=None,
            indication="T2DM",
            source_document="discharge.pdf",
        ),
        Medication(
            name="Lantus",
            dose="10 units",
            route="SC",
            frequency="HS",
            duration=None,
            indication=None,
            source_document="discharge.pdf",
        ),
    ]
    print(tool.reconcile(admission, [], discharge))

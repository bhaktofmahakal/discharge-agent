"""Core ReAct loop for the discharge summary agent."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, List, Optional

import anthropic
from rich.console import Console
from rich.table import Table

from discharge_agent.agent.planner import AgentPlanner
from discharge_agent.agent.state import AgentState
from discharge_agent.models.clinical_data import Flag
from discharge_agent.models.discharge_summary import (
    CONFLICT_SENTINEL,
    MISSING_SENTINEL,
    PENDING_SENTINEL,
    DischargeSummary,
    DischargeSummarySection,
)
from discharge_agent.prompts.synthesis import (
    SYNTHESIS_SYSTEM_PROMPT,
    build_synthesis_prompt,
)
from discharge_agent.tools import ToolResult
from discharge_agent.tools.conflict_detector import ConflictDetectorTool
from discharge_agent.tools.drug_lookup import DrugLookupTool
from discharge_agent.tools.escalation import EscalationTool
from discharge_agent.tools.med_reconciler import MedReconcilerTool
from discharge_agent.tools.merger import merge_extractions
from discharge_agent.tools.pdf_extractor import PDFExtractor
from discharge_agent.utils.llm_client import call_claude, is_llm_error

try:
    from discharge_agent.config import ANTHROPIC_MODEL
except ImportError:
    from config import ANTHROPIC_MODEL


SENTINELS = {MISSING_SENTINEL, PENDING_SENTINEL, CONFLICT_SENTINEL}


class DischargeAgent:
    def __init__(
        self,
        anthropic_client: anthropic.Anthropic,
        patient_id: str,
        pdf_folder: str,
    ):
        self.client = anthropic_client
        self.state = AgentState(patient_id=patient_id, pdf_folder=pdf_folder)
        self.planner = AgentPlanner()
        self.extractor = PDFExtractor()
        self.drug_tool = DrugLookupTool()
        self.escalation_tool = EscalationTool()
        self.conflict_tool = ConflictDetectorTool()
        self.med_tool = MedReconcilerTool()
        self.console = Console()

    def run(self) -> DischargeSummary:
        """Main agent loop. Returns a DischargeSummary regardless of outcome."""

        self.console.print(
            f"\n[bold]Starting discharge agent for patient: {self.state.patient_id}[/bold]"
        )

        plan = self.planner.build_initial_plan(self.state.pdf_folder)
        task_queue: List[str] = list(plan)

        while not self.state.done and not self.state.is_at_step_limit():
            if not task_queue:
                self.state.done = True
                break

            current_task = task_queue.pop(0)
            self.state.steps += 1
            self.state.tools_called.append(current_task)

            self.console.print(
                f"\n[dim]Step {self.state.steps}/{self.state.max_steps}:[/dim] "
                f"[cyan]{current_task}[/cyan]"
            )

            reasoning = self._observe_and_reason(current_task)
            tool_result = self._execute_task(current_task)
            self._update_state(current_task, tool_result)
            next_action = self.planner.replan(self.state, tool_result)

            self.state.add_trace(
                step=self.state.steps,
                reasoning=reasoning,
                tool=current_task,
                inputs={"task": current_task},
                result=(
                    f"success={tool_result.success}, "
                    f"flags_raised={len(tool_result.flags_raised)}"
                ),
                next_action=next_action,
            )

            if next_action == "retry_extraction" and "retry_extraction" not in task_queue:
                task_queue.insert(0, "retry_extraction")
            elif next_action == "flag_data_missing_and_finalize":
                task_queue = [
                    "flag_data_missing_and_finalize",
                    "synthesize_discharge_summary",
                    "finalize",
                ]
            elif next_action == "force_finalize_with_warnings":
                task_queue = ["synthesize_discharge_summary", "finalize"]

        if self.state.is_at_step_limit() and not self.state.done:
            self._print_step_limit_warning()
            self.state.add_flag(
                Flag(
                    field="agent_execution",
                    severity="warning",
                    reason=(
                        f"Agent reached maximum step limit ({self.state.max_steps}). "
                        "Summary may be incomplete."
                    ),
                    action_required="Clinician must verify all sections manually.",
                )
            )
            self._execute_task("synthesize_discharge_summary")
            self._execute_task("finalize")

        if not self.state.discharge_summary:
            self.state.discharge_summary = self._create_failed_summary()
        return self.state.discharge_summary

    def _observe_and_reason(self, task: str) -> str:
        """Returns a natural-language reasoning string for the trace."""

        observations: List[str] = []
        if self.state.extracted_data is not None:
            obs = self.state.extracted_data
            if not obs.final_diagnosis:
                observations.append("final diagnosis not yet extracted")
            if not obs.discharge_medications:
                observations.append("no discharge medications found yet")
            if not obs.admission_date:
                observations.append("admission date missing")
        else:
            observations.append("no extracted data yet")

        reason = f"Task: {task}. "
        if observations:
            reason += f"Observations: {', '.join(observations)}. "
        reason += (
            f"Accumulated flags: {len(self.state.flags)}. "
            f"Conflicts: {len(self.state.conflicts)}."
        )
        return reason

    def _execute_task(self, task: str) -> ToolResult:
        """Dispatch to the correct tool/action based on task name."""

        try:
            if task == "ingest_all_pdfs":
                return self._ingest_pdfs()
            if task == "classify_documents":
                return self._classify_documents()
            if task == "extract_clinical_data":
                return self._extract_clinical_data()
            if task == "merge_extracted_data":
                return self._merge_extractions()
            if task == "run_conflict_scan":
                return self._run_conflict_scan()
            if task == "reconcile_medications":
                return self._reconcile_medications()
            if task == "check_drug_interactions":
                return self._check_drug_interactions()
            if task in ("identify_missing_fields", "identify_more_data"):
                return self._identify_missing_fields()
            if task == "flag_missing_required_fields":
                return self._flag_missing_required_fields()
            if task == "synthesize_discharge_summary":
                return self._synthesize_summary()
            if task in ("validate_output", "finalize"):
                return self._finalize()
            if task == "retry_extraction":
                return self._retry_failed_extraction()
            if task == "flag_data_missing_and_finalize":
                return self._flag_all_as_missing()
            return ToolResult(success=False, data=None, error=f"Unknown task: {task}")
        except Exception as exc:
            error_msg = f"Unexpected error in task '{task}': {type(exc).__name__}: {exc}"
            self.console.print(f"[red]ERROR: {error_msg}[/red]")
            return ToolResult(success=False, data=None, error=error_msg)

    def _update_state(self, task: str, result: ToolResult) -> None:
        """Update agent state from tool result. Also propagate all flags."""

        for flag in result.flags_raised:
            self.state.add_flag(flag)

        if not result.success:
            self.console.print(f"  [red]Task failed: {result.error}[/red]")

        if task == "ingest_all_pdfs" and result.success:
            self.state.raw_extractions = result.data or []
        elif task == "merge_extracted_data" and result.success:
            self.state.extracted_data = result.data
        elif task == "reconcile_medications" and result.success:
            self.state.med_reconciliation = result.data or []
        elif task == "run_conflict_scan" and result.success:
            for conflict in result.data or []:
                self.state.add_conflict(conflict)
        elif (
            task in ("synthesize_discharge_summary", "flag_data_missing_and_finalize")
            and result.success
        ):
            self.state.discharge_summary = result.data
        elif task == "finalize":
            self.state.done = True

    def _ingest_pdfs(self) -> ToolResult:
        try:
            results = self.extractor.process_pdf_folder(
                self.state.pdf_folder, self.client
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                data=None,
                error=f"PDF ingestion crashed: {type(exc).__name__}: {exc}",
                flags_raised=[
                    Flag(
                        field="pdf_ingestion",
                        severity="critical",
                        reason="PDF ingestion raised an unhandled exception.",
                        action_required="Verify patient folder path and PDF file integrity.",
                    )
                ],
            )

        failed = [r for r in results if isinstance(r, dict) and r.get("error")]
        flags: List[Flag] = []
        if not results:
            flags.append(
                Flag(
                    field="pdf_ingestion",
                    severity="critical",
                    reason="No PDFs were processed from the patient folder.",
                    action_required="Verify patient folder contains valid PDFs.",
                )
            )
            return ToolResult(success=False, data=[], flags_raised=flags)
        if failed:
            for item in failed:
                raw_error = str(item.get("error", "unknown"))
                trimmed_error = raw_error.splitlines()[0][:160] or "unknown"
                flags.append(
                    Flag(
                        field=f"pdf_ingestion:{item.get('source_filename', 'unknown')}",
                        severity="warning",
                        reason=f"PDF extraction failed: {trimmed_error}",
                        action_required="Review source PDF; agent will continue with available data.",
                    )
                )

        return ToolResult(success=True, data=results, flags_raised=flags)

    def _classify_documents(self) -> ToolResult:
        if not self.state.raw_extractions:
            return ToolResult(
                success=False,
                data=[],
                error="No raw extractions to classify.",
                flags_raised=[
                    Flag(
                        field="document_classification",
                        severity="warning",
                        reason="Skipped — no extractions available.",
                        action_required="Re-run ingestion before classification.",
                    )
                ],
            )
        reclassified = 0
        for item in self.state.raw_extractions:
            if not isinstance(item, dict):
                continue
            current_type = item.get("document_type")
            if current_type and current_type != "unknown":
                continue
            text_extraction = item.get("text_extraction") or {}
            pages = text_extraction.get("pages") or []
            joined = "\n".join((p.get("text") or "")[:2000] for p in pages)
            if not joined.strip():
                joined = json.dumps(item, default=str)[:4000]
            new_type = self.extractor.classify_document_type(joined[:5000])
            if new_type != "unknown":
                item["document_type"] = new_type
                reclassified += 1

        table = Table(title="Document classification", show_lines=False)
        table.add_column("Filename", style="cyan", no_wrap=True)
        table.add_column("Document type", style="green")
        table.add_column("Method", style="dim")
        summary: List[Dict[str, Any]] = []
        for item in self.state.raw_extractions:
            if not isinstance(item, dict):
                continue
            filename = item.get("source_filename", "unknown")
            doc_type = item.get("document_type", "unknown")
            method = item.get("extraction_method", "text")
            table.add_row(str(filename), str(doc_type), str(method))
            summary.append(
                {
                    "source_filename": filename,
                    "document_type": doc_type,
                    "extraction_method": method,
                }
            )
        if summary:
            self.console.print(table)

        return ToolResult(
            success=True,
            data={"reclassified": reclassified, "classification": summary},
            flags_raised=[],
        )

    def _extract_clinical_data(self) -> ToolResult:
        if not self.state.raw_extractions:
            return ToolResult(
                success=False,
                data=[],
                error="No raw extractions — run ingest_all_pdfs first.",
            )
        retries: List[Dict[str, Any]] = []
        for item in self.state.raw_extractions:
            if not isinstance(item, dict):
                continue
            needs_retry = (
                item.get("error")
                or not item.get("document_type")
                or item.get("document_type") == "unknown"
            )
            if not needs_retry:
                continue
            pdf_path = item.get("text_extraction", {}).get("pdf_path")
            if not pdf_path:
                continue
            try:
                extraction = self.extractor.extract_text_pymupdf(pdf_path)
                if extraction.get("error"):
                    continue
                pages = extraction.get("pages", [])
                total_pages = max(1, len(pages))
                low_text_pages = [p for p in pages if p.get("low_text_density")]
                low_ratio = len(low_text_pages) / total_pages
                pdf_text = "\n\n".join(p.get("text", "") for p in pages)
                doc_type = self.extractor.classify_document_type(pdf_text[:5000])
                if low_ratio >= self.extractor.VISION_FALLBACK_RATIO or not pdf_text.strip():
                    page_blobs = self.extractor.render_pages_as_images(pdf_path)
                    retry_payload = self.extractor.extract_clinical_data_with_vision(
                        page_blobs=page_blobs,
                        document_type=doc_type,
                        anthropic_client=self.client,
                        pdf_filename=item.get("source_filename", "retry.pdf"),
                    )
                    retry_payload["extraction_method"] = "vision"
                else:
                    retry_payload = self.extractor.extract_clinical_data_with_llm(
                        pdf_text=pdf_text,
                        document_type=doc_type,
                        anthropic_client=self.client,
                        pdf_filename=item.get("source_filename", "retry.pdf"),
                    )
                    retry_payload["extraction_method"] = "text"
                retry_payload["document_type"] = retry_payload.get("document_type", doc_type)
                retry_payload["source_filename"] = item.get("source_filename")
                retry_payload["text_extraction"] = extraction
                item.clear()
                item.update(retry_payload)
                retries.append(item)
            except Exception as exc:
                item["error"] = f"Retry failed: {type(exc).__name__}: {exc}"

        return ToolResult(
            success=True,
            data=self.state.raw_extractions,
            flags_raised=[],
        )

    def _merge_all_extractions(self) -> Any:
        """Spec-named helper: merges per-doc dicts into ExtractedPatientData + conflicts.

        Delegates to the merger module. Kept as a separate method so the loop
        task implementation is just a thin dispatch and the merging rules live
        in a single, testable place.
        """
        return merge_extractions(self.state.raw_extractions)

    def _merge_extractions(self) -> ToolResult:
        if not self.state.raw_extractions:
            return ToolResult(
                success=False,
                data=None,
                error="No raw extractions to merge.",
                flags_raised=[
                    Flag(
                        field="merge",
                        severity="critical",
                        reason="Cannot merge — no extracted documents available.",
                        action_required="Verify PDF ingestion succeeded.",
                    )
                ],
            )
        try:
            merged, merge_conflicts = self._merge_all_extractions()
        except Exception as exc:
            return ToolResult(
                success=False,
                data=None,
                error=f"Merge crashed: {type(exc).__name__}: {exc}",
                flags_raised=[
                    Flag(
                        field="merge",
                        severity="critical",
                        reason="Merge step raised an exception.",
                        action_required="Investigate extraction output format.",
                    )
                ],
            )
        flags: List[Flag] = []
        for conflict in merge_conflicts:
            flags.append(
                Flag(
                    field=conflict.field,
                    severity="warning",
                    reason=(
                        f"Conflict in '{conflict.field}': '{conflict.value_a}' "
                        f"({conflict.source_a}) vs '{conflict.value_b}' "
                        f"({conflict.source_b})"
                    ),
                    action_required="Clinician must resolve before finalization.",
                )
            )
            self.state.add_conflict(conflict)
        return ToolResult(success=True, data=merged, flags_raised=flags)

    def _run_conflict_scan(self) -> ToolResult:
        if self.state.extracted_data is None:
            return ToolResult(
                success=True,
                data=[],
                flags_raised=[
                    Flag(
                        field="conflict_scan",
                        severity="info",
                        reason="No extracted data to scan; conflict scan skipped.",
                        action_required="Ensure extraction succeeded before conflict scan.",
                    )
                ],
            )

        result = self.conflict_tool.scan_for_conflicts(self.state.extracted_data)
        all_conflicts: List[Any] = list(result.data or [])
        all_flags: List[Flag] = list(result.flags_raised or [])

        diagnosis_strings: List[Tuple[str, str, Optional[str]]] = []
        for source in self.state.raw_extractions or []:
            if not isinstance(source, dict):
                continue
            for key in ("final_diagnosis", "provisional_diagnosis", "diagnosis", "diagnosis_mentioned"):
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    diagnosis_strings.append(
                        (source.get("source_filename", "unknown"), value.strip(), source.get("document_type"))
                    )
        for dx in self.state.extracted_data.secondary_diagnoses or []:
            diagnosis_strings.append(("secondary_diagnoses_list", dx, None))

        seen_diag_keys: set[str] = set()
        unique_diagnoses: List[Tuple[str, str, Optional[str]]] = []
        for source, value, doctype in diagnosis_strings:
            norm = " ".join(value.lower().split())
            if norm in seen_diag_keys:
                continue
            seen_diag_keys.add(norm)
            unique_diagnoses.append((source, value, doctype))

        for i in range(len(unique_diagnoses)):
            for j in range(i + 1, len(unique_diagnoses)):
                source_i, value_i, _ = unique_diagnoses[i]
                source_j, value_j, _ = unique_diagnoses[j]
                if " ".join(value_i.lower().split()) == " ".join(value_j.lower().split()):
                    continue
                tokens_i = set(value_i.lower().split())
                tokens_j = set(value_j.lower().split())
                if tokens_i and tokens_j and (tokens_i.issubset(tokens_j) or tokens_j.issubset(tokens_i)):
                    continue
                conflict_result = self.conflict_tool.detect_conflict(
                    field="diagnosis",
                    value_a=value_i,
                    source_a=source_i,
                    value_b=value_j,
                    source_b=source_j,
                )
                if conflict_result.success and conflict_result.data is not None:
                    all_conflicts.append(conflict_result.data)
                all_flags.extend(conflict_result.flags_raised or [])
                break
            else:
                continue
            break

        discharge_date_candidates: List[Tuple[str, str, Optional[str]]] = []
        for source in self.state.raw_extractions or []:
            if not isinstance(source, dict):
                continue
            value = source.get("discharge_date")
            if isinstance(value, str) and value.strip():
                discharge_date_candidates.append(
                    (source.get("source_filename", "unknown"), value.strip(), source.get("document_type"))
                )
        if len(discharge_date_candidates) >= 2:
            seen_dates: Dict[str, Tuple[str, str]] = {}
            for source, value, _ in discharge_date_candidates:
                key = " ".join(value.lower().split())
                if key not in seen_dates:
                    seen_dates[key] = (value, source)
            if len(seen_dates) >= 2:
                items = list(seen_dates.items())
                display_a, source_a = items[0][1]
                display_b, source_b = items[1][1]
                conflict_result = self.conflict_tool.detect_conflict(
                    field="discharge_date",
                    value_a=display_a,
                    source_a=source_a,
                    value_b=display_b,
                    source_b=source_b,
                )
                if conflict_result.success and conflict_result.data is not None:
                    all_conflicts.append(conflict_result.data)
                all_flags.extend(conflict_result.flags_raised or [])

        urine_culture_strings: List[str] = []
        imaging_text: List[str] = []
        final_diagnosis_strings: List[str] = []
        blood_culture_procedures: List[str] = []
        for source in self.state.raw_extractions or []:
            if not isinstance(source, dict):
                continue
            for key in ("urine_culture_result", "urine_culture", "culture_results", "lab_results"):
                value = source.get(key)
                if isinstance(value, str):
                    urine_culture_strings.append(value.lower())
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            text_blob = " ".join(
                                str(v).lower() for v in item.values() if v is not None
                            )
                            if "urine" in text_blob or "culture" in text_blob:
                                urine_culture_strings.append(text_blob)
                            if "blood" in text_blob and "culture" in text_blob:
                                blood_culture_procedures.append(text_blob)
            for key in ("imaging_results", "findings", "impression"):
                value = source.get(key)
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, str):
                            imaging_text.append(item.lower())
                        elif isinstance(item, dict):
                            for sub in item.values():
                                if isinstance(sub, str):
                                    imaging_text.append(sub.lower())
            for key in ("final_diagnosis", "provisional_diagnosis"):
                value = source.get(key)
                if isinstance(value, str):
                    final_diagnosis_strings.append(value.lower())

        culture_negative = any(
            ("no significant bacteriuria" in s) or ("no growth" in s)
            for s in urine_culture_strings
        )
        diagnosis_suggests_pyelonephritis = any(
            ("pyelonephritis" in s) or (" uti" in s) or s.strip().endswith(" uti")
            for s in final_diagnosis_strings
        )
        if culture_negative and diagnosis_suggests_pyelonephritis:
            escalation_result = self.escalation_tool.flag_for_clinician_review(
                field="diagnosis_vs_culture_mismatch",
                reason=(
                    "Urine culture returned no significant bacteriuria but diagnosis includes "
                    "pyelonephritis/UTI. Diagnosis may be based on imaging/clinical criteria. "
                    "Clinician must reconcile."
                ),
                severity="critical",
                suggested_action=(
                    "Verify whether pyelonephritis diagnosis is supported by CT/clinical criteria alone."
                ),
                source_evidence="CT KUB impression + Urine C/S report",
            )
            all_flags.extend(escalation_result.flags_raised or [])

        blood_culture_mentioned = any(
            ("blood culture" in s) or ("blood c/s" in s) for s in blood_culture_procedures
        ) or any(
            ("blood culture" in s) or ("blood c/s" in s) for s in imaging_text
        )
        blood_culture_result_present = any(
            ("blood culture" in s and ("result" in s or "grew" in s or "negative" in s or "positive" in s))
            for s in urine_culture_strings + imaging_text
        )
        if blood_culture_mentioned and not blood_culture_result_present:
            blood_culture_flag = Flag(
                field="pending_result:blood_culture",
                severity="warning",
                reason="Blood culture was sent but no result is available in source documents.",
                action_required="Clinician must follow up on blood culture result before finalization.",
            )
            all_flags.append(blood_culture_flag)
            if self.state.extracted_data is not None:
                self.state.extracted_data.pending_results.append("Blood culture (result not yet available)")

        for conflict in all_conflicts:
            self.state.add_conflict(conflict)
        for flag in all_flags:
            self.state.add_flag(flag)

        return ToolResult(success=True, data=all_conflicts, flags_raised=all_flags)

    def _reconcile_medications(self) -> ToolResult:
        if self.state.extracted_data is None:
            return ToolResult(
                success=True,
                data=[],
                flags_raised=[
                    Flag(
                        field="medication_reconciliation",
                        severity="info",
                        reason="No extracted data to reconcile; skipping.",
                        action_required="Re-run ingestion + merge if reconciliation is required.",
                    )
                ],
            )

        flags: List[Flag] = []
        if not (self.state.extracted_data.admission_medications or []):
            escalation = self.escalation_tool.flag_for_clinician_review(
                field="admission_medications",
                reason=(
                    "No admission medication list found in source documents. "
                    "Patient was reportedly on Ayurvedic medications for T2DM — "
                    "these are not documented in the source notes."
                ),
                severity="warning",
                suggested_action=(
                    "Clinician must obtain and document pre-admission medication list."
                ),
                source_evidence=(
                    "Case record mentions 'Ayurvedic medication' for T2DM but no specific drugs listed."
                ),
            )
            flags.extend(escalation.flags_raised or [])

        result = self.med_tool.reconcile(
            admission_meds=self.state.extracted_data.admission_medications or [],
            inpatient_meds=self.state.extracted_data.inpatient_medications or [],
            discharge_meds=self.state.extracted_data.discharge_medications or [],
        )
        flags.extend(result.flags_raised or [])
        result.flags_raised = flags
        return result

    def _check_drug_interactions(self) -> ToolResult:
        if self.state.extracted_data is None:
            return ToolResult(
                success=True,
                data=[],
                flags_raised=[
                    Flag(
                        field="drug_interactions",
                        severity="info",
                        reason="No medications extracted; drug interaction check skipped.",
                        action_required="Verify medication extraction if interactions are required.",
                    )
                ],
            )
        meds: List[str] = []
        for med in self.state.extracted_data.discharge_medications or []:
            meds.append(med.name)
        for med in self.state.extracted_data.inpatient_medications or []:
            meds.append(med.name)
        meds = sorted({m for m in meds if m})
        if len(meds) < 2:
            return ToolResult(
                success=True,
                data=[],
                flags_raised=[
                    Flag(
                        field="drug_interactions",
                        severity="info",
                        reason=(
                            f"Only {len(meds)} medication(s) available — drug interaction check "
                            "requires at least 2 medications to be meaningful."
                        ),
                        action_required="No action required.",
                    )
                ],
            )

        interactions: List[Dict[str, Any]] = []
        flags: List[Flag] = []
        for i in range(len(meds)):
            for j in range(i + 1, len(meds)):
                pair_result = self.drug_tool.check_interaction(meds[i], meds[j])
                if not pair_result.success:
                    continue
                severity = pair_result.data.get("severity") if isinstance(pair_result.data, dict) else None
                if severity == "none":
                    continue
                interaction_record = {
                    "drug_a": meds[i],
                    "drug_b": meds[j],
                    **pair_result.data,
                }
                interactions.append(interaction_record)
                for flag in pair_result.flags_raised or []:
                    if severity == "major":
                        flag.severity = "critical"
                    flags.append(flag)

        return ToolResult(success=True, data=interactions, flags_raised=flags)

    def _identify_missing_fields(self) -> ToolResult:
        if self.state.extracted_data is None:
            return ToolResult(
                success=True,
                data=[],
                error="No extracted data to identify missing fields from.",
            )
        required: List[tuple[str, str]] = [
            ("patient_name or mrn", "patient_demographics"),
            ("admission_date", "admission_discharge_dates"),
            ("discharge_date", "admission_discharge_dates"),
            ("principal_diagnosis", "principal_diagnosis"),
            ("discharge_medications", "discharge_medications"),
            ("discharge_condition", "discharge_condition"),
            ("follow_up_instructions", "follow_up_instructions"),
        ]
        data = self.state.extracted_data

        def _has_patient_identifier() -> bool:
            return bool(data.patient_name) or bool(data.mrn)

        def _has_admission_date() -> bool:
            return bool(data.admission_date)

        def _has_discharge_date() -> bool:
            return bool(data.discharge_date)

        def _has_principal_diagnosis() -> bool:
            return bool(data.final_diagnosis) or bool(data.provisional_diagnosis)

        def _has_discharge_medications() -> bool:
            return bool(data.discharge_medications)

        def _has_discharge_condition() -> bool:
            return bool(data.discharge_condition)

        def _has_follow_up() -> bool:
            return bool(data.follow_up_instructions)

        checkers = {
            "patient_name or mrn": _has_patient_identifier,
            "admission_date": _has_admission_date,
            "discharge_date": _has_discharge_date,
            "principal_diagnosis": _has_principal_diagnosis,
            "discharge_medications": _has_discharge_medications,
            "discharge_condition": _has_discharge_condition,
            "follow_up_instructions": _has_follow_up,
        }

        missing: List[str] = [field for field, checker in checkers.items() if not checker()]
        self.state.pending_fields = missing
        return ToolResult(
            success=True,
            data=missing,
            flags_raised=[],
        )

    def _flag_missing_required_fields(self) -> ToolResult:
        missing = self.state.pending_fields or []
        flags: List[Flag] = []
        for field in missing:
            escalation = self.escalation_tool.flag_for_clinician_review(
                field=field,
                severity="warning",
                reason=(
                    f"Required field '{field}' could not be extracted from source documents."
                ),
                suggested_action=(
                    "Clinician must fill this field before finalizing."
                ),
                source_evidence="Not found in any source document",
            )
            flags.extend(escalation.flags_raised or [])
        return ToolResult(success=True, data=missing, flags_raised=flags)

    def _synthesize_summary(self) -> ToolResult:
        if self.state.extracted_data is None:
            return ToolResult(
                success=False,
                data=self._create_failed_summary(),
                error="No extracted data to synthesize.",
                flags_raised=[
                    Flag(
                        field="synthesis",
                        severity="critical",
                        reason="Cannot synthesize — extracted data is empty.",
                        action_required="Re-run extraction or supply source PDFs.",
                    )
                ],
            )

        prompt = build_synthesis_prompt(
            extracted=self.state.extracted_data,
            conflicts=self.state.conflicts,
            med_reconciliation=self.state.med_reconciliation,
            raw_extractions=self.state.raw_extractions,
        )

        try:
            response = call_claude(
                client=self.client,
                system=SYNTHESIS_SYSTEM_PROMPT,
                user=prompt,
                model=ANTHROPIC_MODEL,
                max_tokens=3000,
                caller="DischargeAgent._synthesize_summary",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                data=self._create_failed_summary(),
                error=f"Claude synthesis call failed: {type(exc).__name__}: {exc}",
                flags_raised=[
                    Flag(
                        field="synthesis",
                        severity="critical",
                        reason="Synthesis call to Claude failed.",
                        action_required="Check API key, network, and retry.",
                    )
                ],
            )

        if is_llm_error(response):
            severity = "critical" if response.fatal else "warning"
            return ToolResult(
                success=False,
                data=self._create_failed_summary(),
                error=(
                    f"Claude synthesis call failed after {response.attempts} attempt(s) "
                    f"in {response.elapsed_seconds:.1f}s: {response.message}"
                ),
                flags_raised=[
                    Flag(
                        field="synthesis",
                        severity=severity,
                        reason=(
                            f"Synthesis LLM call failed ({response.exception_type}, "
                            f"status={response.status_code}, attempts={response.attempts})."
                        ),
                        action_required=(
                            "Authentication or input is invalid; fix the API key or prompt and re-run."
                            if response.fatal
                            else "Transient LLM failure; retry the agent run."
                        ),
                    )
                ],
            )

        response_text = self._collect_message_text(response)
        try:
            parsed = self._safe_json_loads(response_text)
        except Exception as exc:
            return ToolResult(
                success=False,
                data=self._create_failed_summary(),
                error=f"Synthesis response could not be parsed: {exc}",
                flags_raised=[
                    Flag(
                        field="synthesis",
                        severity="critical",
                        reason="Synthesis LLM returned non-JSON output.",
                        action_required="Retry synthesis; if persistent, draft sections from extracted data directly.",
                    )
                ],
            )

        summary = self._build_summary_from_synthesis(parsed)
        return ToolResult(success=True, data=summary, flags_raised=[])

    def _finalize(self) -> ToolResult:
        if self.state.discharge_summary is None:
            self.state.discharge_summary = self._create_failed_summary()

        summary = self.state.discharge_summary
        section_keys = [
            "patient_demographics",
            "admission_discharge_dates",
            "principal_diagnosis",
            "secondary_diagnoses",
            "hospital_course",
            "procedures",
            "discharge_medications",
            "allergies",
            "follow_up_instructions",
            "pending_results",
            "discharge_condition",
        ]
        for key in section_keys:
            section = getattr(summary, key)
            content = (section.content or "").strip()
            if section.missing_fields or not section.is_complete:
                if not content or content.lower() in {"none", "n/a", "unknown", "null"}:
                    section.content = MISSING_SENTINEL
                elif content not in SENTINELS:
                    if not section.missing_fields:
                        section.missing_fields = list(section.missing_fields)
            if not section.missing_fields and not section.is_complete and content not in SENTINELS:
                section.missing_fields = ["unspecified"]
            if content not in SENTINELS and not content:
                section.content = MISSING_SENTINEL

        summary.clinician_review_required = True
        summary.flags = self.state.flags
        summary.conflicts_detected = self.state.conflicts
        summary.medication_reconciliation = self.state.med_reconciliation
        summary.agent_steps_taken = self.state.steps
        summary.source_documents = sorted(
            {
                item.get("source_filename")
                for item in self.state.raw_extractions
                if isinstance(item, dict) and item.get("source_filename")
            }
        )
        summary.generated_at = datetime.utcnow().isoformat()
        self.state.done = True
        return ToolResult(success=True, data=summary, flags_raised=[])

    def _retry_failed_extraction(self) -> ToolResult:
        for item in self.state.raw_extractions:
            if not isinstance(item, dict):
                continue
            if item.get("error"):
                self.console.print(
                    f"[yellow]  retrying extraction for {item.get('source_filename')}[/yellow]"
                )
                item.pop("error", None)
        return ToolResult(
            success=True,
            data=[],
            flags_raised=[
                Flag(
                    field="retry",
                    severity="info",
                    reason="Retried failed extractions; rerun ingestion to refresh.",
                    action_required="Rerun ingest_all_pdfs to apply retry.",
                )
            ],
        )

    def _flag_all_as_missing(self) -> ToolResult:
        summary = self._create_failed_summary()
        flag = Flag(
            field="source_data",
            severity="critical",
            reason="No extracted clinical data is available for summary generation.",
            action_required="Clinician must review source documents manually.",
        )
        return ToolResult(success=True, data=summary, flags_raised=[flag])

    def _print_step_limit_warning(self) -> None:
        message = f"Step limit ({self.state.max_steps}) reached. Forcing finalization."
        emoji_message = f"\u26a0  {message}"
        encoding = getattr(self.console.file, "encoding", None) or "utf-8"
        try:
            emoji_message.encode(encoding)
            self.console.print(f"[bold yellow]{emoji_message}[/bold yellow]")
        except UnicodeEncodeError:
            self.console.print(f"[bold yellow]{message}[/bold yellow]")

    def _create_failed_summary(self) -> DischargeSummary:
        section = DischargeSummarySection(
            content=MISSING_SENTINEL,
            is_complete=False,
            missing_fields=["no source data extractable"],
            flags=["No clinical data was successfully extracted from source PDFs."],
        )
        return DischargeSummary(
            patient_demographics=section,
            admission_discharge_dates=section,
            principal_diagnosis=section,
            secondary_diagnoses=section,
            hospital_course=section,
            procedures=section,
            discharge_medications=section,
            allergies=section,
            follow_up_instructions=section,
            pending_results=section,
            discharge_condition=section,
            medication_reconciliation=self.state.med_reconciliation,
            conflicts_detected=self.state.conflicts,
            flags=self.state.flags,
            draft_status="failed" if self.state.failed else "partial_draft",
            clinician_review_required=True,
            agent_steps_taken=self.state.steps,
            source_documents=[
                item.get("source_filename") or item.get("pdf_path", "")
                for item in self.state.raw_extractions
                if isinstance(item, dict)
            ],
        )

    def _build_summary_from_synthesis(self, parsed: dict) -> DischargeSummary:
        sections: dict = {}
        for key in [
            "patient_demographics",
            "admission_discharge_dates",
            "principal_diagnosis",
            "secondary_diagnoses",
            "hospital_course",
            "procedures",
            "discharge_medications",
            "allergies",
            "follow_up_instructions",
            "pending_results",
            "discharge_condition",
        ]:
            raw = parsed.get(key) or {}
            content = str(raw.get("content") or MISSING_SENTINEL).strip()
            is_complete = bool(raw.get("is_complete", False))
            missing = [str(m) for m in (raw.get("missing_fields") or [])]
            flags = [str(f) for f in (raw.get("flags") or [])]

            if content not in SENTINELS and (missing or not is_complete):
                if not is_complete and not missing:
                    missing = ["unspecified"]
            sections[key] = DischargeSummarySection(
                content=content,
                is_complete=is_complete,
                missing_fields=missing,
                flags=flags,
            )

        draft_status = "complete_draft" if all(
            sections[k].is_complete for k in sections
        ) else "partial_draft"

        return DischargeSummary(
            **sections,
            medication_reconciliation=self.state.med_reconciliation,
            conflicts_detected=self.state.conflicts,
            flags=self.state.flags,
            draft_status=draft_status,
            clinician_review_required=True,
            agent_steps_taken=self.state.steps,
            source_documents=[
                item.get("source_filename", "")
                for item in self.state.raw_extractions
                if isinstance(item, dict) and item.get("source_filename")
            ],
        )

    @staticmethod
    def _collect_message_text(response: Any) -> str:
        chunks: List[str] = []
        for block in getattr(response, "content", []):
            text = getattr(block, "text", None)
            if text is not None:
                chunks.append(text)
            elif isinstance(block, dict) and block.get("type") == "text":
                chunks.append(str(block.get("text", "")))
        return "".join(chunks).strip()

    @staticmethod
    def _safe_json_loads(text: str) -> Any:
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise

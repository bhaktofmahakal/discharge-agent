"""Rule-based planner for the discharge summary ReAct loop."""

from __future__ import annotations

from discharge_agent.agent.state import AgentState
from discharge_agent.tools import ToolResult


class AgentPlanner:
    """Builds the initial plan and replans after each action."""

    def build_initial_plan(self, pdf_folder: str) -> list[str]:
        return [
            "ingest_all_pdfs",
            "classify_documents",
            "extract_clinical_data",
            "merge_extracted_data",
            "run_conflict_scan",
            "reconcile_medications",
            "check_drug_interactions",
            "identify_missing_fields",
            "flag_missing_required_fields",
            "synthesize_discharge_summary",
            "validate_output",
            "finalize",
        ]

    def replan(self, state: AgentState, last_tool_result: ToolResult) -> str:
        if (
            not last_tool_result.success
            and state.tools_called
            and state.tools_called[-1] in {"ingest_all_pdfs", "extract_clinical_data"}
        ):
            return "retry_extraction"

        if (
            "merge_extracted_data" in state.tools_called
            and state.extracted_data is None
            and state.discharge_summary is None
        ):
            return "flag_data_missing_and_finalize"

        if state.pending_fields and state.steps < state.max_steps - 3:
            return "identify_more_data"

        if state.steps >= state.max_steps - 2:
            return "force_finalize_with_warnings"

        return "continue_next_planned_task"

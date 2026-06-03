"""State container for the discharge summary ReAct agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from discharge_agent.config import MAX_AGENT_STEPS
from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    Flag,
    MedReconciliationItem,
)
from discharge_agent.models.discharge_summary import DischargeSummary


@dataclass
class AgentState:
    patient_id: str
    pdf_folder: str

    # Document data
    raw_extractions: list[dict] = field(default_factory=list)
    extracted_data: Optional[ExtractedPatientData] = None

    # Agent control
    steps: int = 0
    max_steps: int = MAX_AGENT_STEPS
    done: bool = False
    failed: bool = False
    failure_reason: Optional[str] = None

    # Accumulated findings
    flags: list[Flag] = field(default_factory=list)
    conflicts: list[ConflictRecord] = field(default_factory=list)
    med_reconciliation: list[MedReconciliationItem] = field(default_factory=list)

    # Pending work
    pending_fields: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)

    # Output
    discharge_summary: Optional[DischargeSummary] = None

    # Trace
    trace: list[dict] = field(default_factory=list)

    def add_trace(
        self,
        step: int,
        reasoning: str,
        tool: str,
        inputs: dict,
        result: str,
        next_action: str,
    ) -> None:
        self.trace.append(
            {
                "step": step,
                "reasoning": reasoning,
                "tool_or_action": tool,
                "inputs": inputs,
                "result": result,
                "next_decision": next_action,
                "timestamp": datetime.utcnow().isoformat(),
            }
        )

    def add_flag(self, flag: Flag) -> None:
        self.flags.append(flag)

    def add_conflict(self, conflict: ConflictRecord) -> None:
        self.conflicts.append(conflict)

    def is_at_step_limit(self) -> bool:
        return self.steps >= self.max_steps

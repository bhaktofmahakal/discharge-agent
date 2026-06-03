"""Pydantic models for clinician-review discharge summary drafts."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from .clinical_data import ConflictRecord, Flag, MedReconciliationItem

MISSING_SENTINEL = "[MISSING — requires clinician input]"
PENDING_SENTINEL = "[PENDING — result not yet available]"
CONFLICT_SENTINEL = "[CONFLICT — see flags]"


class DischargeSummarySection(BaseModel):
    content: str
    is_complete: bool
    missing_fields: List[str] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)


class DischargeSummary(BaseModel):
    patient_demographics: DischargeSummarySection
    admission_discharge_dates: DischargeSummarySection
    principal_diagnosis: DischargeSummarySection
    secondary_diagnoses: DischargeSummarySection
    hospital_course: DischargeSummarySection
    procedures: DischargeSummarySection
    discharge_medications: DischargeSummarySection
    allergies: DischargeSummarySection
    follow_up_instructions: DischargeSummarySection
    pending_results: DischargeSummarySection
    discharge_condition: DischargeSummarySection
    medication_reconciliation: List[MedReconciliationItem] = Field(default_factory=list)
    conflicts_detected: List[ConflictRecord] = Field(default_factory=list)
    flags: List[Flag] = Field(default_factory=list)
    draft_status: Literal["complete_draft", "partial_draft", "failed"] = "partial_draft"
    clinician_review_required: bool = True
    disclaimer: str = (
        "⚠️  DRAFT FOR CLINICIAN REVIEW ONLY. This document was AI-generated "
        "from source notes and must be verified and approved by a licensed "
        "clinician before any clinical use. AI systems can make errors."
    )
    generated_at: Optional[str] = None
    agent_steps_taken: int = 0
    source_documents: List[str] = Field(default_factory=list)

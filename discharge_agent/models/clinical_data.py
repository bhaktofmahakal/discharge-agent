"""Pydantic models for raw extracted clinical data."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class LabResult(BaseModel):
    test_name: str
    value: str  # always string, never parsed to float (avoid fabrication)
    unit: Optional[str]
    reference_range: Optional[str]
    date: Optional[str]
    status: Literal["final", "pending", "unknown"] = "unknown"
    source_document: str


class Medication(BaseModel):
    name: str
    dose: Optional[str]
    route: Optional[str]
    frequency: Optional[str]
    duration: Optional[str]
    indication: Optional[str]
    source_document: str


class MedReconciliationItem(BaseModel):
    medication_name: str
    change_type: Literal["new", "stopped", "dose_changed", "unchanged", "unknown"]
    admission_entry: Optional[Medication]
    discharge_entry: Optional[Medication]
    documented_reason: Optional[str]
    flag_for_review: bool
    flag_reason: Optional[str]


class ConflictRecord(BaseModel):
    field: str
    value_a: str
    source_a: str
    value_b: str
    source_b: str
    resolution: Literal["flagged_for_clinician", "unresolved"] = "flagged_for_clinician"


class Flag(BaseModel):
    field: str
    severity: Literal["critical", "warning", "info"]
    reason: str
    action_required: str


class ExtractedPatientData(BaseModel):
    """All raw data pulled from source PDFs. Every field Optional — never fill with assumed values."""

    patient_name: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    mrn: Optional[str] = None
    blood_group: Optional[str] = None
    weight_kg: Optional[str] = None
    admission_date: Optional[str] = None
    discharge_date: Optional[str] = None
    chief_complaint: Optional[str] = None
    provisional_diagnosis: Optional[str] = None
    final_diagnosis: Optional[str] = None
    past_history: Optional[str] = None
    allergies: Optional[str] = None
    secondary_diagnoses: List[str] = Field(default_factory=list)
    admission_medications: List[Medication] = Field(default_factory=list)
    discharge_medications: List[Medication] = Field(default_factory=list)
    inpatient_medications: List[Medication] = Field(default_factory=list)
    lab_results: List[LabResult] = Field(default_factory=list)
    procedures: List[str] = Field(default_factory=list)
    vitals_on_admission: Optional[str] = None
    vitals_on_discharge: Optional[str] = None
    hospital_course_notes: List[str] = Field(default_factory=list)
    imaging_results: List[str] = Field(default_factory=list)
    consultation_notes: List[str] = Field(default_factory=list)
    follow_up_instructions: Optional[str] = None
    discharge_condition: Optional[str] = None
    pending_results: List[str] = Field(default_factory=list)
    source_documents_processed: List[str] = Field(default_factory=list)

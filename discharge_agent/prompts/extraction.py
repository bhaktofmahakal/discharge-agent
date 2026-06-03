"""Prompt builders for clinically safe source-note extraction."""

from __future__ import annotations

import json
from typing import Any, Dict


EXTRACTION_SYSTEM_PROMPT = """You are a clinical data extraction assistant. Your ONLY job is to extract information that is explicitly present in the provided text.
You MUST NOT infer, assume, calculate, or generate any clinical fact.
If a field is not present in the text, output null — never a plausible value.
If information is partially legible or ambiguous, prefix with [UNCLEAR: ]
If a result is stated as pending/awaited, output 'PENDING'
Output ONLY valid JSON. No explanation, no markdown fences."""


COMMON_SCHEMA: Dict[str, Any] = {
    "source_file": "string",
    "document_type": "string",
    "dates_mentioned": [],
}

DOCUMENT_TYPE_FIELDS: Dict[str, Dict[str, Any]] = {
    "admission_note": {
        "patient_name": "string|null",
        "age": "string|null",
        "gender": "string|null",
        "mrn": "string|null",
        "weight_kg": "string|null",
        "chief_complaint": "string|null",
        "history_of_present_illness": "string|null",
        "past_history": "string|null",
        "allergies": "string|null",
        "vitals_on_admission": "string|null",
        "provisional_diagnosis": "string|null",
        "physical_examination": "string|null",
    },
    "lab_report": {
        "lab_results": [
            {
                "test": "string|null",
                "value": "string|null",
                "unit": "string|null",
                "reference_range": "string|null",
                "status": "final|pending",
            }
        ]
    },
    "drug_chart": {
        "medications": [
            {
                "name": "string|null",
                "dose": "string|null",
                "route": "string|null",
                "frequency": "string|null",
                "dates": "string|null",
                "indication": "string|null",
            }
        ]
    },
    "icu_chart": {
        "medications": [
            {
                "name": "string|null",
                "dose": "string|null",
                "route": "string|null",
                "frequency": "string|null",
                "dates": "string|null",
                "indication": "string|null",
            }
        ],
        "diagnosis_on_chart": "string|null",
        "vitals_trend": "string|null",
    },
    "nursing_note": {
        "date": "string|null",
        "clinical_events": ["string"],
        "medications_given": ["string"],
    },
    "consultation_note": {
        "date": "string|null",
        "consulting_specialty": "string|null",
        "assessment": "string|null",
        "advice_given": ["string"],
        "diagnosis_mentioned": "string|null",
    },
    "radiology_report": {
        "modality": "string|null",
        "findings": ["string"],
        "impression": ["string"],
    },
    "procedure_chart": {
        "procedures": [{"name": "string|null", "dates": ["string"]}]
    },
}

DISCHARGE_SUMMARY_FIELDS: Dict[str, Any] = {
    "patient_name": "string|null",
    "age": "string|null",
    "gender": "string|null",
    "mrn": "string|null",
    "weight_kg": "string|null",
    "admission_date": "string|null",
    "discharge_date": "string|null",
    "chief_complaint": "string|null",
    "history_of_present_illness": "string|null",
    "past_history": "string|null",
    "allergies": "string|null",
    "vitals_on_admission": "string|null",
    "vitals_on_discharge": "string|null",
    "provisional_diagnosis": "string|null",
    "final_diagnosis": "string|null",
    "secondary_diagnoses": ["string"],
    "physical_examination": "string|null",
    "hospital_course": "string|null",
    "procedures": [{"name": "string|null", "dates": ["string"]}],
    "lab_results": [
        {
            "test": "string|null",
            "value": "string|null",
            "unit": "string|null",
            "reference_range": "string|null",
            "status": "final|pending",
        }
    ],
    "medications": [
        {
            "name": "string|null",
            "dose": "string|null",
            "route": "string|null",
            "frequency": "string|null",
            "dates": "string|null",
            "indication": "string|null",
        }
    ],
    "follow_up_instructions": "string|null",
    "pending_results": ["string"],
    "discharge_condition": "string|null",
}


def _schema_for_document_type(document_type: str) -> Dict[str, Any]:
    schema = dict(COMMON_SCHEMA)
    if document_type == "discharge_summary":
        schema.update(DISCHARGE_SUMMARY_FIELDS)
    else:
        schema.update(DOCUMENT_TYPE_FIELDS.get(document_type, {}))
    return schema


def build_extraction_prompt(text: str, document_type: str, filename: str) -> str:
    """Build a strict JSON extraction prompt for one source document."""

    schema = _schema_for_document_type(document_type)
    schema["source_file"] = filename
    schema["document_type"] = document_type

    return (
        "Extract structured clinical data from the source text below.\n\n"
        "Rules:\n"
        "- Only extract information explicitly stated in the source text.\n"
        "- Use null for missing fields.\n"
        "- Preserve clinical values exactly as strings; do not normalize or calculate.\n"
        "- Prefix partially legible or ambiguous values with [UNCLEAR: ].\n"
        "- Use PENDING for results stated as pending or awaited.\n\n"
        "Return a JSON object matching this shape:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        f"Source filename: {filename}\n"
        f"Document type: {document_type}\n\n"
        "Source text:\n"
        f"{text}"
    )

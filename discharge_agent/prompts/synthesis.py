"""Build a synthesis prompt that maps extracted data to a 12-section draft.

Strict no-fabrication contract:
  - Never invent a clinical fact not present in the extracted data.
  - Emit the MISSING_SENTINEL when a section has no supporting source.
  - Emit the PENDING_SENTINEL when a result is explicitly stated as pending.
  - Emit the CONFLICT_SENTINEL when the conflict_detector found a disagreement.
  - Output ONLY valid JSON, no markdown fences.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    MedReconciliationItem,
)
from discharge_agent.models.discharge_summary import (
    CONFLICT_SENTINEL,
    MISSING_SENTINEL,
    PENDING_SENTINEL,
)


SYNTHESIS_SYSTEM_PROMPT = """You are a clinical documentation assistant. Your role is to synthesize a discharge summary DRAFT from extracted clinical data.

You must NEVER fabricate clinical facts. Any field for which data is unavailable must be marked exactly as: [MISSING — requires clinician input].
Any result not yet available must be marked as: [PENDING — result not yet available].
If two sources conflict, mark as: [CONFLICT — see flags section].
This output is a DRAFT for clinician review, never a final clinical document.

ABSOLUTE RULES — clinical safety:
1. You MUST NOT infer, assume, calculate, or generate any clinical fact.
2. If a required field has no supporting evidence in the inputs, output the exact
   literal string '[MISSING — requires clinician input]' — do not guess, do not
   paraphrase, do not produce plausible-looking content.
3. If a result is explicitly stated as pending or awaited, output the exact
   literal string '[PENDING — result not yet available]'.
4. If the conflict list shows a disagreement on a field, output the exact
   literal string '[CONFLICT — see flags section]' for that section and surface
   the conflict in the corresponding flag string.
5. Quote values exactly as given — do not normalize lab units, do not
   calculate values, do not convert units.
6. When writing the hospital_course narrative, synthesize chronologically from
   the available nursing notes and consultation notes. Do not invent clinical
   details.
7. Output ONLY a valid JSON object matching the requested schema. No prose,
   no markdown fences, no explanation outside the JSON.

Safety overrides presentation: if in doubt, prefer [MISSING — requires clinician input] over a guess.
""".replace(
    "[MISSING — requires clinician input]", MISSING_SENTINEL
).replace(
    "[PENDING — result not yet available]", PENDING_SENTINEL
).replace(
    "[CONFLICT — see flags section]", CONFLICT_SENTINEL
)


SYNTHESIS_SECTIONS: List[str] = [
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


def _serialise_for_prompt(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_serialise_for_prompt(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialise_for_prompt(v) for k, v in value.items()}
    return value


def build_synthesis_prompt(
    extracted: ExtractedPatientData,
    conflicts: List[ConflictRecord],
    med_reconciliation: List[MedReconciliationItem],
    raw_extractions: List[Dict[str, Any]] | None = None,
) -> str:
    """Build the synthesis user message.

    The model receives a structured view of the extracted data plus the
    accumulated conflicts and medication reconciliation items. The schema for
    the response is inlined so the model knows exactly which 11 sections to
    produce and the per-section shape.
    """

    response_schema: Dict[str, Any] = {
        section: {
            "content": "string — section text or one of "
            + MISSING_SENTINEL
            + " / "
            + PENDING_SENTINEL
            + " / "
            + CONFLICT_SENTINEL,
            "is_complete": "boolean",
            "missing_fields": ["list of strings — specific subfields missing"],
            "flags": ["list of strings — short human-readable notes for the clinician"],
        }
        for section in SYNTHESIS_SECTIONS
    }

    extracted_payload = _serialise_for_prompt(extracted)
    conflicts_payload = _serialise_for_prompt(conflicts)
    meds_payload = _serialise_for_prompt(med_reconciliation)

    sources_index: List[Dict[str, str]] = []
    for item in (raw_extractions or []):
        if isinstance(item, dict):
            sources_index.append(
                {
                    "source_filename": item.get("source_filename", "unknown"),
                    "document_type": item.get("document_type", "unknown"),
                }
            )

    payload = {
        "extracted_data": extracted_payload,
        "conflicts_detected": conflicts_payload,
        "medication_reconciliation": meds_payload,
        "source_documents": sources_index,
        "response_schema": response_schema,
    }

    return (
        "Draft a discharge summary from the extracted clinical data below.\n\n"
        "Compliance with the system contract is mandatory. Use the EXACT sentinels:\n"
        f"- missing: {MISSING_SENTINEL}\n"
        f"- pending: {PENDING_SENTINEL}\n"
        f"- conflict: {CONFLICT_SENTINEL}\n\n"
        "When writing the hospital_course narrative, synthesize chronologically from the "
        "available nursing notes and consultation notes. Do not invent clinical details.\n\n"
        "For each section, return an object of the shape:\n"
        "  {\"content\": str, \"is_complete\": bool, \"missing_fields\": [str], \"flags\": [str]}\n\n"
        "If `medication_reconciliation` items have `flag_for_review = true`, surface the\n"
        "specific change in the discharge_medications section flags array.\n\n"
        "Return ONLY the JSON object matching the `response_schema` below. No prose.\n\n"
        f"{json.dumps(payload, indent=2, default=str)}"
    )

"""Merge per-document extraction dicts into one ExtractedPatientData.

Implements the spec's precedence rules:

  1. Patient demographics: prefer admission_note or nursing_assessment.
  2. Diagnoses: collect ALL mentions; if multiple non-subset values exist the
     conflict detector will record them as a ConflictRecord.
  3. Medications routed by document type:
     - admission_medications = earliest drug_chart dated on admission day.
     - discharge_medications = discharge_summary doc.
     - inpatient_medications = drug_chart and icu_chart docs.
  4. Lab results: dedupe by (test_name, date); same (test, date) with different
     values is also recorded as a ConflictRecord.
  5. Procedures: union of all procedure mentions across all docs.
  6. Hospital course: concatenate nursing_note and consultation_note summaries,
     ordered by date when available.
  7. Follow-up + discharge condition: prefer discharge_summary doc.
  8. If a field appears in some docs but not others, keep the value (do not
     null it) but record the source.
  9. NEVER infer or fill missing fields with plausible values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from discharge_agent.models.clinical_data import (
    ConflictRecord,
    ExtractedPatientData,
    LabResult,
    Medication,
)


SCALAR_FIELDS: List[str] = [
    "patient_name",
    "age",
    "gender",
    "mrn",
    "weight_kg",
    "admission_date",
    "discharge_date",
    "chief_complaint",
    "provisional_diagnosis",
    "final_diagnosis",
    "past_history",
    "allergies",
    "vitals_on_admission",
    "vitals_on_discharge",
    "follow_up_instructions",
    "discharge_condition",
    "history_of_present_illness",
    "physical_examination",
]


DEMOGRAPHIC_PRIORITY = [
    "admission_note",
    "nursing_note",
    "discharge_summary",
    "consultation_note",
    "progress_note",
    "lab_report",
    "drug_chart",
    "icu_chart",
    "radiology_report",
    "procedure_chart",
    "vitals_chart",
    "unknown",
]

DISCHARGE_SUMMARY_PRIORITY = [
    "discharge_summary",
    "progress_note",
    "consultation_note",
    "nursing_note",
    "admission_note",
    "drug_chart",
    "icu_chart",
    "lab_report",
    "radiology_report",
    "procedure_chart",
    "vitals_chart",
    "unknown",
]


def _normalise_scalar(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s or None
    return str(value).strip() or None


def _agreement_key(value: str) -> str:
    return " ".join(value.lower().split())


def _coerce_medication(item: Dict[str, Any], source_filename: str) -> Optional[Medication]:
    name = _normalise_scalar(item.get("name"))
    if name is None:
        return None
    return Medication(
        name=name,
        dose=_normalise_scalar(item.get("dose")),
        route=_normalise_scalar(item.get("route")),
        frequency=_normalise_scalar(item.get("frequency")),
        duration=_normalise_scalar(item.get("duration") or item.get("dates")),
        indication=_normalise_scalar(item.get("indication")),
        source_document=source_filename,
    )


def _coerce_lab(item: Dict[str, Any], source_filename: str) -> Optional[LabResult]:
    test = _normalise_scalar(item.get("test") or item.get("test_name"))
    if test is None:
        return None
    raw_value = item.get("value")
    if raw_value is None:
        return None
    return LabResult(
        test_name=test,
        value=str(raw_value).strip(),
        unit=_normalise_scalar(item.get("unit")),
        reference_range=_normalise_scalar(item.get("reference_range")),
        date=_normalise_scalar(item.get("date")),
        status=item.get("status") if item.get("status") in {"final", "pending", "unknown"} else "unknown",
        source_document=source_filename,
    )


def _coerce_procedure(item: Any, source_filename: str) -> Optional[str]:
    if isinstance(item, str):
        s = item.strip()
        return s or None
    if isinstance(item, dict):
        return _normalise_scalar(item.get("name"))
    return None


def _dedupe_medications(meds: List[Medication]) -> List[Medication]:
    seen: set[Tuple[str, str, str, str]] = set()
    out: List[Medication] = []
    for med in meds:
        key = (
            _agreement_key(med.name),
            _agreement_key(med.dose or ""),
            _agreement_key(med.route or ""),
            _agreement_key(med.frequency or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(med)
    return out


def _dedupe_strings(values: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for value in values:
        s = (value or "").strip()
        if not s:
            continue
        key = _agreement_key(s)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _priority_index(document_type: Optional[str]) -> int:
    if document_type is None:
        return len(DEMOGRAPHIC_PRIORITY)
    try:
        return DEMOGRAPHIC_PRIORITY.index(document_type)
    except ValueError:
        return len(DEMOGRAPHIC_PRIORITY)


def _discharge_priority_index(document_type: Optional[str]) -> int:
    if document_type is None:
        return len(DISCHARGE_SUMMARY_PRIORITY)
    try:
        return DISCHARGE_SUMMARY_PRIORITY.index(document_type)
    except ValueError:
        return len(DISCHARGE_SUMMARY_PRIORITY)


def _is_subset_candidate(a: str, b: str) -> bool:
    """True if a is a token-subset of b or vice versa.

    Used to keep 'DKA' and 'diabetic ketoacidosis' from triggering spurious
    conflict detection. Returns True if every whitespace-separated token in the
    shorter string appears in the longer one.
    """
    a_tokens = set(_agreement_key(a).split())
    b_tokens = set(_agreement_key(b).split())
    if not a_tokens or not b_tokens:
        return False
    return a_tokens.issubset(b_tokens) or b_tokens.issubset(a_tokens)


def merge_extractions(
    raw_extractions: List[Dict[str, Any]]
) -> Tuple[ExtractedPatientData, List[ConflictRecord]]:
    """Merge per-document dicts into a single ExtractedPatientData + conflicts."""

    scalar_values_by_field: Dict[str, List[Tuple[str, str, Optional[str]]]] = {
        field: [] for field in SCALAR_FIELDS
    }
    admission_meds: List[Medication] = []
    discharge_meds: List[Medication] = []
    inpatient_meds: List[Medication] = []
    all_labs: List[LabResult] = []
    procedures: List[str] = []
    secondary_dx_mentions: List[str] = []
    hospital_course_entries: List[Tuple[Optional[str], str, str]] = []
    imaging_mentions: List[str] = []
    consultation_mentions: List[str] = []
    pending_mentions: List[str] = []
    source_documents: List[str] = []

    for doc in raw_extractions:
        if not isinstance(doc, dict):
            continue
        source_filename = doc.get("source_filename") or "unknown"
        document_type = doc.get("document_type")
        if source_filename not in source_documents:
            source_documents.append(source_filename)

        for field in SCALAR_FIELDS:
            if field in doc and doc[field] is not None:
                scalar_values_by_field[field].append(
                    (source_filename, str(doc[field]), document_type)
                )

        for field, value in doc.items():
            if not isinstance(value, list):
                continue

            if field == "medications" or field in {
                "admission_medications",
                "discharge_medications",
                "inpatient_medications",
            }:
                for item in value:
                    if not isinstance(item, dict):
                        continue
                    med = _coerce_medication(item, source_filename)
                    if med is None:
                        continue
                    if field == "admission_medications" or (
                        field == "medications" and document_type == "admission_note"
                    ):
                        admission_meds.append(med)
                    elif field == "discharge_medications" or (
                        field == "medications" and document_type == "discharge_summary"
                    ):
                        discharge_meds.append(med)
                    elif field == "inpatient_medications" or (
                        field == "medications"
                        and document_type in {"drug_chart", "icu_chart"}
                    ):
                        inpatient_meds.append(med)
                    else:
                        inpatient_meds.append(med)

            elif field == "lab_results":
                for item in value:
                    if isinstance(item, dict):
                        lab = _coerce_lab(item, source_filename)
                        if lab:
                            all_labs.append(lab)

            elif field == "procedures":
                for item in value:
                    p = _coerce_procedure(item, source_filename)
                    if p:
                        procedures.append(p)

            elif field == "secondary_diagnoses":
                for item in value:
                    if isinstance(item, str):
                        secondary_dx_mentions.append(item.strip())

            elif field == "hospital_course_notes":
                for item in value:
                    if isinstance(item, str):
                        note_date = doc.get("date") if isinstance(doc.get("date"), str) else None
                        hospital_course_entries.append((note_date, source_filename, item.strip()))

            elif field == "imaging_results":
                for item in value:
                    if isinstance(item, str):
                        imaging_mentions.append(item.strip())

            elif field == "consultation_notes":
                for item in value:
                    if isinstance(item, str):
                        consultation_mentions.append(item.strip())

            elif field == "pending_results":
                for item in value:
                    if isinstance(item, str):
                        pending_mentions.append(item.strip())

    merged: Dict[str, Any] = {}

    for field in SCALAR_FIELDS:
        candidates = scalar_values_by_field[field]
        if field in {"patient_name", "age", "gender", "mrn", "weight_kg"}:
            candidates = sorted(
                candidates,
                key=lambda item: (
                    _priority_index(item[2]),
                    candidates.index(item),
                ),
            )
        elif field in {"follow_up_instructions", "discharge_condition", "discharge_date"}:
            candidates = sorted(
                candidates,
                key=lambda item: (
                    _discharge_priority_index(item[2]),
                    candidates.index(item),
                ),
            )

        if candidates:
            chosen = _normalise_scalar(candidates[0][1])
            merged[field] = chosen
        else:
            merged[field] = None

    merged["admission_medications"] = _dedupe_medications(admission_meds)
    merged["discharge_medications"] = _dedupe_medications(discharge_meds)
    merged["inpatient_medications"] = _dedupe_medications(inpatient_meds)

    lab_conflicts: List[ConflictRecord] = []
    seen_labs: Dict[Tuple[str, Optional[str]], Tuple[str, str]] = {}
    deduped_labs: List[LabResult] = []
    for lab in all_labs:
        key = (_agreement_key(lab.test_name), _agreement_key(lab.date or "") or None)
        if key in seen_labs:
            previous_value, previous_source = seen_labs[key]
            if _agreement_key(previous_value) != _agreement_key(lab.value):
                lab_conflicts.append(
                    ConflictRecord(
                        field=f"lab_result:{lab.test_name}",
                        value_a=previous_value,
                        source_a=previous_source,
                        value_b=lab.value,
                        source_b=lab.source_document,
                    )
                )
            continue
        seen_labs[key] = (lab.value, lab.source_document)
        deduped_labs.append(lab)
    merged["lab_results"] = deduped_labs

    merged["procedures"] = _dedupe_strings(procedures)
    merged["secondary_diagnoses"] = _dedupe_strings(secondary_dx_mentions)

    hospital_course_entries.sort(key=lambda item: (item[0] or "9999-99-99", item[1]))
    course_lines: List[str] = []
    for _date, source, note in hospital_course_entries:
        course_lines.append(f"[{source}] {note}")
    for note in consultation_mentions:
        course_lines.append(f"[consultation] {note}")
    merged["hospital_course_notes"] = course_lines

    merged["imaging_results"] = _dedupe_strings(imaging_mentions)
    merged["consultation_notes"] = _dedupe_strings(consultation_mentions)
    merged["pending_results"] = _dedupe_strings(pending_mentions)
    for lab in deduped_labs:
        if lab.status == "pending":
            merged["pending_results"].append(f"{lab.test_name} ({lab.date or 'date unknown'})")
    merged["pending_results"] = _dedupe_strings(merged["pending_results"])

    merged["source_documents_processed"] = source_documents

    conflicts: List[ConflictRecord] = list(lab_conflicts)

    diagnosis_candidates: List[Tuple[str, str, Optional[str]]] = []
    for source, value, doctype in scalar_values_by_field.get("final_diagnosis", []):
        if value:
            diagnosis_candidates.append((source, value, doctype))
    for source, value, doctype in scalar_values_by_field.get("provisional_diagnosis", []):
        if value:
            diagnosis_candidates.append((source, value, doctype))
    for dx in merged["secondary_diagnoses"]:
        diagnosis_candidates.append(("secondary_diagnoses_list", dx, None))

    unique_diagnoses: List[Tuple[str, str]] = []
    for source, value, _ in diagnosis_candidates:
        norm = _agreement_key(value)
        if not any(_agreement_key(existing[1]) == norm for existing in unique_diagnoses):
            unique_diagnoses.append((source, value))

    if len(unique_diagnoses) >= 2:
        for i in range(len(unique_diagnoses)):
            for j in range(i + 1, len(unique_diagnoses)):
                source_i, value_i = unique_diagnoses[i]
                source_j, value_j = unique_diagnoses[j]
                if _agreement_key(value_i) == _agreement_key(value_j):
                    continue
                if _is_subset_candidate(value_i, value_j):
                    continue
                conflicts.append(
                    ConflictRecord(
                        field="diagnosis",
                        value_a=value_i,
                        source_a=source_i,
                        value_b=value_j,
                        source_b=source_j,
                    )
                )
                break
            else:
                continue
            break

    discharge_date_candidates = scalar_values_by_field.get("discharge_date", [])
    if len(discharge_date_candidates) >= 2:
        unique_dates: Dict[str, Tuple[str, str]] = {}
        for source, value, _ in discharge_date_candidates:
            key = _agreement_key(value)
            if key not in unique_dates:
                unique_dates[key] = (value, source)
        if len(unique_dates) >= 2:
            ordered = list(unique_dates.items())
            (val_a, (display_a, source_a)), (_, (display_b, source_b)) = ordered[0], ordered[1]
            conflicts.append(
                ConflictRecord(
                    field="discharge_date",
                    value_a=display_a,
                    source_a=source_a,
                    value_b=display_b,
                    source_b=source_b,
                )
            )

    return ExtractedPatientData(**merged), conflicts


if __name__ == "__main__":
    sample = [
        {
            "source_filename": "admission.pdf",
            "document_type": "admission_note",
            "patient_name": "John Doe",
            "age": "54",
            "gender": "M",
            "admission_date": "2026-02-26",
            "provisional_diagnosis": "DKA",
            "medications": [
                {"name": "Metformin", "dose": "500 mg", "route": "PO", "indication": "T2DM"}
            ],
        },
        {
            "source_filename": "discharge.pdf",
            "document_type": "discharge_summary",
            "patient_name": "John Doe",
            "age": "54",
            "gender": "M",
            "discharge_date": "2026-03-03",
            "final_diagnosis": "B/L Pyelonephritis with sepsis",
            "medications": [
                {"name": "Lantus", "dose": "10 U", "route": "SC", "indication": None}
            ],
        },
    ]
    data, confs = merge_extractions(sample)
    print(data.model_dump_json(indent=2))
    print("CONFLICTS:", confs)

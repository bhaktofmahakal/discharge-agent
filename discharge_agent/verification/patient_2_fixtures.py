"""Synthetic raw-extraction fixtures that match the kind of data the assignment
describes for Patient 2.

These fixtures are used by `verify_critical_behaviors.py` to prove the
agent's conflict-detection and reconciliation logic fires on the specific
text the assignment describes, without requiring a real Claude API call.

The fixtures are NOT clinical ground truth; they are the *minimum* structured
input that should trigger each of the three critical behaviors:

  (a) CULTURE vs DIAGNOSIS: urine culture says "no significant bacteriuria"
      but a consultation sheet says "B/L pyelonephritis".
  (b) MISSING ADMISSION MEDS: admission-note source mentions "Ayurvedic
      medication for T2DM" but no drug list was extracted.
  (c) DISCHARGE DATE CONFLICT: doctor note says 02/03/2026, nursing note
      says 03/03/2026.
"""

from __future__ import annotations

from typing import Any, Dict, List


PATIENT_2_SYNTHETIC_EXTRACTIONS: List[Dict[str, Any]] = [
    {
        "source_filename": "admission_note_26_02_2026.pdf",
        "document_type": "admission_note",
        "patient_name": "REDACTED",
        "age": "54",
        "gender": "male",
        "mrn": "REDACTED",
        "admission_date": "2026-02-26",
        "chief_complaint": "Vomiting, abdominal pain, polyuria for 2 days",
        "history_of_present_illness": (
            "Known case of Type 2 diabetes mellitus on Metformin and Ayurvedic "
            "medication, admitted with 2-day history of vomiting and abdominal pain."
        ),
        "provisional_diagnosis": "Diabetic ketoacidosis",
        "allergies": "No known drug allergies",
        "medications": [],
        "lab_results": [
            {
                "test": "Blood glucose",
                "value": "412",
                "unit": "mg/dL",
                "reference_range": "70-140",
                "date": "2026-02-26",
                "status": "final",
            },
            {
                "test": "pH (arterial)",
                "value": "7.18",
                "unit": None,
                "reference_range": "7.35-7.45",
                "date": "2026-02-26",
                "status": "final",
            },
        ],
    },
    {
        "source_filename": "lab_report_urine_culture_27_02_2026.pdf",
        "document_type": "lab_report",
        "lab_results": [
            {
                "test": "Urine culture and sensitivity",
                "value": "No significant bacteriuria, colony count < 10,000 CFU/mL",
                "unit": None,
                "reference_range": None,
                "date": "2026-02-27",
                "status": "final",
            },
            {
                "test": "Blood culture",
                "value": "PENDING",
                "unit": None,
                "reference_range": None,
                "date": "2026-02-27",
                "status": "pending",
            },
        ],
    },
    {
        "source_filename": "consultation_urology_27_02_2026.pdf",
        "document_type": "consultation_note",
        "date": "2026-02-27",
        "consulting_specialty": "Urology",
        "diagnosis_mentioned": "B/L Pyelonephritis",
        "advice_given": [
            "Start IV antibiotics empirically; await culture sensitivity.",
            "Repeat urine culture in 48 hours.",
        ],
    },
    {
        "source_filename": "consultation_medicine_28_02_2026.pdf",
        "document_type": "consultation_note",
        "date": "2026-02-28",
        "consulting_specialty": "Internal Medicine",
        "diagnosis_mentioned": "Bilateral acute pyelonephritis",
        "advice_given": [
            "Continue IV antibiotics per sensitivity.",
            "Reassess after 48 hours.",
        ],
    },
    {
        "source_filename": "discharge_doctor_note_02_03_2026.pdf",
        "document_type": "discharge_summary",
        "patient_name": "REDACTED",
        "age": "54",
        "gender": "male",
        "mrn": "REDACTED",
        "admission_date": "2026-02-26",
        "discharge_date": "02/03/2026",
        "final_diagnosis": "B/L Pyelonephritis on a background of Type 2 diabetes mellitus (DKA on admission, resolved)",
        "follow_up_instructions": (
            "Review blood culture result in 48 hours. "
            "Repeat urine culture in 1 week. "
            "Endocrinology follow-up in 2 weeks."
        ),
        "discharge_condition": "Stable, ambulating, afebrile for 24 hours.",
        "weight_kg": "68",
        "medications": [
            {
                "name": "Metformin",
                "dose": "500 mg",
                "route": "PO",
                "frequency": "BD",
                "dates": "ongoing",
                "indication": "T2DM",
            },
            {
                "name": "Meropenem",
                "dose": "1 g",
                "route": "IV",
                "frequency": "q8h",
                "dates": "x 7 days",
                "indication": "B/L Pyelonephritis",
            },
        ],
    },
    {
        "source_filename": "nursing_discharge_summary_03_03_2026.pdf",
        "document_type": "nursing_note",
        "date": "2026-03-03",
        "discharge_date": "03/03/2026",
        "clinical_events": [
            "Patient discharged on request in the evening per family preference.",
            "Discharge weight 68 kg.",
            "Vitals stable at discharge.",
        ],
        "medications_given": [
            "Metformin 500 mg PO BD",
            "Meropenem 1 g IV q8h",
        ],
    },
    {
        "source_filename": "ct_kub_report_28_02_2026.pdf",
        "document_type": "radiology_report",
        "modality": "CT KUB",
        "findings": [
            "Bilateral renal parenchymal changes, features suggestive of pyelonephritis.",
            "Contrast study recommended for further characterisation; not done during this admission.",
        ],
        "impression": [
            "Features suggestive of bilateral pyelonephritis; contrast study recommended but not performed.",
        ],
    },
]

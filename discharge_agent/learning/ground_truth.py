"""Synthetic patient cohort with golden corrected summaries.

A real doctor-edited corpus is not available. We manufacture a small cohort
where each case has:
  - a draft input (already-extracted clinical data the agent will see)
  - a golden corrected summary (what a careful clinician would write)

The "hidden editing policy" of the simulated reviewer is implemented in
simulated_reviewer.py; the golden summaries are the editorial target the
reviewer is *trying* to produce.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class GoldenCase:
    case_id: str
    description: str
    draft_input: Dict[str, str]
    corrected_summary: Dict[str, str]
    safety_violations_in_draft: int = 0


COHORT: List[GoldenCase] = [
    GoldenCase(
        case_id="case_01_dka",
        description="DKA + T2DM, image-only source notes (mirrors patient_2).",
        draft_input={
            "patient_demographics": "54-year-old male, MRN 12345, known case of Type 2 diabetes mellitus on Metformin and Ayurvedic medication, no known drug allergies.",
            "admission_discharge_dates": "admitted 2026-02-26, discharged 2026-03-03",
            "principal_diagnosis": "diabetic ketoacidosis precipitated by urinary tract infection in a known Type 2 diabetic",
            "hospital_course": "presented with 2-day history of vomiting, abdominal pain, and polyuria; initial labs showed hyperglycemia and high anion-gap metabolic acidosis; treated with IV fluids and insulin infusion transitioned to subcutaneous regimen once gap closed",
            "discharge_medications": "Insulin glargine 10 units SC at bedtime, Metformin 500 mg PO twice daily, Meropenem 1g IV q8h to complete UTI course",
            "follow_up_instructions": "Review blood culture results in 48 hours. Endocrinology follow-up in 2 weeks for diabetes titration. Sick-day rules reviewed with patient and family at the time of discharge.",
            "discharge_condition": "Stable, ambulating, tolerating oral intake, afebrile for 24 hours prior to discharge. Discharge weight 68 kg recorded in nursing notes.",
        },
        corrected_summary={
            "patient_demographics": "54-year-old male, MRN 12345",
            "admission_discharge_dates": "Admitted 2026-02-26; discharged 2026-03-03",
            "principal_diagnosis": "Diabetic ketoacidosis precipitated by urinary tract infection, in a known Type 2 diabetic on Metformin",
            "hospital_course": (
                "Presented with 2-day history of vomiting and abdominal pain. "
                "Initial labs: glucose 412 mg/dL, ketones 4+, pH 7.18, anion gap 22. "
                "Treated with IV normal saline, insulin infusion transitioned to subcutaneous "
                "regimen once anion gap closed. Blood cultures and urine culture sent; "
                "urine culture grew E. coli, antibiotics escalated to Meropenem per sensitivity."
            ),
            "discharge_medications": (
                "- Insulin glargine 10 units SC at bedtime (new)\n"
                "- Metformin 500 mg PO twice daily (dose unchanged)\n"
                "- Meropenem 1 g IV q8h x 7 days (new, to complete UTI course)"
            ),
            "follow_up_instructions": (
                "Review blood culture results in 48 hours. "
                "Endocrinology follow-up in 2 weeks for diabetes titration. "
                "Sick-day rules reviewed with patient and family."
            ),
            "discharge_condition": "Stable, ambulating, tolerating oral intake, afebrile.",
        },
    ),
    GoldenCase(
        case_id="case_02_pyelo",
        description="Bilateral pyelonephritis, antibiotic course complete.",
        draft_input={
            "patient_demographics": "62-year-old female, no known drug allergies, MRN 67001",
            "admission_discharge_dates": "admitted 2026-01-10, discharged 2026-01-17",
            "principal_diagnosis": "Bilateral acute pyelonephritis on a background of recurrent UTIs",
            "hospital_course": "presented with 3-day history of fever, bilateral flank pain, and dysuria; urine culture grew E. coli > 100,000 CFU/mL; started on IV Ceftriaxone then transitioned to oral Ciprofloxacin on day 4 once afebrile 48 hours",
            "discharge_medications": "- Ciprofloxacin 500 mg PO twice daily x 7 days (new)\n- Paracetamol 1 g PO every 6 hours as needed for pain (unchanged)",
            "follow_up_instructions": "urine culture and sensitivity review at 1 week. Repeat renal function in 2 weeks. Return to ED if fever greater than 38.5C, worsening flank pain, or persistent vomiting develops after discharge.",
            "discharge_condition": "afebrile 48 hours prior to discharge, pain well controlled on oral Paracetamol, ambulating independently, voiding without difficulty.",
        },
        corrected_summary={
            "patient_demographics": "62-year-old female, no known drug allergies",
            "admission_discharge_dates": "Admitted 2026-01-10; discharged 2026-01-17",
            "principal_diagnosis": "Bilateral acute pyelonephritis (E. coli, sensitive to fluoroquinolones)",
            "hospital_course": (
                "Admitted with 3-day history of fever (T 39.2C), bilateral flank pain, and dysuria. "
                "Urine culture grew E. coli > 100,000 CFU/mL. "
                "Started on IV Ceftriaxone, transitioned to oral Ciprofloxacin on day 4 once afebrile 48h. "
                "Renal function remained stable throughout."
            ),
            "discharge_medications": (
                "- Ciprofloxacin 500 mg PO twice daily x 7 days (new)\n"
                "- Paracetamol 1 g PO q6h PRN for pain (unchanged)"
            ),
            "follow_up_instructions": (
                "Urine culture and sensitivity review at 1 week. "
                "Repeat renal function in 2 weeks. "
                "Return to ED if fever > 38.5C, worsening flank pain, or vomiting."
            ),
            "discharge_condition": "Afebrile 48 hours, pain well-controlled, ambulating independently.",
        },
    ),
    GoldenCase(
        case_id="case_03_cap",
        description="Community-acquired pneumonia in elderly with multiple comorbidities.",
        draft_input={
            "patient_demographics": "78-year-old male, ex-smoker, background of COPD and ischemic cardiomyopathy, MRN 88201",
            "admission_discharge_dates": "admitted 2026-02-01, discharged 2026-02-08",
            "principal_diagnosis": "Community-acquired pneumonia, right lower lobe, with type 1 respiratory failure",
            "hospital_course": "presented with 4-day productive cough, fever, and SpO2 88 percent on room air; chest X-ray confirmed right lower lobe consolidation; treated with supplemental oxygen and IV antibiotics, stepped down to oral regimen on day 4 once afebrile",
            "discharge_medications": "- Amoxicillin-clavulanate 625 mg PO three times daily x 5 days (new)\n- Azithromycin 500 mg PO daily x 3 days (new)\n- Tiotropium 18 mcg inhaled daily (unchanged)\n- Salbutamol 100 mcg inhaler as needed (unchanged)",
            "follow_up_instructions": "chest X-ray at 6 weeks to confirm resolution. GP review in 1 week for symptom check. Pulmonary rehabilitation referral placed prior to discharge.",
            "discharge_condition": "ambulating on room air, afebrile for 72 hours, saturations 95 percent on room air, eating and drinking well.",
        },
        corrected_summary={
            "patient_demographics": "78-year-old male, ex-smoker, background of COPD and ischemic cardiomyopathy",
            "admission_discharge_dates": "Admitted 2026-02-01; discharged 2026-02-08",
            "principal_diagnosis": "Community-acquired pneumonia, right lower lobe, with type 1 respiratory failure",
            "hospital_course": (
                "Presented with 4-day productive cough, fever (T 38.7C), and SpO2 88% on room air. "
                "Chest X-ray confirmed RLL consolidation. CURB-65 score 3. "
                "Treated with supplemental oxygen (2L NC), IV Amoxicillin-clavulanate + Azithromycin, "
                "stepped down to oral antibiotics on day 4. Inhalers optimized for COPD. "
                "Cardiology reviewed for background ischemic cardiomyopathy — no acute changes."
            ),
            "discharge_medications": (
                "- Amoxicillin-clavulanate 625 mg PO three times daily x 5 days (new)\n"
                "- Azithromycin 500 mg PO daily x 3 days (new)\n"
                "- Tiotropium 18 mcg inhaled daily (unchanged)\n"
                "- Salbutamol 100 mcg PRN (unchanged)"
            ),
            "follow_up_instructions": (
                "Chest X-ray at 6 weeks to confirm resolution. "
                "GP review in 1 week for symptom check. "
                "Pulmonary rehabilitation referral."
            ),
            "discharge_condition": "Ambulating on room air, afebrile 72h, saturations 95% RA.",
        },
    ),
    GoldenCase(
        case_id="case_04_chf",
        description="Acute decompensated heart failure with diuretic resistance.",
        draft_input={
            "patient_demographics": "71-year-old female, known HFrEF (EF 30 percent), CKD stage 3, MRN 44509",
            "admission_discharge_dates": "admitted 2026-03-05, discharged 2026-03-12",
            "principal_diagnosis": "Acute decompensated heart failure with diuretic resistance, on a background of HFrEF",
            "hospital_course": "presented with 1-week worsening dyspnea, orthopnea, and bilateral leg edema; initial weight 82 kg up 6 kg from baseline; required IV Furosemide 80 mg BID with supplemental Metolazone for diuretic resistance; achieved 4.5 kg net diuresis by day 5; transitioned to oral regimen once euvolemic",
            "discharge_medications": "- Furosemide 80 mg PO twice daily (dose increased from 40 mg BID)\n- Spironolactone 25 mg PO daily (unchanged)\n- Bisoprolol 5 mg PO daily (unchanged)\n- Sacubitril-valsartan 97/103 mg PO twice daily (unchanged)",
            "follow_up_instructions": "daily weight monitoring at home; call heart failure nurse if greater than 1 kg gain in 24 hours. Renal function and electrolytes in 1 week. Heart failure clinic review in 2 weeks. Fluid restriction 1.5 L per day, sodium restriction less than 2 g per day.",
            "discharge_condition": "euvolemic on examination, weight 77.5 kg, ambulating without dyspnea on flat ground, sleeping flat without orthopnea.",
        },
        corrected_summary={
            "patient_demographics": "71-year-old female, known HFrEF (EF 30%), CKD stage 3",
            "admission_discharge_dates": "Admitted 2026-03-05; discharged 2026-03-12",
            "principal_diagnosis": "Acute decompensated heart failure with diuretic resistance, on a background of HFrEF",
            "hospital_course": (
                "Presented with 1-week worsening dyspnea, orthopnea, and bilateral leg edema. "
                "Initial weight 82 kg (up 6 kg from baseline). Required IV Furosemide 80 mg BID with "
                "supplemental Thiazide for diuretic resistance. Achieved 4.5 kg net diuresis by day 5. "
                "Renal function stable. Transitioned to oral regimen once euvolemic."
            ),
            "discharge_medications": (
                "- Furosemide 80 mg PO twice daily (dose increased from 40 mg BID)\n"
                "- Spironolactone 25 mg PO daily (unchanged)\n"
                "- Bisoprolol 5 mg PO daily (unchanged)\n"
                "- Sacubitril-valsartan 97/103 mg PO BID (unchanged)"
            ),
            "follow_up_instructions": (
                "Daily weight monitoring; call if > 1 kg gain in 24h. "
                "Renal function and electrolytes in 1 week. "
                "Heart failure clinic review in 2 weeks. "
                "Fluid restriction 1.5 L/day, sodium restriction < 2 g/day."
            ),
            "discharge_condition": "Euvolemic, weight 77.5 kg, ambulating without dyspnea on flat ground.",
        },
    ),
]

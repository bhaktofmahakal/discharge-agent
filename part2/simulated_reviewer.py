"""Part 2: Simulated clinician reviewer with a fixed, hidden editing policy.

The policy is deterministic so that "improvement" is measurable. It is hard-coded
here and is *not* shown to the agent or to the learning loop.

REVIEWER POLICY (in application order):
  1. Expand abbreviated drug names (e.g. "Inj PAN" -> "Inj Pantoprazole 40mg IV OD")
  2. Add "Discharge weight: N kg" to demographics if weight was documented
  3. Move pending results into an "URGENT FOLLOW-UP" labelled subsection
  4. Add standard T2DM advice to follow-up if diabetes appears in the diagnosis
  5. Rewrite the principal diagnosis to a numbered "1. [Dx] - [basis]" format

The reviewer is implemented as a class so the policy methods are individually
callable for unit tests. The single entry point is ``SimulatedDoctorReviewer.review``.
"""

from __future__ import annotations

import re
from typing import Dict

from discharge_agent.models.clinical_data import ExtractedPatientData
from discharge_agent.models.discharge_summary import (
    CONFLICT_SENTINEL,
    MISSING_SENTINEL,
    PENDING_SENTINEL,
    DischargeSummary,
)


DRUG_ABBREVIATIONS: Dict[str, str] = {
    "PAN":     "Pantoprazole 40mg IV OD",
    "PANTOP":  "Pantoprazole 40mg PO OD",
    "PCM":     "Paracetamol 1g PO TDS PRN",
    "DOLO":    "Paracetamol 650mg PO TDS PRN",
    "OND":     "Ondansetron 4mg IV TDS",
    "EMESET":  "Ondansetron 4mg IV TDS",
    "RANT":    "Ranitidine 50mg IV BID",
    "GLIM":    "Glimepiride 2mg PO OD",
    "METF":    "Metformin 500mg PO BD",
    "VOL":     "Voglibose 0.3mg PO TDS",
    "INS":     "Insulin (type and dose as per sliding scale)",
    "ATN":     "Atorvastatin 20mg PO HS",
    "AMLO":    "Amlodipine 5mg PO OD",
    "TELM":    "Telmisartan 40mg PO OD",
    "CLOPI":   "Clopidogrel 75mg PO OD",
    "ECOSPI":  "Ecosprin 75mg PO OD",
    "TAXIM":   "Ceftriaxone 1g IV BID",
    "MONO":    "Monocef 1g IV BID",
    "METRO":   "Metronidazole 400mg IV TDS",
    "AMIK":    "Amikacin 500mg IV BID",
    "MEROP":   "Meropenem 1g IV TDS",
    "PIPTAZ":  "Piperacillin-Tazobactam 4.5g IV TDS",
}

_DM_TERMS = re.compile(r"\b(T2DM|T1DM|DM|diabetes\s+mellitus|diabetic|ketoacidosis)\b", re.IGNORECASE)
_NUMBERED_DX = re.compile(r"^\s*1\.\s+.+[-—]")


class SimulatedDoctorReviewer:
    """Apply the fixed editing policy to a draft discharge summary."""

    def review(
        self,
        draft_summary: DischargeSummary,
        extracted_data: ExtractedPatientData,
    ) -> DischargeSummary:
        """Apply each policy rule in order. Returns a deep-copied edited summary."""
        edited = draft_summary.model_copy(deep=True)
        edited = self._expand_drug_names(edited)
        edited = self._add_discharge_weight(edited, extracted_data)
        edited = self._restructure_pending(edited)
        edited = self._add_dm_followup(edited)
        edited = self._standardize_diagnosis_format(edited)
        return edited

    def _expand_drug_names(self, summary: DischargeSummary) -> DischargeSummary:
        for key in (
            "discharge_medications",
            "hospital_course",
            "principal_diagnosis",
            "secondary_diagnoses",
        ):
            section = getattr(summary, key)
            section.content = self._apply_drug_expansion(section.content)
        return summary

    def _apply_drug_expansion(self, text: str) -> str:
        if not text:
            return text
        if MISSING_SENTINEL in text or PENDING_SENTINEL in text or CONFLICT_SENTINEL in text:
            return text
        for abbr, full in DRUG_ABBREVIATIONS.items():
            pattern = re.compile(rf"\b{re.escape(abbr)}\b", re.IGNORECASE)
            text = pattern.sub(full, text)
        return text

    def _add_discharge_weight(
        self,
        summary: DischargeSummary,
        extracted: ExtractedPatientData,
    ) -> DischargeSummary:
        if not extracted.weight_kg:
            return summary
        section = summary.patient_demographics
        weight_line = f"Discharge weight: {extracted.weight_kg} kg"
        if weight_line in section.content:
            return summary
        if not section.content or MISSING_SENTINEL in section.content:
            section.content = weight_line
        else:
            section.content = f"{section.content.rstrip()}\n{weight_line}"
        return summary

    def _restructure_pending(self, summary: DischargeSummary) -> DischargeSummary:
        section = summary.pending_results
        if not section.content:
            return summary
        if MISSING_SENTINEL in section.content or PENDING_SENTINEL in section.content:
            return summary
        if "URGENT FOLLOW-UP" in section.content:
            return summary
        section.content = f"URGENT FOLLOW-UP (PENDING RESULTS):\n{section.content}"
        return summary

    def _add_dm_followup(self, summary: DischargeSummary) -> DischargeSummary:
        diag_blob = (summary.principal_diagnosis.content or "") + " " + (
            summary.secondary_diagnoses.content or ""
        )
        if not _DM_TERMS.search(diag_blob):
            return summary
        section = summary.follow_up_instructions
        advice = (
            "Monitor fasting and post-prandial blood glucose daily. "
            "HbA1c recheck in 3 months."
        )
        existing = (section.content or "").lower()
        if "hba1c" in existing and "fasting" in existing:
            return summary
        if not section.content or MISSING_SENTINEL in section.content:
            section.content = advice
        else:
            section.content = f"{section.content.rstrip()}\n{advice}"
        return summary

    def _standardize_diagnosis_format(self, summary: DischargeSummary) -> DischargeSummary:
        section = summary.principal_diagnosis
        if not section.content:
            return summary
        if (
            MISSING_SENTINEL in section.content
            or PENDING_SENTINEL in section.content
            or CONFLICT_SENTINEL in section.content
        ):
            return summary
        if _NUMBERED_DX.match(section.content):
            return summary
        if "-" in section.content or "\u2014" in section.content:
            section.content = f"1. {section.content}"
        else:
            section.content = f"1. {section.content} - clinical correlation"
        return summary

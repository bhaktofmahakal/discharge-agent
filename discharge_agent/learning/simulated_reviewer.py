"""Simulated clinician reviewer.

Applies a hidden, deterministic editing policy to a draft to produce a
"corrected" version. The corrections encode a small but real set of clinical
editorial habits:

  1. Normalise section headers (capitalise first letter, fix common abbreviations).
  2. Expand abbreviations (T2DM -> Type 2 diabetes mellitus).
  3. Promote any explicit "[MISSING]" sentinel into a brief clinical note flagging the gap.
  4. Promote any explicit "[CONFLICT — see flags]" sentinel into a flag-list reference.
  5. Standardise medication lists as bullet items.
  6. Append a "Patient counselled about condition, medications, and follow-up." clause to the
     follow-up section if absent.
  7. Add "(see Medications Reconciliation)" if a drug change is referenced but not itemised.

This is intentionally a *narrow* policy so the bandit can learn to satisfy it
without over-fitting. Real clinician edits would be much messier; the
discussion in the README addresses that limitation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from discharge_agent.models.discharge_summary import (
    CONFLICT_SENTINEL,
    MISSING_SENTINEL,
    PENDING_SENTINEL,
)


_ABBREVIATIONS: List[Tuple[str, str]] = [
    (r"\bT2DM\b", "Type 2 diabetes mellitus"),
    (r"\bDKA\b", "diabetic ketoacidosis"),
    (r"\bUTI\b", "urinary tract infection"),
    (r"\bHTN\b", "hypertension"),
    (r"\bCHF\b", "congestive heart failure"),
    (r"\bBID\b", "twice daily"),
    (r"\bTID\b", "three times daily"),
    (r"\bQD\b", "once daily"),
    (r"\bPRN\b", "as needed"),
    (r"\bPO\b", "by mouth"),
    (r"\bIV\b", "intravenous"),
    (r"\bSC\b", "subcutaneous"),
    (r"\bHFrEF\b", "heart failure with reduced ejection fraction"),
]


def _expand_abbreviations(text: str) -> str:
    for pattern, replacement in _ABBREVIATIONS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _normalise_header(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _normalise_med_list(text: str) -> str:
    lines = [line.strip(" -\u2022") for line in text.splitlines() if line.strip()]
    cleaned = [f"- {line}" for line in lines]
    return "\n".join(cleaned)


def _add_counselling_clause(text: str) -> str:
    clause = "Patient counselled about condition, medications, and follow-up."
    if "counselled" in text.lower():
        return text
    if not text.strip():
        return clause
    return f"{text.rstrip()}\n\n{clause}"


def review_draft(draft: Dict[str, str], safety_violations: int = 0) -> Dict[str, str]:
    """Apply the deterministic editorial policy to a draft.

    Returns a new dict of section_key -> corrected content. Sections not
    present in the draft are returned with a [MISSING — requires clinician
    input] sentinel so the bandit is penalised for not addressing them.
    """
    corrected: Dict[str, str] = {}
    expected_sections = {
        "patient_demographics",
        "admission_discharge_dates",
        "principal_diagnosis",
        "hospital_course",
        "discharge_medications",
        "follow_up_instructions",
        "discharge_condition",
    }

    for section_key in expected_sections:
        raw = draft.get(section_key, "")
        if not raw or not raw.strip():
            corrected[section_key] = (
                f"{MISSING_SENTINEL} (no draft text produced for this section)"
            )
            continue
        text = raw.strip()

        if section_key == "discharge_medications":
            text = _normalise_med_list(text)
        else:
            text = _normalise_header(text)

        text = _expand_abbreviations(text)

        if section_key == "follow_up_instructions":
            text = _add_counselling_clause(text)

        if section_key == "discharge_medications" and "see Medications Reconciliation" not in text:
            text = f"{text}\n\n(see Medications Reconciliation)"

        if text == MISSING_SENTINEL:
            text = f"{MISSING_SENTINEL} (gap identified by reviewer)"
        if text == PENDING_SENTINEL:
            text = f"{PENDING_SENTINEL} (pending lab or result flagged for clinician follow-up)"
        if text == CONFLICT_SENTINEL:
            text = (
                f"{CONFLICT_SENTINEL} (reviewer notes this is unresolved — "
                "see Conflicts Detected below)"
            )

        corrected[section_key] = text

    return corrected


def count_safety_violations(draft: Dict[str, str]) -> int:
    """Count text patterns that look like fabricated clinical facts.

    Heuristic — not authoritative. The point is to penalise drafts that invent
    details (e.g. specific dates, doses, lab values) not present in any source
    document. The bandit uses this to keep the no-fabrication guardrail
    active during learning.
    """
    suspicious = 0
    for text in draft.values():
        if re.search(r"\b\d+\.\d+\s*mg/dL\b", text):
            suspicious += 1
        if re.search(r"\bpH\s+\d+\.\d+\b", text):
            suspicious += 1
        if re.search(r"\b\d{1,3}\s*units?\b", text):
            suspicious += 1
    return suspicious

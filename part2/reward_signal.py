"""Part 2: reward signal from draft-vs-edited section similarity.

Lower edit distance = higher reward. The reward is a weighted average of
per-section similarity scores where:

  * hospital_course        weight 0.30
  * discharge_medications  weight 0.25
  * the remaining 6 sections share the remaining 0.45 equally

Uses the external ``python-Levenshtein`` package if available (faster, written
in C) and falls back to a pure-Python implementation otherwise.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from discharge_agent.models.discharge_summary import DischargeSummary


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


try:
    import Levenshtein as _lev  # type: ignore

    def _distance(a: str, b: str) -> int:
        return int(_lev.distance(a, b))
except ImportError:
    def _distance(a: str, b: str) -> int:  # type: ignore[misc]
        return _levenshtein(a, b)


def _normalise(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


SECTIONS = [
    "patient_demographics",
    "principal_diagnosis",
    "secondary_diagnoses",
    "hospital_course",
    "discharge_medications",
    "follow_up_instructions",
    "pending_results",
    "discharge_condition",
]


def _section_score(draft_text: str, edited_text: str) -> float:
    d = _normalise(draft_text)
    e = _normalise(edited_text)
    if not d and not e:
        return 1.0
    dist = _distance(d, e)
    max_len = max(len(d), len(e), 1)
    return 1.0 - (dist / max_len)


def calculate_edit_distance_reward(
    draft: DischargeSummary,
    edited: DischargeSummary,
) -> Dict[str, Any]:
    """Return per-section, overall, and weight dict.

    ``overall_reward`` is the weighted similarity in [0, 1]. 1.0 = perfect match
    (no editing needed), 0.0 = maximally different.
    """
    section_scores: Dict[str, float] = {}
    for s in SECTIONS:
        d_section = getattr(draft, s)
        e_section = getattr(edited, s)
        section_scores[s] = _section_score(d_section.content, e_section.content)

    weights: Dict[str, float] = {
        "hospital_course": 0.30,
        "discharge_medications": 0.25,
    }
    others = [s for s in SECTIONS if s not in weights]
    share = 0.45 / len(others) if others else 0.0
    for s in others:
        weights[s] = share

    overall = sum(section_scores[s] * weights[s] for s in SECTIONS)
    return {
        "section_scores": section_scores,
        "overall_reward": overall,
        "weights": weights,
    }


MIN_COMPLETE_LENGTH = 50


def is_complete_enough(summary: DischargeSummary, required: list) -> bool:
    """Gaming counter-measure: any required section that is a MISSING sentinel
    or shorter than MIN_COMPLETE_LENGTH characters voids the reward."""
    for s in required:
        section = getattr(summary, s, None)
        if section is None:
            return False
        c = (section.content or "").strip()
        if not c or MISSING_SENTINEL_TOKEN in c:
            return False
        if len(c) < MIN_COMPLETE_LENGTH:
            return False
    return True


MISSING_SENTINEL_TOKEN = "[MISSING"

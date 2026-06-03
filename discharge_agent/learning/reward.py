"""Part 2: reward signal from draft-vs-corrected pairs."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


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


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def section_edit_distance(draft_content: str, corrected_content: str) -> int:
    """Raw Levenshtein between normalised draft and corrected section content."""
    return _levenshtein(_normalise(draft_content), _normalise(corrected_content))


def normalised_edit_distance(draft_content: str, corrected_content: str) -> float:
    """Edit distance normalised to [0, 1] where 0 == identical, 1 == completely different."""
    a, b = _normalise(draft_content), _normalise(corrected_content)
    if not a and not b:
        return 0.0
    return _levenshtein(a, b) / max(len(a), len(b), 1)


def section_match_rate(draft_sections: Dict[str, str], corrected_sections: Dict[str, str]) -> float:
    """Fraction of sections whose normalised edit distance is below 0.25.

    A 25%-of-length threshold is a forgiving "match" — it rewards getting the
    key clinical facts right without penalising the agent for stylistic
    differences.
    """
    if not corrected_sections:
        return 0.0
    matches = 0
    for key, corrected in corrected_sections.items():
        draft = draft_sections.get(key, "")
        if normalised_edit_distance(draft, corrected) <= 0.25:
            matches += 1
    return matches / len(corrected_sections)


def reward(
    draft_sections: Dict[str, str],
    corrected_sections: Dict[str, str],
    safety_penalties: int = 0,
) -> float:
    """Composite reward: 1 - normalised edit distance, minus safety penalties.

    Returns a value in (-inf, 1.0] where 1.0 = perfect match, 0 = completely
    different, negative = violated safety. Safety penalties subtract from the
    reward so the bandit will learn to avoid prompts that produce fabrication
    even if they reduce edit distance.
    """
    if not corrected_sections:
        return 0.0
    per_section = []
    for key, corrected in corrected_sections.items():
        draft = draft_sections.get(key, "")
        per_section.append(1.0 - normalised_edit_distance(draft, corrected))
    base = sum(per_section) / len(per_section)
    return base - 0.1 * safety_penalties


def per_section_breakdown(
    draft_sections: Dict[str, str],
    corrected_sections: Dict[str, str],
) -> List[Tuple[str, float]]:
    """Return (section_key, normalised_distance) pairs for logging."""
    return [
        (key, normalised_edit_distance(draft_sections.get(key, ""), corrected))
        for key, corrected in corrected_sections.items()
    ]

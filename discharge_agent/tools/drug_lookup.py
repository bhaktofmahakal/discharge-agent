"""Mock drug interaction lookup tool."""

from __future__ import annotations

import re
from itertools import combinations
from typing import Dict, List, Tuple

from discharge_agent.models.clinical_data import Flag
from discharge_agent.output.trace import trace_emitter
from discharge_agent.tools import ToolResult


MOCK_INTERACTIONS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("meropenem", "valproate"): {
        "severity": "major",
        "interaction": "Meropenem significantly reduces valproate serum levels, risk of seizures",
        "recommendation": "Avoid combination. Monitor valproate levels closely if used.",
    },
    ("metformin", "contrast_dye"): {
        "severity": "major",
        "interaction": "Risk of contrast-induced nephropathy and lactic acidosis",
        "recommendation": "Hold metformin 48h before and after contrast administration.",
    },
    ("lantus", "meropenem"): {
        "severity": "info",
        "interaction": "No direct pharmacological interaction known",
        "recommendation": "Monitor glucose — infection/antibiotics can affect glycemic control.",
    },
    ("nonsteroidal", "warfarin"): {
        "severity": "major",
        "interaction": "Increased bleeding risk",
        "recommendation": "Avoid or use with caution. Monitor INR.",
    },
    ("tramadol", "ssri"): {
        "severity": "major",
        "interaction": "Risk of serotonin syndrome",
        "recommendation": "Avoid combination. Use alternative analgesic.",
    },
}


class DrugLookupTool:
    """Mocked interaction checker with exact and partial drug-name matching."""

    tool_name = "DrugLookupTool"

    def check_interaction(self, drug_a: str, drug_b: str) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "check_interaction",
            {"drug_a": drug_a, "drug_b": drug_b},
        )

        try:
            normalized_a = self._normalize(drug_a)
            normalized_b = self._normalize(drug_b)
            match = self._find_interaction(normalized_a, normalized_b)

            if match is None:
                result = ToolResult(
                    success=True,
                    data={
                        "severity": "none",
                        "interaction": "No known interaction in database (mock)",
                        "note": "This is a mock tool",
                    },
                )
            else:
                key, interaction = match
                severity = self._flag_severity(interaction["severity"])
                flag = Flag(
                    field="medication_interaction",
                    severity=severity,
                    reason=interaction["interaction"],
                    action_required=interaction["recommendation"],
                )
                result = ToolResult(
                    success=True,
                    data={
                        **interaction,
                        "matched_pair": list(key),
                        "input_pair": [drug_a, drug_b],
                    },
                    flags_raised=[flag],
                )

            trace_emitter.log_tool_result(
                self.tool_name,
                "check_interaction",
                result.success,
                result.data,
                result.error,
            )
            return result
        except Exception as exc:
            result = ToolResult(success=False, data=None, error=str(exc))
            trace_emitter.log_tool_result(
                self.tool_name,
                "check_interaction",
                result.success,
                result.data,
                result.error,
            )
            return result

    def check_medications_list(self, medications: List[str]) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "check_medications_list",
            {"medications": medications},
        )

        try:
            interactions: List[dict[str, object]] = []
            flags: List[Flag] = []

            for drug_a, drug_b in combinations(medications, 2):
                result = self.check_interaction(drug_a, drug_b)
                if not result.success:
                    continue

                severity = result.data.get("severity") if isinstance(result.data, dict) else None
                if severity != "none":
                    interaction = {
                        "drug_a": drug_a,
                        "drug_b": drug_b,
                        **result.data,
                    }
                    interactions.append(interaction)
                    for flag in result.flags_raised:
                        if severity == "major":
                            flag.severity = "critical"
                        flags.append(flag)

            result = ToolResult(success=True, data=interactions, flags_raised=flags)
            trace_emitter.log_tool_result(
                self.tool_name,
                "check_medications_list",
                result.success,
                result.data,
                result.error,
            )
            return result
        except Exception as exc:
            result = ToolResult(success=False, data=[], error=str(exc))
            trace_emitter.log_tool_result(
                self.tool_name,
                "check_medications_list",
                result.success,
                result.data,
                result.error,
            )
            return result

    @staticmethod
    def _normalize(drug_name: str) -> str:
        normalized = str(drug_name).lower().replace("_", " ").strip()
        return " ".join(normalized.split())

    @staticmethod
    def _flag_severity(interaction_severity: str) -> str:
        return "critical" if interaction_severity == "major" else "info"

    def _find_interaction(
        self, normalized_a: str, normalized_b: str
    ) -> tuple[tuple[str, str], dict[str, str]] | None:
        for key, interaction in MOCK_INTERACTIONS.items():
            key_a, key_b = key
            direct_match = self._drug_matches(normalized_a, key_a) and self._drug_matches(
                normalized_b, key_b
            )
            reverse_match = self._drug_matches(normalized_a, key_b) and self._drug_matches(
                normalized_b, key_a
            )
            if direct_match or reverse_match:
                return key, interaction
        return None

    @staticmethod
    def _drug_matches(input_name: str, known_name: str) -> bool:
        canonical_input = re.sub(r"[^a-z0-9]+", "", input_name)
        canonical_known = re.sub(r"[^a-z0-9]+", "", known_name)
        return (
            canonical_input == canonical_known
            or canonical_known in canonical_input
            or canonical_input in canonical_known
        )


if __name__ == "__main__":
    tool = DrugLookupTool()
    print(tool.check_interaction("Inj Meropenem", "Valproate"))
    print(tool.check_medications_list(["metformin", "contrast dye", "lantus"]))

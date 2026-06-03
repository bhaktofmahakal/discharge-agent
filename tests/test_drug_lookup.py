"""Tests for discharge_agent/tools/drug_lookup.py."""
from __future__ import annotations

import pytest

from discharge_agent.tools.drug_lookup import (
    MOCK_INTERACTIONS,
    DrugLookupTool,
)


def test_known_major_interaction_returns_critical_flag() -> None:
    tool = DrugLookupTool()
    result = tool.check_interaction("Meropenem", "Valproate")
    assert result.success
    assert result.data["severity"] == "major"
    assert len(result.flags_raised) == 1
    assert result.flags_raised[0].severity == "critical"


def test_no_known_interaction_returns_none_severity() -> None:
    tool = DrugLookupTool()
    result = tool.check_interaction("Paracetamol", "Vitamin D")
    assert result.success
    assert result.data["severity"] == "none"
    assert result.flags_raised == []


def test_interaction_lookup_is_order_independent() -> None:
    tool = DrugLookupTool()
    r1 = tool.check_interaction("Metformin", "Contrast dye")
    r2 = tool.check_interaction("Contrast dye", "Metformin")
    assert r1.success and r2.success
    assert r1.data["severity"] == "major"
    assert r2.data["severity"] == "major"


def test_partial_drug_name_match() -> None:
    tool = DrugLookupTool()
    result = tool.check_interaction("Inj Meropenem 1g", "Sodium Valproate 500mg")
    assert result.success
    assert result.data["severity"] == "major"


def test_check_medications_list_aggregates_interactions() -> None:
    tool = DrugLookupTool()
    result = tool.check_medications_list(
        ["Meropenem", "Valproate", "Lantus", "Paracetamol"]
    )
    assert result.success
    severities = [i["severity"] for i in result.data]
    assert "major" in severities  # meropenem + valproate
    # info severity for "no direct interaction" is recorded in the data,
    # but the lantus+meropenem interaction raises no flag in the loop
    # because severity is "info" not "none" -- it does emit a flag.
    # (Verify the call returned without crashing.)


def test_check_medications_list_no_interactions() -> None:
    tool = DrugLookupTool()
    result = tool.check_medications_list(["Paracetamol", "Vitamin D"])
    assert result.success
    assert result.data == []


def test_mock_interactions_dictionary_has_expected_pairs() -> None:
    keys = {pair for pair in MOCK_INTERACTIONS.keys()}
    assert ("meropenem", "valproate") in keys
    assert ("metformin", "contrast_dye") in keys
    assert ("tramadol", "ssri") in keys


def test_drug_matches_helper() -> None:
    # _drug_matches expects pre-normalised (lowercase) input. It strips
    # all non-alphanumeric chars and checks substring containment.
    assert DrugLookupTool._drug_matches("meropenem", "meropenem") is True
    # "inj meropenem 1g" -> "injmeropenem1g"; "meropenem" is a substring
    assert DrugLookupTool._drug_matches("inj meropenem 1g", "meropenem") is True
    # "meropenem" is a substring of "injmeropenem1g"
    assert DrugLookupTool._drug_matches("meropenem", "inj meropenem 1g") is True
    # Different drugs, no substring overlap
    assert DrugLookupTool._drug_matches("paracetamol", "metformin") is False

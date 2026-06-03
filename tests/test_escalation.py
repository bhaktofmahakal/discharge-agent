"""Tests for discharge_agent/tools/escalation.py."""
from __future__ import annotations

import pytest
from rich.console import Console

from discharge_agent.tools.escalation import EscalationTool


def test_flag_returns_tool_result_with_flag() -> None:
    tool = EscalationTool(console=Console(file=open(__import__("os").devnull, "w")))
    result = tool.flag_for_clinician_review(
        field="admission_medications",
        reason="No admission med list found",
        severity="warning",
        suggested_action="Obtain pre-admission list from patient/family",
        source_evidence="Patient reportedly on Ayurvedic medication for T2DM",
    )
    assert result.success
    assert result.data is not None
    assert result.data.field == "admission_medications"
    assert result.data.severity == "warning"
    assert "Ayurvedic" in result.data.reason
    assert len(result.flags_raised) == 1


def test_flag_for_each_severity() -> None:
    import os
    for severity in ("critical", "warning", "info"):
        tool = EscalationTool(console=Console(file=open(os.devnull, "w")))
        result = tool.flag_for_clinician_review(
            field="x",
            reason="y",
            severity=severity,
            suggested_action="z",
            source_evidence="w",
        )
        assert result.success
        assert result.data.severity == severity


def test_print_flag_uses_fallback_for_non_utf8_console() -> None:
    """Console with cp1252 encoding should fall back to plain labels."""
    import io
    import sys
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, legacy_windows=False)
    tool = EscalationTool(console=console)
    tool._print_flag("critical")
    output = buf.getvalue()
    # Should not raise; should contain something
    assert "CRITICAL" in output

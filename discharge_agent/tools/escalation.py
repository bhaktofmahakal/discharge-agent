"""Clinician review escalation tool."""

from __future__ import annotations

from typing import Literal

from rich.console import Console

from discharge_agent.models.clinical_data import Flag
from discharge_agent.output.trace import trace_emitter
from discharge_agent.tools import ToolResult


class EscalationTool:
    """Raise clinician-review flags without throwing exceptions."""

    tool_name = "EscalationTool"

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def flag_for_clinician_review(
        self,
        field: str,
        reason: str,
        severity: Literal["critical", "warning", "info"],
        suggested_action: str,
        source_evidence: str,
    ) -> ToolResult:
        trace_emitter.log_tool_call(
            self.tool_name,
            "flag_for_clinician_review",
            {
                "field": field,
                "reason": reason,
                "severity": severity,
                "suggested_action": suggested_action,
                "source_evidence": source_evidence,
            },
        )

        flag = Flag(
            field=field,
            severity=severity,
            reason=f"{reason} Source evidence: {source_evidence}",
            action_required=suggested_action,
        )

        self._print_flag(severity)

        result = ToolResult(success=True, data=flag, flags_raised=[flag])

        trace_emitter.log_tool_result(
            self.tool_name,
            "flag_for_clinician_review",
            result.success,
            result.data,
            result.error,
        )
        return result

    def _print_flag(self, severity: str) -> None:
        if not self._console_can_encode(self._label_text(severity)):
            self._print_flag_fallback(severity)
            return

        if severity == "critical":
            self.console.print("[bold red]🚨 CRITICAL FLAG[/bold red]")
        elif severity == "warning":
            self.console.print("[bold yellow]⚠️  WARNING FLAG[/bold yellow]")
        else:
            self.console.print("[blue]ℹ️  INFO FLAG[/blue]")

    @staticmethod
    def _label_text(severity: str) -> str:
        if severity == "critical":
            return "🚨 CRITICAL FLAG"
        if severity == "warning":
            return "⚠️  WARNING FLAG"
        return "ℹ️  INFO FLAG"

    def _console_can_encode(self, text: str) -> bool:
        encoding = getattr(self.console.file, "encoding", None) or "utf-8"
        try:
            text.encode(encoding)
            return True
        except UnicodeEncodeError:
            return False

    def _print_flag_fallback(self, severity: str) -> None:
        if severity == "critical":
            self.console.print("[bold red]CRITICAL FLAG[/bold red]")
        elif severity == "warning":
            self.console.print("[bold yellow]WARNING FLAG[/bold yellow]")
        else:
            self.console.print("[blue]INFO FLAG[/blue]")


if __name__ == "__main__":
    tool = EscalationTool()
    print(
        tool.flag_for_clinician_review(
            field="diagnosis",
            reason="Conflicting diagnosis documented",
            severity="warning",
            suggested_action="Clinician must resolve diagnosis before finalization",
            source_evidence="ER note says DKA; CT note suggests pyelonephritis",
        )
    )

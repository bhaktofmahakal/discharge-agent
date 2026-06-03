"""Trace emitter: collects per-step trace, prints to console, and persists to JSON.

Used in two ways:

  1. As a per-patient instance created in main.py:
        emitter = TraceEmitter(patient_id="patient_2")
        emitter.emit_step({...})
        emitter.print_summary()
        emitter.save_trace("outputs/patient_2_trace.json")

  2. As a module-level singleton for tool calls:
        from discharge_agent.output.trace import trace_emitter
        trace_emitter.log_tool_call("DrugLookupTool", "check_interaction", {...})
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.table import Table


class TraceEmitter:
    def __init__(self, patient_id: Optional[str] = None, console: Optional[Console] = None):
        self.patient_id = patient_id
        self.console = console or Console()
        self.steps: List[Dict[str, Any]] = []

    def emit_step(self, step_dict: Dict[str, Any]) -> None:
        self.steps.append(step_dict)
        tool = step_dict.get("tool_or_action", "")
        result = step_dict.get("result", "")
        self.console.print(f"  [dim]\u2192 {tool}:[/dim] {result}")

    def save_trace(self, output_path: str) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "patient_id": self.patient_id,
            "total_steps": len(self.steps),
            "generated_at": datetime.utcnow().isoformat(),
            "steps": self.steps,
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    def print_summary(self) -> None:
        table = Table(title="Agent Step Trace", show_lines=False)
        table.add_column("Step", style="dim", no_wrap=True)
        table.add_column("Reasoning", max_width=40, overflow="fold")
        table.add_column("Tool/Action", style="cyan")
        table.add_column("Result", max_width=30, overflow="fold")
        table.add_column("Next Decision", style="dim", max_width=20, overflow="fold")
        for step in self.steps:
            table.add_row(
                str(step.get("step", "?")),
                str(step.get("reasoning", ""))[:200],
                str(step.get("tool_or_action", "")),
                str(step.get("result", ""))[:200],
                str(step.get("next_decision", "")),
            )
        self.console.print(table)

    def log_tool_call(self, tool_name: str, method_name: str, inputs: Dict[str, Any]) -> None:
        self.console.print(
            f"[dim]tool_call {tool_name}.{method_name} inputs={inputs}[/dim]"
        )

    def log_tool_result(
        self,
        tool_name: str,
        method_name: str,
        success: bool,
        data: Any = None,
        error: Optional[str] = None,
    ) -> None:
        status = "success" if success else "failed"
        self.console.print(
            f"[dim]tool_result {tool_name}.{method_name} status={status} "
            f"data={data} error={error}[/dim]"
        )


trace_emitter = TraceEmitter()


if __name__ == "__main__":
    e = TraceEmitter(patient_id="patient_2")
    e.emit_step(
        {
            "step": 1,
            "reasoning": "Starting run",
            "tool_or_action": "ingest_all_pdfs",
            "inputs": {"task": "ingest_all_pdfs"},
            "result": "success=True, flags_raised=1",
            "next_decision": "continue_next_planned_task",
        }
    )
    e.print_summary()
    e.save_trace("outputs/patient_2_trace.json")

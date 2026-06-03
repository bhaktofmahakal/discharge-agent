"""Tests for discharge_agent/output/trace.py."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from rich.console import Console

from discharge_agent.output.trace import TraceEmitter


def _silent_console() -> Console:
    """Console that doesn't write to stdout (Windows cp1252 safe)."""
    return Console(file=open(os.devnull, "w", encoding="utf-8"),
                   force_terminal=False, legacy_windows=False)


def test_emit_step_appends_and_prints() -> None:
    emitter = TraceEmitter(patient_id="p1", console=_silent_console())
    emitter.emit_step({
        "step": 1,
        "reasoning": "test",
        "tool_or_action": "ingest",
        "result": "ok",
        "next_decision": "continue",
    })
    assert len(emitter.steps) == 1
    assert emitter.steps[0]["tool_or_action"] == "ingest"


def test_save_trace_writes_json(tmp_path: Path) -> None:
    emitter = TraceEmitter(patient_id="p1", console=_silent_console())
    emitter.emit_step({
        "step": 1,
        "tool_or_action": "x",
        "result": "ok",
        "next_decision": "y",
    })
    out = tmp_path / "trace.json"
    saved = emitter.save_trace(str(out))
    assert saved == out
    assert out.exists()
    data = json.loads(out.read_text())
    assert data["patient_id"] == "p1"
    assert data["total_steps"] == 1
    assert data["steps"][0]["tool_or_action"] == "x"


def test_save_trace_creates_parent_dirs(tmp_path: Path) -> None:
    emitter = TraceEmitter(patient_id="p1", console=_silent_console())
    out = tmp_path / "nested" / "dir" / "trace.json"
    emitter.save_trace(str(out))
    assert out.exists()


def test_log_tool_call_does_not_raise() -> None:
    emitter = TraceEmitter(console=_silent_console())
    emitter.log_tool_call("MyTool", "do_it", {"x": 1})


def test_log_tool_result_with_error() -> None:
    emitter = TraceEmitter(console=_silent_console())
    emitter.log_tool_result("MyTool", "do_it", success=False, error="boom")


def test_module_singleton_exists() -> None:
    from discharge_agent.output.trace import trace_emitter
    assert trace_emitter is not None
    assert isinstance(trace_emitter, TraceEmitter)


def test_print_summary_with_no_steps_does_not_raise() -> None:
    emitter = TraceEmitter(console=_silent_console())
    emitter.print_summary()

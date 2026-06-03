"""Tests for discharge_agent/main.py CLI argument parsing and the package's
public entry point.

The actual end-to-end run requires a real ANTHROPIC_API_KEY (or a dummy
key that will fail at LLM time) and a real PDF folder. We do not run the
end-to-end here -- that is covered by the manual smoke command. These
tests verify the CLI surface (--help, --patient-id required, --pdf-folder
optional, --output-dir optional).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_main_help_exits_0() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-m", "discharge_agent.main", "--help"],
        cwd=str(PROJECT_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(PROJECT_ROOT)},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0
    assert "--patient-id" in result.stdout
    assert "--pdf-folder" in result.stdout
    assert "--output-dir" in result.stdout


def test_main_without_patient_id_exits_2() -> None:
    """argparse exits 2 when a required flag is missing."""
    result = subprocess.run(
        [sys.executable, "-B", "-m", "discharge_agent.main"],
        cwd=str(PROJECT_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(PROJECT_ROOT)},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2


def test_main_with_nonexistent_pdf_folder_exits_1() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-m", "discharge_agent.main",
         "--patient-id", "no_such_patient"],
        cwd=str(PROJECT_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(PROJECT_ROOT)},
        capture_output=True, text=True, timeout=15,
    )
    # exits 1: PDF folder not found
    assert result.returncode == 1
    assert "not found" in result.stdout or "not found" in result.stderr

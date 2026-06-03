"""Tool package for extraction, reconciliation, lookup, escalation, and conflict detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from discharge_agent.models.clinical_data import Flag


@dataclass
class ToolResult:
    success: bool
    data: Any
    error: Optional[str] = None
    flags_raised: list[Flag] = field(default_factory=list)

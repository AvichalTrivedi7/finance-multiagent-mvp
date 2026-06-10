"""
Typed message schema for all inter-agent communication.
Nothing raw (no dicts) flows between agents — only these pydantic models.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RecommendationType(str, Enum):
    APPROVE = "APPROVE"
    DECLINE = "DECLINE"
    APPROVE_WITH_CONDITIONS = "APPROVE_WITH_CONDITIONS"
    ESCALATE = "ESCALATE"
    INSUFFICIENT_INFO = "INSUFFICIENT_INFO"


class AgentResponse(BaseModel):
    agent_name: str
    finding: dict[str, Any]          # structured result (score, flags, etc.)
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str                  # natural-language narration
    citations: list[str] = Field(default_factory=list)  # rule IDs or doc refs
    tokens_in: int = 0
    tokens_out: int = 0
    duration_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ConflictRecord(BaseModel):
    detected: bool
    description: str = ""
    resolution: str = ""
    resolution_tokens_in: int = 0
    resolution_tokens_out: int = 0


class SafetyEvent(BaseModel):
    event_type: str          # "PII_REDACTED", "INJECTION_BLOCKED", etc.
    detail: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MetricsRecord(BaseModel):
    request_id: str
    agents_called: list[str]
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_duration_ms: float = 0.0
    conflict: ConflictRecord
    safety_events: list[SafetyEvent] = Field(default_factory=list)
    agreement_signal: str = ""       # e.g. "RISK:APPROVE, FRAUD:CAUTION, COMPLIANCE:FLAG"


class Decision(BaseModel):
    request_id: str
    original_request: dict[str, Any]
    redacted_request: str
    recommendation: RecommendationType
    final_summary: str
    agent_responses: list[AgentResponse]
    conflict: ConflictRecord
    metrics: MetricsRecord
    timestamp: datetime = Field(default_factory=datetime.utcnow)

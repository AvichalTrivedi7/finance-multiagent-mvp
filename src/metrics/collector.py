"""
Metrics Collector — records per-query agent calls, timings, tokens, and safety events.
This is the audit trail. One instance per pipeline run.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.schemas import AgentResponse

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.schemas import MetricsRecord, ConflictRecord, SafetyEvent


class MetricsCollector:
    def __init__(self, request_id: str):
        self.request_id = request_id
        self._agent_calls: list["AgentResponse"] = []
        self._safety_events: list[SafetyEvent] = []
        self._agreement_signal: str = ""
        self._start_time = datetime.utcnow()

    def record_agent_call(self, response: "AgentResponse") -> None:
        self._agent_calls.append(response)

    def record_safety_event(self, event_type: str, detail: str) -> None:
        self._safety_events.append(SafetyEvent(event_type=event_type, detail=detail))

    def record_agreement(self, signal: str) -> None:
        self._agreement_signal = signal

    def build_record(self, conflict: ConflictRecord) -> MetricsRecord:
        total_in = sum(r.tokens_in for r in self._agent_calls)
        total_out = sum(r.tokens_out for r in self._agent_calls)
        total_in += conflict.resolution_tokens_in
        total_out += conflict.resolution_tokens_out
        elapsed = (datetime.utcnow() - self._start_time).total_seconds() * 1000

        return MetricsRecord(
            request_id=self.request_id,
            agents_called=[r.agent_name for r in self._agent_calls],
            total_tokens_in=total_in,
            total_tokens_out=total_out,
            total_duration_ms=elapsed,
            conflict=conflict,
            safety_events=self._safety_events,
            agreement_signal=self._agreement_signal,
        )

    def persist(self, record: MetricsRecord) -> None:
        """Append the run record to runs.jsonl for later analysis."""
        try:
            with open(config.RUNS_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(record.model_dump_json() + "\n")
        except Exception:
            pass  # Non-critical — don't break the pipeline for a log write

    def summary(self) -> str:
        lines = [
            f"Request: {self.request_id}",
            f"Agents called: {[r.agent_name for r in self._agent_calls]}",
            f"Total tokens: in={sum(r.tokens_in for r in self._agent_calls)}, "
            f"out={sum(r.tokens_out for r in self._agent_calls)}",
            f"Agreement: {self._agreement_signal}",
            f"Safety events: {len(self._safety_events)}",
        ]
        for r in self._agent_calls:
            lines.append(
                f"  {r.agent_name}: {r.duration_ms:.0f}ms, "
                f"in={r.tokens_in}, out={r.tokens_out}, conf={r.confidence:.2%}"
            )
        return "\n".join(lines)

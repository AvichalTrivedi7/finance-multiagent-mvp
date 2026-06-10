"""
BaseAgent: every specialist agent inherits from this.
Centralises timing, token recording, and the LLM client reference so
every agent is measured the same way.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.llm_client import LLMClient
    from src.metrics.collector import MetricsCollector
    from src.schemas import AgentResponse


class BaseAgent(ABC):
    def __init__(
        self,
        name: str,
        model: str,
        system_prompt: str,
        llm_client: "LLMClient",
        metrics: "MetricsCollector",
    ):
        self.name = name
        self.model = model
        self.system_prompt = system_prompt
        self.llm = llm_client
        self.metrics = metrics

    @abstractmethod
    def _run(self, request: dict[str, Any]) -> "AgentResponse":
        """Subclasses implement this with their agent logic."""

    def respond(self, request: dict[str, Any]) -> "AgentResponse":
        """Wraps _run with timing and metrics recording."""
        start = time.perf_counter()
        result = self._run(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        result.duration_ms = elapsed_ms
        self.metrics.record_agent_call(result)
        return result

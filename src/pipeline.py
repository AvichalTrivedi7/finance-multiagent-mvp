"""
Main pipeline: run_decision(request) -> Decision
Wires the full flow:
  safety redact -> coordinator route -> call experts ->
  coordinator consolidate/resolve -> advisory -> assemble Decision

Both the smoke test and the Streamlit UI call this function.
All orchestration logic lives here and in the coordinator.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.agents.advisory_agent import AdvisoryAgent
from src.agents.compliance_agent import ComplianceAgent
from src.agents.coordinator import Coordinator
from src.agents.fraud_agent import FraudAgent
from src.agents.risk_agent import RiskAgent
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.safety import wrapper as safety
from src.schemas import ConflictRecord, Decision


def run_decision(
    request: dict[str, Any],
    on_step: Callable[[str, Any], None] | None = None,
) -> Decision:
    """
    Run a full loan decision pipeline.

    Args:
        request: The loan application dict.
        on_step: Optional callback(step_name, data) called after each stage.
                 Used by the Streamlit UI to show progress in real time.

    Returns:
        Decision object with the final recommendation and full audit trail.
    """
    request_id = request.get("request_id") or str(uuid.uuid4())[:8]
    metrics = MetricsCollector(request_id=request_id)

    def _emit(step: str, data: Any = None):
        if on_step:
            on_step(step, data)

    # ── Stage 1: Safety screening ──────────────────────────────────────────
    raw_text = str(request)
    is_safe, reason = safety.screen(raw_text, metrics)
    if not is_safe:
        raise ValueError(f"Request blocked by safety screen: {reason}")

    redacted_text = safety.redact_request_fields(request, metrics)
    _emit("safety", {"redacted": redacted_text, "events": metrics._safety_events})

    # Build a sanitised copy of the request for agents (no PII in string fields)
    safe_request = dict(request)
    safe_request["applicant_name"] = "[NAME_REDACTED]"
    safe_request["pan"] = "[PAN_REDACTED]"
    safe_request["phone"] = "[PHONE_REDACTED]"
    safe_request["email"] = "[EMAIL_REDACTED]"
    safe_request["account_number"] = "[ACCOUNT_REDACTED]"
    safe_request["aadhaar_last4"] = "[REDACTED]"

    # ── Stage 2: Coordinator routing ───────────────────────────────────────
    llm = LLMClient(model=config.COORDINATOR_MODEL)
    coordinator = Coordinator(llm_client=llm, metrics=metrics)
    agents_to_call = coordinator.route(safe_request)
    _emit("routing", {"agents": agents_to_call})

    # ── Stage 3: Expert agents ─────────────────────────────────────────────
    agent_responses = []

    if "RiskAgent" in agents_to_call:
        risk = RiskAgent(llm_client=llm, metrics=metrics)
        risk_resp = risk.respond(safe_request)
        agent_responses.append(risk_resp)
        _emit("risk", risk_resp)

    if "FraudAgent" in agents_to_call:
        fraud = FraudAgent(llm_client=llm, metrics=metrics)
        fraud_resp = fraud.respond(safe_request)
        agent_responses.append(fraud_resp)
        _emit("fraud", fraud_resp)

    if "ComplianceAgent" in agents_to_call:
        compliance = ComplianceAgent(llm_client=llm, metrics=metrics)
        comp_resp = compliance.respond(safe_request)
        agent_responses.append(comp_resp)
        _emit("compliance", comp_resp)

    # ── Stage 4: Coordinator consolidation and conflict resolution ─────────
    final_rec, conflict = coordinator.consolidate(safe_request, agent_responses)
    _emit("consolidation", {"recommendation": final_rec, "conflict": conflict})

    # ── Stage 5: Advisory agent ────────────────────────────────────────────
    advisory = AdvisoryAgent(llm_client=llm, metrics=metrics)
    advisory_resp = advisory.write_recommendation(
        request=safe_request,
        final_recommendation=final_rec,
        agent_responses=agent_responses,
        conflict_description=conflict.description if conflict.detected else "",
        conflict_resolution=conflict.resolution if conflict.detected else "",
    )
    agent_responses.append(advisory_resp)
    _emit("advisory", advisory_resp)

    # ── Stage 6: Assemble Decision ─────────────────────────────────────────
    metrics_record = metrics.build_record(conflict)
    metrics.persist(metrics_record)

    decision = Decision(
        request_id=request_id,
        original_request=request,
        redacted_request=redacted_text,
        recommendation=final_rec,
        final_summary=advisory_resp.explanation,
        agent_responses=agent_responses,
        conflict=conflict,
        metrics=metrics_record,
    )

    _emit("done", decision)
    return decision

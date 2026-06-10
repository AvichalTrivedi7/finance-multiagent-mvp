"""
Coordinator Agent — the brain of the system.
Three responsibilities:
1. Routing: decide which experts to call (explicit, not hardcoded)
2. Consolidation: collect expert responses and compute agreement signal
3. Conflict resolution: if experts disagree, run one LLM-mediated resolution step
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.schemas import AgentResponse, ConflictRecord, RecommendationType

if TYPE_CHECKING:
    pass

ROUTING_PROMPT = """You are the Coordinator of a multi-agent financial AI system.
A loan application has arrived. Decide which specialist agents to consult.

Available agents:
- RiskAgent: assesses credit risk and default probability
- FraudAgent: detects transaction anomalies and fraud signals
- ComplianceAgent: checks regulatory compliance and cites relevant rules

For a standard loan application, you should call all three agents.
Respond with a JSON object ONLY: {"agents": ["RiskAgent", "FraudAgent", "ComplianceAgent"], "reason": "brief reason"}"""

RESOLUTION_PROMPT = """You are the Coordinator of a multi-agent financial AI system.
Three specialist agents have reviewed a loan application and their findings conflict.
Your job is to reason through the conflict and produce a final decision.

You must:
1. State which agents agree and which conflict
2. Explain which finding takes precedence and why
3. Produce a final recommendation: APPROVE, APPROVE_WITH_CONDITIONS, or DECLINE
4. If APPROVE_WITH_CONDITIONS, state the specific conditions

Respond with a JSON object ONLY:
{
  "final_recommendation": "APPROVE|APPROVE_WITH_CONDITIONS|DECLINE",
  "conditions": "specific conditions if applicable, else null",
  "resolution_reasoning": "2-3 sentences explaining the resolution"
}"""


class Coordinator:
    def __init__(self, llm_client: LLMClient, metrics: MetricsCollector):
        self.llm = llm_client
        self.metrics = metrics
        self.model = config.COORDINATOR_MODEL

    def route(self, request: dict[str, Any]) -> list[str]:
        """Decide which experts to call. Written as explicit decision step, not hardcoded."""
        prompt = f"""
Loan application summary:
- Amount: ₹{request.get("loan_amount_inr", 0):,.0f}
- Purpose: {request.get("purpose", "unknown")}
- Income: ₹{request.get("income_monthly_inr", 0):,.0f}/month
- Past defaults: {request.get("past_defaults", 0)}
- Transaction flags: {request.get("recent_transaction_flags", 0)}
- KYC complete: {request.get("kyc_complete", False)}

Which agents should review this application?"""

        try:
            resp = self.llm.generate(
                system_prompt=ROUTING_PROMPT,
                user_message=prompt,
                model=self.model,
                temperature=0.1,
            )
            import json
            data = json.loads(resp.text.strip())
            agents = data.get("agents", ["RiskAgent", "FraudAgent", "ComplianceAgent"])
        except Exception:
            # Default to all three if parsing fails
            agents = ["RiskAgent", "FraudAgent", "ComplianceAgent"]

        return agents

    def compute_agreement(self, responses: list[AgentResponse]) -> tuple[str, bool]:
        """Compute agreement signal across agent responses. Returns (signal_str, has_conflict)."""
        signals = {}
        for r in responses:
            if r.agent_name == "RiskAgent":
                signals["RISK"] = r.finding.get("recommendation", "UNKNOWN")
            elif r.agent_name == "FraudAgent":
                signals["FRAUD"] = r.finding.get("recommendation", "UNKNOWN")
            elif r.agent_name == "ComplianceAgent":
                status = r.finding.get("compliance_status", "UNKNOWN")
                signals["COMPLIANCE"] = "OK" if status == "COMPLIES" else "FLAG"

        signal_str = ", ".join(f"{k}:{v}" for k, v in signals.items())

        # Conflict exists if Risk approves but Fraud says CAUTION, or Compliance flags
        risk_approves = signals.get("RISK") == "APPROVE"
        fraud_caution = signals.get("FRAUD") == "CAUTION"
        compliance_flags = signals.get("COMPLIANCE") == "FLAG"
        risk_declines = signals.get("RISK") == "DECLINE"
        fraud_clear = signals.get("FRAUD") == "CLEAR"

        has_conflict = (
            (risk_approves and fraud_caution)
            or (risk_approves and compliance_flags)
            or (risk_declines and fraud_clear and not compliance_flags)
            or (risk_approves and fraud_caution and compliance_flags)
        )

        return signal_str, has_conflict

    def resolve_conflict(
        self, request: dict[str, Any], responses: list[AgentResponse]
    ) -> ConflictRecord:
        """Run one LLM-mediated resolution step when agents disagree."""
        findings_text = "\n\n".join(
            f"=== {r.agent_name} ===\n"
            f"Finding: {r.finding}\n"
            f"Confidence: {r.confidence:.2%}\n"
            f"Explanation: {r.explanation[:500]}"
            for r in responses
        )

        resolution_prompt = f"""
Loan application:
- Amount: ₹{request.get("loan_amount_inr", 0):,.0f}
- Purpose: {request.get("purpose", "unknown")}
- Income: ₹{request.get("income_monthly_inr", 0):,.0f}/month

Agent findings (CONFLICTING):
{findings_text}

Resolve this conflict and produce a final decision."""

        try:
            resp = self.llm.generate(
                system_prompt=RESOLUTION_PROMPT,
                user_message=resolution_prompt,
                model=self.model,
                temperature=0.15,
            )
            import json
            data = json.loads(resp.text.strip())
            final_rec = data.get("final_recommendation", "APPROVE_WITH_CONDITIONS")
            conditions = data.get("conditions") or ""
            reasoning = data.get("resolution_reasoning", "")
            resolution_text = reasoning
            if conditions:
                resolution_text += f" Conditions: {conditions}"

            return ConflictRecord(
                detected=True,
                description=self._describe_conflict(responses),
                resolution=resolution_text,
                resolution_tokens_in=resp.input_tokens if hasattr(resp, "input_tokens") else 0,
                resolution_tokens_out=resp.output_tokens if hasattr(resp, "output_tokens") else 0,
            )
        except Exception as exc:
            return ConflictRecord(
                detected=True,
                description=self._describe_conflict(responses),
                resolution=f"Coordinator defaulted to conservative APPROVE_WITH_CONDITIONS due to conflict. Error: {exc}",
            )

    def _describe_conflict(self, responses: list[AgentResponse]) -> str:
        parts = []
        for r in responses:
            if r.agent_name == "RiskAgent":
                parts.append(f"Risk says {r.finding.get('recommendation', '?')}")
            elif r.agent_name == "FraudAgent":
                parts.append(f"Fraud says {r.finding.get('recommendation', '?')}")
            elif r.agent_name == "ComplianceAgent":
                parts.append(f"Compliance says {r.finding.get('compliance_status', '?')}")
        return "; ".join(parts)

    def consolidate(
        self, request: dict[str, Any], responses: list[AgentResponse]
    ) -> tuple[RecommendationType, ConflictRecord]:
        """Combine expert responses into a final recommendation, resolving conflicts."""
        signal_str, has_conflict = self.compute_agreement(responses)
        self.metrics.record_agreement(signal_str)

        if has_conflict:
            conflict = self.resolve_conflict(request, responses)
            # Determine final recommendation from conflict record
            rec_text = conflict.resolution.upper()
            if "APPROVE_WITH_CONDITIONS" in rec_text or "CONDITION" in rec_text:
                final_rec = RecommendationType.APPROVE_WITH_CONDITIONS
            elif "DECLINE" in rec_text:
                final_rec = RecommendationType.DECLINE
            elif "APPROVE" in rec_text:
                final_rec = RecommendationType.APPROVE
            else:
                final_rec = RecommendationType.APPROVE_WITH_CONDITIONS
        else:
            conflict = ConflictRecord(detected=False)
            # Simple majority / unanimous decision
            risk_rec = next(
                (r.finding.get("recommendation") for r in responses if r.agent_name == "RiskAgent"), None
            )
            fraud_rec = next(
                (r.finding.get("recommendation") for r in responses if r.agent_name == "FraudAgent"), None
            )
            compliance_status = next(
                (r.finding.get("compliance_status") for r in responses if r.agent_name == "ComplianceAgent"), None
            )

            if risk_rec == "DECLINE" or compliance_status == "DOES_NOT_COMPLY":
                final_rec = RecommendationType.DECLINE
            elif compliance_status == "PARTIALLY_COMPLIES":
                final_rec = RecommendationType.APPROVE_WITH_CONDITIONS
            else:
                final_rec = RecommendationType.APPROVE

        return final_rec, conflict

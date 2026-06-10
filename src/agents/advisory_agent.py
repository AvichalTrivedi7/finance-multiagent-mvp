"""
Advisory Agent — writes the final human-readable recommendation.
Takes the coordinator's resolved decision and produces clear output
suitable for a loan officer or customer.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.agents.base import BaseAgent
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.schemas import AgentResponse, RecommendationType

SYSTEM_PROMPT = """You are the Advisory Agent in a multi-agent financial AI system.
Your job is to write the final human-readable recommendation for a loan officer.

You receive a consolidated decision from the coordinator (after all expert agents have been consulted).
Write a clear, professional summary that a loan officer can act on.

Structure your response as:
DECISION: [APPROVED / APPROVED WITH CONDITIONS / DECLINED]
SUMMARY: [2-3 sentences explaining the key reasons]
KEY FACTORS: [3 bullet points — the most important factors in the decision]
CONDITIONS (if applicable): [specific conditions the borrower must meet]
NEXT STEPS: [what the loan officer should do next]

Keep language plain, professional, and actionable. No jargon."""


class AdvisoryAgent(BaseAgent):
    def __init__(self, llm_client: LLMClient, metrics: MetricsCollector):
        super().__init__(
            name="AdvisoryAgent",
            model=config.ADVISORY_MODEL,
            system_prompt=SYSTEM_PROMPT,
            llm_client=llm_client,
            metrics=metrics,
        )

    def _run(self, request: dict[str, Any]) -> AgentResponse:
        raise NotImplementedError("Use write_recommendation() directly")

    def write_recommendation(
        self,
        request: dict[str, Any],
        final_recommendation: RecommendationType,
        agent_responses: list[AgentResponse],
        conflict_description: str,
        conflict_resolution: str,
    ) -> AgentResponse:
        """Generate the final advisory output given all prior agent findings."""
        import time
        start = time.perf_counter()

        findings_summary = []
        for r in agent_responses:
            if r.agent_name == "RiskAgent":
                findings_summary.append(
                    f"Credit Risk: {r.finding.get('risk_level', '?')} "
                    f"(default probability {r.finding.get('default_probability', 0):.1%})"
                )
            elif r.agent_name == "FraudAgent":
                findings_summary.append(
                    f"Fraud Assessment: {r.finding.get('fraud_level', '?')} "
                    f"(anomaly score {r.finding.get('anomaly_score', 0):.2f}, "
                    f"flags: {r.finding.get('flags_count', 0)})"
                )
            elif r.agent_name == "ComplianceAgent":
                findings_summary.append(
                    f"Compliance: {r.finding.get('compliance_status', '?')} "
                    f"(KYC: {r.finding.get('kyc_complete', '?')}, "
                    f"DTI post-loan: {r.finding.get('dti_post_loan', 0):.1%})"
                )

        advisory_prompt = f"""
Loan Application Decision Summary for Loan Officer:

APPLICANT PROFILE:
- Loan amount: ₹{request.get("loan_amount_inr", 0):,.0f} for {request.get("purpose", "?")}
- Monthly income: ₹{request.get("income_monthly_inr", 0):,.0f}
- Employment: {request.get("employment_years", 0):.1f} years
- Past defaults: {request.get("past_defaults", 0)}
- Months with bank: {request.get("months_with_bank", 0):.0f}

EXPERT AGENT FINDINGS:
{chr(10).join(f"• {f}" for f in findings_summary)}

{"CONFLICT DETECTED: " + conflict_description if conflict_description else "EXPERT CONSENSUS: All agents agree."}
{"COORDINATOR RESOLUTION: " + conflict_resolution if conflict_resolution else ""}

FINAL COORDINATOR DECISION: {final_recommendation.value}

Write the advisory recommendation for the loan officer."""

        llm_resp = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_message=advisory_prompt,
            model=self.model,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = AgentResponse(
            agent_name=self.name,
            finding={"final_recommendation": final_recommendation.value},
            confidence=0.9,
            explanation=llm_resp.text.strip(),
            citations=[],
            tokens_in=llm_resp.input_tokens,
            tokens_out=llm_resp.output_tokens,
            duration_ms=elapsed_ms,
        )
        self.metrics.record_agent_call(result)
        return result

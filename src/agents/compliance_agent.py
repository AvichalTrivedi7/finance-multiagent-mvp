"""
Compliance Agent — retrieves relevant rules from rules.json and checks
whether the proposed decision complies with them. Citations are mandatory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.agents.base import BaseAgent
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.schemas import AgentResponse

SYSTEM_PROMPT = """You are the Compliance Agent in a multi-agent financial AI system.
Your job is to review a loan application against a set of regulatory rules and determine compliance.

You will be given:
1. The loan application details (sanitised — no PII)
2. A list of relevant regulatory rules with their IDs

You MUST:
- State clearly whether the application COMPLIES, PARTIALLY_COMPLIES, or DOES_NOT_COMPLY
- Cite the specific rule IDs that are relevant (format: [RULE-ID])
- Explain what each cited rule requires and whether it is met
- If any rule is violated, explain what remediation is needed

Output format (plain text, no markdown):
COMPLIANCE STATUS: [COMPLIES / PARTIALLY_COMPLIES / DOES_NOT_COMPLY]
CITED RULES: [comma-separated rule IDs]
ANALYSIS: [2-4 sentences explaining compliance assessment]
CONDITIONS: [any conditions needed for partial compliance, or "None"]"""


def _keyword_score(rule_text: str, request: dict[str, Any]) -> float:
    """Simple keyword-overlap relevance score between rule and request."""
    rule_lower = rule_text.lower()
    score = 0.0

    # KYC relevance
    if not request.get("kyc_complete", True):
        if any(kw in rule_lower for kw in ["kyc", "know your customer", "verification", "identification"]):
            score += 2.0
    # New customer relevance
    if float(request.get("months_with_bank", 99)) < 6:
        if any(kw in rule_lower for kw in ["new", "months", "six months", "due diligence"]):
            score += 1.5
    # Fraud flag relevance
    flags = int(request.get("recent_transaction_flags", 0))
    velocity = int(request.get("transaction_velocity_30d", 0))
    if flags >= 3 or velocity > 50:
        if any(kw in rule_lower for kw in ["fraud", "transaction", "suspicious", "flag", "velocity", "alert"]):
            score += 2.0
    # Exposure limit relevance
    income = float(request.get("income_monthly_inr", 1))
    amount = float(request.get("loan_amount_inr", 0))
    existing_debt = float(request.get("existing_debt_inr", 0))
    total_exposure = amount + existing_debt
    if total_exposure > income * 10:
        if any(kw in rule_lower for kw in ["exposure", "limit", "debt", "income", "ratio"]):
            score += 2.0
    # Default base score for any rule
    score += 0.5
    return score


class ComplianceAgent(BaseAgent):
    def __init__(self, llm_client: LLMClient, metrics: MetricsCollector):
        super().__init__(
            name="ComplianceAgent",
            model=config.COMPLIANCE_MODEL,
            system_prompt=SYSTEM_PROMPT,
            llm_client=llm_client,
            metrics=metrics,
        )
        self._rules: list[dict] | None = None

    def _load_rules(self):
        if self._rules is None:
            with open(config.RULES_PATH, encoding="utf-8") as f:
                self._rules = json.load(f)

    def _retrieve_relevant_rules(self, request: dict[str, Any], top_k: int = 4) -> list[dict]:
        self._load_rules()
        scored = [
            (rule, _keyword_score(rule["text"] + " " + rule["title"], request))
            for rule in self._rules
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [r for r, _ in scored[:top_k]]

    def _run(self, request: dict[str, Any]) -> AgentResponse:
        relevant_rules = self._retrieve_relevant_rules(request)

        rules_text = "\n\n".join(
            f"Rule {r['id']} ({r['category']}) — {r['title']}:\n{r['text']}"
            for r in relevant_rules
        )

        income = float(request.get("income_monthly_inr", 0))
        debt = float(request.get("existing_debt_inr", 0))
        amount = float(request.get("loan_amount_inr", 0))
        kyc = request.get("kyc_complete", False)
        months = float(request.get("months_with_bank", 0))
        flags = int(request.get("recent_transaction_flags", 0))
        velocity = int(request.get("transaction_velocity_30d", 0))
        defaults = int(request.get("past_defaults", 0))
        purpose = request.get("purpose", "Not specified")

        # Compute EMI estimate for DTI check (simplified 10% annual rate)
        monthly_rate = 0.10 / 12
        tenure = int(request.get("tenure_months", 24))
        emi = (amount * monthly_rate * (1 + monthly_rate) ** tenure) / ((1 + monthly_rate) ** tenure - 1)
        total_monthly_obligations = (debt / 12) + emi
        dti_post_loan = total_monthly_obligations / max(income, 1)

        compliance_prompt = f"""
Loan application compliance review:

APPLICATION DETAILS:
- Loan amount requested: ₹{amount:,.0f}
- Loan purpose: {purpose}
- Monthly income (verified): ₹{income:,.0f}
- Existing debt: ₹{debt:,.0f}
- Employment years: {request.get("employment_years", 0):.1f}
- Past defaults: {defaults}
- Months with bank: {months:.0f}
- KYC complete: {kyc}
- Transaction flags (recent): {flags}
- Transaction velocity (30 days): {velocity}
- Estimated monthly EMI for new loan: ₹{emi:,.0f}
- Post-loan debt-to-income ratio: {dti_post_loan:.2%}
- Total exposure (existing debt + new loan): ₹{amount + debt:,.0f}
- Exposure as multiple of monthly income: {(amount + debt) / max(income, 1):.1f}x

RELEVANT REGULATORY RULES TO CHECK AGAINST:
{rules_text}

Assess compliance with each rule. Cite rule IDs. Output must follow the required format.
"""
        llm_resp = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_message=compliance_prompt,
            model=self.model,
        )

        response_text = llm_resp.text.strip()

        # Parse compliance status and cited rules from response
        status = "PARTIALLY_COMPLIES"
        cited_rule_ids = [r["id"] for r in relevant_rules]

        for line in response_text.split("\n"):
            if line.startswith("COMPLIANCE STATUS:"):
                raw = line.replace("COMPLIANCE STATUS:", "").strip()
                if "DOES_NOT_COMPLY" in raw:
                    status = "DOES_NOT_COMPLY"
                elif "COMPLIES" in raw and "PARTIALLY" not in raw:
                    status = "COMPLIES"
                break

        compliance_ok = status == "COMPLIES"
        confidence = 0.80 if status != "PARTIALLY_COMPLIES" else 0.55

        return AgentResponse(
            agent_name=self.name,
            finding={
                "compliance_status": status,
                "compliant": compliance_ok,
                "rules_checked": [r["id"] for r in relevant_rules],
                "dti_post_loan": round(dti_post_loan, 3),
                "kyc_complete": kyc,
            },
            confidence=confidence,
            explanation=response_text,
            citations=cited_rule_ids,
            tokens_in=llm_resp.input_tokens,
            tokens_out=llm_resp.output_tokens,
        )

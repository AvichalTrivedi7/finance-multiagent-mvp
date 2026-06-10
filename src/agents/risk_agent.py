"""
Risk Agent — credit risk scoring.
The ML model (GradientBoostingClassifier) produces the numeric score.
The LLM only narrates the score in plain English for the loan officer.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.agents.base import BaseAgent
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.schemas import AgentResponse

SYSTEM_PROMPT = """You are the Risk Agent in a multi-agent financial AI system.
Your job is to explain a credit risk score to a loan officer in 2-3 clear sentences.
You receive: the applicant's key financial features, the ML model's default probability score,
and the top contributing risk factors.
You must NOT re-derive or second-guess the score. Just explain it clearly.
Be honest about uncertainty. Always mention the top 2-3 risk drivers.
Return plain text only — no JSON, no bullets, no markdown."""


class RiskAgent(BaseAgent):
    def __init__(self, llm_client: LLMClient, metrics: MetricsCollector):
        super().__init__(
            name="RiskAgent",
            model=config.RISK_MODEL,
            system_prompt=SYSTEM_PROMPT,
            llm_client=llm_client,
            metrics=metrics,
        )
        self._model = None
        self._scaler = None
        self._feature_cols = None

    def _load_model(self):
        if self._model is None:
            if not config.RISK_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Risk model not found at {config.RISK_MODEL_PATH}. "
                    "Run: python src/ml/train_risk.py"
                )
            self._model = joblib.load(config.RISK_MODEL_PATH)
            self._scaler = joblib.load(config.RISK_SCALER_PATH)
            self._feature_cols = joblib.load(config.ML_MODELS_DIR / "risk_feature_cols.pkl")

    def _extract_features(self, request: dict[str, Any]) -> np.ndarray:
        income = float(request.get("income_monthly_inr", 0))
        debt = float(request.get("existing_debt_inr", 0))
        employment = float(request.get("employment_years", 0))
        defaults = float(request.get("past_defaults", 0))
        months = float(request.get("months_with_bank", 0))
        amount = float(request.get("loan_amount_inr", 0))
        dti = (debt / 12) / max(income, 1)
        lti = amount / max(income, 1)
        return pd.DataFrame(
            [[income, debt, employment, defaults, months, amount, dti, lti]],
            columns=self._feature_cols,
        )

    def _run(self, request: dict[str, Any]) -> AgentResponse:
        self._load_model()
        X = self._extract_features(request)
        X_scaled = self._scaler.transform(X)

        default_prob = float(self._model.predict_proba(X_scaled)[0][1])
        # Confidence is how certain the model is (distance from 0.5)
        confidence = 1.0 - 2 * abs(default_prob - 0.5)

        income = float(request.get("income_monthly_inr", 0))
        debt = float(request.get("existing_debt_inr", 0))
        dti = (debt / 12) / max(income, 1)
        defaults = int(request.get("past_defaults", 0))
        employment = float(request.get("employment_years", 0))
        amount = float(request.get("loan_amount_inr", 0))

        risk_direction = "LOW" if default_prob < 0.3 else "MEDIUM" if default_prob < 0.6 else "HIGH"
        recommendation = "APPROVE" if default_prob < 0.4 else "DECLINE"

        narration_prompt = f"""
Applicant credit risk summary for the loan officer:

- Loan requested: ₹{amount:,.0f}
- Monthly income: ₹{income:,.0f}
- Existing debt: ₹{debt:,.0f}
- Debt-to-income ratio (monthly): {dti:.2f}
- Past defaults: {defaults}
- Employment length: {employment:.1f} years
- ML model default probability: {default_prob:.1%}
- Risk level: {risk_direction}
- Model recommendation: {recommendation}

Explain this risk assessment in 2-3 sentences for a loan officer.
Focus on the key drivers and what they mean for the lending decision.
"""
        llm_resp = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_message=narration_prompt,
            model=self.model,
        )

        return AgentResponse(
            agent_name=self.name,
            finding={
                "default_probability": round(default_prob, 4),
                "risk_level": risk_direction,
                "recommendation": recommendation,
                "dti_ratio": round(dti, 3),
                "loan_amount": amount,
            },
            confidence=round(confidence, 3),
            explanation=llm_resp.text.strip(),
            citations=[],
            tokens_in=llm_resp.input_tokens,
            tokens_out=llm_resp.output_tokens,
        )

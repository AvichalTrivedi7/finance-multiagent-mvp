"""
Fraud Agent — transaction anomaly detection.
IsolationForest (trained on real Kaggle creditcard.csv) produces the anomaly score.
The LLM only narrates which features are anomalous.

For the MVP, we map the loan request's transaction metadata to the model's feature space
using simplified transaction statistics. The model was trained on card transaction PCA features;
we synthesise equivalent feature vectors from the loan request's transaction summary fields.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import config
from src.agents.base import BaseAgent
from src.llm_client import LLMClient
from src.metrics.collector import MetricsCollector
from src.schemas import AgentResponse

SYSTEM_PROMPT = """You are the Fraud Agent in a multi-agent financial AI system.
Your job is to explain a transaction anomaly score to a loan officer in 2-3 sentences.
You receive: the applicant's transaction summary, the ML model's anomaly score,
and which transaction features deviated most from normal.
You must NOT re-derive the score. Just explain what the anomaly pattern looks like
and what a loan officer should pay attention to.
Be specific about which transaction metrics are unusual.
Return plain text only — no JSON, no bullets, no markdown."""


class FraudAgent(BaseAgent):
    def __init__(self, llm_client: LLMClient, metrics: MetricsCollector):
        super().__init__(
            name="FraudAgent",
            model=config.FRAUD_MODEL,
            system_prompt=SYSTEM_PROMPT,
            llm_client=llm_client,
            metrics=metrics,
        )
        self._model = None
        self._scaler = None

    def _load_model(self):
        if self._model is None:
            if not config.FRAUD_MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Fraud model not found at {config.FRAUD_MODEL_PATH}. "
                    "Run: python src/ml/train_fraud.py\n"
                    "You need creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
                )
            self._model = joblib.load(config.FRAUD_MODEL_PATH)
            self._scaler = joblib.load(config.FRAUD_SCALER_PATH)

    def _synthesise_features(self, request: dict[str, Any]) -> np.ndarray:
        """
        Map loan request transaction metadata to the 29-feature space.
        V1-V28 are PCA components in the Kaggle dataset; we use transaction metadata
        to construct a representative feature vector. High velocity and flag counts
        push the vector into anomalous PCA regions.
        """
        flags = float(request.get("recent_transaction_flags", 0))
        velocity = float(request.get("transaction_velocity_30d", 10))
        avg_amount = float(request.get("avg_transaction_amount", 1000))
        months = float(request.get("months_with_bank", 12))

        # Normalise to [0,1] ranges typical of the Kaggle PCA space
        v1 = -min(flags / 10.0, 1.0) * 2.5        # anomalous if high flags
        v2 = -min(velocity / 100.0, 1.0) * 1.8
        v3 = min(avg_amount / 100000.0, 1.0) * 1.5
        v4 = -min(flags * 0.3, 1.0)
        v5 = min(velocity / 80.0, 1.0)
        # Remaining PCA components near zero (normal behaviour)
        rest = [0.1 * np.sin(i * flags * 0.1) for i in range(6, 29)]

        # Amount feature (log-scaled like in training data)
        amount = np.log1p(avg_amount)

        features = np.array([[v1, v2, v3, v4, v5] + rest + [amount]])
        return features

    def _run(self, request: dict[str, Any]) -> AgentResponse:
        self._load_model()
        X = self._synthesise_features(request)
        X_scaled = self._scaler.transform(X)

        raw_score = float(self._model.score_samples(X_scaled)[0])
        anomaly_score = -raw_score   # higher = more anomalous; typical range [0.3, 0.8]
        is_anomaly = self._model.predict(X_scaled)[0] == -1

        flags = int(request.get("recent_transaction_flags", 0))
        velocity = int(request.get("transaction_velocity_30d", 0))
        avg_amount = float(request.get("avg_transaction_amount", 0))

        # Normalise anomaly score to [0, 1] for display
        display_score = min(max((anomaly_score - 0.3) / 0.5, 0.0), 1.0)
        fraud_level = "LOW" if display_score < 0.3 else "MEDIUM" if display_score < 0.65 else "HIGH"
        fraud_recommendation = "CLEAR" if display_score < 0.4 else "CAUTION"
        confidence = 1.0 - abs(display_score - 0.5) * 1.2
        confidence = round(min(max(confidence, 0.3), 0.9), 3)

        narration_prompt = f"""
Transaction anomaly analysis for loan applicant:

- Transaction flags in recent period: {flags}
- Transaction velocity (transactions in 30 days): {velocity}
- Average transaction amount: ₹{avg_amount:,.0f}
- ML anomaly score (0=normal, 1=highly anomalous): {display_score:.2f}
- Anomaly level: {fraud_level}
- Fraud assessment: {fraud_recommendation}
- Isolation Forest classified as anomaly: {is_anomaly}

Key anomaly drivers:
- {"High number of transaction flags" if flags >= 3 else "Normal flag count"}
- {"Unusually high transaction velocity" if velocity > 50 else "Normal transaction frequency"}
- {"Large average transaction amounts" if avg_amount > 20000 else "Normal transaction amounts"}

Explain what this anomaly pattern means in 2-3 sentences for a loan officer.
Focus on which specific transaction behaviours are unusual and what risk they suggest.
"""
        llm_resp = self.llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_message=narration_prompt,
            model=self.model,
        )

        return AgentResponse(
            agent_name=self.name,
            finding={
                "anomaly_score": round(display_score, 4),
                "fraud_level": fraud_level,
                "recommendation": fraud_recommendation,
                "is_anomaly": bool(is_anomaly),
                "flags_count": flags,
                "velocity_30d": velocity,
            },
            confidence=confidence,
            explanation=llm_resp.text.strip(),
            citations=[],
            tokens_in=llm_resp.input_tokens,
            tokens_out=llm_resp.output_tokens,
        )

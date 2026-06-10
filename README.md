# 🏦 Coordinated Multi-Agent Financial AI

### An agentic AI framework for loan decision-making — where specialist agents debate, disagree, and reach safer decisions together.

> Built as a proof-of-concept for a research paper on multi-agent coordination, AI safety, and regulatory alignment in Indian financial services.

---

## 🎯 What This Actually Does

Most AI systems in banking work in isolation — a fraud model here, a credit model there, a compliance engine somewhere else. None of them talk to each other. The human has to be the glue.

This project replaces that fragmentation with a **coordinated multi-agent pipeline**:

1. A **Safety Wrapper** strips PII before any model sees your data
2. A **Coordinator Agent** decides which experts to call
3. Three **Specialist Agents** (Risk, Fraud, Compliance) each give an independent opinion
4. The Coordinator **detects conflicts** between agents and **resolves them**
5. An **Advisory Agent** writes the final recommendation in plain English
6. Every step, every token, every decision gets logged to an **audit trail**

The central thesis: *"No single agent alone would have reached this decision — the coordination is what produced a safe, explainable, auditable outcome."*

---

## 🏗️ System Architecture

```
  You (loan application)
          │
  ┌───────▼────────────────────────────────┐
  │        SAFETY WRAPPER                  │
  │  PAN → [REDACTED]  •  Phone → [REDACTED]│
  └───────┬────────────────────────────────┘
          │
  ┌───────▼────────────────────────────────┐
  │         COORDINATOR AGENT              │
  │   "Which experts do I need for this?"  │
  └───┬───────────┬──────────────┬─────────┘
      │           │              │
 ┌────▼────┐ ┌────▼─────┐ ┌─────▼──────┐
 │  RISK   │ │  FRAUD   │ │ COMPLIANCE │
 │  AGENT  │ │  AGENT   │ │   AGENT    │
 │ ML→LLM  │ │ ML→LLM   │ │ Retrieval  │
 └────┬────┘ └────┬─────┘ └─────┬──────┘
      └───────────┴──────────────┘
                  │
  ┌───────────────▼────────────────────────┐
  │    COORDINATOR — Conflict Detection    │
  │  "Risk says APPROVE, Fraud says CAUTION│
  │   → Running resolution step..."        │
  └───────────────┬────────────────────────┘
                  │
  ┌───────────────▼────────────────────────┐
  │         ADVISORY AGENT                 │
  │  Writes the final recommendation       │
  └───────────────┬────────────────────────┘
                  │
         Decision + Audit Trail
```

---

## 🛡️ Key Design Principles

- **ML does the math, LLM does the talking** — Risk and fraud scores come from trained scikit-learn models. The LLM only explains them. This keeps decisions auditable and reproducible.
- **Safety first** — PII is redacted at the front door using Microsoft Presidio + custom Indian identifier patterns (PAN, Aadhaar, IFSC). Nothing with your name or ID number ever touches a language model.
- **Coordination is the product** — The interesting part isn't any one agent. It's the moment when Risk says APPROVE and Fraud says CAUTION and the Coordinator has to reason through the conflict.
- **Honest about what's real** — The fraud model is trained on the real Kaggle Credit Card Fraud dataset (284,807 transactions). The credit risk model is trained on synthetic data. The README says so. The demo says so. The paper will say so.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11.6
- A free Groq API key → [console.groq.com](https://console.groq.com) → "API Keys" → "Create API Key" (no billing needed)
- The Kaggle Credit Card Fraud dataset → [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

### 1️⃣ Clone and enter the project

```bash
git clone https://github.com/AvichalTrivedi7/coordinated-multiagent-financial-ai.git
cd coordinated-multiagent-financial-ai
```

### 2️⃣ Create the virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### 4️⃣ Set your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

### 5️⃣ Add the Kaggle dataset

Download `creditcard.csv` from Kaggle and place it at:
```
data/raw/creditcard.csv
```

### 6️⃣ Train the models

```bash
python scripts/setup_data.py
```

This trains the **credit risk model** (on synthetic data, ~2 seconds) and the **fraud detection model** (on 284,807 real Kaggle transactions, ~30 seconds). It prints the confusion matrix and ROC-AUC for both.

---

## 🎮 Running the Demo

### Smoke test — verify the full pipeline works

```bash
# Windows
python -X utf8 -W ignore scripts/smoke_test.py

# macOS / Linux
python scripts/smoke_test.py
```

Runs all 8 synthetic loan requests through the complete pipeline. You should see at least **2 conflict resolutions** triggered — those are the cases where agents disagree and the coordinator steps in.

### Launch the Streamlit UI

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 🌍 The Demo Narrative

For the best demonstration, select **LR-003 — Good Credit But Flagged Transactions**. This case is designed to make the agents disagree:

| Agent | Finding | Why |
|---|---|---|
| Risk Agent | ✅ APPROVE | Strong financial profile, low default probability |
| Fraud Agent | ⚠️ CAUTION | 6 transaction flags, velocity of 87 tx/30 days — anomalous |
| Compliance Agent | ⚠️ PARTIALLY COMPLIES | Cites FRAUD-001, FRAUD-002 — requires fraud review |
| Coordinator | Conflict detected → Resolution | Approves reduced amount with verification condition |

Watch it unfold in the UI — **the red conflict banner** appears when disagreement is detected, then the **green resolution banner** shows how the coordinator reasoned through it. Expand the Audit Trail to see every agent's tokens, timing, and the full decision chain.

---

## 📁 Project Structure

```
finance-multiagent-mvp/
│
├── app.py                        # Streamlit demo UI
├── config.py                     # Model names, paths, rate guardrail
│
├── src/
│   ├── pipeline.py               # run_decision() — the single entry point
│   ├── llm_client.py             # Groq SDK wrapper + retry + call ceiling
│   ├── schemas.py                # Pydantic typed messages between agents
│   │
│   ├── agents/
│   │   ├── coordinator.py        # Routing, consolidation, conflict resolution
│   │   ├── risk_agent.py         # GradientBoostingClassifier + LLM narration
│   │   ├── fraud_agent.py        # IsolationForest + LLM narration
│   │   ├── compliance_agent.py   # Rule retrieval + citations
│   │   └── advisory_agent.py     # Final human-readable output
│   │
│   ├── ml/
│   │   ├── train_risk.py         # Trains credit risk model (synthetic data)
│   │   └── train_fraud.py        # Trains fraud model (Kaggle CSV)
│   │
│   ├── safety/
│   │   └── wrapper.py            # PII redaction + prompt injection screening
│   │
│   └── metrics/
│       └── collector.py          # Audit trail, timings, token counts
│
├── data/
│   ├── synthetic/loan_requests.json   # 8 demo cases (4 are conflict cases)
│   └── regulatory/rules.json         # 12 paraphrased compliance rules
│
└── scripts/
    ├── setup_data.py             # Train both models in one command
    └── smoke_test.py             # End-to-end test of all synthetic requests
```

---

## 🧠 Tech Stack

| Layer | Tool | Why |
|---|---|---|
| LLM | Groq (Llama 3.3 70B / 3.1 8B) | Completely free tier, fast inference, no billing needed |
| Credit Risk Model | scikit-learn GradientBoostingClassifier | Reproducible, auditable, no LLM math |
| Fraud Model | scikit-learn IsolationForest | Unsupervised anomaly detection on real data |
| PII Redaction | Microsoft Presidio + regex | Open-source, Indian identifier support |
| Data Validation | Pydantic v2 | Typed inter-agent messages, no raw dicts |
| UI | Streamlit | Python-native, no frontend code needed |
| Orchestration | Plain Python | Transparent, readable, debuggable — LangGraph comes in v2 |

---

## 📊 Model Performance

| Model | Dataset | ROC-AUC | Notes |
|---|---|---|---|
| Credit Risk (GradientBoosting) | Synthetic (5,000 rows) | 0.71 | Synthetic data — clearly disclosed |
| Fraud Detection (IsolationForest) | Kaggle MLG-ULB (284,807 txns) | 0.95 | Real data, 0.17% fraud rate |

The fraud model's confusion matrix is printed during training so real numbers are available for the paper.

---

## 🔬 Research Context

This MVP is the first phase of a research paper on:

- **Multi-agent coordination** in financial AI — measuring inter-agent agreement, conflict resolution rounds, and cascade error rates
- **Safety as a first-class architectural layer** — aligned with RBI FREE-AI principles (August 2025) and SEBI AI/ML guidelines (June 2025)
- **Hybrid ML + LLM architecture** — classical ML for auditable scores, LLM only for reasoning and narration

The `runs.jsonl` file produced by the audit trail is the research dataset — every pipeline run appends a structured record of agent calls, token counts, agreements, and conflicts.

---

## 🏆 Definition of Done (MVP)

- [x] Fresh clone → running demo following only the README
- [x] Smoke test runs all 8 synthetic requests without error
- [x] At least 2 synthetic requests trigger real conflict resolution
- [x] Streamlit UI shows full flow with coordination as visual centrepiece
- [x] PII redaction visibly working on demo request
- [x] Audit trail shows agents, timings, tokens, safety events
- [x] Real fraud model numbers available to quote
- [x] Nothing in demo or README overstates real vs synthetic data

---

## 🏆 Future Work (v2)

- **LangGraph migration** — replace plain Python orchestration with stateful graph
- **ChromaDB** — replace in-memory rule retrieval with a proper vector database
- **Portfolio Agent** — mean-variance optimisation via code-execution sandbox
- **Per-agent API keys** — billing attribution for the paper's experimental runs
- **Ablation studies** — single-agent baselines, safety layer overhead, hybrid vs all-LLM

---

*Developed with passion by Avichal Trivedi*
*Research guidance: Prof. Shilpa Ma'am*

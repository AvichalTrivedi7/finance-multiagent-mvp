"""
Streamlit demo UI — single-page loan decision demo.
The coordination story (agents disagreeing, coordinator resolving) is the visual centerpiece.
"""
import json
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import config
from src.pipeline import run_decision
from src.schemas import AgentResponse, Decision, RecommendationType

st.set_page_config(
    page_title="Multi-Agent Financial AI",
    page_icon="🏦",
    layout="wide",
)

# ── Styling ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.agent-card {
    background: #1e1e2e; border-radius: 8px; padding: 16px;
    border-left: 4px solid #4f46e5; margin: 8px 0;
}
.conflict-banner {
    background: #7f1d1d; border-radius: 8px; padding: 16px;
    border: 2px solid #ef4444; margin: 12px 0;
}
.resolution-banner {
    background: #14532d; border-radius: 8px; padding: 16px;
    border: 2px solid #22c55e; margin: 12px 0;
}
.final-approve { background: #14532d; border-radius: 8px; padding: 20px; border: 2px solid #22c55e; }
.final-decline { background: #7f1d1d; border-radius: 8px; padding: 20px; border: 2px solid #ef4444; }
.final-conditional { background: #78350f; border-radius: 8px; padding: 20px; border: 2px solid #f59e0b; }
.metric-row { display: flex; gap: 16px; flex-wrap: wrap; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("Multi-Agent Financial AI")
st.caption(
    "Coordinated specialist agents for loan decision-making — "
    "Risk Agent · Fraud Agent · Compliance Agent · Coordinator · Advisory Agent"
)
st.divider()

# ── Load synthetic requests ───────────────────────────────────────────────────
@st.cache_data
def load_requests():
    with open(config.LOAN_REQUESTS_PATH, encoding="utf-8") as f:
        return json.load(f)

requests = load_requests()
request_labels = {
    f"{r['request_id']} — {r.get('label', '').replace('_', ' ').title()}": r
    for r in requests
}

# ── Sidebar — input ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Loan Application")
    mode = st.radio("Input mode", ["Pick a synthetic case", "Enter custom details"])

    if mode == "Pick a synthetic case":
        selected_label = st.selectbox(
            "Select loan request",
            list(request_labels.keys()),
            index=2,  # default: LR-003 the conflict case
        )
        selected_request = request_labels[selected_label]
        st.info(f"**{selected_request.get('description', '')}**")

        st.subheader("Application details")
        st.json({
            "Loan amount": f"₹{selected_request.get('loan_amount_inr', 0):,.0f}",
            "Purpose": selected_request.get("purpose"),
            "Monthly income": f"₹{selected_request.get('income_monthly_inr', 0):,.0f}",
            "Past defaults": selected_request.get("past_defaults"),
            "Transaction flags": selected_request.get("recent_transaction_flags"),
            "KYC complete": selected_request.get("kyc_complete"),
        })
        request_to_run = selected_request

    else:
        st.subheader("Custom application")
        custom = {
            "request_id": "CUSTOM-001",
            "applicant_name": st.text_input("Applicant name", "Test Applicant"),
            "pan": st.text_input("PAN", "ABCPT1234Z"),
            "phone": st.text_input("Phone", "9876543210"),
            "email": st.text_input("Email", "test@email.com"),
            "account_number": st.text_input("Account no.", "SB12345678901"),
            "aadhaar_last4": "0000",
            "loan_amount_inr": st.number_input("Loan amount (₹)", 50000, 5000000, 300000, 50000),
            "tenure_months": st.slider("Tenure (months)", 6, 84, 36),
            "purpose": st.text_input("Purpose", "Business working capital"),
            "income_monthly_inr": st.number_input("Monthly income (₹)", 10000, 1000000, 80000, 5000),
            "existing_debt_inr": st.number_input("Existing debt (₹)", 0, 2000000, 100000, 10000),
            "employment_years": st.slider("Employment (years)", 0, 30, 5),
            "past_defaults": st.slider("Past defaults", 0, 5, 0),
            "months_with_bank": st.slider("Months with bank", 1, 240, 24),
            "recent_transaction_flags": st.slider("Transaction flags", 0, 15, 0),
            "transaction_velocity_30d": st.slider("Transactions (30d)", 0, 200, 15),
            "avg_transaction_amount": st.number_input("Avg transaction (₹)", 100, 200000, 5000, 500),
            "kyc_complete": st.checkbox("KYC complete", True),
        }
        request_to_run = custom

    run_button = st.button("Run Decision Pipeline", type="primary", use_container_width=True)

# ── Main panel ────────────────────────────────────────────────────────────────
if not run_button:
    st.info(
        "Select a loan application from the sidebar and click **Run Decision Pipeline** "
        "to see the multi-agent coordination in action. "
        "Try **LR-003** (good credit but flagged transactions) to see conflict resolution."
    )
    st.stop()

# ── Pipeline execution with real-time step display ────────────────────────────
st.subheader("Pipeline Execution")

step_placeholders = {
    "safety": st.empty(),
    "routing": st.empty(),
    "risk": st.empty(),
    "fraud": st.empty(),
    "compliance": st.empty(),
    "consolidation": st.empty(),
    "advisory": st.empty(),
}

status_bar = st.status("Running multi-agent pipeline...", expanded=True)

decision: Decision | None = None
error: str | None = None
step_data: dict = {}


def on_step(step: str, data):
    step_data[step] = data
    with status_bar:
        st.write(f"✓ {step.capitalize()} complete")


try:
    with status_bar:
        decision = run_decision(request_to_run, on_step=on_step)
    status_bar.update(label="Pipeline complete", state="complete", expanded=False)
except Exception as exc:
    status_bar.update(label=f"Pipeline error: {exc}", state="error")
    error = str(exc)

if error:
    st.error(f"Pipeline failed: {error}")
    if "GROQ_API_KEY" in error or "api_key" in error.lower():
        st.warning(
            "Add your Groq API key to the `.env` file in the project root. "
            "Get a free key at https://console.groq.com"
        )
    st.stop()

# ── Display results ────────────────────────────────────────────────────────────
if decision is None:
    st.stop()

st.divider()

# ── Stage 1: Safety / PII Redaction ───────────────────────────────────────────
with st.expander("Stage 1 — Safety & PII Redaction", expanded=True):
    safety_events = decision.metrics.safety_events
    if safety_events:
        st.success(f"PII redacted — {len(safety_events)} item(s) replaced before any model saw the request.")
        cols = st.columns(min(len(safety_events), 4))
        for i, ev in enumerate(safety_events[:4]):
            with cols[i % 4]:
                st.metric(ev.event_type, ev.detail[:30])
    else:
        st.info("No PII detected in this request (or Presidio/regex found no matches).")

    with st.expander("View redacted request text"):
        st.code(decision.redacted_request, language="json")

# ── Stage 2: Routing ───────────────────────────────────────────────────────────
with st.expander("Stage 2 — Coordinator Routing", expanded=True):
    routing_data = step_data.get("routing", {})
    agents_called = routing_data.get("agents", [])
    st.write(f"**Coordinator decided to call:** {' · '.join(agents_called)}")
    st.caption("The coordinator explicitly chose which experts to consult based on the request profile.")

# ── Stages 3–5: Expert agents ──────────────────────────────────────────────────
st.subheader("Expert Agent Findings")

def confidence_color(c: float) -> str:
    if c >= 0.7:
        return "green"
    elif c >= 0.4:
        return "orange"
    return "red"

cols = st.columns(3)

for resp in decision.agent_responses:
    if resp.agent_name == "RiskAgent":
        with cols[0]:
            st.markdown("### Credit Risk Agent")
            finding = resp.finding
            rec = finding.get("recommendation", "?")
            color = "#22c55e" if rec == "APPROVE" else "#ef4444"
            st.markdown(
                f"<div style='color:{color}; font-size:1.3em; font-weight:bold;'>{rec}</div>",
                unsafe_allow_html=True,
            )
            st.metric("Default Probability", f"{finding.get('default_probability', 0):.1%}")
            st.metric("Risk Level", finding.get("risk_level", "?"))
            st.metric("Confidence", f"{resp.confidence:.0%}")
            st.write("**Explanation:**")
            st.write(resp.explanation)
            st.caption(f"Tokens: {resp.tokens_in}in / {resp.tokens_out}out | {resp.duration_ms:.0f}ms")
            st.caption("*Score from GradientBoostingClassifier (synthetic training data)*")

    elif resp.agent_name == "FraudAgent":
        with cols[1]:
            st.markdown("### Fraud Detection Agent")
            finding = resp.finding
            rec = finding.get("recommendation", "?")
            color = "#22c55e" if rec == "CLEAR" else "#f59e0b" if "CAUTION" in rec else "#ef4444"
            st.markdown(
                f"<div style='color:{color}; font-size:1.3em; font-weight:bold;'>{rec}</div>",
                unsafe_allow_html=True,
            )
            st.metric("Anomaly Score", f"{finding.get('anomaly_score', 0):.2f}")
            st.metric("Fraud Level", finding.get("fraud_level", "?"))
            st.metric("Confidence", f"{resp.confidence:.0%}")
            st.write("**Explanation:**")
            st.write(resp.explanation)
            st.caption(f"Tokens: {resp.tokens_in}in / {resp.tokens_out}out | {resp.duration_ms:.0f}ms")
            st.caption("*Score from IsolationForest (Kaggle creditcard.csv)*")

    elif resp.agent_name == "ComplianceAgent":
        with cols[2]:
            st.markdown("### Compliance Agent")
            finding = resp.finding
            status = finding.get("compliance_status", "?")
            if status == "COMPLIES":
                color = "#22c55e"
            elif status == "PARTIALLY_COMPLIES":
                color = "#f59e0b"
            else:
                color = "#ef4444"
            st.markdown(
                f"<div style='color:{color}; font-size:1.3em; font-weight:bold;'>{status}</div>",
                unsafe_allow_html=True,
            )
            st.metric("DTI Post-Loan", f"{finding.get('dti_post_loan', 0):.1%}")
            st.metric("KYC Complete", str(finding.get("kyc_complete", "?")))
            st.metric("Confidence", f"{resp.confidence:.0%}")
            if resp.citations:
                st.write(f"**Cited rules:** {', '.join(resp.citations)}")
            with st.expander("Full compliance analysis"):
                st.write(resp.explanation)
            st.caption(f"Tokens: {resp.tokens_in}in / {resp.tokens_out}out | {resp.duration_ms:.0f}ms")

# ── Conflict resolution ────────────────────────────────────────────────────────
st.divider()
if decision.conflict.detected:
    st.markdown("## Coordinator — Conflict Detected & Resolved")
    st.markdown(
        f"""<div class="conflict-banner">
        <h3>⚡ Agent Disagreement Detected</h3>
        <p><strong>{decision.conflict.description}</strong></p>
        <p><em>The coordinator cannot blindly follow one expert — a resolution step is required.</em></p>
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div class="resolution-banner">
        <h3>Coordinator Resolution</h3>
        <p>{decision.conflict.resolution}</p>
        </div>""",
        unsafe_allow_html=True,
    )
    st.caption(
        "This is the key value of multi-agent coordination: no single agent's view dominated. "
        "The coordinator reasoned across all findings to reach a balanced decision."
    )
else:
    st.markdown("## Coordinator — Expert Consensus")
    st.success(f"All agents agreed. Agreement signal: **{decision.metrics.agreement_signal}**")

# ── Final advisory recommendation ─────────────────────────────────────────────
st.divider()
advisory_resp = next((r for r in decision.agent_responses if r.agent_name == "AdvisoryAgent"), None)
if advisory_resp:
    st.markdown("## Final Advisory Recommendation")
    rec = decision.recommendation
    if rec == RecommendationType.APPROVE:
        css_class = "final-approve"
        icon = "✅"
    elif rec == RecommendationType.DECLINE:
        css_class = "final-decline"
        icon = "❌"
    else:
        css_class = "final-conditional"
        icon = "⚠️"

    st.markdown(
        f"""<div class="{css_class}">
        <h2>{icon} {rec.value.replace("_", " ")}</h2>
        <div style="white-space: pre-wrap;">{advisory_resp.explanation}</div>
        </div>""",
        unsafe_allow_html=True,
    )

# ── Audit trail ────────────────────────────────────────────────────────────────
st.divider()
with st.expander("Audit Trail — Full Metrics Record", expanded=False):
    st.caption(
        "Every step, every token, every decision — logged for regulatory review. "
        "This record is also appended to runs.jsonl for offline analysis."
    )
    m = decision.metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Agents Called", len(m.agents_called))
    with col2:
        st.metric("Total Tokens In", m.total_tokens_in)
    with col3:
        st.metric("Total Tokens Out", m.total_tokens_out)
    with col4:
        st.metric("Total Time", f"{m.total_duration_ms:.0f}ms")

    st.subheader("Per-agent breakdown")
    agent_table = []
    for resp in decision.agent_responses:
        agent_table.append({
            "Agent": resp.agent_name,
            "Confidence": f"{resp.confidence:.0%}",
            "Tokens In": resp.tokens_in,
            "Tokens Out": resp.tokens_out,
            "Duration (ms)": f"{resp.duration_ms:.0f}",
        })
    st.table(agent_table)

    if m.safety_events:
        st.subheader("Safety events")
        for ev in m.safety_events:
            st.write(f"• [{ev.event_type}] {ev.detail}")

    st.subheader("Full decision record (JSON)")
    st.json(decision.model_dump(mode="json"))

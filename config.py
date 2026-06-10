from pathlib import Path

BASE_DIR = Path(__file__).parent

# Model names — swap here to change globally
# gemini-2.5-flash: free tier, confirmed working. gemini-2.5-pro requires paid.
COORDINATOR_MODEL = "gemini-2.5-flash"
COMPLIANCE_MODEL = "gemini-2.5-flash"
RISK_MODEL = "gemini-2.5-flash"
FRAUD_MODEL = "gemini-2.5-flash"
ADVISORY_MODEL = "gemini-2.5-flash"
SAFETY_MODEL = "gemini-2.5-flash"

# Paths
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_SYNTHETIC = BASE_DIR / "data" / "synthetic"
DATA_REGULATORY = BASE_DIR / "data" / "regulatory"
ML_MODELS_DIR = BASE_DIR / "src" / "ml" / "models"

LOAN_REQUESTS_PATH = DATA_SYNTHETIC / "loan_requests.json"
RULES_PATH = DATA_REGULATORY / "rules.json"
CREDITCARD_CSV = DATA_RAW / "creditcard.csv"

RISK_MODEL_PATH = ML_MODELS_DIR / "risk_model.pkl"
RISK_SCALER_PATH = ML_MODELS_DIR / "risk_scaler.pkl"
FRAUD_MODEL_PATH = ML_MODELS_DIR / "fraud_model.pkl"
FRAUD_SCALER_PATH = ML_MODELS_DIR / "fraud_scaler.pkl"

# Rate and cost guardrail
# Max LLM calls in a single process session (catch runaway bugs)
MAX_LLM_CALLS = 300
# Seconds to sleep between smoke-test requests to stay under free-tier RPM
SMOKE_TEST_SLEEP = 15
# Retry settings for rate-limit errors
RETRY_MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 10

# Audit log
RUNS_LOG_PATH = BASE_DIR / "runs.jsonl"

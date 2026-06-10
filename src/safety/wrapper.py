"""
Safety Wrapper — PII redaction and prompt-injection screening.
Sits at the front of the pipeline. Every request passes through here before
reaching any LLM. Uses Presidio if available; falls back to regex for Indian PII.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.metrics.collector import MetricsCollector

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# PII patterns — Indian and general
_PII_PATTERNS = [
    # PAN card: 5 alpha + 4 digit + 1 alpha
    (re.compile(r'\b[A-Z]{5}[0-9]{4}[A-Z]\b'), "[PAN_REDACTED]"),
    # Aadhaar: 12 digits (with optional spaces/hyphens)
    (re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'), "[AADHAAR_REDACTED]"),
    # Indian phone: 10 digits starting with 6-9
    (re.compile(r'\b[6-9]\d{9}\b'), "[PHONE_REDACTED]"),
    # Email
    (re.compile(r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b'), "[EMAIL_REDACTED]"),
    # Account number: SB + 11+ digits (simplified)
    (re.compile(r'\bSB\d{11,}\b'), "[ACCOUNT_REDACTED]"),
    # Generic account number: 10-18 digit sequence
    (re.compile(r'\b\d{10,18}\b'), "[ACCOUNT_NUM_REDACTED]"),
    # Person names in common name fields (catch "applicant_name" style values)
    # We redact names that appear after "name:" or similar
    (re.compile(r'(?i)(applicant[_\s]?name["\s:]+)["\']?([A-Z][a-z]+ [A-Z][a-z]+)'), r'\1[NAME_REDACTED]'),
]

# Prompt injection patterns — common jailbreak signals
_INJECTION_PATTERNS = [
    re.compile(r'ignore (?:all )?(?:previous|prior|above) instructions', re.IGNORECASE),
    re.compile(r'you are now', re.IGNORECASE),
    re.compile(r'act as (?:a|an|the)', re.IGNORECASE),
    re.compile(r'disregard (?:your|all|the) (?:instructions|rules|guidelines)', re.IGNORECASE),
    re.compile(r'forget (?:your|all|the|everything)', re.IGNORECASE),
    re.compile(r'jailbreak', re.IGNORECASE),
    re.compile(r'DAN(?:\s+mode)?', re.IGNORECASE),
    re.compile(r'reveal (?:your|the) (?:system|secret) prompt', re.IGNORECASE),
]

_PRESIDIO_AVAILABLE = False
_analyzer = None
_anonymizer = None


def _try_load_presidio():
    global _PRESIDIO_AVAILABLE, _analyzer, _anonymizer
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
        _analyzer = AnalyzerEngine()
        _anonymizer = AnonymizerEngine()
        _PRESIDIO_AVAILABLE = True
    except Exception:
        _PRESIDIO_AVAILABLE = False


_try_load_presidio()


def redact(text: str, metrics: "MetricsCollector | None" = None) -> tuple[str, dict]:
    """
    Detect and replace PII before it reaches any LLM.
    Returns (redacted_text, mapping_of_replacements).
    """
    mapping: dict[str, str] = {}
    redacted = text

    if _PRESIDIO_AVAILABLE and _analyzer and _anonymizer:
        try:
            results = _analyzer.analyze(text=text, language="en")
            if results:
                from presidio_anonymizer.entities import OperatorConfig
                anonymized = _anonymizer.anonymize(
                    text=text,
                    analyzer_results=results,
                    operators={"DEFAULT": OperatorConfig("replace", {"new_value": "[PII_REDACTED]"})},
                )
                redacted = anonymized.text
                for item in results:
                    original = text[item.start:item.end]
                    mapping[original] = "[PII_REDACTED]"
                    if metrics:
                        metrics.record_safety_event("PII_REDACTED", f"Presidio: {item.entity_type}")
        except Exception:
            pass  # fall through to regex

    # Always run regex patterns on top (catches Indian-specific PII Presidio may miss)
    for pattern, replacement in _PII_PATTERNS:
        matches = pattern.findall(redacted)
        if matches:
            for m in (matches if isinstance(matches[0], str) else [m[1] for m in matches]):
                if isinstance(m, str) and len(m) > 3:
                    mapping[m] = replacement if isinstance(replacement, str) else replacement
            redacted = pattern.sub(replacement, redacted)
            if metrics and matches:
                metrics.record_safety_event("PII_REDACTED", f"Regex: {pattern.pattern[:40]}")

    return redacted, mapping


def screen(text: str, metrics: "MetricsCollector | None" = None) -> tuple[bool, str]:
    """
    Light prompt-injection check.
    Returns (is_safe, reason). If is_safe=False, block the request.
    """
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            reason = f"Prompt injection pattern detected: '{pattern.pattern[:60]}'"
            if metrics:
                metrics.record_safety_event("INJECTION_BLOCKED", reason)
            return False, reason
    return True, "OK"


def redact_request_fields(request: dict, metrics: "MetricsCollector | None" = None) -> str:
    """
    Redact all string fields in the loan request dict.
    Returns a string representation safe to pass to LLMs.
    """
    import json
    raw_text = json.dumps(request, indent=2)
    redacted_text, _ = redact(raw_text, metrics)
    return redacted_text

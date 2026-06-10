"""
Thin wrapper around the Groq SDK.
Every agent calls the LLM only through this class — never directly.
Enforces the call ceiling, handles rate-limit retries, and reports token counts.
"""
import time
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq

import config

load_dotenv()

_call_counter = 0


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient:
    def __init__(self, model: str | None = None):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Add it to the .env file (get a free key at console.groq.com)."
            )
        self._client = Groq(api_key=api_key)
        self.model = model or config.COORDINATOR_MODEL

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        global _call_counter
        if _call_counter >= config.MAX_LLM_CALLS:
            raise RuntimeError(
                f"LLM call ceiling reached ({config.MAX_LLM_CALLS}). "
                "Possible runaway loop — stopping to protect the free-tier quota."
            )

        target_model = model or self.model

        for attempt in range(config.RETRY_MAX_ATTEMPTS + 1):
            try:
                response = self._client.chat.completions.create(
                    model=target_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    temperature=temperature,
                )
                _call_counter += 1
                usage = response.usage
                return LLMResponse(
                    text=response.choices[0].message.content or "",
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    model=target_model,
                )
            except Exception as exc:
                err_str = str(exc).lower()
                is_retryable = any(
                    kw in err_str for kw in (
                        "429", "quota", "rate", "resource exhausted",
                        "503", "unavailable", "overloaded", "500", "internal",
                        "please retry", "too many requests",
                    )
                )
                if is_retryable and attempt < config.RETRY_MAX_ATTEMPTS:
                    wait = config.RETRY_BACKOFF_SECONDS * (attempt + 1)
                    label = "Rate limit" if "429" in err_str or "quota" in err_str else "Server busy"
                    print(f"[LLMClient] {label} — waiting {wait}s before retry {attempt + 1}/{config.RETRY_MAX_ATTEMPTS}...")
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError("Should not reach here")


def get_call_count() -> int:
    return _call_counter

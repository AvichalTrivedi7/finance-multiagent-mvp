"""
Thin wrapper around the Gemini SDK.
Every agent calls the LLM only through this class — never directly.
Enforces the call ceiling, handles rate-limit retries, and reports token counts.
"""
import time
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from google import genai
from google.genai import types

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
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to the .env file (get a free key at aistudio.google.com)."
            )
        self._client = genai.Client(api_key=api_key)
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
        contents = [
            types.Content(
                role="user",
                parts=[types.Part(text=user_message)],
            )
        ]
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        )

        for attempt in range(config.RETRY_MAX_ATTEMPTS + 1):
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=contents,
                    config=gen_config,
                )
                _call_counter += 1
                usage = response.usage_metadata
                return LLMResponse(
                    text=response.text or "",
                    input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                    output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                    model=target_model,
                )
            except Exception as exc:
                err_str = str(exc).lower()
                is_retryable = any(
                    kw in err_str for kw in (
                        "429", "quota", "rate", "resource exhausted",
                        "503", "unavailable", "overloaded", "500", "internal",
                        "please retry",
                    )
                )
                if is_retryable and attempt < config.RETRY_MAX_ATTEMPTS:
                    wait = config.RETRY_BACKOFF_SECONDS * (attempt + 1)
                    label = "Rate limit" if "429" in err_str or "quota" in err_str else "Server busy (503)"
                    print(f"[LLMClient] {label} — waiting {wait}s before retry {attempt + 1}/{config.RETRY_MAX_ATTEMPTS}...")
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError("Should not reach here")


def get_call_count() -> int:
    return _call_counter

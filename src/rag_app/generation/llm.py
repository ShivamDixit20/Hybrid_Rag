"""Groq LLM client with retries, timeouts, and token streaming."""

import logging
from collections.abc import Iterator

from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag_app.config import Settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when the Groq API key is missing or invalid."""


class GroqLLMClient:
    """Production wrapper around the official Groq Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.groq_model
        self._client: Groq | None = None

    def _get_client(self) -> Groq:
        if not self.settings.has_valid_groq_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and add your key "
                "from https://console.groq.com/keys."
            )
        if self._client is None:
            self._client = Groq(
                api_key=self.settings.groq_api_key.strip(),
                timeout=self.settings.groq_timeout_seconds,
                max_retries=0,  # retries handled explicitly via tenacity
            )
        return self._client

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    )
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> str:
        """Generate a complete response with automatic retry on transient errors."""
        client = self._get_client()
        temp = self.settings.groq_temperature if temperature is None else temperature
        try:
            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temp,
                max_tokens=self.settings.groq_max_tokens,
            )
        except APIStatusError as exc:
            logger.error("Groq API error (status=%s): %s", exc.status_code, exc.message)
            raise

        return (completion.choices[0].message.content or "").strip()

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Yield generated text tokens as they arrive from Groq."""
        client = self._get_client()
        temp = self.settings.groq_temperature if temperature is None else temperature
        stream = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temp,
            max_tokens=self.settings.groq_max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

"""GPT-4o oracle via the OpenAI direct API.

Role: SECONDARY oracle (paired with Gemini 3 Pro). GPT-4o's density advantage
— high semantic content per token — is exactly the property we want for NEST
graphs, because the student model learns verbosity otherwise.

Uses openai-api-key from Secret Manager (lowercase as stored in GCP).
"""
from __future__ import annotations

import asyncio
import logging

from ....orchestrator.trigger import SparseEvent
from ._json_parse import extract_json_object
from ._secrets import get_secret

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o"
DEFAULT_SECRET = "openai-api-key"


def _event_text(event: SparseEvent) -> str:
    return (
        "Sparse Error Event:\n"
        f"event_id: {event.event_id}\n"
        f"signal_tier: {event.tier.value}\n"
        f"gold_flag: {event.gold_flag}\n\n"
        f"PROMPT:\n{event.prompt}\n\n"
        f"FAILED_OUTPUT:\n{event.failed_output}\n\n"
        f"CORRECTION:\n{event.correction or '(none provided)'}\n\n"
        "Produce the Reasoning-NEST v2 JSON record now. Valid JSON only. "
        "The first character of your response must be `{`."
    )


class OpenAIOracle:
    """GPT-4o. Used as SECONDARY oracle or (via different system prompt) as JUDGE."""
    name: str

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        secret_name: str = DEFAULT_SECRET,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        role: str = "oracle",  # "oracle" | "judge" — affects name label only
    ):
        self.name = f"{model}@openai"
        self._model_name = model
        self._secret_name = secret_name
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._role = role
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI  # type: ignore
        self._client = OpenAI(api_key=get_secret(self._secret_name))
        log.info("openai %s ready: %s", self._role, self._model_name)
        return self._client

    async def densify(self, event: SparseEvent, system_prompt: str) -> dict:
        client = self._ensure_client()

        def _call() -> str:
            resp = client.chat.completions.create(
                model=self._model_name,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": _event_text(event)},
                ],
            )
            return resp.choices[0].message.content or ""

        text = await asyncio.to_thread(_call)
        return extract_json_object(text)


# Backward-compat alias — old code that imported OpenAIJudge keeps working.
OpenAIJudge = OpenAIOracle

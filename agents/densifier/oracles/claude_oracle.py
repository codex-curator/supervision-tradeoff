"""Claude Sonnet 4.6 oracle via the Anthropic direct API.

Role: JUDGE. Third-family arbiter (independent from Gemini + OpenAI) used
when the two oracles disagree on the consensus fields. Sonnet scored higher
than Opus on semantic creativity in prior schema work (per Tad's testing);
also dramatically cheaper, which matters since the judge only fires on ~15-25%
of events.

Opus 4.7 is also supported as an override via the `model` kwarg if a harder
judge is ever needed.

Uses ANTHROPIC_API_KEY from Secret Manager (or env override).
"""
from __future__ import annotations

import asyncio
import logging

from ....orchestrator.trigger import SparseEvent
from ._json_parse import extract_json_object
from ._secrets import get_secret

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_SECRET = "ANTHROPIC_API_KEY"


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


class ClaudeOracle:
    name: str

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        secret_name: str = DEFAULT_SECRET,
        temperature: float = 0.2,
        max_tokens: int = 8192,
    ):
        self.name = f"{model}@anthropic"
        self._model_name = model
        self._secret_name = secret_name
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        import anthropic  # type: ignore
        self._client = anthropic.Anthropic(api_key=get_secret(self._secret_name))
        log.info("claude oracle ready: %s", self._model_name)
        return self._client

    async def densify(self, event: SparseEvent, system_prompt: str) -> dict:
        client = self._ensure_client()

        def _call() -> str:
            resp = client.messages.create(
                model=self._model_name,
                system=system_prompt,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                messages=[{"role": "user", "content": _event_text(event)}],
            )
            # content is a list of blocks; text block carries the body
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    return block.text
            raise RuntimeError("claude response contained no text block")

        text = await asyncio.to_thread(_call)
        return extract_json_object(text)

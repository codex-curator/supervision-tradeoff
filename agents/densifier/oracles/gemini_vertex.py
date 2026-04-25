"""Gemini 3.x Pro oracle via Vertex AI.

Mirrors Nova's init pattern (services/nova-genesis/batch_nova_enrichment.py)
but runs in a completely separate client/session — nothing shared with the
production Nova pipeline. Different system instruction, different caller;
no change to Nova's config.
"""
from __future__ import annotations

import asyncio
import logging

from ....orchestrator.trigger import SparseEvent
from ._json_parse import extract_json_object

log = logging.getLogger(__name__)


# Verified from production Nova at agents/nova-agent/main.py:74-75.
# (Earlier batch scripts used `gemini-3-pro-preview`; that ID is now 404.
# The canonical current name is `gemini-3.1-pro-preview` on `global` region.)
DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_REGION = "global"
DEFAULT_PROJECT = "${GCP_PROJECT}"


def _build_event_message(event: SparseEvent) -> str:
    return (
        "### Sparse Error Event\n\n"
        f"**event_id**: `{event.event_id}`\n\n"
        f"**trigger_channel**: `{event.tier.value}`  (signal tier)\n\n"
        f"**gold_flag**: {str(event.gold_flag).lower()}\n\n"
        f"**Prompt** (what the model was asked):\n```\n{event.prompt}\n```\n\n"
        f"**Failed Output** (what the model produced):\n```\n{event.failed_output}\n```\n\n"
        f"**Correction** (ground truth):\n```\n{event.correction or '(none provided)'}\n```\n\n"
        "Produce the Reasoning-NEST v2 JSON record now. Valid JSON only, no prose, no fences."
    )


class GeminiVertexOracle:
    name: str

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        region: str = DEFAULT_REGION,
        project: str = DEFAULT_PROJECT,
        temperature: float = 0.2,
        max_output_tokens: int = 8192,
    ):
        self.name = f"{model}@vertex"
        self._model_name = model
        self._region = region
        self._project = project
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._model = None  # lazy-init so import doesn't require vertexai

    def _ensure_model(self, system_prompt: str):
        if self._model is not None:
            return self._model
        import vertexai  # type: ignore
        from vertexai.generative_models import GenerativeModel  # type: ignore
        vertexai.init(project=self._project, location=self._region)
        self._model = GenerativeModel(
            model_name=self._model_name,
            system_instruction=system_prompt,
        )
        log.info("gemini oracle ready: %s region=%s", self._model_name, self._region)
        return self._model

    async def densify(self, event: SparseEvent, system_prompt: str) -> dict:
        model = self._ensure_model(system_prompt)
        message = _build_event_message(event)

        # Vertex SDK is sync; offload to a thread so the event loop stays free.
        def _call() -> str:
            resp = model.generate_content(
                message,
                generation_config={
                    "temperature": self._temperature,
                    "max_output_tokens": self._max_output_tokens,
                    "response_mime_type": "application/json",
                },
            )
            # 2.5 Pro with extended thinking: `.text` is None when thoughts
            # dominate. Walk parts explicitly and skip thought parts.
            if not resp.candidates:
                raise RuntimeError("gemini returned no candidates")
            content = resp.candidates[0].content
            if not content or not content.parts:
                raise RuntimeError(f"gemini returned no content parts (finish={resp.candidates[0].finish_reason})")
            text_parts = []
            for p in content.parts:
                # Newer SDKs tag thought parts via a `thought` flag; ignore those.
                if getattr(p, "thought", False):
                    continue
                t = getattr(p, "text", None)
                if t:
                    text_parts.append(t)
            text = "".join(text_parts).strip()
            if not text:
                raise RuntimeError(f"gemini produced thoughts but no answer text (finish={resp.candidates[0].finish_reason})")
            return text

        text = await asyncio.to_thread(_call)
        return extract_json_object(text)

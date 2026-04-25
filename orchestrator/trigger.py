"""4-tier Trigger Ladder + GOLD flag.

Principle: densifying noise produces high-density garbage. Every sparse event
gets a signal tier. The Densification queue samples proportionally to tier
weight, biasing strongly toward CLEAN signals. A RAG-Miss event (retrieved a
relevant past lesson but still failed) gets a GOLD flag regardless of tier —
those are the richest learning opportunities and always get densified first.

Tier definitions
----------------
CLEAN      (weight 1.0)  — Compiler/test failure. Binary ground truth, no reward hacking.
GOOD       (weight 0.7)  — Tool-validated: type checker, linter, web-search fact check.
NOISY      (weight 0.3)  — Human thumbs-down. Real signal mixed with taste preferences.
WEAKEST    (weight 0.1)  — Self-consistency vote disagreement. Self-referential, risky.

GOLD is orthogonal: any tier above WEAKEST can be GOLD-flagged if the hippocampal
retriever had surfaced a relevant past lesson and the model still made the error.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class SignalTier(str, Enum):
    CLEAN = "clean"
    GOOD = "good"
    NOISY = "noisy"
    WEAKEST = "weakest"


TIER_WEIGHTS: dict[SignalTier, float] = {
    SignalTier.CLEAN: 1.0,
    SignalTier.GOOD: 0.7,
    SignalTier.NOISY: 0.3,
    SignalTier.WEAKEST: 0.1,
}

# Below this effective weight, events are dropped entirely (noise floor).
# GOLD-flagged events bypass this floor.
NOISE_FLOOR = 0.15


@dataclass(frozen=True)
class SparseEvent:
    """Raw error event, pre-densification. This is what the hippocampus stores."""
    event_id: str
    ts: datetime
    prompt: str
    failed_output: str
    correction: str | None  # None when no canonical answer yet
    tier: SignalTier
    gold_flag: bool = False  # retrieved-but-ignored RAG hit
    metadata: dict = field(default_factory=dict)

    @property
    def effective_weight(self) -> float:
        base = TIER_WEIGHTS[self.tier]
        return 1.0 if self.gold_flag else base

    @property
    def densify(self) -> bool:
        return self.gold_flag or self.effective_weight >= NOISE_FLOOR


def make_event_id(prompt: str, failed_output: str, ts: datetime) -> str:
    h = hashlib.sha256()
    h.update(prompt.encode())
    h.update(b"\x00")
    h.update(failed_output.encode())
    h.update(b"\x00")
    h.update(ts.isoformat().encode())
    return h.hexdigest()[:32]


# --- Tier detectors (each returns None if it does not apply) ---

def detect_compiler_error(stderr: str, exit_code: int) -> SignalTier | None:
    """Tier 1 CLEAN: non-zero exit from compile/run/test. No ambiguity."""
    if exit_code != 0 and stderr.strip():
        return SignalTier.CLEAN
    return None


def detect_tool_disagreement(tool_name: str, verdict: str) -> SignalTier | None:
    """Tier 2 GOOD: linter, type checker, web-search fact checker says wrong.

    `verdict` is a normalized string from the tool. Caller is responsible for
    wiring the specific tool — this just classifies the signal tier.
    """
    if verdict in {"fail", "mismatch", "contradiction"}:
        return SignalTier.GOOD
    return None


def detect_human_feedback(rating: str) -> SignalTier | None:
    """Tier 3 NOISY: user explicitly thumbs-downed or flagged."""
    if rating in {"thumbs_down", "flagged", "incorrect"}:
        return SignalTier.NOISY
    return None


def detect_self_consistency(outputs: list[str], threshold: float = 0.7) -> SignalTier | None:
    """Tier 4 WEAKEST: self-sampled outputs diverge.

    `threshold` is the minimum pairwise agreement rate (0..1). Below it, the
    model is uncertain and we flag. Caller supplies outputs from N sampled runs.
    Cheap proxy: normalized token-level Jaccard. Real impl should use embedding
    cosine from a small sentence encoder.
    """
    if len(outputs) < 2:
        return None
    agreements = 0
    pairs = 0
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            a = set(outputs[i].lower().split())
            b = set(outputs[j].lower().split())
            if not a or not b:
                continue
            jaccard = len(a & b) / len(a | b)
            agreements += jaccard
            pairs += 1
    mean = agreements / pairs if pairs else 1.0
    if mean < threshold:
        return SignalTier.WEAKEST
    return None


def classify(
    *,
    stderr: str = "",
    exit_code: int = 0,
    tool_verdict: tuple[str, str] | None = None,
    human_rating: str | None = None,
    self_samples: list[str] | None = None,
) -> SignalTier | None:
    """Apply detectors in priority order. Returns highest-tier match or None.

    Priority: CLEAN > GOOD > NOISY > WEAKEST. If multiple signals fire, the
    cleaner one wins — a compiler error that the human also thumbs-downed is
    still CLEAN, not NOISY. This matters: NOISY triggers have lower sampling
    weight, so mis-classifying a CLEAN event as NOISY starves the trainer.
    """
    if tier := detect_compiler_error(stderr, exit_code):
        return tier
    if tool_verdict and (tier := detect_tool_disagreement(*tool_verdict)):
        return tier
    if human_rating and (tier := detect_human_feedback(human_rating)):
        return tier
    if self_samples and (tier := detect_self_consistency(self_samples)):
        return tier
    return None


def check_gold_flag(retrieved_lessons: list[dict], failed_output: str) -> bool:
    """GOLD: hippocampus retrieved a relevant lesson, model failed anyway.

    Caller supplies the top-k retrievals from the episodic store that were
    in-context when the model generated the failed output. If any retrieval
    has a tag like `addresses_this_error_class=True`, the miss is GOLD.

    Implementation detail deferred to Phase 1 integration — this is the
    protocol. The real check runs embedding similarity between the retrieval's
    causal_topology field and the failed_output's inferred error class.
    """
    # TODO(phase1): replace stub with embedding-similarity check once NEST schema lands.
    return any(r.get("addresses_this_error_class") for r in retrieved_lessons)

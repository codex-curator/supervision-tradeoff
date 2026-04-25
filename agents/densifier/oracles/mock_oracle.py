"""Deterministic mock oracle + embedder for dry-run plumbing tests.

Used by `densify_batch.py --dry-run` to exercise:
- DualOracleDensifier plumbing
- Schema validation
- DAG acyclicity check
- Consensus scoring
- Provenance fingerprinting

…without spending a cent on real APIs.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ....orchestrator.trigger import SparseEvent


def _canonical_record(event: SparseEvent, variant: str) -> dict:
    """Build a schema-valid NEST record deterministically from the event.

    `variant` perturbs cosmetic details so two mock oracles produce 'similar
    but not identical' records — exactly what we want to exercise the
    consensus-scoring path.
    """
    tag = "oracle_a" if variant == "a" else "oracle_b"
    divergence = 3
    trigger_channel_map = {"clean": "compiler", "good": "tool", "noisy": "human", "weakest": "self_consistency"}
    trigger_channel = trigger_channel_map.get(event.tier.value, "compiler")
    return {
        "event": {
            "prompt": event.prompt,
            "failed_output": event.failed_output,
            "correction": event.correction or "(pending)",
            "trigger_channel": trigger_channel,
            "signal_tier": event.tier.value,
            "gold_flag": event.gold_flag,
        },
        "reasoning": {
            "cot_trace": [
                {"step_id": 0, "thought": f"Parse prompt ({tag})", "is_valid": True, "operation": "premise"},
                {"step_id": 1, "thought": "Identify container type", "is_valid": True, "operation": "inference"},
                {"step_id": 2, "thought": "Select access method", "is_valid": True, "operation": "inference"},
                {"step_id": 3, "thought": "Apply dot notation (erroneous)", "is_valid": False, "operation": "computation"},
                {"step_id": 4, "thought": "Emit code", "is_valid": False, "operation": "conclusion"},
            ],
            "divergence_index": divergence,
            "failure_narrative": f"Model conflated container access patterns across languages at step {divergence}.",
            "failure_mechanism": "syntax_interference",
        },
        "causality": {
            "graph": {
                "nodes": [
                    {"node_id": "X_access_method", "label": "Container access method", "type": "causal_feature"},
                    {"node_id": "Z_syntax_prior", "label": "Cross-language syntax prior", "type": "confounder"},
                    {"node_id": "Y_validity", "label": "Code validity", "type": "outcome"},
                ],
                "edges": [
                    {"from": "Z_syntax_prior", "to": "X_access_method", "causal_mechanism": "latent prior"},
                    {"from": "X_access_method", "to": "Y_validity", "causal_mechanism": "direct"},
                ],
            },
            "adjustment_formula": r"P(Y \mid do(X)) = \sum_z P(Y \mid X, Z=z)\, P(Z=z)",
            "confounders": ["Z_syntax_prior"],
            "adjustment_set": ["Z_syntax_prior"],
        },
        "topology": {
            "error_class": "runtime_semantic_code",
            "avoidance_rule": "Verify container type and its canonical access syntax before resolving attributes.",
            "complexity_score": 0.35,
        },
        "provenance": {
            "ppp": "0" * 64,
            "oracle_fingerprint": {
                "primary": "",
                "secondary": "",
                "consensus_method": "field_match",
                "consensus_score": 0.0,
            },
            "trust": {"tier": "inferred:model", "gradient": 0.7},
            "densified_at": "1970-01-01T00:00:00+00:00",
        },
    }


@dataclass
class MockOracle:
    name: str
    variant: str = "a"

    async def densify(self, event: SparseEvent, system_prompt: str) -> dict:
        return _canonical_record(event, self.variant)


class MockEmbedder:
    """Hashes text into a 32-dim pseudo-embedding. Identical strings → identical
    vectors (cosine 1.0); near-identical strings will typically score ~0.95+.
    Good enough to exercise the consensus path.
    """

    def embed(self, text: str) -> list[float]:
        # Two independent SHA-256 blocks give us 64 bytes = 32 int16 slots.
        raw = hashlib.sha256((text or "").encode()).digest() + hashlib.sha256(("s:" + (text or "")).encode()).digest()
        ints = [int.from_bytes(raw[i : i + 2], "big", signed=True) / 32768.0 for i in range(0, 64, 2)]
        # Normalize so cosine math is well-behaved.
        norm = sum(x * x for x in ints) ** 0.5 or 1.0
        return [x / norm for x in ints]

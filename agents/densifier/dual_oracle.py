"""Dual-Oracle Metacognitive Densification Agent.

Runs Gemini 3.x Pro and Claude 4.7 Opus in parallel on the same sparse event,
then admits the NEST record only if the two outputs agree on the three
consensus fields: divergence_index, adjustment_formula, avoidance_rule.

Disagreement flows to a Judge model for arbitration (Gemini 3.x Deep Think
or similar). Unresolved disagreements are rejected, not averaged — averaging
two wrong answers produces confident nonsense.

External SDK imports are lazy so this module stays importable for testing
without the API keys or SDKs installed.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from ...orchestrator.trigger import SparseEvent

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "teacher_system.md"
SCHEMA_PATH = Path(__file__).parents[2] / "config" / "reasoning_nest_schema.json"

# Consensus thresholds (see dossier Section 7)
SEMANTIC_AGREEMENT_THRESHOLD = 0.90
DIVERGENCE_INDEX_MUST_EXACT_MATCH = True


# --- external oracle interfaces (thin protocols, implementations injected) ---

class Oracle(Protocol):
    """Single model endpoint that produces a NEST record from a sparse event."""
    name: str
    async def densify(self, event: SparseEvent, system_prompt: str) -> dict: ...


class Embedder(Protocol):
    """Used for semantic agreement scoring between oracle outputs."""
    def embed(self, text: str) -> list[float]: ...


# --- consensus logic ---

def _cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def _normalize_latex(expr: str) -> str:
    """Cheap LaTeX normalization for equality check before semantic fallback.
    Strips whitespace, `\\,` spacing, and `\\mid` / `|` variants.
    """
    s = expr.strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace(r"\mid", "|")
    s = s.replace(r"\,", "")
    s = s.replace(r"\;", "")
    return s


@dataclasses.dataclass
class ConsensusVerdict:
    admitted: bool
    method: str  # "field_match" | "judge_arbitrated" | "rejected"
    score: float
    reasons: list[str]
    divergence_match: bool
    formula_similarity: float
    avoidance_similarity: float


def evaluate_consensus(
    a: dict, b: dict, embedder: Embedder
) -> ConsensusVerdict:
    """Compare two oracle outputs on the three critical fields."""
    reasons: list[str] = []

    # 1. divergence_index — must match exactly
    div_a = a.get("reasoning", {}).get("divergence_index")
    div_b = b.get("reasoning", {}).get("divergence_index")
    div_match = div_a is not None and div_a == div_b
    if not div_match:
        reasons.append(f"divergence_index mismatch: {div_a} vs {div_b}")

    # 2. adjustment_formula — normalized LaTeX equality first, embedding fallback
    fa = a.get("causality", {}).get("adjustment_formula", "")
    fb = b.get("causality", {}).get("adjustment_formula", "")
    formula_sim: float
    if _normalize_latex(fa) == _normalize_latex(fb):
        formula_sim = 1.0
    else:
        formula_sim = _cosine(embedder.embed(fa), embedder.embed(fb))
    if formula_sim < SEMANTIC_AGREEMENT_THRESHOLD:
        reasons.append(f"adjustment_formula similarity {formula_sim:.3f} < {SEMANTIC_AGREEMENT_THRESHOLD}")

    # 3. avoidance_rule — embedding cosine
    ra = a.get("topology", {}).get("avoidance_rule", "")
    rb = b.get("topology", {}).get("avoidance_rule", "")
    avoid_sim = _cosine(embedder.embed(ra), embedder.embed(rb))
    if avoid_sim < SEMANTIC_AGREEMENT_THRESHOLD:
        reasons.append(f"avoidance_rule similarity {avoid_sim:.3f} < {SEMANTIC_AGREEMENT_THRESHOLD}")

    admitted = div_match and formula_sim >= SEMANTIC_AGREEMENT_THRESHOLD and avoid_sim >= SEMANTIC_AGREEMENT_THRESHOLD
    # aggregate score for logging / ranking
    score = (float(div_match) + formula_sim + avoid_sim) / 3.0
    return ConsensusVerdict(
        admitted=admitted,
        method="field_match" if admitted else "rejected",
        score=score,
        reasons=reasons,
        divergence_match=div_match,
        formula_similarity=formula_sim,
        avoidance_similarity=avoid_sim,
    )


# --- DAG validation (JSON-Schema can't enforce acyclicity) ---

def assert_dag_acyclic(nest_record: dict) -> None:
    """Validate the causal graph: well-typed nodes/edges + acyclic.

    Defensive about shape — an oracle occasionally emits nodes as bare strings
    or drops required fields. We raise ValueError with a specific message so
    the caller can log it and reject the record cleanly (not crash).
    """
    causality = nest_record.get("causality")
    if not isinstance(causality, dict):
        raise ValueError("missing or malformed 'causality' section")
    graph = causality.get("graph")
    if not isinstance(graph, dict):
        raise ValueError("missing or malformed 'causality.graph'")

    raw_nodes = graph.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("causality.graph.nodes must be a non-empty list")
    nodes: set[str] = set()
    for n in raw_nodes:
        if not isinstance(n, dict):
            raise ValueError(f"node must be an object, got {type(n).__name__}: {n!r}")
        nid = n.get("node_id")
        if not isinstance(nid, str) or not nid:
            raise ValueError(f"node missing node_id: {n!r}")
        nodes.add(nid)

    raw_edges = graph.get("edges")
    if not isinstance(raw_edges, list):
        raise ValueError("causality.graph.edges must be a list")
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in raw_edges:
        if not isinstance(e, dict):
            raise ValueError(f"edge must be an object, got {type(e).__name__}: {e!r}")
        src = e.get("from")
        dst = e.get("to")
        if src not in nodes or dst not in nodes:
            raise ValueError(f"edge references undeclared node: {e!r}")
        adj[src].append(dst)

    # Kahn's algorithm
    indeg = {n: 0 for n in nodes}
    for src, outs in adj.items():
        for d in outs:
            indeg[d] += 1
    queue = [n for n, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        n = queue.pop()
        visited += 1
        for m in adj[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    if visited != len(nodes):
        raise ValueError("causal graph contains a cycle")


def compute_ppp(event: SparseEvent, record: dict) -> str:
    """256-bit perceptual/causal hash over the causally-load-bearing fields."""
    canonical = {
        "event_id": event.event_id,
        "divergence_index": record.get("reasoning", {}).get("divergence_index"),
        "error_class": record.get("topology", {}).get("error_class"),
        "avoidance_rule": record.get("topology", {}).get("avoidance_rule"),
        "confounders": sorted(record.get("causality", {}).get("confounders", [])),
    }
    payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def oracle_fingerprint_hash(primary_name: str, secondary_name: str) -> str:
    return hashlib.sha256(f"{primary_name}|{secondary_name}".encode()).hexdigest()[:32]


# --- the main pipeline ---

@dataclasses.dataclass
class DensifierConfig:
    primary: Oracle
    secondary: Oracle
    judge: Oracle | None
    embedder: Embedder
    system_prompt_path: Path = PROMPT_PATH
    enable_judge_arbitration: bool = True
    raw_dump_dir: Path | None = None  # if set, every oracle output is dumped here for inspection


class DualOracleDensifier:
    def __init__(self, cfg: DensifierConfig):
        self.cfg = cfg
        self._prompt = cfg.system_prompt_path.read_text(encoding="utf-8")

    async def _call_both(self, event: SparseEvent) -> tuple[dict, dict, float]:
        t0 = time.monotonic()
        a, b = await asyncio.gather(
            self.cfg.primary.densify(event, self._prompt),
            self.cfg.secondary.densify(event, self._prompt),
        )
        elapsed = time.monotonic() - t0
        return a, b, elapsed

    async def densify(self, event: SparseEvent) -> dict | None:
        """Returns a NEST record (admitted) or None (rejected after arbitration).

        Raises nothing on oracle-level errors — those log and return None.
        Validation errors (invalid JSON, schema fail, DAG cycle) also → None.
        """
        try:
            out_a, out_b, elapsed = await self._call_both(event)
            log.info("oracles responded in %.1fs: %s, %s", elapsed, self.cfg.primary.name, self.cfg.secondary.name)
        except Exception as exc:  # API, timeout, quota
            log.error("oracle call failed for %s: %s", event.event_id, exc)
            return None

        # dump raw oracle outputs for inspection (regardless of admission)
        if self.cfg.raw_dump_dir is not None:
            self.cfg.raw_dump_dir.mkdir(parents=True, exist_ok=True)
            for out, oracle_name in ((out_a, "primary"), (out_b, "secondary")):
                (self.cfg.raw_dump_dir / f"{event.event_id}__{oracle_name}.json").write_text(
                    json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
                )

        # validate each
        dag_failures: list[str] = []
        for out, name in ((out_a, self.cfg.primary.name), (out_b, self.cfg.secondary.name)):
            try:
                assert_dag_acyclic(out)
            except ValueError as e:
                log.warning("DAG validation failed for %s on event %s: %s", name, event.event_id, e)
                dag_failures.append(name)
        if dag_failures:
            return None

        verdict = evaluate_consensus(out_a, out_b, self.cfg.embedder)
        log.info("consensus score=%.3f admitted=%s reasons=%s", verdict.score, verdict.admitted, verdict.reasons)

        final = out_a if verdict.admitted else None
        method = verdict.method

        if not verdict.admitted and self.cfg.enable_judge_arbitration and self.cfg.judge is not None:
            judged = await self._arbitrate(event, out_a, out_b, verdict)
            if judged is not None:
                final = judged
                method = "judge_arbitrated"

        if final is None:
            return None

        # attach provenance — orchestrator-owned fields
        final.setdefault("provenance", {})
        final["provenance"]["ppp"] = compute_ppp(event, final)
        final["provenance"]["source_event_hash"] = event.event_id if len(event.event_id) == 64 else hashlib.sha256(event.event_id.encode()).hexdigest()
        final["provenance"]["densified_at"] = datetime.now(timezone.utc).isoformat()
        final["provenance"]["oracle_fingerprint"] = {
            "primary": self.cfg.primary.name,
            "secondary": self.cfg.secondary.name,
            "consensus_method": method,
            "consensus_score": verdict.score,
        }
        if method == "judge_arbitrated" and self.cfg.judge is not None:
            final["provenance"]["oracle_fingerprint"]["judge"] = self.cfg.judge.name
        # trust tag defaults to inferred:model; upgraded by human review or tool verification later
        final["provenance"].setdefault("trust", {"tier": "inferred:model", "gradient": round(verdict.score, 3)})
        return final

    async def _arbitrate(
        self, event: SparseEvent, a: dict, b: dict, verdict: ConsensusVerdict
    ) -> dict | None:
        """Judge picks A, B, or rejects. Judge sees both outputs and the disagreement reasons."""
        assert self.cfg.judge is not None
        judge_prompt = (
            self._prompt
            + "\n\n---\n\nJUDGE MODE: Two oracles produced conflicting NEST records. "
            + "Disagreement reasons: " + "; ".join(verdict.reasons)
            + "\n\nPick the structurally correct record and return it verbatim. "
            + "If BOTH are wrong, return {\"reject\": true}. Do not synthesize a third answer.\n\n"
            + "Oracle A:\n" + json.dumps(a, ensure_ascii=False)
            + "\n\nOracle B:\n" + json.dumps(b, ensure_ascii=False)
        )
        try:
            ruling = await self.cfg.judge.densify(event, judge_prompt)
        except Exception as exc:
            log.error("judge arbitration failed for %s: %s", event.event_id, exc)
            return None
        if ruling.get("reject"):
            log.info("judge rejected both oracles for %s", event.event_id)
            return None
        try:
            assert_dag_acyclic(ruling)
        except ValueError as e:
            log.warning("judge produced invalid DAG: %s", e)
            return None
        return ruling

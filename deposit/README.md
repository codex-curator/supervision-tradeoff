# Reasoning-NEST v2 — Gen-0 Pilot Corpus

**100 densified metacognitive reflection records across seven error classes, produced by a tri-model frontier teacher pipeline, released under CC-BY-4.0.**

- **Version**: 0.1.0-gen0
- **Schema**: [`reasoning-nest-v2`](./reasoning_nest_schema.json)
- **Deposit date**: 2026-04-18
- **Organization**: Metavolve Labs, Inc.
- **Primary Investigator**: Tad MacPherson
- **License**: [CC-BY-4.0](./LICENSE)

## What this is

This dataset contains **100 Reasoning-NEST v2 records** — densified, causally-disentangled, provenance-anchored training records designed for Negentropic Self-Correction of language models. Each record transforms a sparse error event (prompt, failed output, correction) into a 600–1,100 token causal knowledge object teaching a generalized avoidance rule for the error class.

The corpus is the **Gen-0 pilot** associated with a forthcoming paper on dual-system recursive self-improvement via metacognitive densification (expected 2026–2027).

## Why this exists

Mainstream self-correction methods (Reflexion, Constitutional AI, Self-Rewarding LMs, STaR/Quiet-STaR) produce sparse, low-entropy correction traces that — when recursively consumed as training data — cause distributional variance collapse (Model Autophagy / Shumailov et al. 2023). Metavolve's **Density Imperative** paper (Zenodo 10.5281/zenodo.18667735) empirically demonstrated that dense structured metadata creates a metacognitive scaffolding effect absent in sparse supervision. **Reasoning-NEST v2** operationalizes that result: every error becomes a high-entropy causal lesson before any parametric update.

This pilot corpus is intended as:
1. **Reference substrate** for Phase-1 generational ablations on Llama 3.2 11B Vision-Instruct
2. **Benchmark seed** for evaluating other densification protocols
3. **Reproducibility anchor** for the Negentropic Self-Correction paper

## Record structure

Each record is a JSON object conforming to [`reasoning-nest-v2`](./reasoning_nest_schema.json) with six required sections:

| Section | Content |
|---|---|
| `event` | Sparse log (prompt, failed_output, correction, trigger_channel, signal_tier, gold_flag) |
| `reasoning` | Chain-of-thought reconstruction with annotated divergence_index, failure_narrative, and named failure_mechanism |
| `causality` | Structural Causal Model (Pearl): graph of causal features / confounders / outcomes, LaTeX back-door adjustment formula, confounders, minimal adjustment set |
| `topology` | Generalized error class (enum), transferable avoidance_rule, complexity_score |
| `provenance` | 256-bit Persistent Provenance Pointer, oracle fingerprint, trust tier + gradient, densification timestamp |
| `token_accounting` | Per-record token distribution (optional) |

## Production pipeline

Every record in this corpus was produced by the following **tri-model frontier pipeline**:

- **Primary Oracle**: `gemini-3.1-pro-preview` via Google Vertex AI (global region)
- **Secondary Oracle**: `gpt-4o` via OpenAI direct API
- **Judge (Arbiter)**: `claude-sonnet-4-6` via Anthropic direct API
- **Embedder (consensus scoring)**: `sentence-transformers/all-MiniLM-L6-v2` (local, CPU)

Oracles receive identical prompts and system instructions (register: Historian · Professor · Poet). Outputs are compared for agreement on three critical fields: `divergence_index` (exact integer match), `adjustment_formula` (≥0.90 similarity after LaTeX normalization), and `avoidance_rule` (≥0.90 embedding cosine). Disagreements flow to the Claude Sonnet judge, which selects the more structurally defensible decomposition or rejects both.

Every record also undergoes runtime validation:
- JSON-schema conformance (draft 2020-12)
- DAG acyclicity check (Kahn's algorithm) — JSON Schema cannot express acyclicity
- Edge endpoint consistency with declared nodes

## Corpus statistics

```
Record count:          100
Error classes:         7 (see schema enum)
Token density (avg):   ~927 tokens per record
CoT steps (avg):       4.5
Confounders (avg):     1.3 per record
Complexity range:      0.10 – 0.85
Consensus score avg:   0.671 (judge-arbitrated admission)
Judge arbitration rate: 100% (cross-family disagreement is expected; see finding below)
```

### Error-class distribution

| Class | Count |
|---|---|
| `runtime_semantic_code` | 27 |
| `math_logic_fallacy` | 25 |
| `factual_hallucination` | 20 |
| `cultural_contextual` | 12 |
| `visual_perceptual` | 11 |
| `multi_step_planning` | 4 |
| `compiler_syntax` | 1 |

### Sparse-event sources

- Hand-crafted seed fixtures (20 events, covering 7 error classes)
- **SWE-bench Verified** (Jimenez et al., NeurIPS 2023) — 25 events, documented common-failure patterns
- **MATH / GSM8K-adjacent** (Hendrycks et al. 2021) — 20 events, competition-level math with canonical error modes
- **HaluEval 2.0** (ACL 2023) — 15 events, factual hallucination probes
- **CounterVQA-style** visual perception — 10 events (textual descriptions)
- **NEST v1 / Alexandria Aeternum-style** cultural misreading — 10 events

Each record's metadata carries the source benchmark and task_id where applicable.

## Novel finding documented in this corpus

**Cross-family consensus on causal attribution is low; judge arbitration recovers admission to unity.**

Gemini and GPT-4o disagreed on `divergence_index` (exact step at which the reasoning chain broke) on ~80% of events. This is NOT a bug — it reflects the epistemic truth that multi-step reasoning failures admit multiple plausible causal decompositions. A single-oracle protocol would overstate confidence in one decomposition; a cross-family judge (here, Claude Sonnet) provides a reasoned selection or rejection.

Implication for the paper: NEST construction protocols should assume structurally-low pre-judge consensus on causal attribution and design for arbitration as a core step, not an edge case.

## Citation

```bibtex
@dataset{macpherson_2026_nest_gen0,
  author       = {MacPherson, Tad and Metavolve Labs, Inc.},
  title        = {Reasoning-NEST v2 — Gen-0 Pilot Corpus},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {0.1.0-gen0},
  doi          = {<assigned on deposit>},
  url          = {https://zenodo.org/records/<id>}
}
```

## Ethics and positioning

This corpus was produced by consulting three frontier commercial language models (Gemini 3.1 Pro, GPT-4o, Claude Sonnet 4.6) as pedagogical teachers under their published API terms of service. No training data was extracted from any provider. The teachers' contribution is **causal articulation** of error structures — not model-weight capability. Small models fine-tuned on this corpus learn to reason about their own failures; they do not inherit the teachers' capabilities via distillation. The architecture is designed for "cord-cut" at later generations (when the student can produce its own NEST records at teacher-equivalent quality).

## Contact

- **Tad MacPherson**: `curator@golden-codex.com` / `research@iaeternum.ai`
- **Metavolve Labs, Inc.**: San Francisco, California
- **Related work**: [Density Imperative](https://doi.org/10.5281/zenodo.18667735) · [Entropy of Recursion](https://doi.org/10.5281/zenodo.18436975) · [Cognitive Nutrition](https://doi.org/10.5281/zenodo.18667742)

---

*Released under CC-BY-4.0. Attribute Metavolve Labs when using or adapting.*

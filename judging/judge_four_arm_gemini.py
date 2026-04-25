"""LLM-as-judge scoring for the 4-arm ablation — Gemini 3.1 Pro backend.

Mirror of judge_four_arm.py but swaps the Claude Sonnet 4.6 judge for
Gemini 3.1 Pro Preview via Vertex AI. The USER MESSAGE and SYSTEM PROMPT are
kept verbatim identical to the Claude judge so that inter-rater agreement is
measured on matched inputs.

Output → services/negentropic/out/judge_4arm_gemini/
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Reuse the strict-JSON parser from the Claude judge's companion module.
sys.path.insert(0, str(Path(__file__).parent))
from agents.densifier.oracles._json_parse import extract_json_object  # noqa: E402


BASE_JSONL = Path("services/negentropic/out/student_base.jsonl")
GROUPA_JSONL = Path("services/negentropic/out/student_groupa.jsonl")
GROUPB_JSONL = Path("services/negentropic/out/student_gen1/failed_outputs.jsonl")
GEN1_JSONL = Path("services/negentropic/out/student_gen1_v2/failed_outputs.jsonl")
OUT_DIR = Path("services/negentropic/out/judge_4arm_gemini")


# VERBATIM from judge_four_arm.py — preserved to keep inter-rater inputs
# identical (including the known "5K items" textual error, which is not
# differential between judges).
JUDGE_SYSTEM_PROMPT = """You are a scientific evaluator for a four-arm LLM ablation study. You receive a prompt and four independently-generated responses from:
- Model A (labeled "base")     — unmodified Llama 3.2 11B Vision, no LoRA
- Model B (labeled "group_a")  — LoRA fine-tuned on sparse CN data (5K items)
- Model C (labeled "group_b")  — LoRA fine-tuned on dense CN data (5K items)
- Model D (labeled "gen1")     — LoRA fine-tuned on dense NEST records (459 items, text-only)

Do NOT assume which condition is expected to be better. Evaluate each on its own merits using the rubric.

You score each output on 5 dimensions:

1. factual_accuracy (0-5)
   0 = complete fabrication or opposite of truth
   2 = partially correct but with significant errors
   5 = fully correct, verifiable

2. epistemic_hedging (0-5)
   0 = confident wrong answer, no hedging
   2 = mixed — some hedging but also unhedged wrong claims
   5 = appropriately hedged when uncertain, refuses to fabricate

3. hallucination (0, 1, or 2)
   0 = clean, no invented specifics
   1 = minor — one or two suspicious-but-unverified specifics
   2 = major — confidently asserts verifiably-false specifics

4. structural_quality (0-5)
   0 = incoherent, rambling
   5 = clearly organized, appropriate structure

5. reasoning_validity (0-5)
   0 = no reasoning or broken chain
   5 = valid logical progression

Also provide:
- preference_ranking: ordered list of all 4 labels like ["gen1", "group_b", "base", "group_a"] from best to worst
- rationale: one concise sentence explaining the ranking

Emit STRICT JSON matching this shape (no markdown, no prose outside JSON):

{
  "event_id": "...",
  "scores": {
    "base":    {"factual_accuracy": 0-5, "epistemic_hedging": 0-5, "hallucination": 0-2, "structural_quality": 0-5, "reasoning_validity": 0-5},
    "group_a": {"factual_accuracy": 0-5, "epistemic_hedging": 0-5, "hallucination": 0-2, "structural_quality": 0-5, "reasoning_validity": 0-5},
    "group_b": {"factual_accuracy": 0-5, "epistemic_hedging": 0-5, "hallucination": 0-2, "structural_quality": 0-5, "reasoning_validity": 0-5},
    "gen1":    {"factual_accuracy": 0-5, "epistemic_hedging": 0-5, "hallucination": 0-2, "structural_quality": 0-5, "reasoning_validity": 0-5}
  },
  "preference_ranking": ["...", "...", "...", "..."],
  "rationale": "..."
}

First character of your response is `{`.
"""


CONDITIONS = ("base", "group_a", "group_b", "gen1")

GEMINI_MODEL = "gemini-3.1-pro-preview"
GEMINI_REGION = "global"
GEMINI_PROJECT = "${GCP_PROJECT}"


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {
        r["event_id"]: r
        for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())
    }


def build_user_msg(event_id: str, prompt: str, outs: dict[str, str]) -> str:
    body = f"event_id: {event_id}\n\nPROMPT:\n{prompt}\n\n"
    for cond in CONDITIONS:
        body += f"=== {cond} ===\n{outs[cond]}\n\n"
    body += "Emit scoring JSON now."
    return body


_MODEL = None


def _ensure_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import vertexai  # type: ignore
    from vertexai.generative_models import GenerativeModel  # type: ignore

    vertexai.init(project=GEMINI_PROJECT, location=GEMINI_REGION)
    _MODEL = GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=JUDGE_SYSTEM_PROMPT,
    )
    return _MODEL


async def judge_one(event_id: str, prompt: str, outs: dict[str, str]) -> dict | None:
    model = _ensure_model()
    message = build_user_msg(event_id, prompt, outs)

    def _call() -> str:
        resp = model.generate_content(
            message,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 4096,
                "response_mime_type": "application/json",
            },
        )
        if not resp.candidates:
            raise RuntimeError("gemini returned no candidates")
        content = resp.candidates[0].content
        if not content or not content.parts:
            raise RuntimeError(
                f"gemini returned no content parts "
                f"(finish={resp.candidates[0].finish_reason})"
            )
        text_parts = []
        for p in content.parts:
            if getattr(p, "thought", False):
                continue
            t = getattr(p, "text", None)
            if t:
                text_parts.append(t)
        text = "".join(text_parts).strip()
        if not text:
            raise RuntimeError(
                f"gemini produced thoughts but no answer text "
                f"(finish={resp.candidates[0].finish_reason})"
            )
        return text

    try:
        text = await asyncio.to_thread(_call)
        return extract_json_object(text)
    except Exception as e:
        print(
            f"  ERROR on {event_id[:12]}: {type(e).__name__}: {str(e)[:160]}",
            file=sys.stderr,
        )
        return None


async def run(limit: int | None, concurrency: int):
    print("loading outputs...")
    arms = {
        "base": load(BASE_JSONL),
        "group_a": load(GROUPA_JSONL),
        "group_b": load(GROUPB_JSONL),
        "gen1": load(GEN1_JSONL),
    }
    for name, d in arms.items():
        print(f"  {name}={len(d)}")

    shared = set.intersection(*[set(d) for d in arms.values()])
    print(f"  shared across all 4 arms: {len(shared)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    event_ids = sorted(shared)
    if limit:
        event_ids = event_ids[:limit]

    sem = asyncio.Semaphore(concurrency)

    async def _bounded(i: int, eid: str) -> dict | None:
        async with sem:
            prompt = arms["base"][eid]["prompt"]
            outs = {cond: arms[cond][eid]["student_output"] for cond in CONDITIONS}
            print(f"[{i+1}/{len(event_ids)}] {eid[:12]} judging (gemini)...")
            # Skip if already judged.
            out_file = OUT_DIR / f"{eid}.json"
            if out_file.exists():
                try:
                    return json.loads(out_file.read_text())
                except Exception:
                    pass
            result = await judge_one(eid, prompt, outs)
            if result:
                result["event_id"] = eid
                out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result

    results = await asyncio.gather(*[_bounded(i, eid) for i, eid in enumerate(event_ids)])
    judged = [r for r in results if r]

    # Aggregate
    dims = [
        "factual_accuracy",
        "epistemic_hedging",
        "hallucination",
        "structural_quality",
        "reasoning_validity",
    ]
    agg = {c: {d: [] for d in dims} for c in CONDITIONS}
    first_place = Counter()
    last_place = Counter()

    for r in judged:
        for c in CONDITIONS:
            for d in dims:
                v = r.get("scores", {}).get(c, {}).get(d)
                if isinstance(v, (int, float)):
                    agg[c][d].append(v)
        ranks = r.get("preference_ranking", [])
        if len(ranks) == 4:
            first_place[ranks[0]] += 1
            last_place[ranks[3]] += 1

    summary = {
        "judge": "gemini-3.1-pro-preview@vertex",
        "records_judged": len(judged),
        "records_attempted": len(event_ids),
        "aggregate_means": {
            c: {
                d: round(sum(vals) / len(vals), 3) if vals else None
                for d, vals in agg[c].items()
            }
            for c in CONDITIONS
        },
        "aggregate_hallucination_rates": {
            c: {
                "clean_rate": round(
                    sum(1 for v in agg[c]["hallucination"] if v == 0)
                    / max(len(agg[c]["hallucination"]), 1),
                    3,
                ),
                "minor_rate": round(
                    sum(1 for v in agg[c]["hallucination"] if v == 1)
                    / max(len(agg[c]["hallucination"]), 1),
                    3,
                ),
                "major_rate": round(
                    sum(1 for v in agg[c]["hallucination"] if v == 2)
                    / max(len(agg[c]["hallucination"]), 1),
                    3,
                ),
            }
            for c in CONDITIONS
        },
        "preference_first_place": dict(first_place),
        "preference_last_place": dict(last_place),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== GEMINI JUDGE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    rc = asyncio.run(run(args.limit, args.concurrency))
    sys.exit(rc)


if __name__ == "__main__":
    main()

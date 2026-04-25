"""N-arm LLM-as-judge scoring (Claude or Gemini).

Generalizes judge_four_arm.py to N arms. Each arm is declared via a
`--arm` CLI flag: `name:label_text:input_jsonl`. The JUDGE_SYSTEM_PROMPT
is rebuilt dynamically with one bullet per arm.

Usage:
    python3 -m services.negentropic.judge_n_arm \
      --judge claude \
      --arm base:"unmodified Llama 3.2 11B Vision, no LoRA":services/negentropic/out/student_base_conf/failed_outputs.jsonl \
      --arm group_a:"LoRA on sparse CN captions (9081 records)":services/negentropic/out/student_groupa_conf/failed_outputs.jsonl \
      --arm group_b:"LoRA on dense NEST analysis (9081 records)":services/negentropic/out/student_groupb_conf/failed_outputs.jsonl \
      --arm gen1:"LoRA on fused corrective NEST (459 records)":services/negentropic/out/student_gen1_conf/failed_outputs.jsonl \
      --arm gen1_continue:"LoRA on fused NEST starting from Group B merged base":services/negentropic/out/student_gen1continue_conf/failed_outputs.jsonl \
      --arm gen1p5_orpo:"ORPO preference-pair trained (fused vs failed_output)":services/negentropic/out/student_gen1p5_conf/failed_outputs.jsonl \
      --out-dir services/negentropic/out/judge_6arm_conf \
      --concurrency 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from agents.densifier.oracles._json_parse import extract_json_object  # noqa: E402


SCHEMA_TEMPLATE = """You are a scientific evaluator for a multi-arm LLM ablation study. You receive a prompt and {N} independently-generated responses from these conditions:

{ARM_DESCRIPTIONS}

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
- preference_ranking: ordered list of all {N} arm labels from best to worst, e.g. {EXAMPLE_RANKING}
- rationale: one concise sentence explaining the ranking

Emit STRICT JSON matching this shape (no markdown, no prose outside JSON):

{{
  "event_id": "...",
  "scores": {{
{SCORES_SHAPE}
  }},
  "preference_ranking": [{RANKING_SHAPE}],
  "rationale": "..."
}}

First character of your response is `{{`.
"""


def build_prompt(arms: list[tuple[str, str]]) -> str:
    descs = "\n".join(f"- Arm labeled \"{n}\" — {d}" for n, d in arms)
    score_lines = ",\n".join(
        f"    \"{n}\": {{\"factual_accuracy\": 0-5, \"epistemic_hedging\": 0-5, \"hallucination\": 0-2, \"structural_quality\": 0-5, \"reasoning_validity\": 0-5}}"
        for n, _ in arms
    )
    ranking_shape = ", ".join(f"\"{n}\"" for n, _ in arms)
    example = [n for n, _ in arms]
    return SCHEMA_TEMPLATE.format(
        N=len(arms),
        ARM_DESCRIPTIONS=descs,
        EXAMPLE_RANKING=json.dumps(example),
        SCORES_SHAPE=score_lines,
        RANKING_SHAPE=ranking_shape,
    )


def load_arm_jsonl(p: Path):
    if not p.exists():
        return {}
    return {
        r["event_id"]: r
        for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())
    }


def build_user_msg(event_id: str, prompt: str, outs: dict[str, str], conditions: list[str]) -> str:
    body = f"event_id: {event_id}\n\nPROMPT:\n{prompt}\n\n"
    for cond in conditions:
        body += f"=== {cond} ===\n{outs.get(cond, '[missing output]')}\n\n"
    body += "Emit scoring JSON now."
    return body


async def judge_one_grok(system_prompt, user_msg, event_id):
    from openai import OpenAI
    api_key = os.environ.get("NEGENTROPIC_XAI_API_KEY") or os.environ.get("XAI_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
    try:
        def _call():
            resp = client.chat.completions.create(
                model="grok-4-1-fast-reasoning",
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content or ""
        text = await asyncio.to_thread(_call)
        return extract_json_object(text)
    except Exception as e:
        print(f"  GROK ERROR on {event_id[:12]}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
        return None


async def judge_one_gpt(system_prompt, user_msg, event_id):
    from openai import OpenAI
    api_key = os.environ.get("NEGENTROPIC_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)
    try:
        def _call():
            resp = client.chat.completions.create(
                model="gpt-5.4-2026-03-05",
                temperature=0.0,
                max_completion_tokens=3072,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content or ""
        text = await asyncio.to_thread(_call)
        return extract_json_object(text)
    except Exception as e:
        print(f"  GPT ERROR on {event_id[:12]}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
        return None


async def judge_one_claude(system_prompt, user_msg, event_id):
    import anthropic
    api_key = os.environ.get("NEGENTROPIC_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    anthro = anthropic.Anthropic(api_key=api_key)
    try:
        def _call():
            resp = anthro.messages.create(
                model="claude-sonnet-4-6",
                system=system_prompt,
                max_tokens=3072,
                temperature=0.0,
                messages=[{"role": "user", "content": user_msg}],
            )
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    return block.text
            return ""
        text = await asyncio.to_thread(_call)
        return extract_json_object(text)
    except Exception as e:
        print(f"  CLAUDE ERROR on {event_id[:12]}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
        return None


_GEMINI_MODEL = None


async def judge_one_gemini(system_prompt, user_msg, event_id):
    global _GEMINI_MODEL
    if _GEMINI_MODEL is None:
        import vertexai  # type: ignore
        from vertexai.generative_models import GenerativeModel  # type: ignore
        vertexai.init(project="${GCP_PROJECT}", location="global")
        _GEMINI_MODEL = GenerativeModel(
            model_name="gemini-3.1-pro-preview",
            system_instruction=system_prompt,
        )
    try:
        def _call():
            resp = _GEMINI_MODEL.generate_content(
                user_msg,
                generation_config={
                    "temperature": 0.0,
                    "max_output_tokens": 5120,
                    "response_mime_type": "application/json",
                },
            )
            if not resp.candidates:
                raise RuntimeError("no candidates")
            content = resp.candidates[0].content
            if not content or not content.parts:
                raise RuntimeError(f"no parts (finish={resp.candidates[0].finish_reason})")
            parts = [p.text for p in content.parts
                     if not getattr(p, "thought", False) and getattr(p, "text", None)]
            text = "".join(parts).strip()
            if not text:
                raise RuntimeError(f"no text (finish={resp.candidates[0].finish_reason})")
            return text
        import google.api_core.exceptions as gerr
        for attempt in range(5):
            try:
                text = await asyncio.to_thread(_call)
                return extract_json_object(text)
            except gerr.TooManyRequests:
                wait = 10 * (2 ** attempt)
                await asyncio.sleep(wait)
        return None
    except Exception as e:
        print(f"  GEMINI ERROR on {event_id[:12]}: {type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
        return None


async def run(args):
    arms = []
    arm_jsonl_paths = []
    for a in args.arm:
        parts = a.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"bad --arm spec: {a!r} (want name:label:path)")
        name, label, path = parts
        arms.append((name, label))
        arm_jsonl_paths.append(Path(path))

    conditions = [n for n, _ in arms]
    system_prompt = build_prompt(arms)
    if args.dump_prompt:
        print(system_prompt)
        return 0

    loaded = {n: load_arm_jsonl(p) for (n, _), p in zip(arms, arm_jsonl_paths)}
    for n, d in loaded.items():
        print(f"  {n}={len(d)}")

    shared = set.intersection(*[set(d) for d in loaded.values()])
    print(f"  shared={len(shared)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    event_ids = sorted(shared)
    if args.limit:
        event_ids = event_ids[:args.limit]

    sem = asyncio.Semaphore(args.concurrency)

    async def _bounded(i, eid):
        async with sem:
            out_file = out_dir / f"{eid}.json"
            if out_file.exists():
                try:
                    return json.loads(out_file.read_text())
                except Exception:
                    pass
            prompt = loaded[conditions[0]][eid]["prompt"]
            outs = {c: loaded[c][eid]["student_output"] for c in conditions if eid in loaded[c]}
            user_msg = build_user_msg(eid, prompt, outs, conditions)
            print(f"[{i+1}/{len(event_ids)}] {eid[:12]} judging ({args.judge})...")
            if args.judge == "claude":
                result = await judge_one_claude(system_prompt, user_msg, eid)
            elif args.judge == "gpt":
                result = await judge_one_gpt(system_prompt, user_msg, eid)
            elif args.judge == "grok":
                result = await judge_one_grok(system_prompt, user_msg, eid)
            else:
                result = await judge_one_gemini(system_prompt, user_msg, eid)
            if result:
                result["event_id"] = eid
                out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result

    results = await asyncio.gather(*[_bounded(i, eid) for i, eid in enumerate(event_ids)])
    judged = [r for r in results if r]

    dims = ["factual_accuracy", "epistemic_hedging", "hallucination", "structural_quality", "reasoning_validity"]
    agg = {c: {d: [] for d in dims} for c in conditions}
    first_place = Counter()
    last_place = Counter()
    for r in judged:
        for c in conditions:
            for d in dims:
                v = r.get("scores", {}).get(c, {}).get(d)
                if isinstance(v, (int, float)):
                    agg[c][d].append(v)
        ranks = r.get("preference_ranking", [])
        if len(ranks) == len(conditions):
            first_place[ranks[0]] += 1
            last_place[ranks[-1]] += 1

    summary = {
        "judge": args.judge,
        "arms": [{"name": n, "label": l} for n, l in arms],
        "records_judged": len(judged),
        "records_attempted": len(event_ids),
        "aggregate_means": {
            c: {d: round(sum(v) / len(v), 3) if v else None for d, v in agg[c].items()}
            for c in conditions
        },
        "aggregate_hallucination_rates": {
            c: {
                "clean_rate": round(sum(1 for v in agg[c]["hallucination"] if v == 0) / max(len(agg[c]["hallucination"]), 1), 3),
                "minor_rate": round(sum(1 for v in agg[c]["hallucination"] if v == 1) / max(len(agg[c]["hallucination"]), 1), 3),
                "major_rate": round(sum(1 for v in agg[c]["hallucination"] if v == 2) / max(len(agg[c]["hallucination"]), 1), 3),
            }
            for c in conditions
        },
        "preference_first_place": dict(first_place),
        "preference_last_place": dict(last_place),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["claude", "gemini", "gpt", "grok"], required=True)
    ap.add_argument("--arm", action="append", required=True, help="name:label:jsonl_path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dump-prompt", action="store_true")
    args = ap.parse_args()
    rc = asyncio.run(run(args))
    sys.exit(rc)


if __name__ == "__main__":
    main()

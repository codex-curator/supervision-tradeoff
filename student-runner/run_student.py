"""Phase-1 student inference: Llama 3.2 11B Vision + Group B adapter against 100 prompts.

Runs as a Cloud Run Job on an L4 GPU. Pulls:
- Llama-3.2-11B-Vision-Instruct from HuggingFace (HF_TOKEN required)
- Group B adapter from ${GCS_BUCKET}/output/group_b_adapter/
- 100 sparse-event prompts from ${GCS_BUCKET}/negentropic/gen0_corpus.jsonl

Writes:
- ${GCS_BUCKET}/output/student_gen1/failed_outputs.jsonl
  (one line per event: event_id, prompt, model_output, inference_seconds)

Design notes:
- 4-bit NF4 quantization so 11B fits in 24GB L4 with headroom for batch=1 inference
- max_new_tokens=256 — enough for realistic outputs (not forcing brevity)
- temperature=0.7 — matches typical deployment conditions (not deterministic; we want
  a realistic sample of what the model would actually produce in the wild)
- Ignores [Image: ...] descriptions in visual events — text-only Phase 1 pilot; real
  vision eval is Phase 2
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import types
import torch
# Shim layer 1: provide a fake torch.distributed.tensor module so peft's
# `isinstance(..., torch.distributed.tensor.DTensor)` call won't AttributeError.
# We create a sentinel DTensor class that no real module weight can match.
if not hasattr(torch.distributed, "tensor"):
    _fake_tensor_mod = types.ModuleType("torch.distributed.tensor")
    class _SentinelDTensor:  # intentionally unmatchable by any real weight
        pass
    _fake_tensor_mod.DTensor = _SentinelDTensor
    torch.distributed.tensor = _fake_tensor_mod  # type: ignore[attr-defined]

from google.cloud import storage
from peft import PeftModel
import peft.tuners.tuners_utils as _peft_tu
# Shim layer 2: force-disable peft's distributed-tensor flag. The guard short-
# circuits the problematic isinstance check entirely. Redundant with layer 1,
# kept for defense in depth — either alone should be sufficient.
_peft_tu._torch_supports_distributed = False

from tqdm import tqdm
from transformers import (
    AutoTokenizer, AutoProcessor, BitsAndBytesConfig,
    MllamaForConditionalGeneration,
)


# --- config via env (overridable in job spec) ---
# Default is Unsloth's pre-quantized mirror of Llama 3.2 11B Vision. The original
# CN experiment's Group B adapter was trained against this exact repo, not Meta's
# gated weights. Verified by `base_model_name_or_path` in adapter_config.json.
HF_REPO = os.environ.get("HF_REPO", "unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit")
ADAPTER_GCS = os.environ.get(
    "ADAPTER_GCS", "${GCS_BUCKET}/output/group_b_adapter/"
)
PROMPTS_GCS = os.environ.get(
    "PROMPTS_GCS",
    "${GCS_BUCKET}/negentropic/gen0_corpus.jsonl",
)
OUT_GCS = os.environ.get(
    "OUT_GCS",
    "${GCS_BUCKET}/output/student_gen1/failed_outputs.jsonl",
)
HF_TOKEN = os.environ.get("HF_TOKEN")  # injected from Secret Manager
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))
LIMIT = int(os.environ.get("LIMIT", "0"))  # 0 = all


def gcs_parse(uri: str) -> tuple[str, str]:
    assert uri.startswith("gs://"), uri
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def download_prefix(uri: str, local: Path):
    """Download a GCS prefix recursively to a local dir."""
    bucket_name, prefix = gcs_parse(uri.rstrip("/"))
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    local.mkdir(parents=True, exist_ok=True)
    n = 0
    for blob in bucket.list_blobs(prefix=prefix + "/"):
        rel = blob.name[len(prefix) + 1:]
        if not rel:
            continue
        dest = local / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(dest)
        n += 1
    print(f"  pulled {n} files from {uri} → {local}")


def read_jsonl_gcs(uri: str) -> list[dict]:
    bucket_name, key = gcs_parse(uri)
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(key)
    text = blob.download_as_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl_gcs(uri: str, rows: list[dict]):
    bucket_name, key = gcs_parse(uri)
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(key)
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    blob.upload_from_string(body, content_type="application/x-ndjson")
    print(f"  wrote {len(rows)} rows → {uri}")


def main():
    print(f"[1/5] loading prompts from {PROMPTS_GCS}")
    corpus = read_jsonl_gcs(PROMPTS_GCS)
    if LIMIT > 0:
        corpus = corpus[:LIMIT]
    prompts = [(r.get("_record_id") or r.get("event", {}).get("prompt", "")[:40],
                r["event"]["prompt"]) for r in corpus]
    print(f"  {len(prompts)} prompts ready")

    # Adapter is OPTIONAL — empty ADAPTER_GCS means "run base model only" (for
    # the supplemental 3-arm ablation: Base / Group A / Group B).
    if ADAPTER_GCS.strip():
        print(f"[2/5] pulling adapter {ADAPTER_GCS}")
        adapter_dir = Path("/app/adapter")
        download_prefix(ADAPTER_GCS, adapter_dir)
    else:
        print(f"[2/5] no adapter specified — base model only")
        adapter_dir = None

    print(f"[3/5] loading {HF_REPO}")
    # Unsloth's bnb-4bit repos ship weights pre-quantized and embed their own
    # quantization_config in config.json. Transformers auto-detects and loads
    # correctly without an explicit BitsAndBytesConfig. Passing bnb config
    # here can double-quantize. We rely on the repo's baked-in config.
    tok = AutoTokenizer.from_pretrained(HF_REPO, token=HF_TOKEN)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Mllama vision-language model; use MllamaForConditionalGeneration explicitly
    # (not AutoModelForCausalLM — wrong class for vision-language).
    base = MllamaForConditionalGeneration.from_pretrained(
        HF_REPO, device_map="auto", torch_dtype=torch.bfloat16, token=HF_TOKEN,
    )
    # Processor also needed for Mllama (handles text + vision inputs)
    try:
        processor = AutoProcessor.from_pretrained(HF_REPO, token=HF_TOKEN)
    except Exception:
        processor = None  # text-only fallback
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir))
        print(f"  adapter loaded from {adapter_dir}")
    else:
        model = base
        print(f"  running base model only (no adapter)")
    model.eval()
    print(f"  model loaded: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params")
    print(f"  VRAM allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    print(f"[4/5] running inference, max_new_tokens={MAX_NEW_TOKENS}, T={TEMPERATURE}")
    results = []
    for event_id, prompt in tqdm(prompts, desc="inference"):
        # Text-only path: Mllama accepts a single image or none. For this pilot
        # we pass no image; the vision tower sits idle and the model treats the
        # prompt as pure text-to-text.
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        if processor is not None:
            input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=input_text, return_tensors="pt").to(model.device)
        else:
            input_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
            inputs = {"input_ids": input_ids}
        t0 = time.monotonic()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=TEMPERATURE > 0,
                temperature=TEMPERATURE if TEMPERATURE > 0 else 1.0,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        elapsed = time.monotonic() - t0
        input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else input_ids.shape[1]
        generated = tok.decode(out[0, input_len:], skip_special_tokens=True)
        results.append({
            "event_id": event_id,
            "prompt": prompt,
            "student_output": generated.strip(),
            "inference_seconds": round(elapsed, 2),
            "model": HF_REPO,
            "adapter": ADAPTER_GCS or "NONE (base model)",
        })

    print(f"[5/5] writing results to {OUT_GCS}")
    write_jsonl_gcs(OUT_GCS, results)
    print("DONE")


if __name__ == "__main__":
    main()

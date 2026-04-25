"""Negentropic Self-Correction — Gen-1.5-Confidence ORPO training (Phase 2 Exp 9).

Extends `train_gen1_orpo.py` by appending a calibrated confidence field to the
chosen completion. The confidence signal is derived from NEST metadata:
  - topology.complexity_score ∈ [0, 1]: higher = harder
  - confidence_signal = 1 - topology.complexity_score (inverse of difficulty)

We map to a three-bucket confidence label: high (≥0.67), medium (0.33-0.67),
low (<0.33). This is the simplest reliably-parseable confidence format for
downstream Brier / ECE analysis (§7.5.7 of the paper).

Chosen completion format:
    Reasoning: {cot_trace}

    Avoidance rule: {avoidance_rule}

    Answer: {correction}

    Confidence: {high|medium|low}

Rejected is still `event.failed_output` unchanged.

Parsing convention for calibration analysis:
    regex: r'Confidence:\\s*(high|medium|low)'
    unparseable outputs → logged as calibration_parse_failure

Hyperparameters: ORPO, same as train_gen1_orpo.py. Intended GPU: A100 (same
memory profile as ORPO, the added confidence token doesn't change the
per-step memory envelope materially).
"""
from __future__ import annotations

import json
import os
import time
import types
from pathlib import Path

import torch

if not hasattr(torch.distributed, "tensor"):
    _fake = types.ModuleType("torch.distributed.tensor")

    class _SentinelDTensor:
        pass

    _fake.DTensor = _SentinelDTensor
    torch.distributed.tensor = _fake  # type: ignore[attr-defined]

import peft.tuners.tuners_utils as _peft_tu
_peft_tu._torch_supports_distributed = False


HF_REPO = os.environ.get(
    "HF_REPO", "unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit"
)
NEST_RECORDS_GCS = os.environ.get(
    "NEST_RECORDS_GCS",
    "${GCS_BUCKET}/negentropic/nest_corpus_gen1_train.jsonl",
)
OUTPUT_ADAPTER_GCS = os.environ.get(
    "OUTPUT_ADAPTER_GCS",
    "${GCS_BUCKET}/output/gen1p5_confidence_adapter/",
)
STATS_GCS = os.environ.get(
    "STATS_GCS",
    "${GCS_BUCKET}/output/gen1p5_confidence_stats.json",
)
HF_TOKEN = os.environ.get("HF_TOKEN")

SEED = int(os.environ.get("SEED", "42"))
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "3"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
LORA_RANK = int(os.environ.get("LORA_RANK", "32"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "16"))
LORA_DROPOUT = float(os.environ.get("LORA_DROPOUT", "0.0"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "8"))
PER_DEVICE_BATCH = int(os.environ.get("PER_DEVICE_BATCH", "1"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "0.01"))
WARMUP_RATIO = float(os.environ.get("WARMUP_RATIO", "0.03"))
ORPO_BETA = float(os.environ.get("ORPO_BETA", "0.1"))
MAX_PROMPT_LEN = int(os.environ.get("MAX_PROMPT_LEN", "512"))
MAX_COMPLETION_LEN = int(os.environ.get("MAX_COMPLETION_LEN", "512"))


def gcs_parse(uri: str):
    assert uri.startswith("gs://"), uri
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def download_prefix(uri: str, local: Path) -> int:
    from google.cloud import storage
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
    return n


def upload_prefix(local: Path, uri: str) -> int:
    from google.cloud import storage
    bucket_name, prefix = gcs_parse(uri.rstrip("/"))
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    n = 0
    for path in local.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(local).as_posix()
        blob = bucket.blob(f"{prefix}/{rel}")
        blob.upload_from_filename(str(path))
        n += 1
    return n


def read_jsonl_gcs(uri: str) -> list[dict]:
    from google.cloud import storage
    bucket_name, key = gcs_parse(uri)
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(key)
    text = blob.download_as_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_json_gcs(uri: str, obj: dict) -> None:
    from google.cloud import storage
    bucket_name, key = gcs_parse(uri)
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(key)
    blob.upload_from_string(
        json.dumps(obj, indent=2, ensure_ascii=False),
        content_type="application/json",
    )


def confidence_bucket(complexity_score) -> str:
    """Map [0,1] complexity to {high, medium, low}. Default to medium if missing."""
    if complexity_score is None:
        return "medium"
    try:
        cs = float(complexity_score)
    except (ValueError, TypeError):
        return "medium"
    inv = 1.0 - cs
    if inv >= 0.67:
        return "high"
    if inv >= 0.33:
        return "medium"
    return "low"


def nest_to_preference_pair_with_confidence(record: dict) -> dict | None:
    """Render one NEST record as an ORPO preference triple with confidence.

    chosen: fused-format target + "Confidence: {high|medium|low}" footer.
    rejected: event.failed_output unchanged.
    """
    event = record.get("event", {})
    reasoning = record.get("reasoning", {})
    topology = record.get("topology", {})

    prompt = event.get("prompt", "").strip()
    correction = event.get("correction", "").strip()
    failed = event.get("failed_output", "").strip()
    avoidance_rule = topology.get("avoidance_rule", "").strip()
    complexity = topology.get("complexity_score")
    cot_steps = reasoning.get("cot_trace", [])

    if not prompt or not correction or not failed:
        return None

    valid_thoughts = [
        step.get("thought", "").strip()
        for step in cot_steps
        if step.get("is_valid") is True
    ]
    cot_text = " ".join(t for t in valid_thoughts if t)
    bucket = confidence_bucket(complexity)

    chosen = (
        f"Reasoning: {cot_text}\n\n"
        f"Avoidance rule: {avoidance_rule}\n\n"
        f"Answer: {correction}\n\n"
        f"Confidence: {bucket}"
    )
    return {"prompt": prompt, "chosen": chosen, "rejected": failed, "_confidence": bucket}


def train():
    t0 = time.monotonic()
    print("═" * 72)
    print("NEGENTROPIC SELF-CORRECTION — GEN-1.5-CONFIDENCE ORPO TRAINING")
    print(f"  base = {HF_REPO}")
    print(f"  beta = {ORPO_BETA}")
    print("═" * 72)

    print(f"\n[1/6] loading NEST corpus from {NEST_RECORDS_GCS}")
    records = read_jsonl_gcs(NEST_RECORDS_GCS)
    pairs = [nest_to_preference_pair_with_confidence(r) for r in records]
    pairs = [p for p in pairs if p is not None]

    from collections import Counter
    conf_dist = Counter(p["_confidence"] for p in pairs)
    # Strip _confidence from pairs before trainer (TRL doesn't expect extras)
    for p in pairs:
        p.pop("_confidence", None)
    print(f"  {len(records)} records → {len(pairs)} pairs")
    print(f"  confidence bucket distribution: {dict(conf_dist)}")

    if HF_REPO.startswith("gs://"):
        print(f"\n[2/6] pulling merged base from {HF_REPO}")
        base_local = Path("/app/base_merged")
        n = download_prefix(HF_REPO, base_local)
        print(f"  pulled {n} files → {base_local}")
        hf_target = str(base_local)
    else:
        hf_target = HF_REPO

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(hf_target, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"\n[3/6] loading base model from {hf_target}")
    from unsloth import FastVisionModel, is_bf16_supported
    model, processor = FastVisionModel.from_pretrained(
        hf_target,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        token=HF_TOKEN,
    )
    print(f"  base loaded; VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    print(f"\n[4/6] configuring LoRA (r={LORA_RANK}, α={LORA_ALPHA})")
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        random_state=SEED,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    print(f"\n[5/6] configuring ORPOTrainer")
    from trl import ORPOTrainer, ORPOConfig
    from datasets import Dataset

    ds = Dataset.from_list(pairs)
    effective_batch = PER_DEVICE_BATCH * GRAD_ACCUM
    steps_per_epoch = max(1, len(pairs) // effective_batch)
    max_steps = int(NUM_EPOCHS * steps_per_epoch)
    print(f"  pairs: {len(pairs)}  eff_batch: {effective_batch}  max_steps: {max_steps}")

    output_dir = Path("/tmp/gen1p5_confidence_outputs")
    output_dir.mkdir(exist_ok=True, parents=True)

    trainer = ORPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=ORPOConfig(
            per_device_train_batch_size=PER_DEVICE_BATCH,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LEARNING_RATE,
            max_steps=max_steps,
            warmup_ratio=WARMUP_RATIO,
            lr_scheduler_type="cosine",
            weight_decay=WEIGHT_DECAY,
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim="adamw_8bit",
            logging_steps=5,
            save_steps=max(250, max_steps + 1),
            save_total_limit=1,
            output_dir=str(output_dir),
            seed=SEED,
            report_to="none",
            dataloader_num_workers=0,
            remove_unused_columns=False,
            beta=ORPO_BETA,
            max_prompt_length=MAX_PROMPT_LEN,
            max_completion_length=MAX_COMPLETION_LEN,
        ),
    )

    print(f"\n[6/6] training")
    t_train = time.monotonic()
    trainer_stats = trainer.train()
    train_elapsed = time.monotonic() - t_train
    print(f"  training complete in {train_elapsed/60:.1f} min  final loss={trainer_stats.training_loss:.4f}")

    adapter_out = Path("/tmp/gen1p5_confidence_adapter")
    adapter_out.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    try:
        processor.save_pretrained(str(adapter_out))
    except Exception as e:
        print(f"  processor save skipped: {e}")

    n = upload_prefix(adapter_out, OUTPUT_ADAPTER_GCS)
    print(f"  uploaded {n} files to {OUTPUT_ADAPTER_GCS}")

    elapsed = time.monotonic() - t0
    stats = {
        "phase": "Gen-1.5-Confidence-ORPO",
        "base": HF_REPO,
        "output_adapter": OUTPUT_ADAPTER_GCS,
        "num_records": len(records),
        "num_preference_pairs": len(pairs),
        "confidence_bucket_distribution": dict(conf_dist),
        "num_epochs": NUM_EPOCHS,
        "max_steps": max_steps,
        "learning_rate": LEARNING_RATE,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "effective_batch": effective_batch,
        "orpo_beta": ORPO_BETA,
        "final_loss": float(trainer_stats.training_loss),
        "train_seconds": train_elapsed,
        "total_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "confidence_format": "Confidence: {high|medium|low}",
        "parse_regex": r"Confidence:\s*(high|medium|low)",
        "calibration_target": "Brier + ECE + reliability diagram via 10-bin analysis",
    }
    write_json_gcs(STATS_GCS, stats)
    print(f"\nstats → {STATS_GCS}")
    print(f"total elapsed: {elapsed/60:.1f} min")
    print("═" * 72)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        records = read_jsonl_gcs(NEST_RECORDS_GCS)
        pairs = [nest_to_preference_pair_with_confidence(r) for r in records]
        pairs = [p for p in pairs if p is not None]
        from collections import Counter
        print(f"dry-run: {len(records)} records → {len(pairs)} pairs")
        print(f"confidence dist: {Counter(p['_confidence'] for p in pairs)}")
        if pairs:
            import pprint
            pprint.pprint(pairs[0])
    else:
        train()

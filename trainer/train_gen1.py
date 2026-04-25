"""Negentropic Self-Correction — Gen-1 QLoRA training.

Implements the decisions in memory/project-gen1-decision-synthesis.md:
  - Path A (Grok): Unsloth FastVisionModel + UnslothVisionDataCollator +
    finetune_vision_layers=False. No custom collator, no sentinel image.
  - Format (Grok): natural-language fused (Reasoning/Avoidance rule/Answer).
  - Tooling: Unsloth with use_gradient_checkpointing="unsloth".
  - Pure SFT, no ORPO, no synthetic negatives (keeps loss constant vs Group A/B).
  - Default: fresh LoRA on Base (no Group B continuation). Toggle with
    CONTINUE_FROM_GROUP_B=true env var.

Runs as a Cloud Run Job on an L4 GPU. Outputs gen1_adapter to GCS.

The torch.distributed.tensor shim is copied from student-runner/run_student.py.
It is load-bearing (peft 0.18.1 × torch 2.5.1 namespace mismatch). Do not remove.
"""
from __future__ import annotations

import json
import os
import time
import types
from pathlib import Path

import torch

# ───────────────────────────────────────────────────────────────────────────────
# Load-bearing torch.distributed.tensor shim.
# ───────────────────────────────────────────────────────────────────────────────
if not hasattr(torch.distributed, "tensor"):
    _fake = types.ModuleType("torch.distributed.tensor")

    class _SentinelDTensor:
        pass

    _fake.DTensor = _SentinelDTensor
    torch.distributed.tensor = _fake  # type: ignore[attr-defined]

import peft.tuners.tuners_utils as _peft_tu
_peft_tu._torch_supports_distributed = False


# ───────────────────────────────────────────────────────────────────────────────
# Config (env-overridable for Cloud Run Job).
# ───────────────────────────────────────────────────────────────────────────────
HF_REPO = os.environ.get(
    "HF_REPO", "unsloth/llama-3.2-11b-vision-instruct-unsloth-bnb-4bit"
)
STARTING_ADAPTER_GCS = os.environ.get(
    "STARTING_ADAPTER_GCS",
    "${GCS_BUCKET}/output/group_b_adapter/",
)
NEST_RECORDS_GCS = os.environ.get(
    "NEST_RECORDS_GCS",
    "${GCS_BUCKET}/negentropic/nest_corpus_gen1_train.jsonl",
)
OUTPUT_ADAPTER_GCS = os.environ.get(
    "OUTPUT_ADAPTER_GCS",
    "${GCS_BUCKET}/output/gen1_adapter/",
)
STATS_GCS = os.environ.get(
    "STATS_GCS",
    "${GCS_BUCKET}/output/gen1_stats.json",
)
HF_TOKEN = os.environ.get("HF_TOKEN")

# Toggle continuation from Group B. Default off for clean 4-arm scientific
# comparison. Flip on for Gen-1-continue variant.
CONTINUE_FROM_GROUP_B = os.environ.get("CONTINUE_FROM_GROUP_B", "false").lower() == "true"

# Hyperparameters locked in project-gen1-decision-synthesis.md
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


# ───────────────────────────────────────────────────────────────────────────────
# GCS helpers.
# ───────────────────────────────────────────────────────────────────────────────
def gcs_parse(uri: str) -> tuple[str, str]:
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


# ───────────────────────────────────────────────────────────────────────────────
# NEST v2 → conversation messages.
# Format: Grok's natural-language fused per project-gen1-decision-synthesis.md
# ───────────────────────────────────────────────────────────────────────────────
def nest_to_messages(record: dict) -> dict:
    """Convert one NEST v2 record to Unsloth-ready conversation dict.

    Emits a text-only message structure. UnslothVisionDataCollator handles
    text-only records when no image items are present in content lists.
    """
    event = record.get("event", {})
    reasoning = record.get("reasoning", {})
    topology = record.get("topology", {})

    prompt = event.get("prompt", "").strip()
    correction = event.get("correction", "").strip()
    avoidance_rule = topology.get("avoidance_rule", "").strip()
    cot_steps = reasoning.get("cot_trace", [])

    # Only include is_valid=True steps. Invalid steps represent the failed
    # reasoning path; training on them would teach the student the wrong
    # trajectory.
    valid_thoughts = [
        step.get("thought", "").strip()
        for step in cot_steps
        if step.get("is_valid") is True
    ]
    cot_text = " ".join(t for t in valid_thoughts if t)

    assistant_text = (
        f"Reasoning: {cot_text}\n\n"
        f"Avoidance rule: {avoidance_rule}\n\n"
        f"Answer: {correction}"
    )

    # Unsloth's vision-aware message format: content is a list of typed items.
    # Text-only records omit image items entirely.
    return {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ]
    }


_ADMITTED_SUBDIRS = ("real", "benchmark", "benchmark_v2", "benchmark_v3")


def load_nest_corpus(source: str) -> list[dict]:
    """Load 459 admitted NEST records from GCS JSONL or local directory-of-JSON."""
    if source.startswith("gs://"):
        return read_jsonl_gcs(source)
    root = Path(source)
    records = []
    for sub in _ADMITTED_SUBDIRS:
        subdir = root / sub
        if not subdir.is_dir():
            continue
        for path in sorted(subdir.glob("*.json")):
            if path.name == "summary.json":
                continue
            records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


# ───────────────────────────────────────────────────────────────────────────────
# Main train.
# ───────────────────────────────────────────────────────────────────────────────
def train():
    t0 = time.monotonic()
    print("═" * 72)
    print("NEGENTROPIC SELF-CORRECTION — GEN-1 QLORA TRAINING")
    print(f"  CONTINUE_FROM_GROUP_B = {CONTINUE_FROM_GROUP_B}")
    print("═" * 72)
    print(f"PyTorch: {torch.__version__}  CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── 1. Load NEST corpus ───────────────────────────────────────────────────
    print(f"\n[1/6] loading NEST corpus from {NEST_RECORDS_GCS}")
    records = load_nest_corpus(NEST_RECORDS_GCS)
    print(f"  {len(records)} NEST records loaded")
    conversations = [nest_to_messages(r) for r in records]
    print(f"  {len(conversations)} conversations prepared")

    # ── 2. Optionally pull Group B adapter ────────────────────────────────────
    if CONTINUE_FROM_GROUP_B:
        print(f"\n[2/6] pulling Group B adapter from {STARTING_ADAPTER_GCS}")
        adapter_dir = Path("/app/starting_adapter")
        n = download_prefix(STARTING_ADAPTER_GCS, adapter_dir)
        print(f"  {n} files pulled to {adapter_dir}")
    else:
        print(f"\n[2/6] fresh LoRA — skipping Group B adapter pull")
        adapter_dir = None

    # ── 3. Load base + (optionally) continue from Group B ─────────────────────
    print(f"\n[3/6] loading base model {HF_REPO}")
    from unsloth import FastVisionModel, is_bf16_supported

    model, tokenizer = FastVisionModel.from_pretrained(
        HF_REPO,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        token=HF_TOKEN,
    )
    print(f"  base loaded; VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    if CONTINUE_FROM_GROUP_B and adapter_dir is not None:
        from peft import PeftModel
        print(f"  loading Group B as starting LoRA...")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
        # Merge Group B into base so we can add a fresh trainable LoRA on top.
        # On 4-bit this is non-trivial; if it OOMs, fall back to adapter stacking.
        try:
            model = model.merge_and_unload()
            print(f"  Group B merged into base; VRAM: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        except Exception as e:
            print(f"  WARN: merge failed ({type(e).__name__}: {e}); proceeding with adapter stacking")

    # ── 4. Add LoRA for Gen-1 training ────────────────────────────────────────
    print(f"\n[4/6] configuring Gen-1 LoRA (r={LORA_RANK}, α={LORA_ALPHA})")
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,      # Path A: vision frozen
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        random_state=SEED,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable: {trainable/1e6:.1f}M / total: {total/1e9:.2f}B  ({100*trainable/total:.3f}%)")

    # ── 5. SFTTrainer wiring ─────────────────────────────────────────────────
    print(f"\n[5/6] configuring SFTTrainer")
    from trl import SFTTrainer, SFTConfig
    from unsloth.trainer import UnslothVisionDataCollator

    effective_batch = PER_DEVICE_BATCH * GRAD_ACCUM
    steps_per_epoch = max(1, len(conversations) // effective_batch)
    max_steps = int(NUM_EPOCHS * steps_per_epoch)

    print(f"  records: {len(conversations)}  eff_batch: {effective_batch}")
    print(f"  steps/epoch: {steps_per_epoch}  epochs: {NUM_EPOCHS}  max_steps: {max_steps}")

    output_dir = Path("/tmp/gen1_outputs")
    output_dir.mkdir(exist_ok=True, parents=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=conversations,
        args=SFTConfig(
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
            save_steps=max(250, max_steps + 1),  # effectively no mid-training save
            save_total_limit=1,
            output_dir=str(output_dir),
            seed=SEED,
            report_to="none",
            dataloader_num_workers=0,
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
    )

    print(f"\n[6/6] training")
    t_train = time.monotonic()
    trainer_stats = trainer.train()
    train_elapsed = time.monotonic() - t_train
    print(f"  training complete in {train_elapsed/60:.1f} min")
    print(f"  final loss: {trainer_stats.training_loss:.4f}")

    # ── 7. Save adapter + upload to GCS ───────────────────────────────────────
    adapter_out = Path("/tmp/gen1_adapter")
    adapter_out.mkdir(exist_ok=True, parents=True)
    print(f"\n[save] saving LoRA adapter to {adapter_out}")
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))

    n = upload_prefix(adapter_out, OUTPUT_ADAPTER_GCS)
    print(f"  uploaded {n} files to {OUTPUT_ADAPTER_GCS}")

    # ── 8. Write stats ────────────────────────────────────────────────────────
    elapsed = time.monotonic() - t0
    stats = {
        "phase": "Gen-1",
        "continue_from_group_b": CONTINUE_FROM_GROUP_B,
        "starting_adapter": STARTING_ADAPTER_GCS if CONTINUE_FROM_GROUP_B else None,
        "output_adapter": OUTPUT_ADAPTER_GCS,
        "hf_repo": HF_REPO,
        "num_records": len(records),
        "num_epochs": NUM_EPOCHS,
        "max_steps": max_steps,
        "learning_rate": LEARNING_RATE,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "effective_batch": effective_batch,
        "final_loss": float(trainer_stats.training_loss),
        "train_seconds": train_elapsed,
        "total_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "format_decision": "Grok natural-language (Reasoning/Avoidance rule/Answer)",
        "path_decision": "Path A (Grok): UnslothVisionDataCollator + frozen vision layers",
    }
    write_json_gcs(STATS_GCS, stats)
    print(f"\nstats → {STATS_GCS}")
    print(f"total elapsed: {elapsed/60:.1f} min")
    print("═" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Load + render only; skip training")
    args = parser.parse_args()

    if args.dry_run:
        records = load_nest_corpus(NEST_RECORDS_GCS)
        print(f"loaded {len(records)} NEST records")
        if records:
            msg = nest_to_messages(records[0])
            print("\n─── first conversation (messages format) ───")
            for m in msg["messages"]:
                content_items = m["content"]
                text = " | ".join(c.get("text", "") for c in content_items if c.get("type") == "text")
                print(f"\n[{m['role']}]\n{text}")
    else:
        train()

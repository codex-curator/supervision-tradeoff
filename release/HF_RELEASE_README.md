# Hugging Face Release — Reasoning-NEST v2

**Target**: `metavolve-labs/reasoning-nest-v2` (Hugging Face Datasets repo)
**Purpose**: primary release for the NeurIPS 2026 Evaluations & Datasets Track submission of *The Supervision Trilemma*. Zenodo remains secondary archive per the 7–14-day pacing rule.

**NeurIPS E&D requirement**: the submission must be accompanied by a valid Croissant JSON-LD metadata file. Hugging Face auto-generates and validates Croissant. Submissions lacking valid Croissant risk desk rejection at the OpenReview portal.

---

## Prerequisites

1. Hugging Face account under the `metavolve-labs` organization. (If the org does not exist, Tad creates it at https://huggingface.co/organizations/new.)
2. `huggingface_hub` installed: `pip install huggingface_hub`
3. HF token with write permission: `huggingface-cli login`

## File inventory to upload

From `services/negentropic/release/`:

| File | Purpose | Notes |
|---|---|---|
| `croissant.json` | Metadata (JSON-LD) | Auto-validated by HF on upload |
| `README.md` | HF dataset card | See template below |

From the corpus source:

| File | Purpose | Notes |
|---|---|---|
| `reasoning_nest_v2_pilot.jsonl` | 100-record Gen-0 pilot corpus | Admitted subset, CC BY 4.0 |
| `schema.json` | JSON Schema for record structure | Derived from the canonical NEST v2 schema |
| `training_corpus_hashes.txt` | MD5 per-record hash list | For provenance / verification |

---

## Step-by-step release procedure

### 1. Create the dataset repo

```bash
huggingface-cli repo create reasoning-nest-v2 --type dataset --organization metavolve-labs
```

Or via the web UI at https://huggingface.co/new-dataset (Organization: metavolve-labs; Name: reasoning-nest-v2; License: cc-by-4.0).

### 2. Clone locally

```bash
git clone https://huggingface.co/datasets/metavolve-labs/reasoning-nest-v2
cd reasoning-nest-v2
```

### 3. Copy release assets

```bash
cp ${REPO_ROOT}/release/croissant.json .
cp ${REPO_ROOT}/release/HF_RELEASE_README.md ./README.md
# (TODO) copy the pilot JSONL + schema + hash list from the canonical source
```

Populate `<to-be-filled-on-upload>` SHA-256 fields in `croissant.json` after the JSONL and schema files are in place:

```bash
python3 -c "
import hashlib, json, pathlib
cjson = json.loads(pathlib.Path('croissant.json').read_text())
for d in cjson['distribution']:
    fname = d['name']
    if pathlib.Path(fname).exists():
        d['sha256'] = hashlib.sha256(pathlib.Path(fname).read_bytes()).hexdigest()
pathlib.Path('croissant.json').write_text(json.dumps(cjson, indent=2))
"
```

### 4. Populate `README.md` (HF dataset card)

Use the template at the end of this file. Required front-matter sections:
- YAML header (license, task categories, language, size category, tags)
- Dataset summary (abstract-paragraph equivalent)
- Dataset structure (record schema + fields)
- Data splits (N=100 pilot, N=459 full — pilot only at this release)
- Source data + collection methodology
- Annotations (three-teacher pipeline)
- Considerations for using the data (biases, limitations, licensing)
- Additional information (citation, license, contact)

### 5. Commit and push

```bash
git add .
git commit -m "Initial Reasoning-NEST v2 pilot release (100-record Gen-0)"
git push
```

### 6. Validate Croissant

HF will automatically validate the `croissant.json` on upload. Check validation status at:

```
https://huggingface.co/datasets/metavolve-labs/reasoning-nest-v2/viewer
```

Look for the Croissant validation badge. If it fails, the error message in the repo's "Files" tab will point to the offending field.

### 7. Link from paper

Update the paper's `\bibitem` for `macpherson2026d` to include the HF URL:

```latex
\bibitem[MacPherson(2026d)]{macpherson2026d}
MacPherson, T. (2026d).
\emph{Reasoning-NEST v2 Gen-0 pilot corpus} [Data set].
Hugging Face: \url{https://huggingface.co/datasets/metavolve-labs/reasoning-nest-v2}.
Zenodo archive: \url{https://doi.org/10.5281/zenodo.19640552}.
```

---

## HF dataset card template (drop into `README.md`)

```markdown
---
language:
  - en
license: cc-by-4.0
task_categories:
  - text-generation
  - question-answering
tags:
  - reasoning
  - failure-topology
  - preference-pairs
  - ORPO
  - causality
  - provenance
size_categories:
  - n<1K
pretty_name: Reasoning-NEST v2 (Pilot)
---

# Reasoning-NEST v2

A provenance-rich post-failure corrective corpus supporting the NeurIPS 2026
Evaluations & Datasets Track submission "The Supervision Trilemma"
(MacPherson 2026).

## Dataset summary

[paste abstract paragraph from paper §4]

## Structure

Each record is a JSON object with five layers:
- **event**: prompt, failed_output, correction
- **reasoning**: cot_trace[], failure_narrative, failure_mechanism
- **causality**: graph, adjustment_formula (Pearl-style DAG)
- **topology**: error_class (7-class enum), avoidance_rule, complexity_score
- **provenance**: oracle_fingerprint, trust.gradient, densified_at, source_event_hash

Full schema: see `schema.json`.

## Splits

- `pilot`: 100 admitted records (this release)
- `full`: 459 admitted records (held for future release)

## Collection

Three-teacher consensus pipeline:
- Primary oracle: Gemini 3.1 Pro Preview (Google Vertex AI)
- Secondary oracle: GPT-4o (OpenAI API)
- Judge/arbitrator: Claude Sonnet 4.6 (Anthropic API)

Only admitted records enter the corpus. Admission criteria detailed in the
paper (§4) and in the Responsible AI section of `croissant.json`.

## Citation

[bibtex block pulled from paper]

## License

CC BY 4.0 (data). Paper is separately licensed (see paper).
Base model is governed by the Llama Community License (Meta, 2024).
```

---

## Post-release checklist

- [ ] HF Croissant validation passes (green badge on repo landing page)
- [ ] Zenodo secondary archive deposited ≥7 days later per pacing rule
- [ ] Paper `\bibitem` updated to include both HF URL and Zenodo DOI
- [ ] Supplementary-materials pointer in submission portal references the HF repo
- [ ] Track submission checklist (NeurIPS E&D OpenReview portal) confirms Croissant validity

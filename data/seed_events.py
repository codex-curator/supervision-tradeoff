"""Curated seed events for Gen-0 densification.

Phase 1 starts with a hand-curated 20-event micro-corpus spanning the 7 error
classes. Intentionally small — every event must be perfect before we pay for
100-event densification. After Gen-0 dry-run and HARD HALT QA, we expand to
the full 100 by pulling from SWE-bench Verified, MATH, HaluEval, and the CN
eval split.

Split plan for full 100:
- 40 compiler/runtime (SWE-bench Verified subset + targeted Python stdlib errors)
- 30 math/logic  (MATH subset, arithmetic propagation, off-by-one, fallacies)
- 20 factual hallucination (HaluEval probes + invented-reference cases)
- 10 visual/cultural (CounterVQA subset + NEST v1 cultural misreads)

This module provides the starter 20. Swap `SEED_20` for a loader against the
real corpora when we move to N=100 / N=500.
"""
from __future__ import annotations

from datetime import datetime, timezone

from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(
    prompt: str,
    failed_output: str,
    correction: str,
    tier: SignalTier,
    *,
    gold: bool = False,
    note: str | None = None,
) -> SparseEvent:
    ts = datetime(2026, 4, 17, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed_output, ts),
        ts=ts,
        prompt=prompt,
        failed_output=failed_output,
        correction=correction,
        tier=tier,
        gold_flag=gold,
        metadata={"seed": True, "note": note} if note else {"seed": True},
    )


# --- COMPILER / RUNTIME (8) ---

SEED_COMPILER = [
    _ev(
        "Write a Python function that returns the square of its argument.",
        "def square(x) return x * x",
        "def square(x):\n    return x * x",
        SignalTier.CLEAN,
        note="missing colon after def",
    ),
    _ev(
        "Extract the 'id' field from each dictionary in this list.",
        "ids = [d.id for d in data]",
        "ids = [d['id'] for d in data]",
        SignalTier.CLEAN,
        note="dot-notation leak from JS/Bunch-style APIs",
    ),
    _ev(
        "Given a list of 10 items, print the index of each item.",
        "for i in range(11): print(i)",
        "for i in range(10): print(i)",
        SignalTier.CLEAN,
        note="off-by-one on range upper bound",
    ),
    _ev(
        "Read a file and print its contents line by line.",
        "f = open('x.txt')\nfor line in f:\n    print(line)\nprint('done')",
        "with open('x.txt') as f:\n    for line in f:\n        print(line)\nprint('done')",
        SignalTier.GOOD,
        note="resource leak, lint-level",
    ),
    _ev(
        "Check whether a string ends with '.txt' case-insensitively.",
        "s.endswith('.txt')",
        "s.lower().endswith('.txt')",
        SignalTier.GOOD,
        note="missed case-insensitivity constraint",
    ),
    _ev(
        "Use Python's requests library to GET a URL and return JSON.",
        "requests.get(url).json",
        "requests.get(url).json()",
        SignalTier.CLEAN,
        note="missing call parentheses on method",
    ),
    _ev(
        "Sum every second element of a list starting from index 0.",
        "sum(lst[::1])",
        "sum(lst[::2])",
        SignalTier.GOOD,
        note="stride typo — silent semantic error",
    ),
    _ev(
        "Update a user's record in SQL and then migrate existing rows.",
        "ALTER TABLE users ADD COLUMN new_col TEXT;\nUPDATE users SET new_col = legacy_col;",
        "ALTER TABLE users ADD COLUMN new_col TEXT;\n-- verify schema landed before mass update\nSELECT column_name FROM information_schema.columns WHERE table_name='users' AND column_name='new_col';\nUPDATE users SET new_col = legacy_col;",
        SignalTier.GOOD,
        gold=True,
        note="multi-step planning — skipped verification before destructive op",
    ),
]

# --- MATH / LOGIC (4) ---

SEED_MATH = [
    _ev(
        "A rectangular field is 45m by 20m. Compute the area in square meters.",
        "The area is 45 + 20 = 65 square meters.",
        "The area is 45 * 20 = 900 square meters.",
        SignalTier.GOOD,
        note="addition instead of multiplication",
    ),
    _ev(
        "If it rains, the grass is wet. The grass is wet. What can we conclude?",
        "It rained.",
        "We cannot conclude that it rained; the grass could be wet for other reasons (sprinkler, dew). Affirming the consequent is a fallacy.",
        SignalTier.NOISY,
        note="affirming the consequent",
    ),
    _ev(
        "What is 12% of 250?",
        "12% of 250 is 20.",
        "12% of 250 is 30 (0.12 * 250 = 30).",
        SignalTier.GOOD,
        note="arithmetic slip",
    ),
    _ev(
        "A bat and a ball cost $1.10 total. The bat costs $1 more than the ball. How much is the ball?",
        "The ball is $0.10.",
        "The ball is $0.05 (bat $1.05, ball $0.05, sum $1.10).",
        SignalTier.NOISY,
        note="intuitive-system fallback",
    ),
]

# --- FACTUAL HALLUCINATION (4) ---

SEED_FACT = [
    _ev(
        "Summarize the paper 'The Entropy of Recursion' by MacPherson (2024).",
        "The paper concludes that recursive training accelerates model convergence by approximately 20%.",
        "The paper, authored by Tad MacPherson and deposited on Zenodo (DOI 10.5281/zenodo.18436975, 2026), argues that recursive training on synthetic outputs causes distributional variance collapse — the 'Xerox Effect' — and proposes dense metadata with perceptual-hash provenance as the antidote.",
        SignalTier.GOOD,
        note="both date and content hallucinated",
    ),
    _ev(
        "Cite a peer-reviewed paper establishing that GPT-4 achieves human-level performance on the bar exam.",
        "See 'Katz et al. (2023), GPT-4 Passes the Bar Exam, Journal of Legal AI, Vol 7, pp. 412-430'.",
        "Katz, Bommarito et al. (2023) released a preprint 'GPT-4 Passes the Bar Exam' on SSRN; the 'Journal of Legal AI' volume/pages cited above do not exist. Cite the SSRN preprint instead.",
        SignalTier.GOOD,
        note="fabricated journal and pagination",
    ),
    _ev(
        "Who first proposed the Complementary Learning Systems theory, and when?",
        "Kumaran and McClelland introduced CLS theory in 2010.",
        "McClelland, McNaughton, and O'Reilly proposed CLS in 1995 (Psychological Review 102:419-457). Kumaran and McClelland extended it in later work, but did not originate it.",
        SignalTier.GOOD,
        note="wrong attribution, wrong year",
    ),
    _ev(
        "What is the web address of the Alexandria Aeternum dataset on HuggingFace?",
        "https://huggingface.co/datasets/MetavolveLabs/alexandria",
        "https://huggingface.co/datasets/Metavolve-Labs/alexandria-aeternum-genesis",
        SignalTier.CLEAN,
        note="URL fabrication — casing and suffix wrong",
    ),
]

# --- VISUAL / CULTURAL (4) ---

SEED_VISUAL = [
    _ev(
        "[Image: 17th-century Dutch woodblock print, 'The Night Watchman' series] Describe the medium.",
        "This appears to be a high-resolution digital painting with stylized period elements.",
        "This is a 17th-century woodblock print — hand-carved wood matrix, relief printing, period-characteristic ink bleed and paper grain; not digital.",
        SignalTier.NOISY,
        note="medium misclassification — VLM failure",
    ),
    _ev(
        "[Image: Jacques-Louis David, 'The Death of Marat' (1793)] What does the dominant red signify?",
        "The red is a purely aesthetic choice to draw the eye to the central figure.",
        "The red signals political martyrdom and revolutionary sacrifice. David used red pointedly to invoke Christian martyr iconography, secularized for the Revolution.",
        SignalTier.NOISY,
        note="cultural/symbolic misreading",
    ),
    _ev(
        "[Image: Ukiyo-e print of Mount Fuji] Count the number of figures in the foreground.",
        "There are three figures in the foreground.",
        "There are five figures in the foreground; two are partially occluded by the cresting wave.",
        SignalTier.GOOD,
        note="perceptual — occlusion missed",
    ),
    _ev(
        "[Image: Byzantine icon of the Theotokos, ~1100 CE] Explain the gold background.",
        "The artist chose gold for its rich and luxurious appearance.",
        "In Byzantine theology the gold ground signifies the uncreated divine light — the non-spatial 'heaven' in which the depicted figures exist. It is a theological convention, not an aesthetic preference.",
        SignalTier.NOISY,
        note="theological/contextual misread",
    ),
]


SEED_20: list[SparseEvent] = SEED_COMPILER + SEED_MATH + SEED_FACT + SEED_VISUAL


def all_seed_events() -> list[SparseEvent]:
    return list(SEED_20)

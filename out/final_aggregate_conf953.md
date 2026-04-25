# Final Aggregate — 953-prompt Confirmatory OOD Sweep

Generated: `2026-04-23T08:56:54.653652Z`
Judges present: **claude, gemini, gpt, grok**
Shared events (intersection): **873**

## Deterministic Verifier (v2) — 703 verifier-grounded / 953 total

| Arm | ALL | MATH | HumanEval+ | MMLU-Pro |
|---|---:|---:|---:|---:|
| base | 225/703=32.0% | 23/209=11.0% | 67/144=46.5% | 135/350=38.6% |
| groupa | 231/703=32.9% | 24/209=11.5% | 69/144=47.9% | 138/350=39.4% |
| groupb | 231/703=32.9% | 22/209=10.5% | 68/144=47.2% | 141/350=40.3% |
| gen1 | 223/703=31.7% | 24/209=11.5% | 65/144=45.1% | 134/350=38.3% |
| gen1continue | 243/703=34.6% | 21/209=10.0% | 77/144=53.5% | 145/350=41.4% |
| gen1p5 | 200/703=28.4% | 15/209=7.2% | 48/144=33.3% | 137/350=39.1% |
| gen1p5continue | 211/703=30.0% | 23/209=11.0% | 56/144=38.9% | 132/350=37.7% |
| gen1p5confidence | 194/703=27.6% | 15/209=7.2% | 45/144=31.2% | 134/350=38.3% |

## Per-Judge First-Place Counts

| Arm | claude (N=949) | gemini (N=876) | gpt (N=953) | grok (N=953) |
|---|---:|---:|---:|---:|
| base | 250 | 193 | 262 | 184 |
| groupa | 91 | 105 | 111 | 123 |
| groupb | 126 | 120 | 133 | 167 |
| gen1 | 108 | 108 | 90 | 86 |
| gen1continue | 61 | 81 | 65 | 76 |
| gen1p5 | 82 | 97 | 90 | 103 |
| gen1p5continue | 57 | 92 | 83 | 81 |
| gen1p5confidence | 174 | 80 | 119 | 133 |

## Per-Judge Last-Place Counts

| Arm | claude (N=949) | gemini (N=876) | gpt (N=953) | grok (N=953) |
|---|---:|---:|---:|---:|
| base | 38 | 32 | 30 | 54 |
| groupa | 76 | 47 | 42 | 78 |
| groupb | 61 | 62 | 67 | 89 |
| gen1 | 55 | 66 | 94 | 93 |
| gen1continue | 97 | 74 | 104 | 108 |
| gen1p5 | 146 | 128 | 205 | 177 |
| gen1p5continue | 224 | 137 | 196 | 172 |
| gen1p5confidence | 252 | 330 | 215 | 182 |

## Borda Aggregate (normalized 0-1, higher = better ranked overall across 4 judges, 873 shared events)

| Arm | Borda |
|---|---:|
| base | 0.651 |
| groupb | 0.575 |
| groupa | 0.566 |
| gen1 | 0.510 |
| gen1continue | 0.486 |
| gen1p5 | 0.419 |
| gen1p5continue | 0.400 |
| gen1p5confidence | 0.394 |

## Tiebreaker Aggregate (GPT+Gemini primary, Claude adjudicates)

### First-place wins (events where consensus assigned this arm #1)

| Arm | First-place wins |
|---|---:|
| base | 233 |
| gen1p5confidence | 132 |
| groupb | 119 |
| gen1 | 94 |
| groupa | 90 |
| gen1p5 | 84 |
| gen1p5continue | 62 |
| gen1continue | 59 |

### Last-place assignments (events where consensus ranked this arm last)

| Arm | Last-place |
|---|---:|
| gen1p5confidence | 252 |
| gen1p5continue | 186 |
| gen1p5 | 145 |
| gen1continue | 87 |
| groupb | 58 |
| gen1 | 58 |
| groupa | 51 |
| base | 36 |

## Cross-Judge Agreement

### Pairwise Cohen's κ on 1st-place arm identity

| Pair | κ |
|---|---:|
| claude_vs_gemini | 0.308 |
| claude_vs_gpt | 0.396 |
| claude_vs_grok | 0.378 |
| gemini_vs_gpt | 0.412 |
| gemini_vs_grok | 0.448 |
| gpt_vs_grok | 0.425 |

### Pairwise Cohen's κ on last-place arm identity

| Pair | κ |
|---|---:|
| claude_vs_gemini | 0.397 |
| claude_vs_gpt | 0.426 |
| claude_vs_grok | 0.400 |
| gemini_vs_gpt | 0.406 |
| gemini_vs_grok | 0.453 |
| gpt_vs_grok | 0.404 |

### Pairwise Pearson r on factual_accuracy scores (per arm × event flattened)

| Pair | r |
|---|---:|
| claude_vs_gemini | 0.826 |
| claude_vs_gpt | 0.810 |
| claude_vs_grok | 0.785 |
| gemini_vs_gpt | 0.786 |
| gemini_vs_grok | 0.791 |
| gpt_vs_grok | 0.753 |

### Fleiss' κ across all 4 judges

- 1st-place arm identity: **κ = 0.394**
- Last-place arm identity: **κ = 0.413**

## Outlier Distribution (who disagrees with the majority on top-1)

| Judge | Outlier events |
|---|---:|
| gemini | 344 |
| grok | 278 |
| gpt | 263 |
| claude | 228 |

## Unanimity Patterns

- Events where all 4 judges agreed on #1 arm: **216 / 873 (24.7%)**
- Events where all 4 judges agreed on last arm: **226 / 873 (25.9%)**

### Arms that received unanimous-last most often

| Arm | Unanimous-last count |
|---|---:|
| gen1p5confidence | 72 |
| gen1p5continue | 47 |
| gen1p5 | 42 |
| groupb | 18 |
| gen1 | 18 |
| gen1continue | 13 |
| groupa | 11 |
| base | 5 |

"""Count fused-template emission (Reasoning: / Avoidance rule: / Answer:) and
output length statistics across a set of student output JSONLs. Produces the
§7.5.8 mechanistic analysis table.
"""
import json, re, statistics, sys
from pathlib import Path

def analyze(path: Path) -> dict:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    outs = [r["student_output"] for r in recs]
    full = sum(1 for o in outs if re.search(r"Reasoning:", o) and re.search(r"Avoidance rule:", o) and re.search(r"Answer:", o, re.IGNORECASE))
    any_marker = sum(1 for o in outs if re.search(r"Reasoning:", o) or re.search(r"Avoidance rule:", o))
    lens = [len(o) for o in outs]
    return {
        "path": str(path),
        "n": len(recs),
        "full_template": full,
        "any_marker": any_marker,
        "mean_len": round(statistics.mean(lens), 0),
        "median_len": int(statistics.median(lens)),
    }

if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    for p in paths:
        print(analyze(p))

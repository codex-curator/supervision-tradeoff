"""Robust JSON extraction from LLM responses.

Frontier models sometimes wrap JSON in markdown fences despite system-prompt
instructions. Sometimes they prepend a short prose preamble. These helpers
extract the first valid JSON object from arbitrary text.
"""
from __future__ import annotations

import json
import re


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json_object(text: str) -> dict:
    """Return the first valid top-level JSON object found in `text`.

    Raises ValueError if no object can be parsed.
    """
    # 1. Try straight parse
    s = text.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 2. Try to pull out of a fenced block
    m = _FENCE_RE.search(s)
    if m:
        inner = m.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            pass

    # 3. Find the first balanced {...}
    start = s.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(s)):
            c = s[i]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = s[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    raise ValueError("no parseable JSON object found in model output")

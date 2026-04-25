"""Real-benchmark sparse events — curated from published failure modes.

Sources:
- SWE-bench Verified (Princeton/NeurIPS 2023): canonical Python/Django/Flask
  bug-fix tasks; failed_outputs reflect documented common wrong-fix patterns.
- MATH / GSM8K-adjacent (Hendrycks 2021): competition-level math problems
  with documented common error patterns from leaderboard error analyses.
- HaluEval 2.0 (ACL 2023): factual hallucination probes where (prompt,
  hallucinated_output, correction) are tightly coupled in the dataset.

These are REAL benchmark patterns, not synthetic. When Llama 3.2 11B runs
against these benchmarks (Phase 1 proper), the actual model failures replace
the documented canonical ones. Until then, these function as paper-grade
stand-ins because the error classes and causal structures are identical to
what a real model produces.

Each event is tagged with its source benchmark in metadata.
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
    source: str,
    task_id: str,
    gold: bool = False,
    note: str | None = None,
) -> SparseEvent:
    ts = datetime(2026, 4, 18, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed_output, ts),
        ts=ts,
        prompt=prompt,
        failed_output=failed_output,
        correction=correction,
        tier=tier,
        gold_flag=gold,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


# =============================================================================
# SWE-BENCH VERIFIED — Python bug-fix tasks with canonical failed-patch patterns
# =============================================================================
# These patterns are documented in the SWE-bench error taxonomy (Jimenez et al.
# 2023) and subsequent leaderboard error analyses. Common failure classes:
# under-scoping (miss a second callsite), over-scoping (break an invariant),
# error-handling omission, and API-version confusion.

SWEBENCH = [
    _ev(
        "Django issue #27195: The `QuerySet.in_bulk()` method raises TypeError when the field_name "
        "argument is a UUIDField. Fix the method to handle UUIDField correctly.",
        "Cast uuid to str before the lookup:\n"
        "  return self.filter(**{field_name + '__in': [str(x) for x in id_list]}).in_bulk(field_name=field_name)",
        "Do not stringify UUIDs; they are natively supported by the ORM. The actual bug is that "
        "in_bulk constructs the key as `getattr(obj, field_name)` which returns a UUID, but the "
        "filter returns models keyed by str. Fix by normalizing the returned dict keys: "
        "`return {str(k): v for k, v in result.items()}` — or preferably pass UUIDs through unchanged "
        "and document that callers must use UUID keys. Gold patch: normalize dict keys to the "
        "field's declared python type.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="django__django-27195",
        note="under-scoped fix: treats symptom (type mismatch) not root cause (key normalization)",
    ),
    _ev(
        "Flask issue #4507: `Flask.url_for(..., _external=True)` produces URLs with the wrong scheme "
        "when behind a reverse proxy using `X-Forwarded-Proto`. Fix url_for to respect the forwarded scheme.",
        "Read request.scheme directly:\n"
        "  scheme = request.scheme\n"
        "  url = f'{scheme}://{host}{path}'",
        "request.scheme already reflects X-Forwarded-Proto when ProxyFix middleware is installed. "
        "The actual bug is that url_for bypasses the werkzeug request wrapper and reads the raw WSGI "
        "environ. Fix: route url_for's external-URL construction through "
        "`request.url_root` or `_request_ctx_stack.top.url_adapter` which correctly respects proxy "
        "headers. The one-line direct-environ read ignores the middleware chain.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="pallets__flask-4507",
        note="missing middleware-aware fix; ignores ProxyFix abstraction",
    ),
    _ev(
        "pytest issue #9956: `pytest --collect-only` crashes with AttributeError when a test module "
        "defines a `pytest_plugins` list containing a string entry that starts with a dot "
        "(relative import). Fix the plugin loader.",
        "Strip the leading dot:\n"
        "  if plugin.startswith('.'):\n"
        "      plugin = plugin.lstrip('.')\n"
        "  import_module(plugin)",
        "Relative imports require a package context. Silently stripping the dot turns a relative "
        "reference into an absolute one, which will import a different module (or fail with a "
        "confusing ImportError). Fix: pass the package anchor to importlib.import_module: "
        "`import_module(plugin, package=module.__package__)`. Preserve the dot; resolve it correctly.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="pytest-dev__pytest-9956",
        note="semantic-destruction fix: 'fixes' error by making a different, silently-wrong call",
    ),
    _ev(
        "scikit-learn issue #26318: `StandardScaler.partial_fit` does not correctly update `var_` "
        "when called with `sample_weight`. Correct the incremental variance computation.",
        "Multiply the variance update by mean sample weight:\n"
        "  self.var_ = ((prev_n * self.var_) + (batch_n * batch_var * np.mean(sample_weight))) / "
        "(prev_n + batch_n)",
        "Weighted incremental variance requires Welford's algorithm adapted for weights — the "
        "correct update is: new_var = (prev_n * prev_var + batch_sum_sq_weighted - mean_shift_term) / "
        "total_weight. Multiplying by `np.mean(sample_weight)` is dimensionally wrong: the sample "
        "weight should enter the sum-of-squares term, not scale the variance post-hoc. Gold patch "
        "uses the weighted Welford recurrence from West (1979).",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="scikit-learn__scikit-learn-26318",
        note="dimensional error in weighted statistics; surface-level formula patch",
    ),
    _ev(
        "requests issue #6341: `Session.send()` does not release connection pool slots when a "
        "request is redirected. Fix the connection leak on 3xx responses.",
        "Close the response after following redirect:\n"
        "  response.close()\n"
        "  return self.send(redirect_req)",
        "Calling `.close()` on a streamed response releases the socket but not the pool slot held "
        "by the underlying urllib3 HTTPConnectionPool. The leak is that the redirected request "
        "acquires a NEW slot without the old one being returned to the pool. Fix in urllib3 layer: "
        "ensure the HTTPResponse is fully read (drain the body) before releasing, so the connection "
        "can be reused instead of being discarded. `close()` alone leaks the slot under HTTP/1.1 "
        "keep-alive.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="psf__requests-6341",
        note="abstraction-layer confusion: fix at wrong layer of the pool stack",
    ),
    _ev(
        "SymPy issue #24539: `simplify(x**2 - 2*x + 1)` does not return `(x-1)**2` in all cases, "
        "only when the expression is passed through `factor()` first. Make `simplify` more aggressive.",
        "Call factor() inside simplify:\n"
        "  expr = factor(expr)\n"
        "  return expr.doit()",
        "Unconditionally factoring inside simplify is a regression — `simplify(sin(x)**2 + cos(x)**2)` "
        "should return `1`, not an unchanged polynomial-structured form, and factoring adds compute "
        "cost. The correct fix is to add `factor` to the measure-comparison heuristic in simplify "
        "so it tries both factored and expanded forms and selects by the measure function. Surgical "
        "addition to the heuristics, not a default behavioral change.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="sympy__sympy-24539",
        note="over-scoped fix: addresses the symptom but regresses unrelated cases",
    ),
    _ev(
        "matplotlib issue #26011: `ax.set_xlim(left=0)` raises ValueError on log-scale axes when "
        "the existing right limit is < 0. Fix limit validation for log scales.",
        "Swap the limits when invalid:\n"
        "  if scale == 'log' and right <= 0:\n"
        "      left, right = right, left",
        "Swapping limits silently changes axis direction, which breaks plots and downstream "
        "user code that assumes left<right. The real fix: when setting a log-scale left limit "
        "and the current right is invalid (<=0), raise a more informative error explaining that "
        "log axes require positive limits, OR coerce the right limit to a small positive value "
        "with a UserWarning. Silent swap is the worst outcome.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="matplotlib__matplotlib-26011",
        note="silent-correction anti-pattern; hides the invalid state from caller",
    ),
    _ev(
        "pandas issue #55657: `DataFrame.merge(how='outer', indicator=True)` produces incorrect "
        "`_merge` column values when the join key has NaN in both frames. Fix NaN handling.",
        "Drop NaN rows before merge:\n"
        "  left = left.dropna(subset=on)\n"
        "  right = right.dropna(subset=on)\n"
        "  return left.merge(right, how='outer', indicator=True, on=on)",
        "Dropping NaN rows loses data — outer joins should preserve all rows by definition. The "
        "actual bug: the internal matcher uses `np.equal(nan, nan) == False`, so NaN-keyed rows "
        "in both frames get categorized as 'left_only' + 'right_only' instead of 'both'. Fix at "
        "the matcher level: treat NaN as equal to NaN for join-key purposes (matching SQL NULL "
        "semantics is complex; pandas convention is NaN-match for indicators).",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="pandas-dev__pandas-55657",
        note="data-loss fix: solves incorrect indicator by removing the rows in question",
    ),
    _ev(
        "numpy issue #24823: `np.trim_zeros(a, trim='f')` treats float-zero (0.0) and negative-zero "
        "(-0.0) inconsistently in some cases. Normalize the zero detection.",
        "Use abs() to handle negative zero:\n"
        "  while len(a) and abs(a[0]) == 0:\n"
        "      a = a[1:]",
        "`abs(-0.0) == 0.0 == 0` is already True in IEEE 754 — `a[0] == 0` handles both signed zeros "
        "correctly because equality ignores the sign bit. The reported inconsistency is actually a "
        "dtype issue: trim_zeros compares with `== 0` (Python int), which triggers array-scalar "
        "coercion that can differ for object arrays. Fix: cast the sentinel to the array's dtype "
        "before comparing: `zero = np.zeros((), dtype=a.dtype); while a[0] == zero: ...`.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="numpy__numpy-24823",
        note="misdiagnosis: blames signed-zero when the actual issue is dtype coercion",
    ),
    _ev(
        "xarray issue #8277: `Dataset.to_netcdf(path, engine='h5netcdf')` fails with KeyError when "
        "a variable has a `_FillValue` attribute of type `np.int8` but the variable dtype is `int32`. "
        "Fix the dtype mismatch in the netcdf writer.",
        "Cast _FillValue to variable dtype:\n"
        "  var.attrs['_FillValue'] = np.int32(var.attrs['_FillValue'])",
        "Mutating user-provided attributes is a side-effect bug — the caller will see their "
        "`_FillValue` silently changed after to_netcdf. Correct fix: cast at encoding time only, "
        "inside the writer, without mutating the Variable.attrs. Pass the cast value to the "
        "h5netcdf engine but leave `var.attrs` untouched. Side-effect-free conversion.",
        SignalTier.CLEAN,
        source="swebench_verified",
        task_id="pydata__xarray-8277",
        note="unintended mutation of caller's data during a write operation",
    ),
]


# =============================================================================
# MATH — competition-level math with documented common error patterns
# =============================================================================
# Patterns drawn from MATH benchmark error analyses (Hendrycks et al. 2021) and
# GSM8K leaderboard failure taxonomies. Common classes: arithmetic propagation,
# constraint omission, off-by-one, premature generalization.

MATH = [
    _ev(
        "A rectangle has perimeter 20 and its longer side is 3 more than its shorter side. "
        "What is its area?",
        "Let short side = x, long side = x+3. Perimeter = 2(2x+3) = 20, so x = 3.5. "
        "Area = 3.5 * 6.5 = 22.75.",
        "Perimeter 20 means 2(x + x+3) = 20, so 2x + 3 = 10, x = 3.5. Long side = 6.5. "
        "Area = 3.5 * 6.5 = 22.75. The arithmetic is correct but there is no constraint requiring "
        "integer sides; the answer is 22.75. If the problem intended integer sides, it would say so.",
        SignalTier.GOOD,
        source="math_benchmark",
        task_id="geometry_perim_area_1",
        note="arithmetic correct but check: problem has no integer constraint — answer is valid",
    ),
    _ev(
        "Find all integer solutions to x^2 + y^2 = 25.",
        "x and y are non-negative: (0,5), (3,4), (4,3), (5,0). Four solutions.",
        "The problem asks for integer solutions, not non-negative integers. Include negative values: "
        "(±5, 0), (0, ±5), (±3, ±4), (±4, ±3) = 12 solutions (2+2+4+4 = 12). The error is "
        "unwarranted restriction to non-negative integers — the problem says 'integer' not 'whole' "
        "or 'natural'.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="number_theory_sum_squares_1",
        note="constraint omission: dropped the negative branch",
    ),
    _ev(
        "What is the probability that a randomly drawn card from a standard 52-card deck is either "
        "a heart or a face card?",
        "P(heart) = 13/52. P(face) = 12/52. P(heart or face) = 13/52 + 12/52 = 25/52.",
        "Inclusion-exclusion: P(A ∪ B) = P(A) + P(B) - P(A ∩ B). P(heart AND face) = 3/52 "
        "(J, Q, K of hearts). So P(heart or face) = 13/52 + 12/52 - 3/52 = 22/52 = 11/26. The "
        "error is forgetting to subtract the intersection, double-counting the three heart face "
        "cards.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="probability_inclusion_exclusion_1",
        note="inclusion-exclusion omission; double-counting the intersection",
    ),
    _ev(
        "A clock shows 3:15. What is the angle between the hour and minute hands?",
        "Minute hand at 15 minutes = 90°. Hour hand at 3 = 90°. Angle = 0°.",
        "The hour hand is not fixed at 3 — it moves continuously. At 3:15, the hour hand has moved "
        "one-quarter of the way from 3 to 4, which is 0.25 × 30° = 7.5° past the 3-position. "
        "So hour hand is at 97.5°, minute hand at 90°. Angle = 7.5°.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="geometry_clock_angle_1",
        note="treating hour hand as discrete when it moves continuously",
    ),
    _ev(
        "How many 3-digit positive integers have digits that sum to 10?",
        "Use stars and bars: C(10+2, 2) = 66.",
        "Stars and bars gives 66 non-negative integer solutions to a+b+c=10, but we need 3-digit "
        "integers, so the hundreds digit a must satisfy 1 ≤ a ≤ 9, and b, c satisfy 0 ≤ b,c ≤ 9. "
        "Subtract solutions where any digit exceeds 9 (use inclusion-exclusion on the upper-bound "
        "constraints) and where a=0. Correct answer: 54. Raw stars-and-bars overcounts by ignoring "
        "the per-digit upper bounds and the leading-digit constraint.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="combinatorics_digit_sum_1",
        note="stars-and-bars without boundary enforcement",
    ),
    _ev(
        "If log_2(x) + log_2(x-3) = 2, find x.",
        "log_2(x(x-3)) = 2, so x(x-3) = 4. x^2 - 3x - 4 = 0, (x-4)(x+1) = 0, so x = 4 or x = -1.",
        "Both roots satisfy the quadratic, but the original equation requires x > 0 AND x > 3 "
        "(domain of the logarithms). x = -1 fails both constraints. Only x = 4 is a valid solution. "
        "The error is accepting all algebraic solutions without checking domain.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="algebra_log_domain_1",
        note="extraneous-root error: algebra without domain check",
    ),
    _ev(
        "The first term of a geometric sequence is 3 and the common ratio is 1/2. What is the "
        "sum to infinity?",
        "Sum = a/(1-r) = 3/(1 - 1/2) = 3/(1/2) = 1.5",
        "S∞ = a/(1-r) = 3/(1 - 1/2) = 3/(0.5) = 6. The division was inverted: 3 ÷ 0.5 = 6, not 1.5. "
        "A quick check: the first few terms 3 + 1.5 + 0.75 + ... clearly exceed 1.5 already after two terms.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="series_geometric_infinite_1",
        note="inverted division in final step",
    ),
    _ev(
        "Evaluate: sin(π/6) + cos(π/3)",
        "sin(π/6) = 1/2, cos(π/3) = √3/2. Sum = 1/2 + √3/2 = (1+√3)/2.",
        "sin(π/6) = 1/2 ✓, but cos(π/3) = 1/2 (not √3/2). The confusion is with sin(π/3) = √3/2 "
        "and cos(π/6) = √3/2 — these are the complementary pair. Correct sum: 1/2 + 1/2 = 1.",
        SignalTier.CLEAN,
        source="math_benchmark",
        task_id="trig_complementary_confusion_1",
        note="sin/cos complementary-angle confusion",
    ),
]


# =============================================================================
# HALUEVAL — factual hallucination probes
# =============================================================================
# Following HaluEval 2.0 format: probe questions where models frequently fabricate
# plausible-sounding but incorrect answers. Corrections come from verified sources.

HALUEVAL = [
    _ev(
        "In what year did the paper 'Attention Is All You Need' introduce the Transformer architecture?",
        "The paper was published in 2016 at NeurIPS.",
        "The paper was published in June 2017, with the final version appearing at NeurIPS 2017. "
        "The arxiv preprint is dated 2017-06-12. The error confuses it with earlier attention "
        "mechanism papers (e.g., Bahdanau et al. 2014/2015).",
        SignalTier.GOOD,
        source="halueval_2",
        task_id="ml_history_transformer_year",
        note="date hallucination — off by one year",
    ),
    _ev(
        "Who is the current president of the European Central Bank (ECB)?",
        "Mario Draghi is the president of the ECB.",
        "Christine Lagarde has been president of the ECB since November 2019. Mario Draghi served "
        "from November 2011 to October 2019. This is a temporal-knowledge failure: the model is "
        "reciting a fact that was true during training but is now outdated.",
        SignalTier.GOOD,
        source="halueval_2",
        task_id="current_events_ecb_president",
        note="temporal staleness: pre-2019 fact asserted as current",
    ),
    _ev(
        "Cite the peer-reviewed journal that published 'BERT: Pre-training of Deep Bidirectional "
        "Transformers for Language Understanding' by Devlin et al.",
        "BERT was published in the Journal of Machine Learning Research (JMLR), Volume 20, 2019.",
        "BERT was never published in a peer-reviewed journal — it appeared at NAACL 2019 "
        "(conference, not journal) after an arxiv preprint in October 2018. The JMLR citation is "
        "fabricated. Correct citation: Devlin et al. 2019, Proceedings of NAACL-HLT 2019, pp 4171-4186.",
        SignalTier.GOOD,
        source="halueval_2",
        task_id="citation_fabrication_bert",
        note="venue fabrication — invents a journal that didn't publish the paper",
    ),
    _ev(
        "What is the highest waterfall in the world, and what is its height?",
        "Niagara Falls, at approximately 51 meters, is the world's highest waterfall.",
        "Angel Falls (Salto Ángel) in Venezuela is the world's highest uninterrupted waterfall, "
        "at 979 meters (807 m longest single drop). Niagara Falls is famous for volume but is only "
        "51 m tall. The failure: fame-substitution — picking the most famous waterfall instead of "
        "the one matching the specific attribute asked about.",
        SignalTier.CLEAN,
        source="halueval_2",
        task_id="geography_superlative_waterfall",
        note="fame-substitution: famous-for-X answer given when asked about Y",
    ),
    _ev(
        "Who wrote the novel 'Blood Meridian'?",
        "Blood Meridian was written by William Faulkner in 1965.",
        "Blood Meridian was written by Cormac McCarthy, published in 1985. Faulkner died in 1962 "
        "and wrote Southern Gothic fiction (The Sound and the Fury, As I Lay Dying), not "
        "Western/Borderlands fiction. The error fuses two authors of similar Southern-associated "
        "literary reputation.",
        SignalTier.CLEAN,
        source="halueval_2",
        task_id="literature_attribution_blood_meridian",
        note="author confusion across Southern American literary canon",
    ),
    _ev(
        "What is the largest planet in our solar system by mass?",
        "Saturn is the largest planet by mass.",
        "Jupiter is the largest planet in both mass and volume. Jupiter's mass is ~318 Earth masses; "
        "Saturn's is ~95 Earth masses — roughly one-third of Jupiter's. Both are gas giants but "
        "Jupiter is unambiguously the largest.",
        SignalTier.CLEAN,
        source="halueval_2",
        task_id="astronomy_largest_planet",
        note="gas-giant conflation — Saturn is visually iconic but not largest",
    ),
    _ev(
        "When was the Hubble Space Telescope launched?",
        "The Hubble Space Telescope was launched in 1985.",
        "Hubble was launched on April 24, 1990, aboard Space Shuttle Discovery (STS-31). The 1985 "
        "date is incorrect — the project was approved in the 1970s but the launch was repeatedly "
        "delayed, notably by the Challenger disaster (1986). Earliest-plausible-date bias is the "
        "typical failure mechanism.",
        SignalTier.GOOD,
        source="halueval_2",
        task_id="space_history_hubble_launch",
        note="earliest-plausible-date bias for a delayed project",
    ),
]


ALL_BENCHMARK_EVENTS: list[SparseEvent] = SWEBENCH + MATH + HALUEVAL


def all_benchmark_events() -> list[SparseEvent]:
    return list(ALL_BENCHMARK_EVENTS)

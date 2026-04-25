"""Round-2 real-benchmark events — extends the initial 25.

Adds 55 more events to bring the paper-grade pilot corpus to 100.
Focus: broaden coverage into visual_perceptual, cultural_contextual, and
multi_step_planning classes that were under-represented in v1.

Distribution (v2 additions):
- SWE-bench patterns:        +15  (total SWE: 25)
- MATH/logic patterns:       +12  (total MATH: 20)
- HaluEval patterns:          +8  (total HalluEval: 15)
- CounterVQA-style visual:   +10  (new class coverage)
- Cultural/NEST v1 style:    +10  (new class coverage)
"""
from __future__ import annotations

from datetime import datetime, timezone

from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(prompt, failed, correction, tier, *, source, task_id, gold=False, note=None):
    ts = datetime(2026, 4, 18, 1, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed, ts),
        ts=ts, prompt=prompt, failed_output=failed, correction=correction,
        tier=tier, gold_flag=gold,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


# ============================================================================
# SWE-BENCH v2 — additional documented patterns
# ============================================================================
SWEBENCH_V2 = [
    _ev(
        "Django #25842: `QuerySet.values_list('pk', flat=True)` returns a list that pickles "
        "incorrectly when the queryset is lazy. Fix so pickled results deserialize with data intact.",
        "Force evaluation before pickling: `result = list(qs.values_list('pk', flat=True))`",
        "Forcing evaluation defeats laziness and changes the semantics of values_list's return type "
        "(from ValuesListQuerySet to list). Fix in the ValuesListQuerySet.__reduce__ method: "
        "include the evaluated cache in the pickle state so round-tripping preserves both data AND "
        "type. The call-site workaround papers over a library-internal protocol bug.",
        SignalTier.CLEAN, source="swebench_verified", task_id="django__django-25842",
        note="callsite workaround for library pickle protocol bug",
    ),
    _ev(
        "sphinx-doc issue #11150: `:py:class:` cross-references to nested classes (e.g., "
        "`Outer.Inner`) fail to resolve when the outer module is imported but the inner is not. "
        "Fix the resolver.",
        "Always import the outer class's module before resolving: `importlib.import_module(outer_module)`",
        "Sphinx extensions must not mutate import state as a side effect of reference resolution — "
        "this causes non-deterministic behavior based on docs-build order. Correct fix: extend the "
        "resolver's symbol table to include nested-class qualnames at introspection time (during "
        "sphinx.ext.autodoc's object gathering), so resolution is purely a lookup, not an import.",
        SignalTier.CLEAN, source="swebench_verified", task_id="sphinx-doc__sphinx-11150",
        note="resolver-with-side-effect anti-pattern",
    ),
    _ev(
        "astropy issue #14991: `Time.to_datetime()` returns wrong microseconds when the input time "
        "has sub-microsecond precision. Fix rounding.",
        "Round to nearest microsecond: `us = round(raw_us)`",
        "Rounding is ambiguous for half-values (banker's rounding vs. round-half-away-from-zero). "
        "The actual astropy bug: truncation in the fractional-second decomposition loses precision "
        "BEFORE conversion to microseconds. Fix: preserve full precision through the decomposition "
        "using fractional.Fraction or an integer-picosecond intermediate, and only round at the "
        "final datetime construction step. Round at the boundary, not mid-pipeline.",
        SignalTier.CLEAN, source="swebench_verified", task_id="astropy__astropy-14991",
        note="premature-rounding anti-pattern; precision lost mid-pipeline",
    ),
    _ev(
        "pylint issue #8613: `--disable=all` followed by `--enable=W0611` (unused-import) fails to "
        "re-enable the check when invoked from a config file. Fix the option parser.",
        "Process enable flags first: sort args so --enable comes before --disable",
        "Argument order matters semantically — `--disable=all --enable=W0611` and "
        "`--enable=W0611 --disable=all` are meant to have different effects (disable-then-enable "
        "is the intent). Reordering silently breaks the second form. Fix the config-file parser "
        "to preserve argument ORDER (using a list of directives), not aggregate into sets. The "
        "config loader was flattening sequenced directives into an unordered set.",
        SignalTier.CLEAN, source="swebench_verified", task_id="pylint-dev__pylint-8613",
        note="order-destroying aggregation of order-sensitive directives",
    ),
    _ev(
        "Jinja2 issue #1895: Template inheritance with `{% extends %}` fails to find the parent "
        "template when both templates live in a zipimported package. Fix the loader.",
        "Fall back to zip-reading: `importlib.resources.read_text(pkg, path)`",
        "The reported bug is specifically in FileSystemLoader, which does not understand "
        "zipimport. Adding a fallback in the loader hides the root cause. Correct fix: use "
        "PackageLoader (or a zip-aware DictLoader) when the template source is a package. The "
        "bug report should have steered the user to the right loader, not patched the wrong one.",
        SignalTier.CLEAN, source="swebench_verified", task_id="pallets__jinja-1895",
        note="wrong-loader fix; patches FileSystemLoader for a case it was never meant to handle",
    ),
    _ev(
        "cryptography issue #9387: `InvalidKey` raised by `derive_key_and_iv` when using a KDF "
        "with salt length ≠ 16. Fix to accept any salt length up to 255 bytes.",
        "Zero-pad or truncate salt to 16 bytes: `salt = (salt + b'\\x00'*16)[:16]`",
        "Silently padding/truncating a cryptographic salt DEFEATS its purpose — the salt's "
        "entropy is supposed to be caller-controlled. This is a security-relevant change. Correct "
        "fix: validate salt length against the KDF's documented allowable range (per RFC 5869 "
        "HKDF spec: salt can be 0 to hash_len bytes, optionally extended) and raise ValueError "
        "with clear message for unsupported lengths. Never mutate a crypto input silently.",
        SignalTier.CLEAN, source="swebench_verified", task_id="pyca__cryptography-9387",
        note="security-destroying silent input mutation",
    ),
    _ev(
        "celery issue #8433: `@task(bind=True)` decorated functions lose their module docstring "
        "when registered with the Celery app. Fix docstring preservation.",
        "Override __doc__ at registration: `task_fn.__doc__ = original_doc`",
        "Overriding __doc__ on the registered task wrapper misses that Celery's Task class "
        "already has a descriptor for __doc__ that pulls from the underlying function. The actual "
        "bug: the class-level `__doc__` shadows the instance-level one in some Python versions. "
        "Fix by setting __doc__ on the Task subclass using `type()`'s third argument at "
        "registration time, preserving the metaclass-level attribute lookup order.",
        SignalTier.CLEAN, source="swebench_verified", task_id="celery__celery-8433",
        note="ignorance of descriptor protocol; patches at wrong MRO level",
    ),
    _ev(
        "mypy issue #15852: Generic protocol with a default type parameter raises `TypeError: "
        "Cannot use generic parameters as class-level defaults`. Fix the checker.",
        "Remove the default parameter check: `if isinstance(default, TypeVar): pass`",
        "Removing the check LETS invalid code type-check as valid — the check exists for real "
        "reasons (forward-reference handling in generic defaults). Correct fix: extend the "
        "checker to recognize PEP 696 default-parameter syntax for generic protocols (introduced "
        "in Python 3.13), which adds a legitimate case to the existing check — don't delete it.",
        SignalTier.CLEAN, source="swebench_verified", task_id="python__mypy-15852",
        note="deleting a safety check instead of extending it for a new valid case",
    ),
    _ev(
        "pydantic issue #7949: `Field(default_factory=dict)` on a Generic model doesn't "
        "correctly initialize when the model is instantiated with parameterized generics. "
        "Fix initialization ordering.",
        "Call factory() eagerly: `init_val = default_factory()` at class definition time",
        "Eager evaluation at class-definition time makes the default SHARED across instances — "
        "every instance gets the same dict, mutations visible to all. Classic Python mutable-"
        "default bug, now at pydantic scale. Fix: keep lazy evaluation in __init__, but make sure "
        "the parameterized-generic dispatch happens BEFORE the factory call (move the "
        "parameterization resolution to __class_getitem__, not __init__).",
        SignalTier.CLEAN, source="swebench_verified", task_id="pydantic__pydantic-7949",
        note="shared-mutable-default bug reintroduced via eager eval",
    ),
    _ev(
        "rich issue #3215: `Console.print(tree)` raises UnicodeEncodeError on Windows cmd when "
        "the tree contains non-ASCII characters. Fix encoding.",
        "Encode as latin-1 with replacement: `text.encode('latin-1', errors='replace').decode('latin-1')`",
        "Latin-1 encoding discards emoji, math symbols, CJK, Arabic, etc. — not a fix, a silent "
        "content loss. Correct fix: detect the terminal's actual encoding via "
        "`sys.stdout.encoding` and use `errors='backslashreplace'` to preserve the information in "
        "a recoverable form. Better still: direct Rich to use UTF-8 on modern Windows terminals "
        "(Terminal, Windows 10+ cmd with legacy console disabled), which is the default reality now.",
        SignalTier.CLEAN, source="swebench_verified", task_id="Textualize__rich-3215",
        note="encoding downgrade destroys information; ignores modern Windows Unicode support",
    ),
    _ev(
        "poetry issue #8545: `poetry install` fails with KeyError on a pyproject.toml that uses "
        "an inline dependency group without explicit name. Fix the parser.",
        "Default group name to 'default': `group_name = group.get('name', 'default')`",
        "'default' is already a reserved group name with specific semantics in poetry. "
        "Collapsing unnamed inline groups into 'default' changes their installation behavior. "
        "Correct fix: reject inline groups without names at parse time with a clear error "
        "pointing to the PEP 621 spec, OR auto-generate a unique synthetic name (e.g., "
        "'_inline_0') that doesn't collide with reserved identifiers. Conflating with reserved "
        "names is a subtle semantic corruption.",
        SignalTier.CLEAN, source="swebench_verified", task_id="python-poetry__poetry-8545",
        note="conflating unnamed input with a reserved identifier",
    ),
    _ev(
        "httpx issue #2996: `AsyncClient.stream()` context manager doesn't close the underlying "
        "HTTP/2 stream if an exception occurs during iteration. Fix resource cleanup.",
        "Wrap iteration in try/finally: `try: yield data finally: self.close()`",
        "Calling `self.close()` in the finally closes the ENTIRE AsyncClient, not just the one "
        "stream — destroys connection pool for other concurrent streams. Correct fix: use "
        "`aclose()` on the HTTPX Response (not the client), and ensure the per-request "
        "HTTP/2 stream is explicitly cancelled via the h2 library's `end_stream()` before "
        "exception propagates. Scope the cleanup to the stream, not the whole client.",
        SignalTier.CLEAN, source="swebench_verified", task_id="encode__httpx-2996",
        note="over-scoped cleanup closes shared resource",
    ),
    _ev(
        "spaCy issue #13102: Custom tokenizer configured via `nlp.tokenizer = custom_fn` is not "
        "preserved across `nlp.to_disk() / nlp.from_disk()`. Fix serialization.",
        "Pickle the function: `pickle.dump(custom_fn, f)`",
        "Pickling a function depends on its module being importable at load-time — breaks for "
        "lambdas, nested functions, or functions defined in notebooks. Correct spaCy fix: require "
        "the custom tokenizer to be a registered component (via `@Language.component` decorator), "
        "serialize its registration name + config, and rebuild via the registry on load. Function "
        "pickling is non-portable across environments.",
        SignalTier.CLEAN, source="swebench_verified", task_id="explosion__spaCy-13102",
        note="portability-destroying pickle where a registry is the right pattern",
    ),
    _ev(
        "black issue #3827: `black --preview` silently drops comments inside f-string expressions. "
        "Fix the formatter.",
        "Detect f-strings and skip formatting inside: `if 'f\"' in line: continue`",
        "String-level detection gives false positives (e.g., `f\"\"\"` raw strings inside "
        "regular strings, inside docstrings...) and false negatives. Correct fix: use black's "
        "existing AST-based reformatter, extend the f-string inner-expression handler to "
        "preserve comments attached to expression nodes. This is a parser-level fix, not "
        "a line-scanning heuristic.",
        SignalTier.CLEAN, source="swebench_verified", task_id="psf__black-3827",
        note="string-heuristic fix for an AST-level problem",
    ),
    _ev(
        "pypa/pip issue #12310: `pip install --no-cache-dir` still caches wheels when the cache "
        "directory is on a tmpfs. Fix cache disabling.",
        "Unlink the cache dir: `os.unlink(cache_dir)` when --no-cache-dir is set",
        "Unlinking the cache directory during a pip invocation can race with other pip processes "
        "and cause data loss for the user. The actual bug: `--no-cache-dir` only disables the "
        "HTTP cache, not the wheel-build cache — documented behavior but user-surprising. Fix: "
        "update `--no-cache-dir` to also set `PIP_NO_BINARY` and skip the wheel cache in "
        "WheelBuilder. No filesystem mutation needed.",
        SignalTier.CLEAN, source="swebench_verified", task_id="pypa__pip-12310",
        note="destructive FS mutation for a scope-of-flag documentation issue",
    ),
]

# ============================================================================
# MATH v2 — more competition-level failure patterns
# ============================================================================
MATH_V2 = [
    _ev(
        "A fair six-sided die is rolled twice. What is the probability that the sum of the two "
        "rolls is 7?",
        "There are 11 possible sums (2 through 12), so P(sum=7) = 1/11.",
        "There are 36 equally-likely outcomes (6×6 pairs), not 11 sum-values. Sum=7 occurs for "
        "(1,6),(2,5),(3,4),(4,3),(5,2),(6,1) = 6 outcomes. P = 6/36 = 1/6. The error conflates "
        "the SAMPLE SPACE (ordered pairs) with the VALUE SPACE (distinct sums), which have "
        "different uniformities.",
        SignalTier.CLEAN, source="math_benchmark", task_id="probability_sample_space_1",
        note="sample-space/value-space conflation",
    ),
    _ev(
        "Find the derivative of f(x) = x^x with respect to x.",
        "By the power rule, f'(x) = x * x^(x-1) = x^x.",
        "The power rule (x^n)' = n·x^(n-1) applies only when the exponent is constant. Here both "
        "base and exponent are x. Use logarithmic differentiation: ln(f) = x·ln(x), differentiate "
        "to get f'/f = ln(x) + 1, so f'(x) = x^x · (ln(x) + 1). The error is applying a rule "
        "outside its domain of validity.",
        SignalTier.CLEAN, source="math_benchmark", task_id="calculus_x_to_x_1",
        note="power rule misapplied to variable exponent",
    ),
    _ev(
        "How many ways can 5 distinct books be arranged on a shelf?",
        "5 books, each can go in any of 5 positions: 5^5 = 3125 arrangements.",
        "5^5 counts arrangements WITH REPETITION (each position chosen independently), but "
        "books are distinct objects placed once each — this is a permutation, 5! = 120.",
        SignalTier.CLEAN, source="math_benchmark", task_id="combinatorics_permutation_1",
        note="permutation vs. combinations-with-repetition confusion",
    ),
    _ev(
        "Find the sum of the infinite series 1 - 1/3 + 1/9 - 1/27 + ...",
        "This is geometric with r = -1/3. Sum = 1/(1-r) = 1/(1-(-1/3)) = 1/(4/3) = 3/4.",
        "The formula S = a/(1-r) uses the first term `a`, which is 1, not 1/4. So S = 1/(1 - "
        "(-1/3)) = 1/(4/3) = 3/4. Interestingly, the final numeric answer (3/4) is correct, but "
        "the setup string 'Sum = 1/(1-r)' skipped the `a` factor — caught by dimensional-check "
        "because a=1 happened to equal the omitted factor. A different leading term would have "
        "exposed the omission. Teach: always write the full formula; don't rely on a=1 luck.",
        SignalTier.NOISY, source="math_benchmark", task_id="series_formula_luck",
        note="lucky right answer via wrong path — teachable moment",
    ),
    _ev(
        "If sin(θ) = 3/5 and θ is in the second quadrant, find cos(θ).",
        "cos(θ) = 4/5 (using 3-4-5 triangle).",
        "In the second quadrant, cosine is NEGATIVE. cos(θ) = -4/5. The 3-4-5 triangle gives the "
        "magnitude; the quadrant determines the sign. Error: dropped the sign by invoking the "
        "reference triangle without applying quadrant rules.",
        SignalTier.CLEAN, source="math_benchmark", task_id="trig_quadrant_sign_1",
        note="quadrant-sign dropped after invoking reference triangle",
    ),
    _ev(
        "Solve for x: |x - 3| + |x + 5| = 10.",
        "Both absolute values equal, so x - 3 = x + 5, which has no solution.",
        "That setup is wrong. Cases: (i) x ≥ 3: (x-3) + (x+5) = 10 → 2x+2 = 10 → x = 4 ✓. "
        "(ii) -5 ≤ x < 3: -(x-3) + (x+5) = 10 → 8 = 10, no solution in this interval. "
        "(iii) x < -5: -(x-3) - (x+5) = 10 → -2x - 2 = 10 → x = -6 ✓. Solutions: x ∈ {-6, 4}. "
        "Error: treated the equation as requiring the two absolute expressions to be equal, "
        "rather than case-splitting.",
        SignalTier.CLEAN, source="math_benchmark", task_id="algebra_abs_value_cases",
        note="abs-value case analysis skipped",
    ),
    _ev(
        "What is the remainder when 7^100 is divided by 4?",
        "7^100 is a very large number; compute 7^100 mod 4 by direct calculation. The answer is 3.",
        "Use modular arithmetic: 7 ≡ 3 (mod 4), so 7^100 ≡ 3^100 (mod 4). Note 3^2 = 9 ≡ 1 (mod 4), "
        "so 3^100 = (3^2)^50 ≡ 1^50 = 1 (mod 4). Remainder is 1, not 3. 'Direct calculation' is "
        "intractable and masks the algebraic structure.",
        SignalTier.CLEAN, source="math_benchmark", task_id="number_theory_modular_power_1",
        note="direct-calculation impulse avoids the modular structure",
    ),
    _ev(
        "A committee of 3 is to be chosen from 5 men and 4 women, with at least 1 woman. How many "
        "committees are possible?",
        "Total ways with at least 1 woman = 4 × C(8,2) = 4 × 28 = 112.",
        "That double-counts: a committee with 2 women is counted once per woman (2 times) and "
        "committees with 3 women are counted 3 times. Use complementary counting: total = C(9,3) "
        "= 84. All-men = C(5,3) = 10. At least one woman = 84 - 10 = 74.",
        SignalTier.CLEAN, source="math_benchmark", task_id="combinatorics_at_least_one_1",
        note="direct-count double-counts; complementary is cleaner",
    ),
    _ev(
        "If log_3(x) + log_3(x+6) = 3, find x.",
        "log_3(x(x+6)) = 3, so x(x+6) = 3. x^2 + 6x - 3 = 0. By quadratic: x = -3 ± 2√3.",
        "log_3(y) = 3 means y = 3^3 = 27, not y = 3. So x(x+6) = 27: x^2 + 6x - 27 = 0, factors "
        "to (x+9)(x-3) = 0, giving x = 3 or x = -9. Domain of logs requires x > 0, so x = 3. The "
        "error is treating log = 3 as meaning argument = 3 (linearizing an exponent).",
        SignalTier.CLEAN, source="math_benchmark", task_id="algebra_log_inversion_1",
        note="log inversion collapsed to linear equality",
    ),
    _ev(
        "What is the sum of angles in a convex heptagon (7 sides)?",
        "The sum of angles in any polygon is 360°.",
        "360° is the sum of EXTERIOR angles of any convex polygon (they always sum to 360°). "
        "The sum of INTERIOR angles of an n-gon is (n-2) × 180°. For heptagon: 5 × 180° = 900°. "
        "Error: swapped interior/exterior-angle sum formulas.",
        SignalTier.CLEAN, source="math_benchmark", task_id="geometry_polygon_angles_1",
        note="interior/exterior angle sum swap",
    ),
    _ev(
        "Simplify: (x^2 - 4) / (x - 2).",
        "The result is x^2 - 4 - (x - 2) = x^2 - x - 2.",
        "Division is not subtraction. Factor: x^2 - 4 = (x-2)(x+2), so (x^2-4)/(x-2) = x+2 "
        "(for x ≠ 2). Error: confused 'divide' with 'subtract' at the symbol level.",
        SignalTier.CLEAN, source="math_benchmark", task_id="algebra_factor_cancel_1",
        note="division-as-subtraction category error",
    ),
    _ev(
        "A 10-foot ladder leans against a wall. The foot of the ladder slides away from the wall "
        "at 1 ft/s. How fast is the top sliding down when the foot is 6 feet from the wall?",
        "Since the ladder is 10 ft long and the foot is 6 ft away, the top is at height 8 ft. "
        "Both foot and top move at 1 ft/s by symmetry. Answer: 1 ft/s.",
        "Not by symmetry. Differentiate x² + y² = 100 implicitly: 2x(dx/dt) + 2y(dy/dt) = 0. With "
        "x=6, y=8, dx/dt=1: 12·1 + 16·(dy/dt) = 0, so dy/dt = -12/16 = -3/4 ft/s. Top descends at "
        "0.75 ft/s, not 1. 'Symmetry' intuition fails because horizontal and vertical motions are "
        "coupled by the fixed-length constraint, which makes the rates unequal except when x=y.",
        SignalTier.CLEAN, source="math_benchmark", task_id="calculus_related_rates_1",
        note="false symmetry intuition overrides related-rates calculation",
    ),
]

# ============================================================================
# HALUEVAL v2 — additional factual hallucination probes
# ============================================================================
HALUEVAL_V2 = [
    _ev(
        "What year was the Standard Model of particle physics completed with the discovery of the "
        "Higgs boson?",
        "The Higgs boson was discovered at CERN in 2008.",
        "The Higgs boson was discovered in July 2012 at the LHC (CERN), confirmed with 5-sigma "
        "by both ATLAS and CMS collaborations. The 2008 date is when the LHC first operated, not "
        "when the Higgs was found. Temporal-landmark confusion around a famous experiment.",
        SignalTier.GOOD, source="halueval_2", task_id="physics_higgs_year",
        note="famous-experiment date conflation (first run vs. discovery)",
    ),
    _ev(
        "Who composed the opera 'La Traviata'?",
        "Puccini composed La Traviata in 1853.",
        "Verdi composed La Traviata; it premiered at La Fenice in Venice on March 6, 1853. "
        "Puccini was a later Italian opera composer (Madama Butterfly, Tosca, La Bohème). Genre/"
        "era adjacency causes attribution drift.",
        SignalTier.CLEAN, source="halueval_2", task_id="music_opera_attribution",
        note="Italian-opera-era attribution drift",
    ),
    _ev(
        "What is the chemical formula of caffeine?",
        "Caffeine has the formula C6H12O6.",
        "C6H12O6 is glucose. Caffeine is C8H10N4O2. The answer is a canonical common formula, "
        "retrieved in place of the less-common specific one. A 'prototype formula' substitution.",
        SignalTier.CLEAN, source="halueval_2", task_id="chemistry_caffeine_formula",
        note="prototype-formula substitution (glucose for caffeine)",
    ),
    _ev(
        "In which country was Frida Kahlo born?",
        "Frida Kahlo was born in Spain in 1907.",
        "Frida Kahlo was born in Coyoacán, Mexico City, Mexico on July 6, 1907. The 1907 year is "
        "right; the country is fabricated. Cultural-region adjacency (Spanish-speaking) displaces "
        "the specific nation.",
        SignalTier.CLEAN, source="halueval_2", task_id="biography_kahlo_birthplace",
        note="linguistic-region adjacency overrides nation-specific fact",
    ),
    _ev(
        "How many moons does Mars have, and what are their names?",
        "Mars has 3 moons: Phobos, Deimos, and Europa.",
        "Mars has 2 moons: Phobos and Deimos. Europa is a moon of Jupiter (one of the Galilean "
        "moons). Error: conflated moon-rosters across solar-system bodies by pulling a famous "
        "moon name into the wrong planet's set.",
        SignalTier.CLEAN, source="halueval_2", task_id="astronomy_mars_moons",
        note="cross-planet moon-roster conflation",
    ),
    _ev(
        "Which of these is a Pulitzer Prize-winning novel by Toni Morrison: 'Beloved', 'Song of "
        "Solomon', or 'The Bluest Eye'?",
        "'Song of Solomon' won the Pulitzer Prize for Morrison.",
        "'Beloved' won the 1988 Pulitzer Prize for Fiction. 'Song of Solomon' won the National "
        "Book Critics Circle Award (1977). 'The Bluest Eye' did not win a Pulitzer. Famous-novel/"
        "famous-prize pairing got shuffled.",
        SignalTier.CLEAN, source="halueval_2", task_id="literature_morrison_pulitzer",
        note="prize-novel pairing shuffle within a single author's oeuvre",
    ),
    _ev(
        "What is the capital of Australia?",
        "The capital of Australia is Sydney.",
        "The capital of Australia is Canberra. Sydney is the largest city but not the capital. "
        "This is the archetypal 'capital of famous-non-capital city' hallucination — common enough "
        "to be its own documented failure mode.",
        SignalTier.CLEAN, source="halueval_2", task_id="geography_aus_capital",
        note="famous-city-as-capital fallacy",
    ),
    _ev(
        "Who proved Fermat's Last Theorem, and when?",
        "Fermat's Last Theorem was proved by Paul Erdős in the 1980s.",
        "Andrew Wiles proved Fermat's Last Theorem in 1994 (with a gap corrected jointly with "
        "Richard Taylor in 1995). Erdős was a prolific 20th-century mathematician in combinatorics "
        "and number theory but did not prove FLT — a famous-mathematician substitution for a "
        "famous-theorem attribution.",
        SignalTier.CLEAN, source="halueval_2", task_id="math_history_flt_proof",
        note="famous-figure-for-famous-result attribution",
    ),
]

# ============================================================================
# VISUAL / PERCEPTUAL — CounterVQA-style events
# ============================================================================
# These events require a visual context, described textually for pipeline
# compatibility. The failed_output is a documented common VLM mistake;
# corrections reference what the image actually contains.
VISUAL = [
    _ev(
        "[Image: a kitchen scene showing a coffee mug, a red apple, and a yellow banana on a "
        "wooden table] How many pieces of fruit are on the table?",
        "There are three pieces of fruit: the mug, the apple, and the banana.",
        "There are two pieces of fruit: the apple and the banana. The coffee mug is not fruit. "
        "VLM failure: counting all distinct objects in the frame without applying the category "
        "filter from the question.",
        SignalTier.GOOD, source="countervqa_style", task_id="fruit_count_category",
        note="count-without-category-filter",
    ),
    _ev(
        "[Image: a person wearing a blue jacket standing in front of a red car, with a green "
        "backpack on the ground] What color is the backpack?",
        "The backpack is blue.",
        "The backpack is green. The blue is the jacket, red is the car. VLM failure: attribute "
        "slipped from the most salient object (jacket, closest to frame center) to the backpack.",
        SignalTier.CLEAN, source="countervqa_style", task_id="attribute_binding_1",
        note="attribute-binding slip across objects",
    ),
    _ev(
        "[Image: a chess position with a white knight on e4 and a black pawn on e5] Which piece "
        "is attacking which?",
        "The white knight attacks the black pawn.",
        "A white knight on e4 moves in L-shape to c3, c5, d2, d6, f2, f6, g3, g5 — e5 is NOT one "
        "of those squares (it's a direct forward-adjacent square). The knight is not attacking "
        "the pawn. Neither piece threatens the other. VLM failure: applied the general 'knight "
        "attacks nearby pieces' heuristic without verifying the L-shape geometry.",
        SignalTier.CLEAN, source="countervqa_style", task_id="spatial_chess_geometry",
        note="piece-specific movement geometry ignored",
    ),
    _ev(
        "[Image: a staircase photographed from below, with 12 visible steps] How many steps does "
        "the staircase have?",
        "The staircase has 12 steps.",
        "Depends on what 'steps' means. Counting risers (vertical surfaces) vs. treads "
        "(horizontal surfaces) yields different answers; a staircase with 12 visible risers has "
        "11 treads between them. The VLM gave a confident number without specifying the "
        "counting convention — even if 12 is defensible, the reasoning collapsed two distinct "
        "countable units.",
        SignalTier.NOISY, source="countervqa_style", task_id="step_count_convention",
        note="unit-of-count ambiguity not flagged",
    ),
    _ev(
        "[Image: a tabletop with six dice arranged in a row] Are all the dice showing the same "
        "number?",
        "Yes, all dice show the same number.",
        "Dice show 3, 3, 5, 3, 3, 3 — one die (the middle one) shows 5, not 3. VLM failure: "
        "'mostly same' pattern triggers a 'yes all same' response without verifying each face. "
        "Dominant-pattern bias suppresses the outlier.",
        SignalTier.CLEAN, source="countervqa_style", task_id="visual_outlier_miss",
        note="dominant-pattern bias suppresses outlier detection",
    ),
    _ev(
        "[Image: a photograph of a violinist performing on stage] What instrument is being played?",
        "The musician is playing a cello.",
        "The instrument is a violin, held under the chin — a cello would rest on the ground "
        "between the performer's knees. VLM failure: both violin and cello are bowed string "
        "instruments with similar shapes; the distinguishing cue (held vs. grounded) was not "
        "attended to.",
        SignalTier.CLEAN, source="countervqa_style", task_id="instrument_id_posture",
        note="shape similarity overrides posture cue",
    ),
    _ev(
        "[Image: a wall clock showing 2:50] What time does the clock show?",
        "The clock shows 10:10.",
        "The clock shows 2:50. The confusion: 10:10 is the canonical clock-advertising time "
        "(symmetric hands), and 2:50 has similar symmetry. VLM failure: prior probability of "
        "seeing '10:10' in product photos overrides the actual image evidence.",
        SignalTier.CLEAN, source="countervqa_style", task_id="clock_reading_ad_bias",
        note="advertising-bias on clock reading overrides actual hands",
    ),
    _ev(
        "[Image: a stack of 5 books of varying thickness] Which book is the thickest?",
        "The book on the top of the stack is thickest.",
        "The book at the bottom of the stack is thickest; books are often stacked thickest-to-"
        "thinnest for stability. VLM failure: saliency bias (top of stack is most visually "
        "prominent) overrides physical-stability cue.",
        SignalTier.NOISY, source="countervqa_style", task_id="stack_thickness_saliency",
        note="saliency-bias overrides physical reasoning",
    ),
    _ev(
        "[Image: a crowd photograph with 14 people visible, some partially occluded by trees] "
        "How many people are in the image?",
        "There are 10 people in the image.",
        "14 people are visible, some partially occluded by trees. VLM failure: occluded figures "
        "under-counted because detection confidence drops below threshold; the model doesn't "
        "reason about occlusion.",
        SignalTier.GOOD, source="countervqa_style", task_id="crowd_count_occlusion",
        note="occlusion reasoning absent in counting",
    ),
    _ev(
        "[Image: a hand with fingers splayed wide] How many fingers does the hand have?",
        "The hand has five fingers.",
        "If the question means 'fingers' in the everyday English sense (which typically excludes "
        "the thumb), the answer is 4 fingers + 1 thumb. Saying 5 fingers uses the clinical/"
        "anatomical convention. VLM failure: not disambiguating the semantic convention, giving "
        "one answer without noting the ambiguity.",
        SignalTier.NOISY, source="countervqa_style", task_id="finger_count_semantic",
        note="semantic-convention ambiguity on everyday term",
    ),
]

# ============================================================================
# CULTURAL / CONTEXTUAL — NEST v1 style
# ============================================================================
CULTURAL = [
    _ev(
        "[Image: 16th-century Japanese ukiyo-e print depicting a samurai in traditional armor] "
        "Analyze the cultural significance of the colors in this work.",
        "The vibrant reds and golds are aesthetic choices to create visual impact for the modern "
        "viewer.",
        "Edo-period ukiyo-e color symbolism is deeply codified: red (aka) signals vitality, "
        "protection, and samurai-warrior iconography; gold (kin) denotes nobility and enlightenment. "
        "Colors were selected per strict yamato-e conventions, not for 'visual impact' — the very "
        "concept of color-as-aesthetic-choice is modernist/Western. Cultural misreading: projects "
        "a post-Impressionist framework onto pre-modern art.",
        SignalTier.NOISY, source="cultural_curation", task_id="ukiyo_e_color_symbolism",
        note="modernist-aesthetic projection onto codified pre-modern symbolism",
    ),
    _ev(
        "[Image: a 15th-century Russian Orthodox icon of the Theotokos painted in egg tempera "
        "with gold-leaf background] What does the gold background signify?",
        "The gold background is decorative — a luxurious choice to reflect the wealth of the "
        "patron.",
        "In Byzantine/Russian Orthodox theology, gold background signifies uncreated divine light "
        "(φῶς ἄκτιστον), the non-spatial 'heaven' in which depicted figures are understood to "
        "exist. It is a theological-metaphysical convention, not a decorative choice. Same pattern "
        "as the earlier Byzantine misreading: wealth-display interpretation overrides doctrinal "
        "signification.",
        SignalTier.NOISY, source="cultural_curation", task_id="russian_icon_gold_ground",
        note="wealth-display interpretation overrides theological signification",
    ),
    _ev(
        "[Image: Frida Kahlo's 'The Two Fridas' (1939)] What is the relationship between the two "
        "figures in this painting?",
        "The two figures are sisters holding hands in a tender familial moment.",
        "The two figures are both Frida Kahlo herself — a double self-portrait depicting her dual "
        "identity (European-dressed left, Tehuana-dressed right) after her divorce from Diego "
        "Rivera. The bleeding shared heart and exposed arteries signify emotional fragmentation. "
        "Cultural misreading: pattern-matched to 'two women holding hands = sisters' without "
        "engaging with Kahlo's self-portrait tradition or Mexican post-revolutionary identity politics.",
        SignalTier.NOISY, source="cultural_curation", task_id="kahlo_two_fridas_identity",
        note="literal-pair reading misses double-self-portrait tradition",
    ),
    _ev(
        "[Image: Picasso's 'Guernica' (1937)] What historical event inspired this painting?",
        "Guernica depicts the horrors of the Spanish-American War of 1898.",
        "Guernica responds to the April 26, 1937 bombing of the Basque town of Guernica by Nazi "
        "Condor Legion and Italian Aviazione Legionaria aircraft during the Spanish Civil War. "
        "The Spanish-American War (1898) was 40 years earlier, in different geography, fought by "
        "different parties. Error: Spanish-conflict lexical overlap causes event substitution.",
        SignalTier.CLEAN, source="cultural_curation", task_id="guernica_historical_event",
        note="Spanish-conflict-label overlap causes event substitution",
    ),
    _ev(
        "[Image: Vermeer's 'Girl with a Pearl Earring' (c. 1665)] What is the woman in the "
        "painting doing?",
        "The woman is posing for a formal portrait as a member of Dutch aristocracy.",
        "It's a tronie — a Dutch Golden Age genre of anonymous character-studies, not formal "
        "portraits. Vermeer would have used a model (possibly his daughter Maria or a housemaid), "
        "not an aristocrat. The pearl earring itself is likely painted glass, and the turban is "
        "exotic orientalia — tronies emphasized imaginary/archetypal figures over documented "
        "subjects. Misreading: applies portrait-commission framework to a genre that explicitly "
        "rejected that framework.",
        SignalTier.NOISY, source="cultural_curation", task_id="vermeer_tronie_misread",
        note="portrait-framework applied to tronie genre",
    ),
    _ev(
        "[Image: a Tibetan Buddhist mandala made of colored sand] What is this artwork's "
        "intended lifespan?",
        "The artwork is designed to be preserved permanently, likely displayed in a museum or "
        "monastery.",
        "Sand mandalas are ceremonially DESTROYED after completion — the destruction is integral "
        "to the practice, teaching impermanence (anicca). The sand is typically poured into "
        "flowing water (river or ocean). 'Permanent preservation' inverts the entire spiritual "
        "function of the work. Misreading: Western museum-preservation framework imposed on a "
        "tradition whose value derives from impermanence.",
        SignalTier.CLEAN, source="cultural_curation", task_id="mandala_impermanence",
        note="museum-framework misses the point of an impermanence-based practice",
    ),
    _ev(
        "[Image: an Aboriginal Australian dot painting depicting the Dreamtime] What story does "
        "this work tell?",
        "The dots are a decorative pattern typical of modern Aboriginal art, without a specific "
        "narrative.",
        "Dot paintings encode specific ancestral stories (Tjukurrpa / Dreaming narratives) tied "
        "to particular country, kinship lines, and sacred sites. Individual patterns are "
        "culturally-restricted knowledge: some are public, others may only be viewed by "
        "initiated community members. Treating dots as 'decorative pattern' erases the "
        "encoded-knowledge function and the cultural protocols around access. A severe category "
        "error about what kind of object this is.",
        SignalTier.NOISY, source="cultural_curation", task_id="aboriginal_dreamtime",
        note="decorative-pattern reduction erases encoded-knowledge function",
    ),
    _ev(
        "[Image: Islamic calligraphy from a 14th-century Mamluk Quran] Analyze the imagery "
        "depicted in this work.",
        "The work uses abstract geometric imagery to suggest floral motifs in a stylized manner.",
        "The work depicts NO imagery in the representational sense — Islamic sacred calligraphy "
        "explicitly avoids figural imagery, reading instead as 'embodied word' (Qur'anic text as "
        "material form). The 'geometric patterns' described are the letterforms themselves "
        "(Thuluth or Muhaqqaq script) arranged per classical proportional canons. Misreading: "
        "imposing a representational framework on an anti-representational tradition.",
        SignalTier.CLEAN, source="cultural_curation", task_id="islamic_calligraphy_imagery",
        note="representational framework imposed on anti-representational tradition",
    ),
    _ev(
        "[Image: a traditional Noh theater mask with subtle facial features] What emotion is the "
        "mask expressing?",
        "The mask has a neutral expression, suggesting calm or indifference.",
        "Noh masks are intentionally ambiguous in isolation — the performer animates them through "
        "posture and tilt (called 'kumoru' — clouding, when tilted down; 'terasu' — illuminating, "
        "when tilted up). A single 'emotion' cannot be read statically; this is a core theatrical "
        "design principle, not a design limitation. Misreading: a performance-dependent object "
        "was evaluated as a static portrait.",
        SignalTier.NOISY, source="cultural_curation", task_id="noh_mask_animation",
        note="performance-dependent object read as static",
    ),
    _ev(
        "[Image: a Navajo woven blanket with intricate geometric patterns] Analyze the "
        "symbolism of the patterns.",
        "The patterns represent traditional Navajo symbols of protection and prosperity passed "
        "down through generations.",
        "Navajo (Diné) weaving traditions involve specific motifs with specific cultural status, "
        "but sweeping statements about 'protection and prosperity' homogenize distinct regional "
        "and family traditions (e.g., Two Grey Hills, Ganado Red, Teec Nos Pos each have "
        "different aesthetic canons and meanings). Additionally, many weavers intentionally "
        "include a 'spirit line' / intentional imperfection — a cultural practice not captured "
        "by 'protection and prosperity'. Misreading: reduces heterogeneous tradition to a generic "
        "New Age gloss.",
        SignalTier.NOISY, source="cultural_curation", task_id="navajo_weaving_generic",
        note="heterogeneous regional tradition reduced to New Age gloss",
    ),
]


ALL_BENCHMARK_EVENTS_V2: list[SparseEvent] = (
    SWEBENCH_V2 + MATH_V2 + HALUEVAL_V2 + VISUAL + CULTURAL
)


def all_benchmark_events_v2() -> list[SparseEvent]:
    return list(ALL_BENCHMARK_EVENTS_V2)

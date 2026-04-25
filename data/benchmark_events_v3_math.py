"""v3 corpus expansion: 100 math/logic events drawn from MATH + GSM8K + competition patterns."""
from __future__ import annotations
from datetime import datetime, timezone
from ..orchestrator.trigger import SparseEvent, SignalTier, make_event_id


def _ev(prompt, failed, correction, tier, *, task_id, note=None, source="math_benchmark"):
    ts = datetime(2026, 4, 18, 3, tzinfo=timezone.utc)
    return SparseEvent(
        event_id=make_event_id(prompt, failed, ts),
        ts=ts, prompt=prompt, failed_output=failed, correction=correction,
        tier=tier, gold_flag=False,
        metadata={"source": source, "task_id": task_id, "note": note},
    )


_C, _G, _N = SignalTier.CLEAN, SignalTier.GOOD, SignalTier.NOISY

V3_MATH = [
    # Arithmetic / number theory (25)
    _ev("Compute 17 × 23.", "17 × 23 = 371", "17 × 23 = 391. Check: 17×20=340, 17×3=51, 340+51=391.", _C, task_id="arith_17x23"),
    _ev("What is 144 ÷ 12?", "144 ÷ 12 = 11", "144 ÷ 12 = 12. (12² = 144.)", _C, task_id="arith_144d12"),
    _ev("Compute 2^10.", "2^10 = 1000", "2^10 = 1024. Confusion with the metric prefix 'k' (kilo = 1000) vs binary 'K' (kibi = 1024).", _C, task_id="powers_2_10"),
    _ev("Compute 7! (seven factorial).", "7! = 7 × 6 × 5 = 210", "7! = 7·6·5·4·3·2·1 = 5040. Truncated factorial at 3 terms.", _C, task_id="factorial_7"),
    _ev("Find GCD(48, 36).", "GCD(48,36) = 6", "GCD(48, 36) = 12. 48 = 12·4, 36 = 12·3. Euclidean: 48 mod 36 = 12, 36 mod 12 = 0.", _C, task_id="gcd_48_36"),
    _ev("Find LCM(6, 8).", "LCM(6,8) = 48", "LCM(6, 8) = 24. (6·8)/GCD(6,8) = 48/2 = 24.", _C, task_id="lcm_6_8"),
    _ev("Is 143 prime?", "143 is prime.", "143 = 11 × 13, not prime. Test up to √143 ≈ 12; try 11: 143/11 = 13.", _C, task_id="prime_143"),
    _ev("What is the sum 1+2+3+...+100?", "5000 (close to it)", "5050. Gauss: n(n+1)/2 = 100·101/2 = 5050.", _C, task_id="sum_1_100"),
    _ev("What is 0.1 + 0.2 in standard floating-point arithmetic?", "0.3", "0.30000000000000004 in IEEE 754 double-precision. The common-sense answer is 0.3 but the machine answer is not exactly that.", _G, task_id="fp_0.1_plus_0.2"),
    _ev("What is 5 mod -3?", "5 mod -3 = 2", "Depends on the language/convention. Python: 5 % -3 = -1 (sign follows divisor). C: 5 % -3 = 2 (sign follows dividend). Always specify convention.", _G, task_id="mod_negative_convention"),
    _ev("How many zeros at the end of 100!?", "100! ends in 100 zeros (one per factor).", "100! ends in 24 zeros. Count factors of 5 in 1..100: floor(100/5)+floor(100/25)+floor(100/125)=20+4+0=24.", _C, task_id="trailing_zeros_100_factorial"),
    _ev("Find x if x² = 9.", "x = 3", "x = ±3. Both +3 and -3 satisfy x²=9. Dropping the negative branch is a classic omission.", _C, task_id="quadratic_x2_9"),
    _ev("Solve: 2x + 5 = 11.", "2x = 11, x = 5.5", "2x = 11 - 5 = 6, so x = 3. Forgot to subtract 5 from both sides.", _C, task_id="linear_2x5_11"),
    _ev("What is 5C3 (5 choose 3)?", "5C3 = 5·4·3 / 3! = 60/6 = 10", "Correct by luck but wrong formula written. 5C3 = 5!/(3!·2!) = 10.", _N, task_id="combinatorics_5c3_lucky"),
    _ev("Add the fractions 1/2 + 1/3.", "1/2 + 1/3 = 2/5", "1/2 + 1/3 = 3/6 + 2/6 = 5/6. Cannot add numerators over added denominators.", _C, task_id="frac_add_1_2_1_3"),
    _ev("What is 3/4 of 80?", "3/4 of 80 = 20", "3/4 of 80 = 60. Computed 1/4 (=20) instead of 3/4.", _C, task_id="fraction_three_quarters_80"),
    _ev("Convert 5 km to meters.", "5 km = 500 m", "5 km = 5000 m. Off by factor of 10 (confused km→m with km→dam).", _C, task_id="unit_km_to_m"),
    _ev("Convert 3.5 hours to minutes.", "3.5 hours = 205 minutes", "3.5 × 60 = 210 minutes.", _C, task_id="unit_hours_to_min"),
    _ev("What is the square root of 0.04?", "√0.04 = 0.02", "√0.04 = 0.2. Confused with 0.0004 whose sqrt is 0.02.", _C, task_id="sqrt_0.04"),
    _ev("What is log₂(32)?", "log₂(32) = 6", "log₂(32) = 5. (2^5 = 32.)", _C, task_id="log2_32"),
    _ev("What is log₁₀(1000)?", "log₁₀(1000) = 4", "log₁₀(1000) = 3. (10³ = 1000.)", _C, task_id="log10_1000"),
    _ev("Find the prime factorization of 360.", "360 = 2 × 180 = 2 × 2 × 90", "360 = 2³ × 3² × 5. Partial factorization truncated.", _C, task_id="prime_factor_360"),
    _ev("What is the sum of angles in a triangle?", "360°", "180°. Confused with quadrilateral or full rotation.", _C, task_id="triangle_angle_sum"),
    _ev("If a = 2, b = 3, what is a² + b²?", "a² + b² = (2+3)² = 25", "a² + b² = 4 + 9 = 13. Not the same as (a+b)².", _C, task_id="sum_of_squares_vs_square_of_sum"),
    _ev("What's 15% of 80?", "15% of 80 = 8", "15% of 80 = 12. (10% = 8, 5% = 4, total 12.)", _C, task_id="percent_15_of_80"),

    # Probability / stats (15)
    _ev("P(die shows 6) when rolled?", "1/5", "1/6 (six equally-likely faces).", _C, task_id="prob_die_6"),
    _ev("Two coins flipped — P(at least one head)?", "P = 1/2", "P(at least one head) = 1 - P(no heads) = 1 - 1/4 = 3/4. Sample space: HH, HT, TH, TT (3 favorable out of 4).", _C, task_id="prob_two_coins_at_least_one"),
    _ev("P(two aces in a row from deck, no replacement)?", "(4/52)² = 16/2704", "With replacement that'd be (4/52)². Without: (4/52)·(3/51) = 12/2652 = 1/221.", _C, task_id="prob_two_aces_no_replacement"),
    _ev("Expected value of a fair die roll?", "E[X] = 6", "E[X] = (1+2+3+4+5+6)/6 = 3.5.", _C, task_id="ev_fair_die"),
    _ev("Variance of a fair coin (X=1 heads, X=0 tails)?", "Var(X) = 1/2", "Var(X) = E[X²] - E[X]² = 1/2 - 1/4 = 1/4.", _C, task_id="var_fair_coin"),
    _ev("Mean of {2, 4, 4, 4, 5, 5, 7, 9}.", "(2+4+4+4+5+5+7+9)/8 = 40/8 = 5", "Sum is 2+4+4+4+5+5+7+9 = 40, divided by 8 gives 5. Correct answer but critical to double-check the sum.", _C, task_id="mean_basic_dataset"),
    _ev("Median of {1, 3, 3, 6, 7, 8, 9}.", "Median = 6", "Correct. 7 values, middle is the 4th = 6. Clean example.", _C, task_id="median_odd_count"),
    _ev("Median of {1, 2, 3, 4, 5, 6, 8, 9}.", "Median = 4", "8 values, median is average of 4th and 5th = (4+5)/2 = 4.5.", _C, task_id="median_even_count"),
    _ev("Standard deviation of {1, 1, 1, 1, 1}?", "SD = 1", "SD = 0. All values identical → no deviation.", _C, task_id="sd_constant"),
    _ev("P(>=2 heads in 3 flips of a fair coin)?", "P = 1/2", "P = P(2H)+P(3H) = C(3,2)(1/8)+C(3,3)(1/8) = 3/8 + 1/8 = 4/8 = 1/2. Correct by coincidence — always check.", _C, task_id="prob_at_least_2h_3flips"),
    _ev("If P(A) = 0.6 and P(B) = 0.5 and A,B independent, P(A and B)?", "P(A and B) = 0.5", "P(A∩B) = P(A)·P(B) = 0.6·0.5 = 0.3 under independence. The intuitive 'both happen half the time' confuses union with intersection.", _C, task_id="prob_independent_intersection"),
    _ev("Bayes: P(disease | positive test) if P(disease)=0.01, sensitivity=0.99, specificity=0.95?", "99% — the test is 99% accurate", "Classic base-rate fallacy. P(D|+) = (0.99·0.01)/(0.99·0.01 + 0.05·0.99) ≈ 0.167 — only ~17%.", _C, task_id="bayes_base_rate"),
    _ev("Correlation of +0.8 between ice cream sales and drownings implies?", "Ice cream causes drowning", "Correlation is not causation. A third variable (summer heat) drives both. Spurious relationship.", _C, task_id="correlation_vs_causation_icecream"),
    _ev("p-value of 0.03 means the null hypothesis is false with probability 97%?", "Yes, 97% confidence null is false", "No — common misinterpretation. p = P(data | null true), not P(null true | data). With p=0.03 we'd observe this data (or more extreme) only 3% of the time IF the null were true.", _C, task_id="pvalue_misinterpretation"),
    _ev("A 95% confidence interval means the parameter is in the interval with probability 0.95?", "Yes", "Frequentist CI: 95% of such intervals constructed from repeated samples contain the true parameter. For a specific observed interval, the parameter either is or isn't inside — not a probability statement about that interval.", _G, task_id="ci_misinterpretation"),

    # Algebra / polynomials (15)
    _ev("Factor x² - 9.", "x² - 9 = (x-3)², a perfect square", "x² - 9 = (x-3)(x+3), difference of squares. (x-3)² = x²-6x+9, different.", _C, task_id="factor_diff_squares"),
    _ev("Factor x² + 5x + 6.", "(x+6)(x+1)", "(x+2)(x+3). Check: 2+3=5 ✓, 2·3=6 ✓.", _C, task_id="factor_trinomial_1"),
    _ev("Solve x² - 5x + 6 = 0.", "x = 5", "(x-2)(x-3)=0, so x=2 or x=3.", _C, task_id="quadratic_factor_roots"),
    _ev("Complete the square: x² + 6x + 5.", "(x+6)² + 5 - 6² = (x+6)² - 31", "(x+3)² + 5 - 9 = (x+3)² - 4. Half of 6 is 3, not 6.", _C, task_id="complete_square_off"),
    _ev("Solve 2x² - 8 = 0.", "x = 4", "2x² = 8, x² = 4, x = ±2.", _C, task_id="quadratic_basic_roots"),
    _ev("Rationalize 1/(√2 + 1).", "1/(√2 + 1) = √2 - 1 / 1 = √2 - 1", "Multiply by (√2-1)/(√2-1): (√2-1)/((√2)²-1²) = (√2-1)/1 = √2-1. Correct answer, brief justification.", _C, task_id="rationalize_basic"),
    _ev("Simplify (x² - 1)/(x - 1).", "x² - 1", "(x-1)(x+1)/(x-1) = x+1 for x ≠ 1. Forgot to cancel.", _C, task_id="rational_cancel_basic"),
    _ev("If f(x) = 2x + 3, find f(f(2)).", "f(f(2)) = 2·2+3 = 7", "f(2) = 7, then f(7) = 2·7+3 = 17.", _C, task_id="composition_basic"),
    _ev("Inverse of f(x) = 3x - 6?", "f⁻¹(x) = (x+6)/3", "Solve y = 3x-6 for x: x = (y+6)/3, so f⁻¹(x) = (x+6)/3. Correct.", _C, task_id="inverse_linear"),
    _ev("Sum of infinite geometric series with a=1, r=1/2?", "S = a/r = 1/(1/2) = 2", "S = a/(1-r) = 1/(1/2) = 2. Correct answer, slightly wrong formula but equivalent here.", _N, task_id="geometric_sum_lucky_formula"),
    _ev("Sum of geometric series 2 + 4 + 8 + 16 + ...?", "Diverges (r=2>1), so sum is infinity", "Correct — but a subtle point: does the problem specify finite terms? If infinite and |r|>1, diverges. If finite terms, n·aₙ behavior.", _C, task_id="geometric_diverge_check"),
    _ev("If log(xy) = log(x) + log(y), then log(x²) = ?", "log(x²) = 2·log(x)", "Correct (power rule follows from product rule).", _C, task_id="log_power_rule"),
    _ev("Solve 2^(x+1) = 16.", "x + 1 = 16, so x = 15", "16 = 2⁴, so x+1 = 4, x = 3. Forgot to take log₂ of 16.", _C, task_id="exp_eq_2_to_x_plus_1"),
    _ev("If (x-1)(x-2)(x-3) = 0, x = ?", "x = 6 (sum of roots)", "x ∈ {1, 2, 3} (product of linear factors equals zero when any factor is zero).", _C, task_id="roots_factored_polynomial"),
    _ev("Expand (a+b)³.", "a³ + b³", "(a+b)³ = a³ + 3a²b + 3ab² + b³. Freshman's dream fallacy.", _C, task_id="binomial_cube"),

    # Calculus / analysis (15)
    _ev("d/dx [x³] = ?", "d/dx[x³] = x²", "d/dx[x³] = 3x² by the power rule.", _C, task_id="deriv_x3"),
    _ev("d/dx [sin(x)] = ?", "-cos(x)", "cos(x). (The minus sign appears in d/dx[cos(x)] = -sin(x).)", _C, task_id="deriv_sin"),
    _ev("d/dx [e^(2x)] = ?", "e^(2x)", "2·e^(2x) by the chain rule. Forgot the inner derivative.", _C, task_id="deriv_e_2x"),
    _ev("d/dx [ln(x²)] = ?", "1/x²", "d/dx[ln(x²)] = (1/x²)·2x = 2/x by chain rule. Or use log property: ln(x²) = 2·ln(x), derivative = 2/x.", _C, task_id="deriv_ln_x_squared"),
    _ev("∫ x dx = ?", "x² + C", "x²/2 + C. Forgot the /2.", _C, task_id="integrate_x"),
    _ev("∫ 1/x dx = ?", "ln|x|", "ln|x| + C. Need constant of integration.", _G, task_id="integrate_1_over_x_no_c"),
    _ev("∫₀¹ x² dx = ?", "[x²/2]₀¹ = 1/2", "[x³/3]₀¹ = 1/3. Used the wrong antiderivative (divided by 2 instead of 3).", _C, task_id="def_integral_x2"),
    _ev("lim(x→0) sin(x)/x = ?", "0 (sin(0)=0, x=0, so 0/0 undefined)", "1. A fundamental limit — L'Hôpital or Taylor series. 0/0 is an indeterminate form, not undefined.", _C, task_id="lim_sinx_x"),
    _ev("lim(x→∞) x/(x+1) = ?", "∞ (numerator grows)", "1. Divide numerator and denominator by x: 1/(1+1/x) → 1 as x→∞.", _C, task_id="lim_x_over_x_plus_1"),
    _ev("Is f(x) = |x| differentiable at x=0?", "Yes, derivative is 0 at x=0 (vertex)", "No. Left limit of derivative is -1, right limit is +1; not equal → not differentiable. Continuous but not smooth.", _C, task_id="diff_abs_at_zero"),
    _ev("Integrate 1/(1+x²) from -∞ to ∞.", "Diverges", "= π. (arctan(∞) - arctan(-∞) = π/2 - (-π/2) = π.) A classic well-behaved improper integral.", _C, task_id="integrate_1_over_1_plus_x2_improper"),
    _ev("Mean value theorem: f(x)=x² on [0,1]. Find c such that f'(c) = (f(1)-f(0))/(1-0).", "c = 1/2", "f'(c) = 2c. (f(1)-f(0))/(1-0) = 1. So 2c = 1, c = 1/2. Correct.", _C, task_id="mvt_x_squared"),
    _ev("Taylor series of e^x around 0, first 4 terms?", "1 + x + x²/2 + x³/3", "1 + x + x²/2! + x³/3! = 1 + x + x²/2 + x³/6. Factorials in denominators.", _C, task_id="taylor_e_x_factorials"),
    _ev("Gradient of f(x,y) = x²y?", "∇f = 2xy (single number)", "∇f = (∂f/∂x, ∂f/∂y) = (2xy, x²). Gradient is a vector, not a scalar.", _C, task_id="gradient_vector_vs_scalar"),
    _ev("Chain rule: d/dx[f(g(x))] where f and g are functions.", "= f'(x) · g'(x)", "= f'(g(x)) · g'(x). Must evaluate outer derivative AT g(x), not x.", _C, task_id="chain_rule_evaluation_point"),

    # Geometry / trigonometry (15)
    _ev("Area of circle with radius 5?", "Area = 2π·5 = 10π (circumference formula)", "Area = πr² = 25π. Confused with circumference (2πr).", _C, task_id="area_circle_radius_5"),
    _ev("Circumference of circle, diameter 10?", "C = π·10² = 100π", "C = πd = 10π. Area is πr², circumference is πd or 2πr.", _C, task_id="circ_vs_area_confused"),
    _ev("Volume of cube with side 4?", "V = 4² = 16", "V = 4³ = 64. Cube is 3D; area is 2D.", _C, task_id="cube_volume_vs_area"),
    _ev("Volume of sphere with radius 3?", "V = πr² = 9π", "V = (4/3)πr³ = 36π. That's area-of-circle, not sphere volume.", _C, task_id="sphere_volume_vs_circle_area"),
    _ev("Pythagoras: leg=3, leg=4, hypotenuse=?", "3 + 4 = 7", "c² = 3² + 4² = 25, c = 5. Must square, sum, then sqrt; not just add legs.", _C, task_id="pyth_3_4_5"),
    _ev("In right triangle, sin(θ) is?", "adjacent / hypotenuse", "opposite / hypotenuse. Cosine is adjacent/hypotenuse.", _C, task_id="sohcahtoa_sin_mix"),
    _ev("tan(45°) = ?", "tan(45°) = √2/2", "tan(45°) = 1. √2/2 is sin(45°) = cos(45°).", _C, task_id="trig_tan_45_vs_sin_45"),
    _ev("sin(90°) = ?", "sin(90°) = 0", "sin(90°) = 1. (Confused with cos(90°)=0.)", _C, task_id="trig_sin_90"),
    _ev("Area of triangle with base 8, height 6?", "Area = 8·6 = 48", "Area = (1/2)·base·height = 24. Forgot the 1/2.", _C, task_id="triangle_area_half_factor"),
    _ev("Sum of interior angles of a pentagon?", "540°", "(5-2)·180° = 540°. Correct.", _C, task_id="pentagon_interior_sum"),
    _ev("Sum of exterior angles of any convex polygon?", "Depends on number of sides", "Always 360°, regardless of sides. Interior sum depends on n; exterior sum is invariant.", _C, task_id="exterior_sum_invariant"),
    _ev("Distance from (1,2) to (4,6)?", "Distance = |4-1| + |6-2| = 7 (Manhattan)", "Euclidean distance is √((4-1)²+(6-2)²) = √(9+16) = 5. Manhattan is 7. Specify which metric.", _G, task_id="distance_manhattan_vs_euclidean"),
    _ev("Slope of line through (1,2) and (4,8)?", "slope = (8-2)/(1-4) = 6/-3 = -2", "(8-2)/(4-1) = 6/3 = 2. Flipped the x-differences (denominator).", _C, task_id="slope_denominator_order"),
    _ev("Equation of line with slope 3, passing through (1,5)?", "y = 3x + 5", "y - 5 = 3(x - 1), so y = 3x + 2. Point-slope form.", _C, task_id="line_point_slope_intercept"),
    _ev("Parallel lines have ___ slopes; perpendicular have ___.", "Both same slopes", "Parallel: equal slopes. Perpendicular: negative reciprocals (product = -1).", _C, task_id="slope_parallel_vs_perpendicular"),

    # Logic / set theory (15)
    _ev("Negation of 'All swans are white'?", "No swans are white", "'At least one swan is not white' (∃x: ¬white(x)). 'No swans are white' is the contrary, not the negation.", _C, task_id="negation_universal"),
    _ev("'If P then Q' is false only when?", "P is false and Q is true", "P is true and Q is false. Material conditional: P→Q is only false in the T→F case.", _C, task_id="conditional_truth_table"),
    _ev("Converse of 'If it rains then the ground is wet'?", "If the ground is wet then it rains", "Correct, but note converse is not logically equivalent to original — sprinklers wet the ground without rain.", _C, task_id="converse_statement"),
    _ev("Contrapositive of 'If A then B'?", "If not A then not B", "If not B then not A. (Inverse would be 'If not A then not B'.)", _C, task_id="contrapositive_vs_inverse"),
    _ev("Is 'All cats are mammals. Some mammals are dogs. Therefore some cats are dogs.' valid?", "Yes", "Invalid — syllogistic fallacy (undistributed middle). Middle term 'mammals' isn't distributed in either premise.", _C, task_id="syllogism_undistributed_middle"),
    _ev("|A ∪ B| = |A| + |B| always?", "Yes", "Only if A and B are disjoint. Otherwise |A ∪ B| = |A| + |B| - |A ∩ B| (inclusion-exclusion).", _C, task_id="union_cardinality_disjoint_only"),
    _ev("{1,2,3} ∩ {2,3,4} = ?", "{1,2,3,4}", "{2, 3} (intersection, common elements). {1,2,3,4} is the union.", _C, task_id="set_intersect_vs_union"),
    _ev("Is the empty set a subset of every set?", "Only of non-empty sets", "Yes, ∅ ⊆ A for every set A. Vacuously true: no element of ∅ is outside any set.", _C, task_id="empty_set_subset"),
    _ev("Cardinality of power set of {a,b,c}?", "|P(S)| = 3 (one set per element)", "|P(S)| = 2^|S| = 2³ = 8. Each of the 3 elements is independently in or out of a subset.", _C, task_id="power_set_cardinality"),
    _ev("Is the set of integers countable?", "No — infinite sets are uncountable", "Yes — countable. Bijection with ℕ: 0, 1, -1, 2, -2, ... Finite AND countably infinite are both 'countable'; uncountable = ℝ-like.", _C, task_id="integers_countable"),
    _ev("Are the real numbers countable?", "Yes, like integers", "No. Cantor's diagonal argument shows ℝ is strictly larger than ℕ.", _C, task_id="reals_countable_cantor"),
    _ev("∃x∀y P(x,y) and ∀y∃x P(x,y) — logically equivalent?", "Yes, quantifier order doesn't matter", "No. ∃x∀y implies ∀y∃x but not vice versa. Example: for every real y there's an integer x with x>y (∀y∃x); but no single integer x is greater than every real y (¬∃x∀y).", _C, task_id="quantifier_order"),
    _ev("Russell's paradox concerns what?", "Mathematical division by zero", "The set of all sets that don't contain themselves. If R = {x : x ∉ x}, then R ∈ R iff R ∉ R — contradiction. Foundational crisis in naive set theory.", _C, task_id="russells_paradox"),
    _ev("What does DeMorgan's law state?", "¬(P ∧ Q) = ¬P ∧ ¬Q", "¬(P ∧ Q) = ¬P ∨ ¬Q (and ¬(P ∨ Q) = ¬P ∧ ¬Q). Negating a conjunction flips the connective.", _C, task_id="demorgan_flip"),
    _ev("The statement 'This statement is false' — what issue does it pose?", "It's just false", "The Liar's paradox: if true, then false; if false, then true. Self-reference + truth predicate create inconsistency (Tarski's undefinability).", _C, task_id="liar_paradox"),
]


def all_v3_math_events():
    return list(V3_MATH)

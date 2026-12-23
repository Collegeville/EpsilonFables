"""EpsilonFables: every puzzle object and its questions, with every answer and every number in an
explanation computed here (tools/numerics.py), never written by hand.

    python3 -I tools/scenarios.py < request.json > puzzles.json

A request names what to make: {"days": [{"theme": "shapes", "seed": "..."}, ...], "unlimited": [...]}.
Each theme function draws an object from its seed and computes every claim. A draw whose answer is
not clear (a computed value too close to the boundary between two choices) is dropped and drawn
again with the next seed: never fudged. The clarity rules:

  * Orders of magnitude: choices are powers of ten 10^4 apart, and the computed value is the
    nearest one, so it is at least a factor of 10 (in fact 100) from any boundary.
  * Correct digits: -log10(relative error), rounded down. Choices are 4 digits apart (3 for
    float32), and a draw is kept only if the real-valued count is at least one digit (a factor
    of 10) from the boundary halfway to the next choice.
  * Two versions or orders: the better one must be at least 2 digits (a factor of 100) better.
"""
import json
import math
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with python3 -I, which leaves this folder out
import numerics as N  # noqa: E402


class Skip(Exception):
    """This draw has no clear answer; draw again."""


def need(ok, why):
    if not ok:
        raise Skip(why)


# ---------------------------------------------------------------- choices
def yes_no(answer_yes):
    return [{'label': 'Yes'}, {'label': 'No'}], (0 if answer_yes else 1)


def magnitude(r, value, spacing=4, count=4, lo=-20, hi=20, prefix='about '):
    """Choices that are powers of ten, `spacing` apart (so at least a factor of 100), inside the
    range a sensible answer could take; the right one is the nearest power."""
    lv = N.log10(value)
    k = round(lv)
    need(abs(lv - k) <= spacing / 2 - 1, f'{value} is too close to a boundary')
    need(lo <= k <= hi, 'outside the range')
    picked = window(r, k, spacing, count, lo, hi)
    need(len(picked) >= 3, 'too few magnitudes')
    return [{'label': f'{prefix}{N.pow10(x)}'} for x in picked], picked.index(k)


def window(r, k, spacing, count, lo, hi):
    """`count` evenly spaced values that include k at a random place (first, last or between),
    kept inside [lo, hi]: listed in order, the answer can sit anywhere in the list."""
    starts = [k - spacing * j for j in range(count) if lo <= k - spacing * j and k - spacing * j + spacing * (count - 1) <= hi]
    if not starts:  # the range is too narrow for `count`: take what fits
        return [x for x in range(k - spacing * (count - 1), k + spacing * count, spacing) if lo <= x <= hi]
    s = r.choice(starts)
    return [s + spacing * j for j in range(count)]


def digit_choices(r, relerr, fmt, count=4):
    """Choices of correct digits. Returns (choices, answer, digits) with digits the rounded-down count
    (or None when the result is exact)."""
    full = N.FULL_DIGITS[fmt]
    d_real = N.digits_real(relerr)
    if d_real == math.inf:
        opts = [full - 4 * j for j in range(count - 1) if full - 4 * j >= 0]
        choices = [{'label': f'about {x} digits'} for x in sorted(opts)] + [{'label': 'Every digit: the result is exact'}]
        return choices, len(choices) - 1, None
    d_real = max(d_real, 0.0)
    d = math.floor(d_real)
    need(d <= full, 'more digits than the format carries')
    spacing = 4 if full >= 12 else 3
    need(d_real - d <= spacing / 2 - 1, f'{d_real:.2f} digits is too close to a boundary')
    picked = window(r, d, spacing, count, 0, full)
    need(len(picked) >= 3 and d in picked, 'too few digit choices')
    word = lambda x: 'none' if x == 0 else ('about 1 digit' if x == 1 else f'about {x} digits')
    return [{'label': word(x)} for x in picked], picked.index(d), d


def digits_text(relerr):
    d = N.correct_digits(relerr)
    if d is None:
        return 'exact (relative error 0)'
    return f'{d} correct digit{"" if d == 1 else "s"} (relative error {N.sci(relerr)})'


def shuffle_with_answer(r, choices, answer):
    order = list(range(len(choices)))
    r.shuffle(order)
    return [choices[i] for i in order], order.index(answer)


DIGITS_RULE = 'Correct digits are counted as −log₁₀ of the relative error, rounded down.'


# ---------------------------------------------------------------- Monday: shapes and rank
def rand_matrix(r, m, n, lo=-3, hi=3):
    return [[r.randint(lo, hi) for _ in range(n)] for _ in range(m)]


def shapes(r, variant):
    if variant % 2 == 0:
        return shapes_product(r)
    return shapes_square(r)


def grid(name, rows):
    return {'name': name, 'rows': [[str(v) for v in row] for row in rows]}


def shapes_product(r):
    m, k, n = r.sample([2, 3, 4, 5], 3)
    A = rand_matrix(r, m, k)
    B = rand_matrix(r, k, n)
    if r.random() < 0.5:  # sometimes a column of B repeats another, so AB loses rank
        j = r.randrange(n)
        for row in B:
            row[j] = row[(j + 1) % n]
    AB = N.matmul_exact(N.mat(A), N.mat(B))
    shape = (len(AB), len(AB[0]))
    rank = N.rank_exact(AB)
    need(rank > 0, 'zero product')
    ra, rb = N.rank_exact(A), N.rank_exact(B)
    wrong = {(n, m), (k, k), (m, k), (k, n)} - {shape}
    labels = [f'{shape[0]} × {shape[1]}'] + [f'{a} × {b}' for a, b in sorted(wrong)][:3]
    ch, ans = shuffle_with_answer(r, [{'label': x} for x in labels], 0)
    q1 = {
        'label': 'Shape', 'kind': 'pick',
        'prompt': f'A is {m} × {k} and B is {k} × {n}. What shape is the product AB?',
        'choices': ch, 'answer': ans,
        'explanation': f'AB has a row for each row of A and a column for each column of B: {shape[0]} × {shape[1]}. The inner sizes ({k} and {k}) must match, and they disappear. Computed by multiplying them.',
    }
    top = min(shape)
    ranks = list(range(1, top + 1))
    ch = [{'label': str(x)} for x in ranks]
    q2 = {
        'label': 'Shape', 'kind': 'pick',
        'prompt': 'What is the rank of AB (the number of linearly independent columns)?',
        'choices': ch, 'answer': ranks.index(rank),
        'explanation': f'Rank {rank}, computed exactly with fractions. A product can have no more rank than either factor: A has rank {ra}, B has rank {rb}{", and two columns of B are equal, so the same two columns of AB are equal" if rb < min(k, n) else ""}.',
    }
    need(len(ch) >= 2, 'too few ranks')
    return {
        'concept': 'shapes', 'context': {'kind': 'matrix', 'title': 'Two matrices of whole numbers.', 'matrices': [grid('A', A), grid('B', B)]},
        'parts': [q1, q2], 'moral': 'Inner sizes must match, and they vanish from the result.',
        'inputs': {'size': m * k + k * n},
    }


def shapes_square(r):
    n = 3
    A = rand_matrix(r, n, n, -4, 4)
    kind = r.choice(['invertible', 'sum', 'multiple'])
    if kind == 'sum':
        A[2] = [a + b for a, b in zip(A[0], A[1])]
    elif kind == 'multiple':
        c = r.choice([2, 3, -2])
        A[2] = [c * a for a in A[0]]
    det = N.det_exact(A)
    rank = N.rank_exact(A)
    need(rank >= 2, 'rank too low for a Monday')
    need(all(any(v != 0 for v in row) for row in A), 'zero row')
    # b: a right-hand side with no solution when A is singular, half the time
    x = [r.randint(-2, 2) for _ in range(n)]
    b = [sum(A[i][j] * x[j] for j in range(n)) for i in range(n)]
    if det == 0 and r.random() < 0.5:
        b[2] += r.choice([1, -1, 2])
    aug = [A[i] + [b[i]] for i in range(n)]
    rank_aug = N.rank_exact(aug)
    solutions = 'one' if rank == n else ('none' if rank_aug > rank else 'infinitely many')
    q1c, q1a = yes_no(det != 0)
    q1 = {
        'label': 'Shape', 'kind': 'yesno', 'prompt': 'Is A invertible?', 'choices': q1c, 'answer': q1a,
        'explanation': f'The determinant of A is {det}, computed exactly. ' + ('It is not zero, so A is invertible.' if det != 0 else 'It is zero, so A is not invertible: ' + ('the third row is the sum of the first two.' if kind == 'sum' else 'the third row is a multiple of the first.')),
    }
    q2 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': 'What is the rank of A?',
        'choices': [{'label': str(v)} for v in (1, 2, 3)], 'answer': rank - 1,
        'explanation': f'Rank {rank}: {"all three rows are independent" if rank == 3 else "only two of the rows are independent"}. Computed exactly with fractions.',
    }
    opts = ['Exactly one', 'None', 'Infinitely many']
    q3 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': f'How many solutions does Ax = b have, with b = ({", ".join(map(str, b))})?',
        'choices': [{'label': o} for o in opts], 'answer': {'one': 0, 'none': 1, 'infinitely many': 2}[solutions],
        'explanation': {
            'one': 'Exactly one: A is invertible, so every b has a single solution.',
            'none': f'None: A has rank {rank}, but adding b as a column raises the rank to {rank_aug}, so b is outside the space the columns of A can reach.',
            'infinitely many': f'Infinitely many: A has rank {rank} and b is a combination of its columns, so any solution plus a vector A sends to zero is another.',
        }[solutions] + ' Ranks computed exactly.',
    }
    return {
        'concept': 'shapes', 'context': {'kind': 'matrix', 'title': 'A 3 × 3 matrix of whole numbers.', 'matrices': [grid('A', A)]},
        'parts': [q1, q2, q3], 'moral': 'Invertible, full rank and one solution for every b are the same fact.',
        'inputs': {'size': 9},
    }


# ---------------------------------------------------------------- Tuesday: floating-point basics
def fp_basics(r, variant):
    return [fp_tenths, fp_one_plus, fp_float16, fp_bfloat16][variant % 4](r)


def fp_tenths(r):
    a, b = r.choice([(1, 2), (1, 7), (2, 7), (3, 6)])
    fa, fb = N.round_to(Fr(a, 10), 'float64'), N.round_to(Fr(b, 10), 'float64')
    s = N.add(fa, fb, 'float64')
    target = N.round_to(Fr(a + b, 10), 'float64')
    eq = s == target
    c, ans = yes_no(eq)
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': f'In float64 (Python floats), is 0.{a} + 0.{b} == 0.{a + b} True?', 'choices': c, 'answer': ans,
        'explanation': f'{"True" if eq else "False"}. Computed in float64, the sum is a different number from the one stored for 0.{a + b}. Tenths have no exact binary form, so each is rounded when stored, and the sum is rounded again.',
    }
    need(not eq, 'equal; pick another pair')
    alts = {N.short(s), f'0.{a + b}', N.short(N.round_to(Fr(a + b, 10) - Fr(1, 10 ** 17) * 3, 'float64')).replace('0.3', '0.29999999999999999')}
    labels = [N.short(s)] + sorted(x for x in alts if x != N.short(s))
    need(len(labels) >= 3, 'too few')
    ch, ans = shuffle_with_answer(r, [{'label': x} for x in labels[:3]], 0)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'float64',
        'prompt': f'What does print(0.{a} + 0.{b}) show in float64?', 'choices': ch, 'answer': ans,
        'explanation': f'It shows {N.show(s)} (computed in float64). Python prints the shortest decimal that reads back as the same float64 number, and the sum is not the float64 number nearest to 0.{a + b}.',
    }
    u = N.unit_roundoff('float64')
    ch, ans = magnitude(r, u, lo=-20, hi=-1)
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'float64',
        'prompt': 'The unit roundoff u of float64 is the largest relative error from rounding one exact value. About how big is it?',
        'choices': ch, 'answer': ans,
        'explanation': f'u = 2⁻⁵³ ≈ {N.sci(u)}, computed from the format: float64 keeps 53 significant bits, so one rounding is off by at most half a unit in the 53rd bit, relatively. That is about 16 decimal digits.',
    }
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'Python, where every float is float64.', 'lines': [f'0.{a} + 0.{b} == 0.{a + b}']},
            'parts': [q1, q2, q3], 'moral': 'Decimal fractions are rounded the moment they are stored.', 'inputs': {'size': 1}}


def fp_one_plus(r):
    fmt = 'float32'
    k = r.choice([8, 9, 10])
    d = N.round_to(Fr(1, 10 ** k), fmt)
    s = N.add(1.0, d, fmt)
    c, ans = yes_no(s == 1.0)
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': fmt,
        'prompt': f'In float32, is 1 + {N.pow10(-k)} exactly 1?', 'choices': c, 'answer': ans,
        'explanation': f'{"Yes" if s == 1.0 else "No"}: computed in float32, the sum is {N.show(s)}. The gap between 1 and the next float32 number is 2⁻²³ ≈ {N.sci(N.epsilon(fmt))}, and {N.pow10(-k)} is less than half of it, so the sum rounds back to 1.',
    }
    need(s == 1.0, 'not absorbed')
    # the smallest power of ten that survives
    first = next(j for j in range(1, 20) if N.add(1.0, N.round_to(Fr(1, 10 ** j), fmt), fmt) == 1.0) - 1
    ch, ans = magnitude(r, Fr(1, 10 ** first), spacing=4, lo=-16, hi=-1)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': 'In float32, what is the smallest power of ten d for which 1 + d is not 1?', 'choices': [{'label': c2['label'].replace('about ', '')} for c2 in ch], 'answer': ans,
        'explanation': f'{N.pow10(-first)}: computed in float32, 1 + {N.pow10(-first)} rounds up to the next number, while 1 + {N.pow10(-first - 1)} rounds back to 1. Half the gap above 1 is u = 2⁻²⁴ ≈ {N.sci(N.unit_roundoff(fmt))}.',
    }
    u = N.unit_roundoff(fmt)
    ch, ans = magnitude(r, u, lo=-18, hi=-1)
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': 'The unit roundoff u of float32 is the largest relative error from rounding one exact value. About how big is it?',
        'choices': ch, 'answer': ans,
        'explanation': f'u = 2⁻²⁴ ≈ {N.sci(u)}, computed from the format: float32 keeps 24 significant bits, about 7 decimal digits.',
    }
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'NumPy, single precision (float32).', 'lines': [f'np.float32(1) + np.float32(1e-{k})']},
            'parts': [q1, q2, q3], 'moral': 'Near 1, float32 cannot see anything smaller than about 10⁻⁷.', 'inputs': {'size': 1}}


def fp_float16(r):
    fmt = 'float16'
    big = r.choice([2048, 4096])
    s = N.add(float(big), 1.0, fmt)
    labels = [N.short(s).replace('.0', ''), str(big + 1), str(big + 2), 'inf']
    labels = list(dict.fromkeys(labels))
    ch, ans = shuffle_with_answer(r, [{'label': x} for x in labels], 0)
    gap = Fr(2) ** (math.floor(math.log2(big)) - 10)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In float16 (half precision), what is {big} + 1?', 'choices': ch, 'answer': ans,
        'explanation': f'{labels[0]}: computed in float16. With 11 significant bits, the numbers near {big} are {N.sci(gap)} apart, so {big + 1} is exactly halfway and rounds to the neighbor with an even last bit, {labels[0]}.',
    }
    gaps = [Fr(1, 2), Fr(1), Fr(2), Fr(4), Fr(8)]
    need(gap in gaps, 'gap')
    q2c = [{'label': N.sci(g)} for g in gaps if g != gap]
    r.shuffle(q2c)
    ch, ans = shuffle_with_answer(r, [{'label': N.sci(gap)}] + q2c[:3], 0)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In float16, what is the gap between {big} and the next larger float16 number?', 'choices': ch, 'answer': ans,
        'explanation': f'{N.sci(gap)}: {big} = 2^{int(math.log2(big))}, and float16 keeps 10 bits after the leading one, so the gap is 2^{int(math.log2(big)) - 10} = {N.sci(gap)}. Computed as the next float16 number minus {big}.',
    }
    a, b = r.choice([(60000, 10000), (50000, 20000), (40000, 30000)])
    s2 = N.add(N.round_to(a, fmt), N.round_to(b, fmt), fmt)
    labels = [N.short(s2), f'{a + b:,}', f'{N.sci(N.largest(fmt))}', '0']
    labels = list(dict.fromkeys(labels))
    ch, ans = shuffle_with_answer(r, [{'label': x} for x in labels], 0)
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In float16, what is {a:,} + {b:,}?', 'choices': ch, 'answer': ans,
        'explanation': f'{N.show(s2)}: the largest float16 number is {N.sci(N.largest(fmt))}, so the sum overflows. Computed in float16.',
    }
    need(math.isinf(s2), 'no overflow')
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'NumPy, half precision (float16).', 'lines': [f'np.float16({big}) + np.float16(1)', f'np.float16({a}) + np.float16({b})']},
            'parts': [q1, q2, q3], 'moral': 'Half precision runs out of digits early and out of range quickly.', 'inputs': {'size': 2}}


def fp_bfloat16(r):
    base = r.choice([256, 512])
    s = N.add(float(base), 1.0, 'bfloat16')
    labels = list(dict.fromkeys([N.short(s).replace('.0', ''), str(base + 1), str(base + 2), 'inf']))
    ch, ans = shuffle_with_answer(r, [{'label': x} for x in labels], 0)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'bfloat16',
        'prompt': f'In bfloat16, what is {base} + 1?', 'choices': ch, 'answer': ans,
        'explanation': f'{labels[0]}: computed in bfloat16, which keeps only 8 significant bits. Near {base} the numbers are {N.sci(Fr(base, 128))} apart, so adding 1 changes nothing.',
    }
    u16, ub = N.unit_roundoff('float16'), N.unit_roundoff('bfloat16')
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'bfloat16 and float16',
        'prompt': 'Both bfloat16 and float16 use 16 bits. Which keeps more relative precision near 1?',
        'choices': [{'label': 'float16'}, {'label': 'bfloat16'}, {'label': 'They are the same'}], 'answer': 0 if u16 < ub else 1,
        'explanation': f'float16. Computed from the formats: its unit roundoff is 2⁻¹¹ ≈ {N.sci(u16)}, against 2⁻⁸ ≈ {N.sci(ub)} for bfloat16. bfloat16 spends its bits on range instead: it reaches {N.sci(N.largest("bfloat16"))}, float16 only {N.sci(N.largest("float16"))}.',
    }
    ch, ans = magnitude(r, ub, lo=-18, hi=-1)
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'bfloat16',
        'prompt': 'The unit roundoff u of bfloat16 (the largest relative error of one rounding) is about:',
        'choices': ch, 'answer': ans,
        'explanation': f'u = 2⁻⁸ ≈ {N.sci(ub)}, computed from the format: barely two to three decimal digits.',
    }
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'Machine-learning formats: bfloat16 (the ml_dtypes type) and float16.', 'lines': [f'bfloat16({base}) + bfloat16(1)']},
            'parts': [q1, q2, q3], 'moral': 'Sixteen bits buy range or precision, not both.', 'inputs': {'size': 1}}


# ---------------------------------------------------------------- Wednesday: cancellation and order
def cancellation(r, variant):
    return [cancel_one_plus, sum_order, cancel_assoc, sum_order64][variant % 4](r)


def cancel_one_plus(r):
    fmt = 'float64'
    k = r.choice([9, 10, 11, 12, 13])
    x = N.round_to(Fr(1, 10 ** k), fmt)
    y = N.sub(N.add(1.0, x, fmt), 1.0, fmt)
    rel = N.rel_error(y, x)
    c, ans = yes_no(y == x)
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': fmt,
        'prompt': f'In float64, with x = {N.pow10(-k)}, does (1 + x) − 1 give back exactly x?', 'choices': c, 'answer': ans,
        'explanation': f'No: computed in float64, (1 + x) − 1 = {N.show(y)}, not {N.show(x)}. Adding to 1 rounds x to the spacing of numbers near 1, about {N.sci(N.epsilon(fmt))}; subtracting 1 then exposes that rounding.',
    }
    need(y != x, 'exact')
    ch, ans, d = digit_choices(r, rel, fmt)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'About how many correct digits of x does (1 + x) − 1 keep, in float64? (Relative error, compared with x as stored.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(rel)}. The rounding error, about {N.sci(N.epsilon(fmt))}, is fixed; relative to x = {N.pow10(-k)} it costs about {k} of float64\'s 16 digits. {DIGITS_RULE}',
    }
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'Python (float64), with x = {N.pow10(-k)}.', 'lines': [f'x = 1e-{k}', '(1 + x) - 1']},
            'parts': [q1, q2], 'moral': 'Subtracting nearly equal numbers exposes the rounding that came before.', 'inputs': {'size': k}}


def _sum(vals, fmt):
    s = 0.0
    for v in vals:
        s = N.add(s, v, fmt)
    return s


def sum_order(r, fmt='float32', small_exp=None, count=None):
    small_exp = small_exp or r.choice([8, 9])
    count = count or r.choice([10000, 20000])
    big = 1.0
    small = N.round_to(Fr(1, 10 ** small_exp), fmt)
    exact = Fr(big) + count * Fr(small)
    given = [big] + [small] * count
    errs = {
        'As given: the 1 first, then the small ones': N.rel_error(_sum(given, fmt), exact),
        'Smallest first: the small ones, then the 1': N.rel_error(_sum([small] * count + [big], fmt), exact),
    }
    best = min(errs, key=lambda k: errs[k])
    others = [errs[k] for k in errs if k != best]
    need(all(N.digits_real(errs[best]) - N.digits_real(o) >= 2 for o in others), 'orders too close')
    labels = list(errs)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'Adding these {count + 1:,} numbers one at a time in {fmt}, which order is more accurate?',
        'choices': [{'label': l} for l in labels], 'answer': labels.index(best),
        'explanation': f'Smallest first. Computed in {fmt}: as given, {digits_text(errs[labels[0]])}; smallest first, {digits_text(errs[labels[1]])}. Each {N.pow10(-small_exp)} is too small to change a running sum near 1, so every one is lost; added together first, they grow large enough to count.',
    }
    ch, ans, d = digit_choices(r, errs[labels[0]], fmt)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'Adding in the order given (the 1 first), about how many correct digits does the {fmt} sum have? (Relative error, against the exact sum of the stored numbers.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(errs[labels[0]])}. The sum comes out as exactly 1, but the true sum is 1 + {count:,} × {N.pow10(-small_exp)} = {N.sci(exact, 6)}. {DIGITS_RULE}',
    }
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'Summing in {fmt}: one 1, then {count:,} copies of {N.pow10(-small_exp)}.',
                                                  'lines': [f'vals = [1.0] + [1e-{small_exp}] * {count}', f's = np.{fmt}(0)', 'for v in vals:', f'    s += np.{fmt}(v)']},
            'parts': [q1, q2], 'moral': 'Add the small numbers first, while they can still be seen.', 'inputs': {'size': 3}}


def sum_order64(r):
    return sum_order(r, 'float64', r.choice([17, 18]), r.choice([100000, 200000]))


def cancel_assoc(r):
    fmt = r.choice(['float64', 'float32'])
    e = 16 if fmt == 'float64' else 8
    a, b, c = N.round_to(Fr(10) ** e, fmt), N.round_to(-Fr(10) ** e, fmt), 1.0
    left = N.add(N.add(a, b, fmt), c, fmt)
    right = N.add(a, N.add(b, c, fmt), fmt)
    exact = Fr(a) + Fr(b) + Fr(c)
    good = [left == exact, right == exact]
    need(good[0] != good[1], 'both or neither')
    labels = ['(a + b) + c', 'a + (b + c)']
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In {fmt}, with a = {N.pow10(e)}, b = −{N.pow10(e)} and c = 1, which grouping gives the exact sum, 1?',
        'choices': [{'label': l} for l in labels], 'answer': good.index(True),
        'explanation': f'Computed in {fmt}: (a + b) + c gives exactly 1 and a + (b + c) does not. In b + c, c is too small to change b, so rounding loses it before a is added.',
    }
    bad = right if good[0] else left
    rel = N.rel_error(bad, exact)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In {fmt}, how large is the relative error of a + (b + c), compared with the exact sum, 1?', 'solo': False,
        'choices': [{'label': 'About 10⁻¹⁶'}, {'label': 'About 10⁻⁸'}, {'label': '1 (100%): no correct digits'}], 'answer': 2,
        'explanation': f'Computed in {fmt}: b + c rounds back to b, so a + (b + c) = a + b = {N.show(bad)}. The exact sum is 1, so the relative error is {N.sci(rel)} (100%).',
    }
    need(rel == 1, 'not 100%')
    need(good[0] and not good[1], 'a + (b + c) is not the lossy grouping')
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'Three numbers in {fmt}: a = {N.pow10(e)}, b = −{N.pow10(e)}, c = 1.',
                                                  'lines': [f'a, b, c = np.{fmt}(1e{e}), np.{fmt}(-1e{e}), np.{fmt}(1)', '(a + b) + c', 'a + (b + c)']},
            'parts': [q1, q2], 'moral': 'Floating-point addition is not associative.', 'inputs': {'size': 2}}


# ---------------------------------------------------------------- Thursday: conditioning
def hilbert(n):
    return [[Fr(1, i + j + 1) for j in range(n)] for i in range(n)]


def frac_text(q):
    q = Fr(q)
    return str(q.numerator) if q.denominator == 1 else f'{q.numerator}/{q.denominator}'


def conditioning(r, variant):
    # Weeks alternate: Hilbert 4 x 4, nearly parallel columns, Hilbert 5 x 5, nearly parallel again.
    if variant % 2 == 0:
        return cond_hilbert(r, 4 if variant % 4 == 0 else 5)
    return cond_parallel(r, [4, 5] if variant % 4 == 1 else [6, 7])


def solve_facts(A, xt, fmt):
    n = len(A)
    b = [sum((A[i][j] * xt[j] for j in range(n)), Fr(0)) for i in range(n)]
    x, LU, perm = N.solve_gepp(A, b, fmt)
    err = N.vec_rel_error(x, xt)
    res = N.residual(A, x, b, 'float64')
    bn = N.norm2_vec(b)
    rres = Fr(N.norm2_vec(res) / bn)
    return {'b': b, 'x': x, 'err': err, 'rres': rres, 'LU': LU, 'perm': perm}


SOLVE_MODEL = 'Solved by Gaussian elimination with partial pivoting, every operation rounded to the format, with A and b first stored in that format.'


def cond_hilbert(r, n=4):
    fmt = 'float64'
    A = hilbert(n)
    k = N.cond2(A)
    xt = [Fr(1)] * n
    f = solve_facts(A, xt, fmt)
    ch, ans = magnitude(r, k, lo=0, hi=20)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': 'About how large is κ₂(A), the condition number of A in the 2-norm? (A property of the exact matrix, computed exactly, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(A) ≈ {N.sci(k)}, computed as the ratio of A\'s largest and smallest singular values (from the exact AᵀA). The Hilbert matrix\'s columns are nearly parallel, and it gets worse fast as it grows.',
    }
    ch, ans, d = digit_choices(r, f['err'], fmt)
    q2 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': fmt,
        'prompt': f'Solving Ax = b in float64 (Gaussian elimination with partial pivoting), with b chosen so the exact solution is all ones: about how many correct digits does x have? (Relative error in the 2-norm.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(f["err"])}. The rule of thumb: float64 carries about 16 digits and solving loses about log₁₀ κ ≈ {N.log10(k):.1f} of them. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    small = f['rres'] < f['err'] / 100
    c, a3 = yes_no(not small)
    q3 = {
        'label': 'Conditioning', 'kind': 'yesno', 'format': fmt,
        'solo': False,
        'prompt': f'The relative residual ‖b − Ax̂‖ / ‖b‖ of that float64 solution x̂ is about {N.pow10(round(N.log10(f["rres"])))}. Is the relative error of x̂ about as small?',
        'choices': c, 'answer': a3,
        'explanation': f'No: computed, the relative residual is {N.sci(f["rres"])} but the relative error is {N.sci(f["err"])}. A small residual says x̂ solves a nearby problem; with κ ≈ {N.sci(k)}, a nearby problem can have a quite different solution.',
    }
    need(small, 'residual not much smaller than error')
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': f'The {n} × {n} Hilbert matrix A: entry (i, j) is 1/(i + j − 1). The system Ax = b has b chosen so the exact solution x is all ones.',
                                                  'matrices': [{'name': 'A', 'rows': [[frac_text(v) for v in row] for row in A]}]},
            'parts': [q1, q2, q3], 'moral': 'A small residual does not mean a small error.', 'inputs': {'size': n * n}}


def cond_parallel(r, exps=(4, 5, 6, 7)):
    k_exp = r.choice(list(exps))
    fmt = 'float64'
    delta = Fr(1, 10 ** k_exp)
    A = [[Fr(1), Fr(1)], [Fr(1), 1 + delta]]
    k = N.cond2(A)
    xt = [Fr(r.choice([3, 7, 9]), 10), Fr(r.choice([2, 4, 6]), 10)]
    f = solve_facts(A, xt, fmt)
    ch, ans = magnitude(r, k, lo=0, hi=20)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': 'About how large is κ₂(A), the condition number of A in the 2-norm? (A property of the exact matrix, computed exactly, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(A) ≈ {N.sci(k)}, computed from A\'s singular values. Its two columns differ by only {N.pow10(-k_exp)} in one entry: nearly parallel.',
    }
    ch, ans, d = digit_choices(r, f['err'], fmt)
    q2 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': fmt,
        'prompt': f'Solving Ax = b in float64 (Gaussian elimination with partial pivoting), with b = Ax for the exact solution x = ({", ".join(N.short(float(v)) for v in xt)}): about how many correct digits does the computed x have? (Relative error in the 2-norm.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(f["err"])}. Rule of thumb: about 16 − log₁₀ κ ≈ {16 - N.log10(k):.0f} digits. Even storing 1 + {N.pow10(-k_exp)} in float64 rounds it, and κ magnifies that. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    ratio = N.cond2([[1, 1], [1, 1 + delta / 10]]) / k
    labels = ['About 10 times larger', 'About 100 times larger', 'About the same']
    got = 0 if 5 < ratio < 20 else (1 if 50 < ratio < 200 else 2)
    q3 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'If the {N.pow10(-k_exp)} in A were 10 times smaller, how would κ₂(A), its 2-norm condition number, change? (Exact, with no floating point.)',
        'choices': [{'label': l} for l in labels], 'answer': got,
        'explanation': f'Computed: κ₂ goes from {N.sci(k)} to {N.sci(k * ratio)}, {ratio:.1f} times larger. Shrinking the gap between the columns tenfold makes κ about tenfold larger.',
    }
    need(got == 0, 'unexpected growth')
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': f'A 2 × 2 matrix whose columns are nearly parallel.',
                                                  'matrices': [{'name': 'A', 'rows': [['1', '1'], ['1', f'1 + {N.pow10(-k_exp)}']]}]},
            'parts': [q1, q2, q3], 'moral': 'Nearly parallel columns make a nearly singular matrix.', 'inputs': {'size': 4}}


# ---------------------------------------------------------------- Friday: stability
STABLE = {
    'log1p': {
        'title': 'log(1 + x) for small x', 'x': 'x',
        'unsafe': ['np.log(1 + x)'], 'safe': ['np.log1p(x)'],
        'run_unsafe': lambda x, f: N.fn('log', N.add(1.0, x, f), f), 'run_safe': lambda x, f: N.fn('log1p', x, f),
        'ref': lambda x: N.ref('log1p', x), 'xs': [-k for k in range(2, 16)],
        'why': 'Adding 1 first rounds x to the spacing near 1; log1p works with x directly.',
        'moral': 'Use the function built for the small case: log1p, expm1.',
    },
    'expm1': {
        'title': 'eˣ − 1 for small x', 'x': 'x',
        'unsafe': ['np.exp(x) - 1'], 'safe': ['np.expm1(x)'],
        'run_unsafe': lambda x, f: N.sub(N.fn('exp', x, f), 1.0, f), 'run_safe': lambda x, f: N.fn('expm1', x, f),
        'ref': lambda x: N.ref('expm1', x), 'xs': [-k for k in range(2, 16)],
        'why': 'exp(x) is close to 1, and subtracting 1 cancels nearly all its digits; expm1 never forms the 1.',
        'moral': 'Use the function built for the small case: log1p, expm1.',
    },
    'quadratic': {
        'title': 'the smaller root of t² + bt + 1 = 0, for large b', 'x': 'b',
        'unsafe': ['(-b + np.sqrt(b*b - 4)) / 2'], 'safe': ['2 / (-b - np.sqrt(b*b - 4))'],
        'run_unsafe': lambda b, f: N.div(N.add(-b, N.fn('sqrt', N.sub(N.mul(b, b, f), 4.0, f), f), f), 2.0, f),
        'run_safe': lambda b, f: N.div(2.0, N.sub(-b, N.fn('sqrt', N.sub(N.mul(b, b, f), 4.0, f), f), f), f),
        'ref': lambda b: (-N.dec(b) + (N.dec(b) ** 2 - 4).sqrt()) / 2, 'xs': list(range(2, 9)),
        'why': 'For large b, −b + √(b² − 4) subtracts two nearly equal numbers; multiplying top and bottom by the other root\'s numerator turns the subtraction into an addition.',
        'moral': 'Rearrange to add, not subtract, nearly equal numbers.',
    },
    'one_minus_cos': {
        'title': '1 − cos x for small x', 'x': 'x',
        'unsafe': ['1 - np.cos(x)'], 'safe': ['2 * np.sin(x / 2)**2'],
        'run_unsafe': lambda x, f: N.sub(1.0, N.fn('cos', x, f), f),
        'run_safe': lambda x, f: N.mul(2.0, (lambda s: N.mul(s, s, f))(N.fn('sin', N.div(x, 2.0, f), f)), f),
        'ref': lambda x: 1 - N.ref('cos', x), 'xs': [-k for k in range(1, 9)],
        'why': 'cos x is nearly 1 for small x, so 1 − cos x cancels; the half-angle form has no subtraction.',
        'moral': 'Rearrange to add, not subtract, nearly equal numbers.',
    },
    'sqrt_diff': {
        'title': '√(x + 1) − √x for large x', 'x': 'x',
        'unsafe': ['np.sqrt(x + 1) - np.sqrt(x)'], 'safe': ['1 / (np.sqrt(x + 1) + np.sqrt(x))'],
        'run_unsafe': lambda x, f: N.sub(N.fn('sqrt', N.add(x, 1.0, f), f), N.fn('sqrt', x, f), f),
        'run_safe': lambda x, f: N.div(1.0, N.add(N.fn('sqrt', N.add(x, 1.0, f), f), N.fn('sqrt', x, f), f), f),
        'ref': lambda x: (N.dec(x) + 1).sqrt() - N.dec(x).sqrt(), 'xs': list(range(2, 15)),
        'why': 'The two square roots agree in most of their digits; multiplying by the conjugate removes the subtraction.',
        'moral': 'Rearrange to add, not subtract, nearly equal numbers.',
    },
}
FRIDAY_KEYS = ['log1p', 'quadratic', 'expm1', 'one_minus_cos']


def stability(r, variant, key=None, fmt='float64'):
    key = key or FRIDAY_KEYS[variant % len(FRIDAY_KEYS)]
    s = STABLE[key]
    half = N.FULL_DIGITS[fmt] // 2
    xs = s['xs']
    # an x where the unsafe version is clearly worse
    e = r.choice(xs[len(xs) // 3: 2 * len(xs) // 3 + 1])
    x = N.round_to(Fr(10) ** e, fmt)
    ref = s['ref'](x)
    du = N.digits_real(N.rel_error(s['run_unsafe'](x, fmt), ref))
    ds = N.digits_real(N.rel_error(s['run_safe'](x, fmt), ref))
    need(ds - du >= 2, 'not clearly worse')
    versions = [{'label': 'Version 1', 'lines': s['unsafe']}, {'label': 'Version 2', 'lines': s['safe']}]
    order = [0, 1]
    r.shuffle(order)
    ch = [dict(versions[i], label=f'Version {k + 1}') for k, i in enumerate(order)]
    safe_at = order.index(1)
    q1 = {
        'label': 'Stability', 'kind': 'version', 'format': fmt,
        'prompt': f'Both compute {s["title"]} in {fmt}. With {s["x"]} = {N.pow10(e)}, which is safe?',
        'choices': ch, 'answer': safe_at,
        'explanation': f'Version {safe_at + 1}. Computed in {fmt} at {s["x"]} = {N.pow10(e)}: {s["safe"][0]} gives {digits_text(N.rel_error(s["run_safe"](x, fmt), ref))}; {s["unsafe"][0]} gives {digits_text(N.rel_error(s["run_unsafe"](x, fmt), ref))}. {s["why"]}',
    }
    rel_u = N.rel_error(s['run_unsafe'](x, fmt), ref)
    ch2, ans2, d = digit_choices(r, rel_u, fmt)
    q2 = {
        'label': 'Stability', 'kind': 'pick', 'format': fmt,
        'prompt': f'At {s["x"]} = {N.pow10(e)}, about how many correct digits does {s["unsafe"][0]} give in {fmt}? (Relative error, against the exact value.)',
        'choices': ch2, 'answer': ans2,
        'explanation': f'Computed: {digits_text(rel_u)}, against the exact value ≈ {N.sci(ref, 9)} (computed to 60 digits). {DIGITS_RULE}',
    }
    # where does the unsafe version first fall below half the digits?
    path = xs
    dig = {k: N.digits_real(N.rel_error(s['run_unsafe'](N.round_to(Fr(10) ** k, fmt), fmt), s['ref'](N.round_to(Fr(10) ** k, fmt)))) for k in path}
    first = next((k for k in path if dig[k] < half), None)
    need(first is not None, 'never loses half')
    i = path.index(first)
    need(i >= 2 and i + 2 < len(path), 'edge')
    candidates = [path[i - 2], first, path[i + 2]] + ([path[i - 4]] if i >= 4 else [])
    need(dig[path[i - 2]] >= half + 1 and dig[first] <= half - 1 + 0.999, 'not clear')
    need(dig[path[i - 1]] >= half, 'not monotone')
    ordered = [c for c in path if c in candidates]
    q3 = {
        'label': 'Stability', 'kind': 'pick', 'format': fmt,
        'prompt': f'As {s["x"]} goes {"down" if xs[0] > xs[-1] else "up"} through these values, at which does {s["unsafe"][0]} first keep fewer than {half} correct digits in {fmt}, half of them? (Relative error, against the exact value.)',
        'choices': [{'label': f'{s["x"]} = {N.pow10(c)}'} for c in ordered], 'answer': ordered.index(first),
        'explanation': f'At {s["x"]} = {N.pow10(first)}. Computed in {fmt}: ' + '; '.join(f'{N.pow10(c)}: {max(0, math.floor(dig[c]))} digits' for c in ordered) + '.',
    }
    # The code lists the versions in the same shuffled order as the choices, so which comes first gives nothing away.
    shown = [line for k, c in enumerate(ch) for line in (f'# Version {k + 1}', *c['lines'])]
    return {'concept': 'stability', 'context': {'kind': 'code', 'title': f'Two ways to compute {s["title"]}, in {fmt}.', 'lines': shown, 'note': f'Every operation is rounded to {fmt}; np.log1p, np.expm1 and the like are correctly rounded.'},
            'parts': [q1, q2, q3], 'moral': s['moral'], 'inputs': {'size': 2}}


# ---------------------------------------------------------------- Saturday: convergence
SHAPES = {'settles': 'Settles: the error falls toward zero', 'oscillates': 'Oscillates: it bounces without settling',
          'diverges': 'Diverges: the error grows', 'stalls': 'Stalls: the error stops falling short of zero'}


def classify(errors, floor):
    """settles, oscillates, diverges or stalls, from measured errors. `floor` is the error a run
    in the format can reach (about u times the answer)."""
    e = [float(x) for x in errors]
    if any(math.isinf(v) or math.isnan(v) for v in e) or e[-1] > 100 * e[0]:
        return 'diverges'
    if e[-1] <= floor:
        return 'settles'
    tail = e[-6:]
    if max(tail) / max(min(tail), 1e-300) < 3 and e[-1] < e[0] / 100:
        return 'stalls'
    if e[-1] > e[0] / 10:
        return 'oscillates'
    return 'settles'


def rate(errors):
    """linear or quadratic, fitted from measured errors before roundoff takes over."""
    e = [float(x) for x in errors if float(x) > 1e-13]
    need(len(e) >= 4, 'too few errors to fit')
    lin = [e[i + 1] / e[i] for i in range(len(e) - 1)]
    quad = [e[i + 1] / e[i] ** 2 for i in range(len(e) - 1)]
    spread = lambda v: max(v[-3:]) / min(v[-3:])
    if spread(quad) < spread(lin) and lin[-1] < 0.05:
        return 'quadratic', quad
    return 'linear', lin


def spark(errors):
    """log10 of the measured errors, for the small pictures (clipped to the plotted range)."""
    out = []
    for v in errors:
        v = float(v)
        out.append(18 if math.isinf(v) else (-17 if v == 0 else max(-17, min(18, math.log10(v)))))
    return [round(x, 2) for x in out]


def run_iteration(step, x0, xstar, fmt, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(step(xs[-1], fmt))
    errs = [abs(Fr(x) - Fr(xstar)) if not math.isinf(x) else math.inf for x in xs]
    return xs, errs


def convergence(r, variant):
    return [conv_cos, conv_newton, conv_jacobi, conv_logistic][variant % 4](r)


_REFERENCE = {}


def reference_sparks():
    """One measured run of each behavior, for the picture choices: every picture is the error of a
    real iteration, never a drawing."""
    if not _REFERENCE:
        f = 'float64'
        xstar = _fixed_point_cos()
        _REFERENCE['settles'] = spark(run_iteration(lambda x, g: N.fn('cos', x, g), 1.0, xstar, f, 30)[1])
        rr = 3.2
        _REFERENCE['oscillates'] = spark(run_iteration(lambda x, g: N.mul(N.mul(rr, x, g), N.sub(1.0, x, g), g), 0.2, 1 - Fr(1) / Fr(rr), f, 30)[1])
        _REFERENCE['diverges'] = spark(run_iteration(lambda x, g: N.mul(-1.6, x, g), 1e-3, 0, f, 30)[1])
        root = Fr(N.dec(2).sqrt())
        _REFERENCE['stalls'] = spark(run_iteration(lambda x, g: N.mul(0.5, N.add(x, N.div(2.0, x, g), g), g), 1.0, root, 'float16', 30)[1])
    return _REFERENCE


def spark_choices(r, shape, measured):
    keys = list(SHAPES)
    r.shuffle(keys)
    ref = reference_sparks()
    return [{'label': SHAPES[k], 'shape': k, 'spark': measured if k == shape else ref[k]} for k in keys], keys.index(shape)


def _conv_puzzle(r, title, lines, xs, errs, fmt, floor, moral, extra_parts=(), steps_shown=6, symbol='x'):
    shape = classify(errs, floor)
    ch, ans = spark_choices(r, shape, spark(errs[:31]))
    q1 = {
        'label': 'Convergence', 'kind': 'spark', 'format': fmt,
        'prompt': f'Run on in {fmt}, what does the error |{symbol}ₖ − {symbol}*| do?',
        'choices': ch, 'answer': ans,
        'explanation': f'It {shape}. Computed: the error goes ' + ', '.join(N.sci(e, 2) for e in errs[:8]) + (' …' if len(errs) > 8 else '') + f' over the first {min(8, len(errs))} iterates.',
    }
    table = {'head': ['k', f'{symbol}ₖ'], 'rows': [[str(i), N.short(x)] for i, x in enumerate(xs[:steps_shown])]}
    return {'context': {'kind': 'iteration', 'title': title, 'lines': lines, 'table': table},
            'parts': [q1, *extra_parts], 'moral': moral, 'shape': shape}


def conv_cos(r):
    fmt = 'float64'
    x0 = r.choice([0.5, 1.0, 1.5])
    xstar = _fixed_point_cos()
    xs, errs = run_iteration(lambda x, f: N.fn('cos', x, f), x0, xstar, fmt, 80)
    kind, ratios = rate(errs)
    rho = abs(float(N.ref('sin', xstar)))
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': 'Does it converge linearly (a fixed factor per step) or quadratically (digits double each step)?',
        'choices': [{'label': 'Linearly'}, {'label': 'Quadratically'}], 'answer': 0 if kind == 'linear' else 1,
        'explanation': f'Linearly: the measured ratio of successive errors settles near {ratios[-2]:.3f}, the size of the slope |−sin x*| ≈ {rho:.3f} at the fixed point.',
    }
    need(kind == 'linear', 'fit')
    spd = -1 / math.log10(rho)
    labels = [1, 6, 30, 200]
    got = min(labels, key=lambda v: abs(math.log(v / spd)))
    need(abs(math.log(got / spd)) < math.log(2), 'steps per digit unclear')
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': f'The error shrinks by a factor of about {rho:.2f} per step. About how many steps does each tenfold drop in the relative error (one more correct digit) take?',
        'choices': [{'label': str(v)} for v in labels], 'answer': labels.index(got),
        'explanation': f'About {spd:.1f}: one digit is a factor of 10, and {rho:.2f}ⁿ = 1/10 for n = −1/log₁₀ {rho:.2f} ≈ {spd:.1f}. Measured: {_steps_per_digit(errs):.1f} steps per digit over the run.',
    }
    return dict(_conv_puzzle(r, f'The fixed-point iteration xₖ₊₁ = cos(xₖ) in float64, from x₀ = {x0}. x* ≈ {float(xstar):.6f} is where cos x = x.',
                             ['x = ' + str(x0), 'for k in range(80):', '    x = np.cos(x)'], xs, errs, fmt, 1e-14,
                             'Linear convergence buys the same number of digits every few steps.', (q2, q3)), concept='convergence')


def _steps_per_digit(errs):
    e = [float(v) for v in errs if float(v) > 1e-14]
    return (len(e) - 1) / (math.log10(e[0]) - math.log10(e[-1]))


def _fixed_point_cos():
    x = N.dec(Fr(7, 10))
    for _ in range(400):
        x = N.dec(Fr(N.ref('cos', Fr(x))))
    return Fr(x)


def conv_newton(r):
    fmt = 'float64'
    a = r.choice([2, 3, 5, 7])
    x0 = float(r.choice([1, 2, 3]))
    xstar = Fr(N.dec(a).sqrt())
    xs, errs = run_iteration(lambda x, f: N.mul(0.5, N.add(x, N.div(float(a), x, f), f), f), x0, xstar, fmt, 8)
    kind, _ = rate(errs)
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': 'Does it converge linearly (a fixed factor per step) or quadratically (digits double each step)?',
        'choices': [{'label': 'Linearly'}, {'label': 'Quadratically'}], 'answer': 0 if kind == 'linear' else 1,
        'explanation': 'Quadratically: measured, each error is about a constant times the square of the one before, so the number of correct digits roughly doubles each step. Newton\'s method does this near a simple root.',
    }
    need(kind == 'quadratic', 'fit')
    rel = N.rel_error(xs[-1], xstar)
    ch, ans, d = digit_choices(r, rel, fmt)
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': f'After 8 steps in float64, about how many correct digits of √{a} does x₈ have? (Relative error.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(rel)}. Quadratic convergence reaches float64\'s limit in a handful of steps; after that, rounding is the only error left. {DIGITS_RULE}',
    }
    return dict(_conv_puzzle(r, f'Newton\'s method for √{a} in float64: xₖ₊₁ = (xₖ + {a}/xₖ) / 2, from x₀ = {int(x0)}. x* = √{a}.',
                             [f'x = {x0}', 'for k in range(8):', f'    x = (x + {a} / x) / 2'], xs, errs, fmt, 1e-14,
                             'Near the answer, Newton doubles the digits each step.', (q2, q3)), concept='convergence')


def conv_jacobi(r):
    fmt = 'float64'
    # A 2 x 2 system; diagonally dominant settles, the swapped one diverges.
    p, q = r.choice([(4, 1), (5, 2), (3, 1), (10, 9)])
    dominant = r.random() < 0.6
    A = [[p, q], [q, p]] if dominant else [[q, p], [p, q]]
    b = [p + q, p + q]
    xstar = N.solve_exact(A, b)
    def step(xv, f):
        x1 = N.div(N.sub(float(b[0]), N.mul(float(A[0][1]), xv[1], f), f), float(A[0][0]), f)
        x2 = N.div(N.sub(float(b[1]), N.mul(float(A[1][0]), xv[0], f), f), float(A[1][1]), f)
        return (x1, x2)
    xs = [(0.0, 0.0)]
    for _ in range(60):
        xs.append(step(xs[-1], fmt))
    errs = [N.vec_rel_error(list(x), xstar) if all(not math.isinf(v) for v in x) else math.inf for x in xs]
    rho = Fr(abs(A[0][1] * A[1][0]), abs(A[0][0] * A[1][1]))
    rho_f = math.sqrt(float(rho))
    shape = classify(errs, 1e-14)
    labels = ['Less than 1: it settles', 'Exactly 1', 'More than 1: it diverges']
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': 'Each step, Jacobi\'s relative error shrinks or grows by about the spectral radius ρ of its iteration matrix. For this A, how big is ρ?',
        'choices': [{'label': l} for l in labels], 'answer': 0 if rho_f < 1 else (1 if rho_f == 1 else 2),
        'explanation': f'ρ = √(|a₁₂a₂₁| / |a₁₁a₂₂|) = √({frac_text(rho)}) ≈ {rho_f:.3f}, computed exactly. ' + ('A diagonal that outweighs the rest of each row keeps ρ below 1.' if rho_f < 1 else 'With the big numbers off the diagonal, each step multiplies the error by more than 1.'),
    }
    parts = [q2]
    if rho_f < 1:
        spd = -1 / math.log10(rho_f)
        labels3 = [1, 3, 12, 50]
        got = min(labels3, key=lambda v: abs(math.log(v / spd)))
        need(abs(math.log(got / spd)) < math.log(1.6), 'steps per digit unclear')
        parts.append({
            'label': 'Convergence', 'kind': 'pick', 'format': fmt,
            'prompt': f'With ρ ≈ {rho_f:.2f}, about how many steps does each tenfold drop in the relative error (one more correct digit) take?',
            'choices': [{'label': str(v)} for v in labels3], 'answer': labels3.index(got),
            'explanation': f'About {spd:.1f}: ρⁿ = 1/10 when n = −1/log₁₀ ρ ≈ {spd:.1f}. Measured over the run: {_steps_per_digit(errs):.1f} steps per digit.',
        })
    title = f'Jacobi\'s method for Ax = b in float64, from x₀ = (0, 0): each step solves row i for xᵢ using the other entry from the step before.'
    lines = [f'A = [[{A[0][0]}, {A[0][1]}], [{A[1][0]}, {A[1][1]}]];  b = [{b[0]}, {b[1]}]', 'x = [0, 0]', 'for k in range(60):',
             '    x = [(b[0] - A[0][1]*x[1]) / A[0][0],', '         (b[1] - A[1][0]*x[0]) / A[1][1]]']
    shown = [x[0] for x in xs]
    base = _conv_puzzle(r, title, lines, shown, errs, fmt, 1e-14,
                        'Jacobi settles when the diagonal dominates; the spectral radius sets the pace.', parts, symbol='x')
    base['parts'][0]['prompt'] = 'Run on in float64, what does the relative error ‖xₖ − x*‖ / ‖x*‖ do (x* the exact solution)?'
    base['context']['table'] = {'head': ['k', 'xₖ'], 'rows': [[str(i), f'({N.short(x[0])}, {N.short(x[1])})'] for i, x in enumerate(xs[:5])]}
    need(shape in ('settles', 'diverges'), 'jacobi shape')
    return dict(base, concept='convergence')


def conv_logistic(r):
    fmt = 'float64'
    rr = r.choice([3.2, 3.3, 2.8, 2.6])
    x0 = 0.2
    xstar = 1 - Fr(1) / Fr(rr)
    xs, errs = run_iteration(lambda x, f: N.mul(N.mul(rr, x, f), N.sub(1.0, x, f), f), x0, xstar, fmt, 80)
    slope = abs(2 - rr)
    labels = ['|g′(x*)| < 1: it settles', '|g′(x*)| > 1: it cannot settle there']
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': fmt,
        'prompt': f'A fixed-point iteration xₖ₊₁ = g(xₖ) settles at x* only if |g′(x*)| < 1. Here g′(x*) = 2 − r = {2 - rr:g}. Which holds?'.replace('= -', '= −'),
        'choices': [{'label': l} for l in labels], 'answer': 0 if slope < 1 else 1,
        'explanation': f'|g′(x*)| = {slope:g}, computed from g′(x) = r(1 − 2x) at x*: ' + ('below 1, so nearby iterates are pulled in.' if slope < 1 else 'above 1, so iterates are pushed away from x* and, here, end up bouncing between two values.'),
    }
    base = _conv_puzzle(r, f'The logistic map xₖ₊₁ = {rr:g}·xₖ(1 − xₖ) in float64, from x₀ = {x0}. Its fixed point is x* = 1 − 1/{rr:g} ≈ {float(xstar):.4f}.',
                        ['x = 0.2', 'for k in range(80):', f'    x = {rr:g} * x * (1 - x)'], xs, errs, fmt, 1e-14,
                        'A fixed point attracts only where the map is flatter than 45 degrees.', (q2,))
    need(base['shape'] in ('settles', 'oscillates'), 'logistic shape')
    return dict(base, concept='convergence')


# ---------------------------------------------------------------- Sunday: the capstones
def capstone(r, variant):
    if variant == 2:  # week 3's daily capstone: log1p, since the launch capstone is 1 − cos x
        return cap_float32_stability(r, key='log1p', strict=True)
    return [cap_refine, cap_sum, cap_float32_stability, cap_newton_half][variant % 4](r)


def cond_matrix(r, target_exp):
    """A 3 x 3 matrix with small whole-number-and-short-decimal entries and kappa near 10^target."""
    for _ in range(400):
        eps = Fr(r.choice([1, 2, 3, 5]), 10 ** r.choice([3, 4, 5, 6]))
        base = [[r.randint(1, 5) for _ in range(3)] for _ in range(2)]
        third = [a + b + (eps if j == 2 else 0) for j, (a, b) in enumerate(zip(base[0], base[1]))]
        A = [[Fr(v) for v in base[0]], [Fr(v) for v in base[1]], third]
        if N.det_exact(A) == 0:
            continue
        k = N.cond2(A)
        if abs(N.log10(k) - target_exp) < 0.5:
            return A, k
    raise Skip('no matrix near the target')


def cap_refine(r):
    A, k = cond_matrix(r, 5)
    xt = [Fr(1), Fr(1), Fr(1)]
    b = [sum(A[i][j] * xt[j] for j in range(3)) for i in range(3)]
    x32, LU, perm = N.solve_gepp(A, b, 'float32')
    e32 = N.vec_rel_error(x32, xt)
    def refine(res_fmt):
        res = N.residual(A, x32, b, res_fmt)
        d = N.lu_solve(LU, perm, [N.round_to(Fr(v), 'float32') for v in res], 'float32')
        return [N.add(x, y, res_fmt) for x, y in zip(x32, d)]
    e64 = N.vec_rel_error(refine('float64'), xt)
    e_same = N.vec_rel_error(refine('float32'), xt)
    ch, ans, d = digit_choices(r, e32, 'float32')
    q1 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': 'float32',
        'prompt': f'κ₂(A) ≈ {N.pow10(round(N.log10(k)))} (2-norm). Solving Ax = b in float32 (Gaussian elimination with partial pivoting), with b chosen so the exact solution is all ones: about how many correct digits does x have? (Relative error in the 2-norm.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e32)}. Rule of thumb: float32\'s 7 digits, less log₁₀ κ ≈ {N.log10(k):.1f}. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    better = N.digits_real(e64) - N.digits_real(e32) >= 2
    c, a2 = yes_no(better)
    q2 = {
        'label': 'Stability', 'kind': 'yesno', 'format': 'float32 and float64',
        'prompt': 'One step of iterative refinement: compute the residual r = b − Ax in float64, solve for the correction d with the same float32 factors, and set x = x + d in float64. Does it gain at least two digits?',
        'choices': c, 'answer': a2,
        'explanation': f'{"Yes" if better else "No"}. Computed: before, {digits_text(e32)}; after one step, {digits_text(e64)}. An accurate residual lets the cheap float32 factors correct their own error.',
    }
    need(better, 'refinement did not help')
    same_helps = N.digits_real(e_same) - N.digits_real(e32) >= 2
    c, a3 = yes_no(same_helps)
    q3 = {
        'label': 'Stability', 'kind': 'yesno', 'format': 'float32',
        'prompt': 'Would the same step help as much if the residual were computed in float32 too?', 'solo': False,
        'choices': c, 'answer': a3,
        'explanation': f'{"Yes" if same_helps else "No"}. Computed: with a float32 residual, {digits_text(e_same)}. The residual is a difference of nearly equal numbers; in float32 it is mostly rounding error, so the correction is too.',
    }
    need(not same_helps, 'float32 residual helped')
    rows = [[_short_frac(v) for v in row] for row in A]
    return {'concept': 'capstone', 'context': {'kind': 'matrix', 'title': 'A 3 × 3 system Ax = b whose third row is nearly the sum of the first two, with b chosen so the exact solution x is all ones.', 'matrices': [{'name': 'A', 'rows': rows}]},
            'parts': [q1, q2, q3], 'moral': 'Compute the residual in higher precision, and cheap factors can still give an accurate answer.', 'inputs': {'size': 9}}


def _short_frac(v):
    v = Fr(v)
    if v.denominator == 1:
        return str(v.numerator)
    s = f'{float(v):.10f}'.rstrip('0')
    need(Fr(s) == v, 'not a short decimal')
    return s


def cap_sum(r, avoid=None):
    fmt = 'float32'
    count = r.choice([c for c in (4096, 8192, 16384) if c != avoid])
    val = N.round_to(Fr(1, 10), fmt)
    exact = count * Fr(val)
    naive = _sum([val] * count, fmt)
    # Kahan's compensated sum, in float32
    s, c = 0.0, 0.0
    for _ in range(count):
        y = N.sub(val, c, fmt)
        t = N.add(s, y, fmt)
        c = N.sub(N.sub(t, s, fmt), y, fmt)
        s = t
    kahan = s
    def pairwise(n):
        if n == 1:
            return val
        h = n // 2
        return N.add(pairwise(h), pairwise(n - h), fmt)
    pw = pairwise(count)
    errs = {'Plain loop': N.rel_error(naive, exact), 'Pairwise (halves, then halves of halves)': N.rel_error(pw, exact), 'Kahan (compensated)': N.rel_error(kahan, exact)}
    ch, ans, d = digit_choices(r, errs['Plain loop'], fmt)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'Adding 0.1 (as stored in float32) {count:,} times in a plain float32 loop: about how many correct digits? (Relative error, against the exact sum of the stored values.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(errs["Plain loop"])}. Each addition rounds to the running sum\'s spacing, and the errors pile up as the sum grows. {DIGITS_RULE}',
    }
    worst = 'Plain loop'
    need(all(N.digits_real(errs[k]) - N.digits_real(errs[worst]) >= 2 for k in errs if k != worst), 'fixes not clearly better')
    labels = list(errs)
    q2 = {
        'label': 'Stability', 'kind': 'pick', 'format': fmt,
        'prompt': 'All three add the same numbers in float32. Which is the least accurate?',
        'choices': [{'label': l} for l in labels], 'answer': labels.index(worst),
        'explanation': 'The plain loop. Computed in float32: ' + '; '.join(f'{k}: {digits_text(v)}' for k, v in errs.items()) + '. Pairwise summation keeps partial sums of similar size; Kahan carries each step\'s lost low bits into the next.',
    }
    f64 = N.rel_error(_sum([val] * count, 'float64'), exact)
    c, a3 = yes_no(N.digits_real(f64) - N.digits_real(errs['Plain loop']) >= 2)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': 'Would a plain loop with a float64 running sum (the same float32 values) also fix it?',
        'choices': c, 'answer': a3,
        'explanation': f'Yes. Computed: a float64 accumulator gives {digits_text(f64)}. A wider accumulator is often the simplest fix.',
    }
    need(a3 == 0, 'float64 did not help')
    return {'concept': 'capstone', 'context': {'kind': 'code', 'title': f'Adding 0.1, {count:,} times, in float32, three ways.',
                                              'lines': ['x = np.float32(0.1)', 's = np.float32(0)', f'for _ in range({count}):', '    s += x            # plain loop', '# pairwise: split in halves, sum each half the same way, add', '# Kahan: carry the low bits each addition loses into the next']},
            'parts': [q1, q2, q3], 'moral': 'Long sums need a better algorithm or a wider accumulator.', 'inputs': {'size': 3}}


def cap_float32_stability(r, key=None, strict=False):
    key = key or r.choice(['log1p', 'sqrt_diff', 'one_minus_cos'])
    p = stability(r, 0, key=key, fmt='float32')
    s = STABLE[key]
    # Also: does float64 rescue the unsafe version at the same x?
    xexp = next(k for k in s['xs'] if N.pow10(k) in p['parts'][0]['prompt'])
    x32 = N.round_to(Fr(10) ** xexp, 'float32')
    ref = s['ref'](x32)
    d64 = N.digits_real(N.rel_error(s['run_unsafe'](x32, 'float64'), ref))
    d32s = N.digits_real(N.rel_error(s['run_safe'](x32, 'float32'), ref))
    labels = ['The safe formula in float32', 'The unsafe formula in float64']
    better = 0 if d32s >= d64 else 1
    need(abs(d32s - d64) >= 1, 'too close to call')
    # A float32 result can land closer than float32's 7 digits by luck; that is not a fair comparison.
    # (Daily capstones only: published Unlimited questions stay exactly as they are.)
    need(not strict or math.floor(d32s) <= N.FULL_DIGITS['float32'] and math.floor(d64) <= N.FULL_DIGITS['float64'], 'more digits than the format carries')
    q = {
        'label': 'Stability', 'kind': 'pick', 'format': 'float32 and float64',
        'solo': False,
        'prompt': f'At the same {s["x"]}, which gives more correct digits: the safe formula in float32, or the unsafe one in float64? (Relative error, against the exact value.)',
        'choices': [{'label': l} for l in labels], 'answer': better,
        'explanation': f'Computed: the safe formula in float32 gives {max(0, math.floor(d32s))} digits; the unsafe one in float64 gives {max(0, math.floor(d64))}. ' + ('The right formula in a small format beats the wrong one in a large format.' if better == 0 else 'Here float64\'s extra digits outlast the cancellation.'),
    }
    p['parts'] = [p['parts'][0], p['parts'][1], q]
    p['concept'] = 'capstone'
    # The moral follows what was computed: which side won.
    p['moral'] = ('Fix the formula before you reach for more precision.' if better == 0
                  else 'More precision only delays cancellation; the right formula removes it.')
    return p


def cap_newton_half(r):
    a = r.choice([2, 3, 5])
    xstar = Fr(N.dec(a).sqrt())
    out = {}
    for fmt in ('float16', 'float32', 'float64'):
        xs, errs = run_iteration(lambda x, f: N.mul(0.5, N.add(x, N.div(float(a), x, f), f), f), N.round_to(1, fmt), xstar, fmt, 12)
        out[fmt] = (xs, errs, N.rel_error(xs[-1], xstar))
    xs16, errs16, rel16 = out['float16']
    shape = classify(errs16, float(N.unit_roundoff('float64')) * 10)
    need(shape == 'stalls', f'float16 Newton {shape}')
    ch, ans = spark_choices(r, shape, spark(errs16))
    q1 = {
        'label': 'Convergence', 'kind': 'spark', 'format': 'float16',
        'prompt': f'Run in float16, what does the error |xₖ − √{a}| do, measured against the exact √{a}?',
        'choices': ch, 'answer': ans,
        'explanation': 'It stalls. Computed: ' + ', '.join(N.sci(e, 2) for e in errs16[:8]) + ' … Newton converges quickly, but float16 cannot get closer to √' + str(a) + ' than its spacing allows.',
    }
    ch, ans, d = digit_choices(r, out['float32'][2], 'float32')
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'float32',
        'prompt': f'The same 12 steps in float32: about how many correct digits of √{a}? (Relative error.)',
        'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(out["float32"][2])}. Where the iteration stops improving is set by the format, not by the method. {DIGITS_RULE}',
    }
    c, a3 = yes_no(N.digits_real(out['float64'][2]) >= N.digits_real(out['float32'][2]) + 2)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': 'Would float64 reach more correct digits than float32 with the same 12 steps? (Relative error.)',
        'choices': c, 'answer': a3,
        'explanation': f'Yes. Computed: float64 gives {digits_text(out["float64"][2])}. Twelve Newton steps are plenty; the format is the limit.',
    }
    need(a3 == 0, 'float64 not better')
    table = {'head': ['k', 'xₖ (float16)'], 'rows': [[str(i), N.short(x)] for i, x in enumerate(xs16[:6])]}
    return {'concept': 'capstone', 'context': {'kind': 'iteration', 'title': f'Newton\'s method for √{a}, xₖ₊₁ = (xₖ + {a}/xₖ) / 2, from x₀ = 1, run in float16, float32 and float64.',
                                              'lines': ['x = dtype(1)', 'for k in range(12):', f'    x = (x + dtype({a}) / x) / dtype(2)'], 'table': table},
            'parts': [q1, q2, q3], 'moral': 'A fast method still stops where the format runs out of digits.', 'inputs': {'size': 3}}


# ---------------------------------------------------------------- Unlimited: tap in order
def order_formulas(r):
    """Three ways to compute one quantity, from most to least accurate (computed)."""
    key = r.choice(['log1p', 'expm1', 'sqrt_diff', 'one_minus_cos'])
    s = STABLE[key]
    fmt = 'float64'
    e = r.choice(s['xs'][len(s['xs']) // 3: 2 * len(s['xs']) // 3 + 1])
    x = N.round_to(Fr(10) ** e, fmt)
    ref = s['ref'](x)
    options = [
        ('Safe formula, float64', s['safe'][0], s['run_safe'](x, 'float64')),
        ('Unsafe formula, float64', s['unsafe'][0], s['run_unsafe'](x, 'float64')),
        ('Unsafe formula, float32', s['unsafe'][0].replace('np.', 'np32.'), s['run_unsafe'](N.round_to(x, 'float32'), 'float32')),
    ]
    digs = [N.digits_real(N.rel_error(v, ref)) for _, _, v in options]
    order = sorted(range(3), key=lambda i: -digs[i])
    need(all(digs[order[i]] - digs[order[i + 1]] >= 2 for i in range(2)), 'not clearly ordered')
    shown = [0, 1, 2]
    r.shuffle(shown)
    if shown == order:
        shown = shown[1:] + shown[:1]
    return {
        'concept': 'stability', 'level': 5,
        'context': {'kind': 'snippets', 'title': f'Three ways to compute {s["title"]}, at {s["x"]} = {N.pow10(e)}.'},
        'parts': [{
            'label': 'Stability', 'kind': 'order', 'format': 'float64 and float32',
            'prompt': f'Tap these in order, from most to least accurate at {s["x"]} = {N.pow10(e)} (np32 means the same function in float32).',
            'choices': [{'title': options[i][0], 'lines': [options[i][1]]} for i in shown],
            'answer': [shown.index(i) for i in order],
            'explanation': 'Computed: ' + '; '.join(f'{options[i][0]}: {max(0, math.floor(digs[i]))} digits' for i in order) + '.',
        }],
        'moral': 'The formula matters more than the format.',
    }


def order_sums(r):
    fmt = 'float32'
    count = r.choice([1000, 3000])
    small = N.round_to(Fr(1, 10 ** r.choice([8, 9])), fmt)
    big = 1.0
    vals = [big] + [small] * count
    exact = Fr(big) + count * Fr(small)
    opts = {
        'Largest first, in float32': _sum(vals, fmt),
        'Smallest first, in float32': _sum(list(reversed(vals)), fmt),
        'Largest first, with a float64 running sum': _sum(vals, 'float64'),
    }
    digs = {k: N.digits_real(N.rel_error(v, exact)) for k, v in opts.items()}
    order = sorted(opts, key=lambda k: -digs[k])
    need(all(digs[order[i]] - digs[order[i + 1]] >= 1 for i in range(2)), 'not clearly ordered')
    names = list(opts)
    shown = [0, 1, 2]
    r.shuffle(shown)
    if [names[i] for i in shown] == order:
        shown = shown[1:] + shown[:1]
    return {
        'concept': 'cancellation', 'level': 3,
        'context': {'kind': 'snippets', 'title': f'Adding one 1 and {count:,} copies of {N.sci(small)} (stored in float32), three ways.'},
        'parts': [{
            'label': 'Precision', 'kind': 'order', 'format': 'float32 and float64',
            'prompt': 'Tap these in order, from most to least accurate. (Relative error, against the exact sum of the stored values.)',
            'choices': [{'title': names[i], 'lines': [_sum_line(names[i])]} for i in shown],
            'answer': [shown.index(names.index(k)) for k in order],
            'explanation': 'Computed: ' + '; '.join(f'{k}: {max(0, math.floor(digs[k])) if digs[k] != math.inf else "every"} digits' for k in order) + '.',
        }],
        'moral': 'Order and accumulator width both decide what a sum keeps.',
    }


def _sum_line(name):
    return {'Largest first, in float32': 's32 = sum32(sorted(vals, reverse=True))',
            'Smallest first, in float32': 's32 = sum32(sorted(vals))',
            'Largest first, with a float64 running sum': 's64 = sum64(sorted(vals, reverse=True))'}[name]


# ---------------------------------------------------------------- driver
THEMES = {
    'shapes': (1, shapes), 'precision': (2, fp_basics), 'cancellation': (3, cancellation),
    'conditioning': (4, conditioning), 'stability': (5, stability), 'convergence': (6, convergence),
    'capstone': (7, capstone),
}


# Particular objects, by name, for days that must not repeat their neighbors (the launch week).
PICKS = {
    'hilbert3': lambda r, v: cond_hilbert(r, 3),
    'sqrt_diff': lambda r, v: stability(r, 0, key='sqrt_diff'),
    'jacobi': lambda r, v: conv_jacobi(r),
    'cos_float32': lambda r, v: cap_float32_stability(r, key='one_minus_cos', strict=True),  # the other float32 capstone (Dec 27) is log1p
}


def make(theme, seed, variant, pick=None):
    level, f = THEMES[theme]
    if pick:
        f = PICKS[pick]
    reasons = {}
    for attempt in range(60):
        r = random.Random(f'{seed}#{attempt}')
        try:
            p = f(r, variant)
            p.setdefault('level', level)
            p['seed'] = f'{seed}#{attempt}'
            return p
        except Skip as e:
            reasons[str(e)] = reasons.get(str(e), 0) + 1
    raise SystemExit(f'{theme} {seed}: no clear puzzle in 60 draws: {reasons}')


def make_order(kind, seed):
    f = {'formulas': order_formulas, 'sums': order_sums}[kind]
    for attempt in range(60):
        try:
            p = f(random.Random(f'{seed}#{attempt}'))
            p['seed'] = f'{seed}#{attempt}'
            return p
        except Skip:
            continue
    raise SystemExit(f'order {kind} {seed}: no clear puzzle')


def main():
    req = json.load(sys.stdin)
    out = {'days': [make(d['theme'], d['seed'], d.get('variant', 0), d.get('pick')) for d in req.get('days', [])],
           'unlimited': [make(u['theme'], u['seed'], u.get('variant', 0)) for u in req.get('unlimited', [])],
           'orders': [make_order(o['kind'], o['seed']) for o in req.get('orders', [])]}
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()

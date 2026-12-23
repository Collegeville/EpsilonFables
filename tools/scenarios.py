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


# ================================================================ Phase 2: the weeks from Monday 2027-01-04
# New objects only, reached through PHASE2 below, so no earlier daily or Unlimited puzzle changes.
# Week w of Phase 2 uses object kind w % 4 of its weekday with parameter set w // 4: every kind is
# drawn three times, each time with different sizes, formats or numbers, so no object repeats.
SUB = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
NONZERO = [-3, -2, -1, 1, 2, 3]


def _sqrt60(q):
    """√q to 60 digits, as an exact Fraction of that decimal."""
    from decimal import localcontext
    with localcontext() as c:
        c.prec = N.PREC
        return Fr(N.dec(q).sqrt())


def _picks(r, right, wrong, limit=4):
    """Choices from a right label and distinct wrong ones, shuffled."""
    labels = [right] + [w for w in dict.fromkeys(wrong) if w != right][:limit - 1]
    need(len(labels) >= 3, 'too few distinct choices')
    return shuffle_with_answer(r, [{'label': x} for x in labels], 0)


def _versions(r, safe_lines, unsafe_lines):
    """Two versions of the same computation, in a random order. Returns (choices, safe index, shown lines)."""
    versions = [{'label': 'Version 1', 'lines': unsafe_lines}, {'label': 'Version 2', 'lines': safe_lines}]
    order = [0, 1]
    r.shuffle(order)
    ch = [dict(versions[i], label=f'Version {k + 1}') for k, i in enumerate(order)]
    shown = [line for k, c in enumerate(ch) for line in (f'# Version {k + 1}', *c['lines'])]
    return ch, order.index(1), shown


def _steps_choice(spd, labels):
    got = min(labels, key=lambda v: abs(math.log(v / spd)))
    need(abs(math.log(got / spd)) < math.log(1.6), 'steps per digit unclear')
    return [{'label': str(v)} for v in labels], labels.index(got)


def _result_text(relerr):
    return 'the exact answer' if relerr == 0 else digits_text(relerr)


def _digits_word(relerr):
    d = N.correct_digits(relerr) if relerr != math.inf else 0
    return 'every digit (exact)' if d is None else f'{d} digit{"" if d == 1 else "s"}'


# ---------------------------------------------------------------- Phase 2 Monday: shapes and rank
def p2_outer(r, m, n):
    v = [r.choice(NONZERO) for _ in range(m)]
    w = [r.choice(NONZERO) for _ in range(n)]
    P = N.matmul_exact(N.mat([[a] for a in v]), N.mat([w]))
    rank = N.rank_exact(P)
    need(rank == 1, 'outer product rank')
    ch, ans = _picks(r, f'{m} × {n}', [f'{n} × {m}', '1 × 1', f'{m} × 1', f'1 × {n}'])
    q1 = {
        'label': 'Shape', 'kind': 'pick',
        'prompt': f'v is a column of {m} numbers and w a column of {n}. What shape is the outer product v wᵀ?',
        'choices': ch, 'answer': ans,
        'explanation': f'{len(P)} × {len(P[0])}: v is {m} × 1 and wᵀ is 1 × {n}. The inner sizes (1 and 1) match and disappear. Computed by multiplying them.',
    }
    ranks = list(range(1, min(m, n) + 1))
    q2 = {
        'label': 'Shape', 'kind': 'pick',
        'prompt': 'What is the rank of v wᵀ (the number of linearly independent columns)?',
        'choices': [{'label': str(x)} for x in ranks], 'answer': ranks.index(rank),
        'explanation': f'Rank {rank}, computed exactly with fractions. Column j of v wᵀ is v times the j-th entry of w, so every column is a multiple of v.',
    }
    return {'concept': 'shapes', 'context': {'kind': 'matrix', 'title': 'Two columns of whole numbers, v and w.', 'matrices': [grid('v', [[a] for a in v]), grid('w', [[a] for a in w])]},
            'parts': [q1, q2], 'moral': 'An outer product of two vectors has rank one, however big it is.', 'inputs': {'size': m + n}}


def p2_gram(r, m, n):
    A = rand_matrix(r, m, n)
    dependent = r.random() < 0.5
    if dependent:  # the last column a multiple of the first
        c = r.choice([2, -1, -2])
        for row in A:
            row[n - 1] = c * row[0]
    need(all(any(row[j] for row in A) for j in range(n)), 'zero column')
    At = [list(col) for col in zip(*A)]
    G = N.matmul_exact(N.mat(At), N.mat(A))
    H = N.matmul_exact(N.mat(A), N.mat(At))
    dg, dh = N.det_exact(G), N.det_exact(H)
    ra = N.rank_exact(A)
    need((dg == 0) == dependent and dh == 0, 'unexpected determinants')
    ch, ans = _picks(r, f'{n} × {n}', [f'{m} × {m}', f'{m} × {n}', f'{n} × {m}'])
    q1 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': f'A is {m} × {n}. What shape is AᵀA?', 'choices': ch, 'answer': ans,
        'explanation': f'{len(G)} × {len(G[0])}: Aᵀ is {n} × {m} and A is {m} × {n}, so the inner size {m} disappears. Computed by multiplying them.',
    }
    c2, a2 = yes_no(dg != 0)
    q2 = {
        'label': 'Shape', 'kind': 'yesno', 'prompt': 'Is AᵀA invertible?', 'choices': c2, 'answer': a2,
        'explanation': f'{"Yes" if dg != 0 else "No"}: det(AᵀA) = {str(dg).replace("-", "−")}, computed exactly. In general, AᵀA is invertible exactly when the columns of A are independent.',
    }
    c3, a3 = yes_no(dh != 0)
    q3 = {
        'label': 'Shape', 'kind': 'yesno', 'prompt': f'Is AAᵀ ({m} × {m}) invertible?', 'choices': c3, 'answer': a3,
        'explanation': f'No: det(AAᵀ) = {dh}, computed exactly. AAᵀ has the same rank as A, {ra}' + (f' (its last column is a multiple of the first)' if dependent else '') + f', which is at most {n}, the number of columns, and less than {m}.',
    }
    return {'concept': 'shapes', 'context': {'kind': 'matrix', 'title': f'A tall {m} × {n} matrix of whole numbers.', 'matrices': [grid('A', A)]},
            'parts': [q1, q2, q3], 'moral': 'AᵀA and AAᵀ both have the rank of A, whatever their size.', 'inputs': {'size': m * n}}


def p2_wide(r, m, n):
    A = rand_matrix(r, m, n)
    dependent = r.random() < 0.5
    if dependent:
        A[m - 1] = [a + b for a, b in zip(A[0], A[1])] if m >= 3 else [2 * a for a in A[0]]
    need(all(any(v != 0 for v in row) for row in A), 'zero row')
    rank = N.rank_exact(A)
    need(rank >= m - 1 and (rank < m) == dependent, 'rank')
    q1 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': 'What is the rank of A?',
        'choices': [{'label': str(v)} for v in range(1, m + 1)], 'answer': rank - 1,
        'explanation': f'Rank {rank}, computed exactly with fractions: ' + (('the last row is the sum of the first two.' if m >= 3 else 'the second row is twice the first.') if dependent else 'every row is independent of the others.'),
    }
    nulls = list(range(n - m, n))
    q2 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': 'How many independent solutions does Ax = 0 have (the dimension of the null space of A)?',
        'choices': [{'label': str(v)} for v in nulls], 'answer': nulls.index(n - rank),
        'explanation': f'{n - rank}: A has {n} columns and rank {rank}, and the columns left over, {n} − {rank}, each give an independent solution. Computed exactly.',
    }
    bs = ', '.join(f'b{str(i + 1).translate(SUB)}' for i in range(m))
    c3, a3 = yes_no(rank == m)
    q3 = {
        'label': 'Shape', 'kind': 'yesno', 'prompt': f'Does Ax = b have a solution for every right-hand side b = ({bs})?', 'choices': c3, 'answer': a3,
        'explanation': ('Yes: computed, A has rank {0}, as many as its rows, so its columns reach every b.' if rank == m else 'No: computed, A has rank {0}, fewer than its {1} rows, so its columns reach only part of the space of right-hand sides.').format(rank, m),
    }
    return {'concept': 'shapes', 'context': {'kind': 'matrix', 'title': f'A wide {m} × {n} matrix of whole numbers.', 'matrices': [grid('A', A)]},
            'parts': [q1, q2, q3], 'moral': 'Rank plus the dimension of the null space equals the number of columns.', 'inputs': {'size': m * n}}


def p2_triangular(r, n):
    A = [[(r.choice([-4, -3, -2, -1, 1, 2, 3, 4]) if i == j else (r.randint(-3, 3) if j > i else 0)) for j in range(n)] for i in range(n)]
    zero = r.random() < 0.5
    if zero:
        k = r.randrange(n)
        A[k][k] = 0
    det = N.det_exact(A)
    diag = [A[i][i] for i in range(n)]
    trace = sum(diag)
    prod_nz = math.prod(v for v in diag if v != 0)
    num = lambda v: str(v).replace('-', '−')
    wrong = [num(trace), num(-det), '0', num(prod_nz), num(sum(A[0]))]
    ch, ans = _picks(r, num(det), wrong)
    q1 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': 'What is det(A), the determinant of A?', 'choices': ch, 'answer': ans,
        'explanation': f'{num(det)}, computed exactly. A is upper triangular (zeros below the diagonal), so its determinant is the product of the diagonal entries.',
    }
    rank = N.rank_exact(A)
    q2 = {
        'label': 'Shape', 'kind': 'pick', 'prompt': 'What is the rank of A?',
        'choices': [{'label': str(v)} for v in range(n - 2, n + 1)], 'answer': rank - (n - 2),
        'explanation': f'Rank {rank}, computed exactly with fractions. ' + ('No diagonal entry is zero, so every column brings a new direction.' if rank == n else 'A zero on the diagonal makes A singular, but the other columns stay independent.'),
    }
    need(rank >= n - 1, 'rank too low')
    return {'concept': 'shapes', 'context': {'kind': 'matrix', 'title': f'An upper triangular {n} × {n} matrix of whole numbers.', 'matrices': [grid('A', A)]},
            'parts': [q1, q2], 'moral': 'A triangular matrix shows its determinant on its diagonal.', 'inputs': {'size': n * n}}


# ---------------------------------------------------------------- Phase 2 Tuesday: floating-point basics
def p2_integers(r, fmt, e):
    p = N.FORMATS[fmt][0]
    n = 2 ** (p + e)
    g = 2 ** (e + 1)  # the gap between n and the next number
    half = g // 2
    s1 = N.add(float(n), float(half), fmt)
    s3 = N.add(float(n), float(3 * half), fmt)
    need(s1 == n and s3 == n + 2 * g, 'not the expected ties')
    gap2 = Fr(2) ** (N._floor_log2(Fr(2 * n)) - (p - 1))
    need(N.round_to(2 * n + gap2, fmt) == 2 * n + gap2 and N.round_to(Fr(2 * n) + gap2 * Fr(3, 4), fmt) != 2 * n + gap2 * Fr(3, 4), 'gap')
    ch, ans = _picks(r, f'{int(s3):,}', [f'{n + g:,}', f'{n + 3 * half:,}', f'{n:,}'])
    py = fmt == 'float64'
    q1c, q1a = yes_no(s1 == n)
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': fmt,
        'prompt': f'In {fmt}, with n = {N.pow2(p + e)} = {n:,}, does n + {half} come out exactly equal to n?', 'choices': q1c, 'answer': q1a,
        'explanation': f'Yes: computed in {fmt}, n + {half} rounds back to n. {fmt} keeps {p} significant bits, so from {N.pow2(p + e)} up the numbers are {g} apart, and n + {half} falls exactly between n and n + {g}.',
    }
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In {fmt}, what does n + {3 * half} give?', 'choices': ch, 'answer': ans,
        'explanation': f'{int(s3):,}: computed in {fmt}. n + {3 * half} is exactly halfway between n + {g} and n + {2 * g}, and a tie goes to the neighbor whose last bit is even, n + {2 * g}.',
    }
    gaps = [g // 2 or 1, g, 2 * g, 4 * g] if g > 1 else [1, 2, 4, 8]
    gaps = sorted(set(gaps + [int(gap2)]))[:4]
    need(int(gap2) in gaps, 'gap choices')
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In {fmt}, what is the gap between 2n = {2 * n:,} and the next larger {fmt} number?',
        'choices': [{'label': str(x)} for x in gaps], 'answer': gaps.index(int(gap2)),
        'explanation': f'{int(gap2)}: computed as the next {fmt} number after 2n, minus 2n. Each power of two doubles the gap.',
    }
    lines = ([f'n = 2.0**{p + e}   # {n:,}', f'n + {half}', f'n + {3 * half}'] if py else
             [f'n = np.{fmt}(2**{p + e})   # {n:,}', f'n + np.{fmt}({half})', f'n + np.{fmt}({3 * half})'])
    title = 'Python, where every float is float64.' if py else f'NumPy, {"single precision (float32)" if fmt == "float32" else fmt}.'
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': title, 'lines': lines},
            'parts': [q1, q2, q3], 'moral': 'Past a power of two, whole numbers are skipped, and ties go to even.', 'inputs': {'size': 2}}


def p2_underflow(r, fmt, k, j):
    a = N.round_to(Fr(1, 10 ** k), fmt)
    prod = N.mul(a, a, fmt)
    need(prod == 0, 'no underflow')
    ch, ans = _picks(r, '0', [f'about {N.pow10(-2 * k)}', 'inf', f'about {N.pow10(-k)}'])
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'In {fmt}, what is {N.pow10(-k)} × {N.pow10(-k)}?', 'choices': ch, 'answer': ans,
        'explanation': f'0: computed in {fmt}. The exact product, about {N.pow10(-2 * k)}, is less than half the smallest positive {fmt} number, so it rounds to zero (underflow).',
    }
    emin = N.FORMATS[fmt][1]
    tiny = Fr(2) ** emin
    ch, ans = magnitude(r, tiny, lo=-400, hi=0)
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': fmt,
        'prompt': f'About how big is the smallest positive normal {fmt} number (the smallest with all its significant bits)?', 'choices': ch, 'answer': ans,
        'explanation': f'{N.pow2(emin)} ≈ {N.sci(tiny)}, computed from the format. Below it, subnormal numbers fill the gap to zero with fewer and fewer significant bits.',
    }
    b = N.round_to(Fr(1, 10 ** j), fmt)
    p2v = N.mul(a, b, fmt)
    c3, a3 = yes_no(p2v == 0)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': fmt,
        'prompt': f'In {fmt}, is {N.pow10(-k)} × {N.pow10(-j)} zero?', 'choices': c3, 'answer': a3,
        'explanation': f'No: computed in {fmt}, it is {N.show(p2v)}' + (', a normal number.' if abs(Fr(p2v)) >= tiny else ', a subnormal number: tiny, with fewer significant bits, but not zero.'),
    }
    need(p2v != 0, 'second product underflows')
    py = fmt == 'float64'
    lines = [f'a = 1e-{k}', 'a * a', f'a * 1e-{j}'] if py else [f'a = np.{fmt}(1e-{k})', 'a * a', f'a * np.{fmt}(1e-{j})']
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'Python, where every float is float64.' if py else f'NumPy, {fmt}.', 'lines': lines},
            'parts': [q1, q2, q3], 'moral': 'Numbers too small for the format quietly become zero.', 'inputs': {'size': 2}}


def p2_tenth_loop(r, step, count):
    st = N.round_to(Fr(step), 'float64')
    s = 0.0
    for _ in range(count):
        s = N.add(s, st, 'float64')
    target = Fr(step) * count
    need(target.denominator == 1, 'target')
    T = int(target)
    need(s != T, 'exact')
    c1, a1 = yes_no(s == T)
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': f'In float64 (Python floats), after adding {step} to s = 0 {count} times, is s == {T}.0 True?', 'choices': c1, 'answer': a1,
        'explanation': f'False: computed in float64, s is a different number from {T}.0. {step} has no exact binary form, so it is rounded when stored, and every addition rounds again.',
    }
    nb = N.round_to(Fr(T) + (Fr(T) * N.epsilon('float64') if s < T else -Fr(T) * N.epsilon('float64') / 2), 'float64')
    ch, ans = _picks(r, N.short(s), [f'{T}.0', N.short(nb)])
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'float64',
        'prompt': 'What does print(s) show in float64?', 'choices': ch, 'answer': ans,
        'explanation': f'It shows {N.show(s)} (computed in float64). Python prints the shortest decimal that reads back as the same number; the rounding errors of the {count} additions add up instead of cancelling.',
    }
    s32 = 0.0
    st32 = N.round_to(Fr(step), 'float32')
    for _ in range(count):
        s32 = N.add(s32, st32, 'float32')
    c3, a3 = yes_no(s32 == T)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float32',
        'prompt': f'With np.float32({step}) added {count} times in float32 instead, does the sum equal {T} exactly?', 'choices': c3, 'answer': a3,
        'explanation': f'{"Yes" if s32 == T else "No"}: computed in float32, the sum is {N.show(s32)}. ' + ('Here the float32 errors happen to cancel; a different count would not be so lucky.' if s32 == T else 'Fewer bits, bigger roundings: float32 misses too.'),
    }
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': 'Python, where every float is float64.', 'lines': ['s = 0.0', f'for _ in range({count}):', f'    s += {step}', f's == {T}.0']},
            'parts': [q1, q2, q3], 'moral': 'Repeated additions of a rounded step add up their rounding errors.', 'inputs': {'size': 2}}


def p2_cast_back(r, num, den, low='float16'):
    x = N.round_to(Fr(num, den), 'float64')
    y32 = N.round_to(x, 'float32')
    y16 = N.round_to(x, low)
    shown = f'{num}/{den}' if den != 10 else f'0.{num}'
    c1, a1 = yes_no(y32 == x)
    need(y32 != x, 'exact in float32')
    q1 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': 'In float64, does np.float64(np.float32(x)) == x come out True?', 'choices': c1, 'answer': a1,
        'explanation': f'False: computed, the float32 copy of x is rounded to fewer bits, and converting it back to float64 fills the rest with zeros, not with the lost bits of {shown}.',
    }
    e32 = N.rel_error(y32, x)
    ch, ans, d = digit_choices(r, e32, 'float64')
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': 'float32 and float64',
        'prompt': 'About how many correct digits of x does np.float64(np.float32(x)) keep? (Relative error, against x as stored in float64.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e32)}. That is float32\'s precision: the float64 container does not restore anything. {DIGITS_RULE}',
    }
    e16 = N.rel_error(y16, x)
    lowname = 'np.float16' if low == 'float16' else 'bfloat16'
    ch, ans, d = digit_choices(r, e16, 'float64')
    q3 = {
        'label': 'Precision', 'kind': 'pick', 'format': f'{low} and float64',
        'prompt': f'And through {low} instead, np.float64({lowname}(x)): about how many correct digits? (Relative error, against x as stored in float64.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e16)}. {low} keeps {N.FORMATS[low][0]} significant bits, about {N.FULL_DIGITS[low]} decimal digits. {DIGITS_RULE}',
    }
    return {'concept': 'precision', 'context': {'kind': 'code', 'title': f'Python (float64), with x = {shown}, cast down and back up.', 'lines': [f'x = {num} / {den}', 'y = np.float64(np.float32(x))', f'z = np.float64({lowname}(x))']},
            'parts': [q1, q2, q3], 'moral': 'Casting down loses digits, and casting back up never brings them back.', 'inputs': {'size': 2}}


# ---------------------------------------------------------------- Phase 2 Wednesday: cancellation and order
def p2_variance(r, fmt, shift, offsets):
    xs = [Fr(shift + d) for d in offsets]
    need(all(N.round_to(v, fmt) == v for v in xs), 'data not exact')
    n = len(xs)
    mean = sum(xs) / n
    exact = sum((v - mean) ** 2 for v in xs) / (n - 1)
    f = fmt
    fx = [float(v) for v in xs]
    s = _sum(fx, f)
    s2 = _sum([N.mul(v, v, f) for v in fx], f)
    one = N.div(N.sub(s2, N.div(N.mul(s, s, f), float(n), f), f), float(n - 1), f)
    m = N.div(s, float(n), f)
    two = N.div(_sum([(lambda dv: N.mul(dv, dv, f))(N.sub(v, m, f)) for v in fx], f), float(n - 1), f)
    e1, e2 = N.rel_error(one, exact), N.rel_error(two, exact)
    need(N.digits_real(e2) - N.digits_real(e1) >= 2, 'one-pass not clearly worse')
    ch, ans, d = digit_choices(r, min(e1, Fr(1)), f)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': f'In {f}, about how many correct digits does the one-pass formula give? (Relative error, against the exact variance, {frac_text(exact)}.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in {f}: the one-pass formula gives {N.show(one)}, so {digits_text(e1)}. Σx² and (Σx)²/n are both about {N.sci(Fr(s2), 3)} and agree in nearly every digit; their difference is mostly the rounding error in each. {DIGITS_RULE}',
    }
    safe = ['m = np.sum(x) / n', 'v = np.sum((x - m)**2) / (n - 1)']
    unsafe = ['v = (np.sum(x*x) - np.sum(x)**2 / n) / (n - 1)']
    ch2, ans2, shown = _versions(r, safe, unsafe)
    q2 = {
        'label': 'Precision', 'kind': 'version', 'format': f,
        'prompt': f'Both compute the sample variance of x in {f}. Which is safe?', 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}, the two-pass formula. Computed in {f}: it gives {_result_text(e2)}. Subtracting the mean first leaves small numbers, so nothing large cancels.',
    }
    data = ', '.join(str(shift + d) for d in offsets)
    lines = [f'x = np.array([{data}], dtype=np.{f})', 'n = len(x)', *shown]
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'The sample variance of {n} numbers near {N.pow10(round(math.log10(shift)))}, in {f}, two ways.', 'lines': lines,
                                                  'note': f'Every operation is rounded to {f}.'},
            'parts': [q2, q1], 'moral': 'Subtract the mean before you square, not after.', 'inputs': {'size': 3}}


DERIV = {
    'exp_fwd': {'name': 'eˣ at x = 1', 'x': Fr(1), 'f': 'exp', 'kind': 'forward', 'exact': lambda: N.ref('exp', 1), 'exact_text': 'e ≈ 2.718',
                'line': 'd = (np.exp(x + h) - np.exp(x)) / h', 'hs': [4, 8, 12], 'small': 13, 'rule': 'truncation error about h/2, relative'},
    'log_fwd': {'name': 'ln x at x = 2', 'x': Fr(2), 'f': 'log', 'kind': 'forward', 'exact': lambda: N.dec(Fr(1, 2)), 'exact_text': '1/2',
                'line': 'd = (np.log(x + h) - np.log(x)) / h', 'hs': [3, 8, 13], 'small': 14, 'rule': 'truncation error about h/4, relative'},
    'sin_ctr': {'name': 'sin x at x = 1', 'x': Fr(1), 'f': 'sin', 'kind': 'central', 'exact': lambda: N.ref('cos', 1), 'exact_text': 'cos 1 ≈ 0.5403',
                'line': 'd = (np.sin(x + h) - np.sin(x - h)) / (2 * h)', 'hs': [2, 5, 8, 11], 'small': 13, 'rule': 'truncation error about h²/6, relative'},
}


def p2_derivative(r, key):
    s = DERIV[key]
    f = 'float64'
    x = float(s['x'])
    exact = s['exact']()
    def d(k):
        h = N.round_to(Fr(1, 10 ** k), f)
        if s['kind'] == 'forward':
            num = N.sub(N.fn(s['f'], N.add(x, h, f), f), N.fn(s['f'], x, f), f)
            return N.div(num, h, f)
        num = N.sub(N.fn(s['f'], N.add(x, h, f), f), N.fn(s['f'], N.sub(x, h, f), f), f)
        return N.div(num, N.mul(2.0, h, f), f)
    es = s['small']
    e_small = N.rel_error(d(es), exact)
    ch, ans, dg = digit_choices(r, e_small, f)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': f'With h = {N.pow10(-es)}, about how many correct digits of the derivative does d have, in float64? (Relative error, against the exact derivative.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in float64: {digits_text(e_small)}. The two function values agree in nearly all their digits, so the subtraction keeps mostly their rounding errors, and dividing by a tiny h magnifies them. {DIGITS_RULE}',
    }
    digs = {k: N.digits_real(N.rel_error(d(k), exact)) for k in s['hs']}
    best = max(digs, key=lambda k: digs[k])
    need(all(digs[best] - v >= 2 for k, v in digs.items() if k != best), 'best h not clear')
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': 'Which step h gives the most correct digits in float64? (Relative error, against the exact derivative.)',
        'choices': [{'label': f'h = {N.pow10(-k)}'} for k in s['hs']], 'answer': s['hs'].index(best),
        'explanation': f'h = {N.pow10(-best)}. Computed in float64: ' + '; '.join(f'{N.pow10(-k)}: {max(0, math.floor(v))} digits' for k, v in digs.items()) + f'. A large h has {s["rule"]}; a small h has rounding error that grows like u/h. The best h balances the two.',
    }
    title = f'A {s["kind"]} difference for the derivative of {s["name"]}, in float64 (the exact derivative is {s["exact_text"]}).'
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': title, 'lines': [f'x = {x}', 'h = 10.0**-k   # k varies', s['line']],
                                                  'note': 'Every operation is rounded to float64; np.exp, np.log and np.sin are correctly rounded.'},
            'parts': [q1, q2], 'moral': 'A smaller step is not always better: below the sweet spot, cancellation wins.', 'inputs': {'size': 3}}


def p2_series(r, kind, xv, fmt, K):
    f = fmt
    x = N.round_to(Fr(xv), f)
    if kind == 'exp':
        ref = N.ref('exp', -Fr(x))
        t, s, big = 1.0, 1.0, Fr(1)
        for k in range(1, K):
            t = N.div(N.mul(t, -x, f), float(k), f)
            s = N.add(s, t, f)
            big = max(big, abs(Fr(t)))
        t2, s2 = 1.0, 1.0
        for k in range(1, K):
            t2 = N.div(N.mul(t2, x, f), float(k), f)
            s2 = N.add(s2, t2, f)
        safe_val = N.div(1.0, s2, f)
        one = '1.0' if f == 'float64' else f'np.{f}(1)'
        unsafe = [f't = s = {one}', f'for k in range(1, {K}):', '    t = t * (-x) / k', '    s = s + t']
        safe = [f't = s = {one}', f'for k in range(1, {K}):', '    t = t * x / k', '    s = s + t', 's = 1 / s']
        what, value_text = f'e⁻ˣ at x = {xv}', f'e⁻{str(xv).translate(N.SUPERSCRIPT)}'
        why = 'The terms of the series for eˣ are all positive, so nothing cancels; dividing 1 by the sum loses nothing.'
        direct = f'Summing the alternating series for e⁻ˣ term by term (t = t * (−x) / k)'
        ask = 'Which is safe?'
        moral = 'A sum of huge terms with opposite signs cannot deliver a tiny answer.'
    else:  # sin by its Taylor series, without and with first subtracting 2π multiples
        ref = N.ref('sin', Fr(x))
        def series(y):
            t, s, big = y, y, abs(Fr(y))
            y2 = N.mul(y, y, f)
            for k in range(1, K):
                t = N.div(N.mul(t, -y2, f), float((2 * k) * (2 * k + 1)), f)
                s = N.add(s, t, f)
                big = max(big, abs(Fr(t)))
            return s, big
        s, big = series(x)
        six_pi = N.mul(6.0, N.round_to(Fr(_pi_dec()), 'float64'), f)
        safe_val, _ = series(N.sub(x, six_pi, f))
        unsafe = ['t = s = x', f'for k in range(1, {K}):', '    t = t * (-x*x) / ((2*k) * (2*k + 1))', '    s = s + t']
        safe = ['y = x - 6 * np.pi   # the same sine, near 0', 't = s = y', f'for k in range(1, {K}):', '    t = t * (-y*y) / ((2*k) * (2*k + 1))', '    s = s + t']
        what, value_text = f'sin x at x = {xv}', f'sin {xv}'
        why = 'Near 0 the series has small terms that shrink at once, so there is nothing large to cancel.'
        direct = f'Summing the series at x = {xv} itself, without subtracting 6π'
        ask = 'Which keeps more correct digits? (Relative error, against the exact value.)'
        moral = 'Large terms that cancel cost digits: reduce the argument first.'
    eu, es_ = N.rel_error(s, ref), N.rel_error(safe_val, ref)
    need(N.digits_real(es_) - N.digits_real(eu) >= 2, 'safe not clearly better')
    ch, ans, dg = digit_choices(r, min(eu, Fr(1)), f)
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': f'{direct}, in {f}: about how many correct digits of {value_text} does s have? (Relative error, against the exact value.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in {f}: {digits_text(eu)}, against the exact value ≈ {N.sci(ref, 4)}. The terms grow to {N.sci(big)} before they shrink, and each carries a rounding error near u times its size, about {N.sci(big * N.unit_roundoff(f))}, against an answer of {N.sci(ref)}: the digits below that rounding error are lost. {DIGITS_RULE}',
    }
    ch2, ans2, shown = _versions(r, safe, unsafe)
    q2 = {
        'label': 'Precision', 'kind': 'version', 'format': f,
        'prompt': f'Both compute {what} in {f}. {ask}', 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}. Computed in {f}: it gives {digits_text(es_)}. {why}',
    }
    fx = f'x = {xv}.0' if f == 'float64' else f'x = np.{f}({xv})'
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'Two ways to sum the Taylor series for {what}, in {f}.', 'lines': [fx, *shown],
                                                  'note': f'Every operation is rounded to {f}.' + (' np.pi is π rounded to float64.' if kind == 'sin' else '')},
            'parts': [q2, q1], 'moral': moral, 'inputs': {'size': 3}}


_PI = []


def _pi_dec():
    """π to 60 digits (Machin's formula)."""
    if not _PI:
        from decimal import Decimal, localcontext
        with localcontext() as c:
            c.prec = N.PREC + 20
            def arctan_inv(n):
                x = Decimal(1) / n
                x2 = x * x
                term, total, k = x, x, 0
                while True:
                    term = -term * x2
                    k += 1
                    t = term / (2 * k + 1)
                    if abs(t) < Decimal(10) ** -(N.PREC + 15):
                        break
                    total += t
                return total
            _PI.append(16 * arctan_inv(5) - 4 * arctan_inv(239))
    return _PI[0]


def p2_counter(r, fmt, step, count):
    f = fmt
    st = float(step)
    s = 0.0
    for _ in range(count):
        s = N.add(s, st, f)
    total = Fr(step) * count
    need(Fr(s) < total, 'no stall')
    stall = Fr(s)
    show = lambda v: f'{float(v):,.0f}' if Fr(v).denominator == 1 else str(float(v))
    ch, ans = _picks(r, show(stall), [show(2 * stall), show(total), show(stall / 2)])
    stepw = 'a 1' if step == 1 else f'{step}'
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': f'Adding {step} to a {f} running sum, starting at 0, {count:,} times: what is the sum at the end?', 'choices': ch, 'answer': ans,
        'explanation': f'{show(stall)}: computed in {f}. Once the sum reaches {show(stall)}, the {f} numbers there are {show(2 * Fr(step))} apart, so adding {step} is a tie that rounds back to even: the sum stops growing.',
    }
    def pairwise(n):
        if n == 1:
            return st
        h = n // 2
        return N.add(pairwise(h), pairwise(n - h), f)
    pw = pairwise(count)
    c2, a2 = yes_no(Fr(pw) == total)
    q2 = {
        'label': 'Precision', 'kind': 'yesno', 'format': f,
        'prompt': f'Adding the same {count:,} copies of {step} pairwise in {f} (halves, then halves of halves), does the sum come out exactly {show(total)}?', 'choices': c2, 'answer': a2,
        'explanation': f'{"Yes" if Fr(pw) == total else "No"}: computed in {f}, pairwise summation gives {show(pw)}. Every partial sum adds two numbers of similar size, and each of them is exact in {f}.',
    }
    need(Fr(pw) == total, 'pairwise not exact')
    s32 = 0.0
    for _ in range(count):
        s32 = N.add(s32, st, 'float32')
    c3, a3 = yes_no(Fr(s32) == total)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float32',
        'prompt': f'With a float32 running sum instead (the same loop), is the final sum exact?', 'choices': c3, 'answer': a3,
        'explanation': f'{"Yes" if a3 == 0 else "No"}: computed in float32, the sum is {show(s32)}. float32 counts by {step} exactly up to {N.sci(Fr(2) ** 24 * Fr(step))}.',
    }
    need(a3 == 0, 'float32 not exact')
    tname = {'float16': 'np.float16', 'bfloat16': 'bfloat16'}[f]
    return {'concept': 'cancellation', 'context': {'kind': 'code', 'title': f'A running sum in {f}: adding {step}, {count:,} times.', 'lines': [f's = {tname}(0)', f'for _ in range({count}):', f'    s += {tname}({step})']},
            'parts': [q1, q2, q3], 'moral': 'A low-precision running sum stops growing long before the count is done.', 'inputs': {'size': 3}}


# ---------------------------------------------------------------- Phase 2 Thursday: conditioning
def p2_vandermonde(r, nodes):
    n = len(nodes)
    V = lambda ts: [[Fr(t) ** j for j in range(len(ts))] for t in ts]
    A = V(nodes)
    k = N.cond2(A)
    xt = [Fr(1, i + 1) for i in range(n)]
    f = solve_facts(A, xt, 'float64')
    ch, ans = magnitude(r, k, lo=0, hi=20)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': 'About how large is κ₂(A), the condition number of A in the 2-norm? (A property of the exact matrix, computed exactly, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(A) ≈ {N.sci(k)}, computed from A\'s singular values (from the exact AᵀA). The columns 1, t, t², … grow alike across the nodes, so they point in nearly the same direction.',
    }
    ch, ans, d = digit_choices(r, f['err'], 'float64')
    q2 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': 'float64',
        'prompt': 'Solving Ax = b in float64 (Gaussian elimination with partial pivoting), with b chosen so the exact solution is x = (1, 1/2, 1/3, …): about how many correct digits does x have? (Relative error in the 2-norm.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(f["err"])}. Rule of thumb: float64\'s 16 digits, less log₁₀ κ ≈ {N.log10(k):.1f}. b is rounded when stored, and κ magnifies that. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    step = Fr(nodes[1]) - Fr(nodes[0])
    more = list(nodes) + [Fr(nodes[-1]) + step]
    ratio = N.cond2(V(more)) / k
    # Brackets, not a rounded factor: the value must sit well inside one (at least 20% from an edge).
    buckets = [(0, 10, 'Less than 10 times larger'), (10, 100, 'Between 10 and 100 times larger'), (100, math.inf, 'More than 100 times larger')]
    got = next(i for i, (a, b, _) in enumerate(buckets) if a <= ratio < b)
    need(ratio >= buckets[got][0] * 1.2 and ratio <= buckets[got][1] / 1.2, 'growth too near a bracket edge')
    q3 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'With one more node, t = {frac_text(more[-1])} (a {n + 1} × {n + 1} matrix), how would κ₂, the 2-norm condition number, change? (Exact, with no floating point.)',
        'choices': [{'label': b[2]} for b in buckets], 'answer': got,
        'explanation': f'Computed: κ₂ goes from {N.sci(k)} to {N.sci(k * ratio)}, {ratio:.0f} times larger. Each extra power of t makes the columns more alike.',
    }
    ts = ', '.join(frac_text(t) for t in nodes)
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': f'The {n} × {n} Vandermonde matrix A for the nodes t = {ts}: row i is (1, tᵢ, tᵢ², …), as in fitting a polynomial through {n} points. The system Ax = b has b chosen so the exact solution is x = ({", ".join(frac_text(v) for v in xt)}).',
                                                  'matrices': [{'name': 'A', 'rows': [[frac_text(v) for v in row] for row in A]}]},
            'parts': [q1, q2, q3], 'moral': 'Monomials 1, t, t², … make an ill-conditioned basis.', 'inputs': {'size': n * n}}


def _char_poly(M):
    """Coefficients c (c[0] = 1) of det(λI − M), exactly (Faddeev–LeVerrier)."""
    n = len(M)
    M = N.mat(M)
    c = [Fr(1)]
    Mk = [[Fr(0)] * n for _ in range(n)]
    I = [[Fr(int(i == j)) for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        Mk = N.matmul_exact(M, [[Mk[i][j] + c[-1] * I[i][j] for j in range(n)] for i in range(n)])
        c.append(-sum(Mk[i][i] for i in range(n)) / k)
    return c


def _roots_near(c, guesses):
    """Real roots of the polynomial c near each guess, by Newton's method in 80-digit decimals."""
    from decimal import Decimal, localcontext
    out = []
    with localcontext() as ctx:
        ctx.prec = N.PREC + 20
        cd = [N.dec(v) for v in c]
        for g in guesses:
            x = Decimal(g) if not isinstance(g, Decimal) else g
            for _ in range(200):
                p, dp = Decimal(0), Decimal(0)
                for a in cd:
                    dp = dp * x + p
                    p = p * x + a
                if dp == 0:
                    break
                step = p / dp
                x -= step
                if abs(step) < Decimal(10) ** -(N.PREC + 5):
                    break
            out.append(x)
    return out


def p2_eigen(r, n, k, a):
    eps = Fr(1, 10 ** k)
    J = [[Fr(a) if i == j else (Fr(1) if j == i + 1 else Fr(0)) for j in range(n)] for i in range(n)]
    S = [[Fr(a) if i == j else (Fr(1) if abs(i - j) == 1 else Fr(0)) for j in range(n)] for i in range(n)]
    Jp = [row[:] for row in J]
    Jp[n - 1][0] += eps
    Sp = [row[:] for row in S]
    Sp[n - 1][0] += eps
    # The changed Jordan block has (λ − a)ⁿ = ε, checked from its characteristic polynomial.
    cj = _char_poly(Jp)
    binom = [Fr(math.comb(n, i)) * (-a) ** i for i in range(n + 1)]
    need(cj[:-1] == binom[:-1] and cj[-1] == binom[-1] - eps, 'Jordan polynomial')
    move_j = Fr(_nth_root(eps, n))
    # The symmetric one: every eigenvalue followed from its old value, exactly to 60 digits.
    old = [N.dec(a) + 2 * _cos_dec(Fr(i + 1, n + 1)) for i in range(n)]
    c0, c1 = _char_poly(S), _char_poly(Sp)
    r0 = _roots_near(c0, old)
    r1 = _roots_near(c1, r0)
    move_s = max(abs(Fr(x1) - Fr(x0)) for x0, x1 in zip(r0, r1))
    need(move_s > 0, 'no move')
    ch, ans = magnitude(r, move_j, lo=-20, hi=0)
    root = '√ε' if n == 2 else ('∛ε' if n == 3 else f'ε to the power 1/{n}')
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'If the bottom-left entry of A changes by ε = {N.pow10(-k)}, about how far do its eigenvalues move? (Exact, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'About {N.sci(move_j)}, computed exactly: the changed matrix has (λ − {a}){str(n).translate(N.SUPERSCRIPT)} = ε, so every eigenvalue moves by {root}. A change of {N.pow10(-k)} becomes a move of {N.sci(move_j)}.',
    }
    ch, ans = magnitude(r, move_s, lo=-20, hi=0)
    q2 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'The same change, ε = {N.pow10(-k)} in the bottom-left entry, made to the symmetric matrix B: about how far do its eigenvalues move? (Exact, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'About {N.sci(move_s)}, computed from the exact characteristic polynomial, its roots found to 60 digits: no more than the change itself. B is symmetric, so its eigenvalues are perfectly conditioned; A is a Jordan block with a single eigenvector, and that makes its eigenvalue extremely sensitive.',
    }
    show = lambda M: [[frac_text(v) for v in row] for row in M]
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': f'Two {n} × {n} matrices with {a} on the diagonal: A is a Jordan block (1s just above the diagonal, every eigenvalue {a}); B is symmetric (1s on both sides of the diagonal).',
                                                  'matrices': [{'name': 'A', 'rows': show(J)}, {'name': 'B', 'rows': show(S)}]},
            'parts': [q1, q2], 'moral': 'Symmetric matrices have well-conditioned eigenvalues; defective ones can be very sensitive.', 'inputs': {'size': 2 * n * n}}


def _nth_root(q, n):
    from decimal import localcontext
    with localcontext() as c:
        c.prec = N.PREC + 20
        return (N.dec(q).ln() / n).exp()


def _cos_dec(frac_of_pi):
    """cos(fraction × π) to 60 digits."""
    return N._trig('cos', _pi_dec() * N.dec(frac_of_pi))


DET_TRAPS = [
    {'A': ('0.1', 5), 'B': [['1', '1000'], ['0', '1']]},
    {'A': ('0.01', 3), 'B': [['100', '99'], ['99', '98']]},
    {'A': ('10', 4), 'B': [['1', '2'], ['2', '4.001']]},
]


def p2_det_trap(r, case):
    c = DET_TRAPS[case]
    val, n = c['A']
    A = [[Fr(val) if i == j else Fr(0) for j in range(n)] for i in range(n)]
    B = [[Fr(v) for v in row] for row in c['B']]
    da, db = N.det_exact(A), N.det_exact(B)
    ka, kb = N.cond2(A), N.cond2(B)
    need(abs(ka - 1) < 1e-9, 'kappa of a multiple of I')
    dtext = lambda d: (N.pow10(round(N.log10(abs(d)))) if abs(d) != 1 and Fr(10) ** round(N.log10(abs(d))) == abs(d) else frac_text(abs(d))) if d > 0 else '−' + frac_text(-d)
    ch, ans = magnitude(r, Fr(ka), lo=0, hi=20)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'det(A) = {dtext(da)}. About how large is κ₂(A), the condition number of A in the 2-norm? (Exact, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(A) = {N.sci(ka)}, computed exactly: A is {val} times the identity, so every direction is scaled alike and a solve loses nothing. The determinant, {dtext(da)}, only measures how A scales volume.',
    }
    ch, ans = magnitude(r, kb, lo=0, hi=20)
    q2 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': f'det(B) = {dtext(db)}. About how large is κ₂(B), the condition number of B in the 2-norm? (Exact, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(B) ≈ {N.sci(kb)}, computed from B\'s singular values: one direction is stretched far more than another. A determinant of {dtext(db)} says nothing about that.',
    }
    title = f'Two matrices: A is the {n} × {n} identity times {val}, and B is 2 × 2.'
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': title, 'matrices': [{'name': 'A', 'rows': [[val if i == j else '0' for j in range(n)] for i in range(n)]}, {'name': 'B', 'rows': c['B']}]},
            'parts': [q1, q2], 'moral': 'The determinant measures volume, not closeness to singular; κ₂ does.', 'inputs': {'size': 4}}


NEAR_SINGULAR = {'sum': ('nearly the sum of the first two', lambda a, b: a + b),
                 'diff': ('nearly the first minus the second', lambda a, b: a - b),
                 'combo': ('nearly twice the first minus the second', lambda a, b: 2 * a - b)}


def p2_near_singular(r, kind, target):
    words, comb = NEAR_SINGULAR[kind]
    for _ in range(400):
        eps = Fr(r.choice([1, 2, 3, 5]), 10 ** r.choice(range(max(1, target - 4), target + 1)))
        base = [[r.randint(1, 6) for _ in range(3)] for _ in range(2)]
        j = r.randrange(3)
        third = [Fr(comb(a, b)) + (eps if jj == j else 0) for jj, (a, b) in enumerate(zip(base[0], base[1]))]
        A = [[Fr(v) for v in base[0]], [Fr(v) for v in base[1]], third]
        if N.det_exact(A) == 0:
            continue
        k = N.cond2(A)
        if abs(N.log10(k) - target) < 0.5:
            break
    else:
        raise Skip('no matrix near the target')
    xt = [Fr(1)] * 3
    f64 = solve_facts(A, xt, 'float64')
    try:
        f32 = solve_facts(A, xt, 'float32')
    except ZeroDivisionError:
        raise Skip('a zero pivot in float32')
    ch, ans = magnitude(r, k, lo=0, hi=20)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick',
        'prompt': 'About how large is κ₂(A), the condition number of A in the 2-norm? (A property of the exact matrix, computed exactly, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(A) ≈ {N.sci(k)}, computed from A\'s singular values. The third row is {words}, off by a single small entry, so A is close to a singular matrix.',
    }
    ch, ans, d = digit_choices(r, f64['err'], 'float64')
    q2 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': 'float64',
        'prompt': 'Solving Ax = b in float64 (Gaussian elimination with partial pivoting), with b chosen so the exact solution is all ones: about how many correct digits does x have? (Relative error in the 2-norm.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(f64["err"])}. Rule of thumb: about 16 − log₁₀ κ ≈ {16 - N.log10(k):.0f} digits. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    d32 = N.digits_real(f32['err'])
    A32 = N.round_matrix(A, 'float32')
    singular32 = ''
    if N.det_exact(A32) == 0:
        moved = [(_short_frac(v), N.short(w)) for row, row32 in zip(A, A32) for v, w in zip(row, row32) if Fr(w) != v]
        singular32 = f' Worse, the float32 copy of A is exactly singular: {moved[0][0]} rounds to {moved[0][1].rstrip("0").rstrip(".") if "." in moved[0][1] else moved[0][1]}, so the small entry that kept A invertible is gone.'
    need(d32 < 0.7 or d32 >= 1.3, 'float32 digit count unclear')
    c3, a3 = yes_no(d32 >= 1)
    q3 = {
        'label': 'Conditioning', 'kind': 'yesno', 'format': 'float32',
        'prompt': 'The same solve in float32 (Gaussian elimination with partial pivoting): does x keep at least one correct digit? (Relative error in the 2-norm.)', 'choices': c3, 'answer': a3,
        'explanation': f'{"Yes" if d32 >= 1 else "No"}. Computed: {digits_text(f32["err"])}. float32 carries about 7 digits, and κ ≈ {N.sci(k)} takes about {N.log10(k):.0f} of them.' + singular32,
    }
    return {'concept': 'conditioning', 'context': {'kind': 'matrix', 'title': f'A 3 × 3 system Ax = b whose third row is {words}, with b chosen so the exact solution x is all ones.',
                                                  'matrices': [{'name': 'A', 'rows': [[_short_frac(v) for v in row] for row in A]}]},
            'parts': [q1, q2, q3], 'moral': 'The digits a solve keeps are the format\'s digits less log₁₀ κ.', 'inputs': {'size': 9}}


# ---------------------------------------------------------------- Phase 2 Friday: stability
def p2_hypot(r, fmt, mant, e):
    f = fmt
    x, y = N.round_to(Fr(mant[0]) * Fr(10) ** e, f), N.round_to(Fr(mant[1]) * Fr(10) ** e, f)
    ref = _sqrt60(Fr(x) ** 2 + Fr(y) ** 2)
    sq = N.add(N.mul(x, x, f), N.mul(y, y, f), f)
    naive = sq if math.isinf(sq) else N.fn('sqrt', sq, f)
    m, s = max(abs(x), abs(y)), min(abs(x), abs(y))
    q = N.div(s, m, f)
    safe = N.mul(m, N.fn('sqrt', N.add(1.0, N.mul(q, q, f), f), f), f)
    # Exact when safe² equals x² + y² as rationals; otherwise measure against the 60-digit root.
    es = 0 if Fr(safe) ** 2 == Fr(x) ** 2 + Fr(y) ** 2 else N.rel_error(safe, ref)
    need(es <= 4 * N.unit_roundoff(f), 'safe version not accurate')
    big = e > 0
    need(math.isinf(naive) if big else naive == 0, 'naive survives')
    exact_word = f'{N.sci(ref)}'
    ch, ans = _picks(r, N.short(naive), [exact_word, 'nan', '0.0' if big else 'inf'])
    q1 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'With x = {mant[0]} × {N.pow10(e)} and y = {mant[1]} × {N.pow10(e)}, what does np.sqrt(x*x + y*y) return in {f}?', 'choices': ch, 'answer': ans,
        'explanation': f'{N.short(naive)}: computed in {f}. x*x is already ' + ('too big for the format, so it overflows to inf' if big else 'too small for the format, so it underflows to 0') + f', though the answer, {exact_word}, is an ordinary {f} number.',
    }
    unsafe_l = ['np.sqrt(x*x + y*y)']
    safe_l = ['m = max(abs(x), abs(y)); s = min(abs(x), abs(y))', 'm * np.sqrt(1 + (s/m)**2)']
    ch2, ans2, shown = _versions(r, safe_l, unsafe_l)
    q2 = {
        'label': 'Stability', 'kind': 'version', 'format': f,
        'prompt': f'Both compute √(x² + y²) in {f}. Which is safe for x = {mant[0]} × {N.pow10(e)} and y = {mant[1]} × {N.pow10(e)}?', 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}. Computed in {f}: it gives {N.show(safe)}, {"exactly the true length of the stored " + f + " x and y" if es == 0 else "relative error " + N.sci(es) + ", as accurate as " + f + " allows"}. Dividing by the larger of the two first keeps every intermediate value near 1. (np.hypot does this for you.)',
    }
    # The first power of ten whose square overflows, or the last whose square underflows to zero.
    ks = range(-400, 400)
    if big:
        kk = next(j for j in ks if math.isinf(N.mul(N.round_to(Fr(10) ** j, f), N.round_to(Fr(10) ** j, f), f)))
        prompt3 = f'In {f}, what is the smallest power of ten t for which t*t overflows?'
        why = f'{N.pow10(kk)}: computed in {f}, {N.pow10(kk - 1)} squared still fits and {N.pow10(kk)} squared does not. The largest {f} number is {N.sci(N.largest(f))}, and its square root is {N.sci(_sqrt60(N.largest(f)))}.'
    else:
        kk = max(j for j in ks if j < 0 and N.mul(N.round_to(Fr(10) ** j, f), N.round_to(Fr(10) ** j, f), f) == 0)
        prompt3 = f'In {f}, what is the largest power of ten t for which t*t underflows to 0?'
        tiny = Fr(2) ** (N.FORMATS[f][1] - N.FORMATS[f][0] + 1)
        why = f'{N.pow10(kk)}: computed in {f}, {N.pow10(kk)} squared rounds to 0 and {N.pow10(kk + 1)} squared does not. The smallest positive {f} number (a subnormal) is {N.sci(tiny)}.'
    ch3, ans3 = magnitude(r, Fr(10) ** kk, lo=-400, hi=400, prefix='')
    q3 = {'label': 'Stability', 'kind': 'pick', 'format': f, 'prompt': prompt3, 'choices': ch3, 'answer': ans3, 'explanation': why}
    xs = f'x, y = {mant[0]}e{e}, {mant[1]}e{e}' if f == 'float64' else f'x, y = np.{f}({mant[0]}e{e}), np.{f}({mant[1]}e{e})'
    return {'concept': 'stability', 'context': {'kind': 'code', 'title': f'Two ways to compute the length √(x² + y²) in {f}.', 'lines': [xs, *shown], 'note': f'Every operation is rounded to {f}; np.sqrt is correctly rounded.'},
            'parts': [q2, q1, q3], 'moral': 'Scale before you square: intermediate results can overflow or underflow when the answer would not.', 'inputs': {'size': 2}}


def _dot(a, b, f):
    s = 0.0
    for x, y in zip(a, b):
        s = N.add(s, N.mul(x, y, f), f)
    return s


def gram_schmidt(cols, f, method):
    Q = []
    for a in cols:
        v = list(a)
        for _ in range(2 if method == 'cgs2' else 1):
            if method == 'mgs':
                for q in Q:
                    c = _dot(q, v, f)
                    v = [N.sub(vi, N.mul(c, qi, f), f) for vi, qi in zip(v, q)]
            else:
                cs = [_dot(q, v, f) for q in Q]
                for c, q in zip(cs, Q):
                    v = [N.sub(vi, N.mul(c, qi, f), f) for vi, qi in zip(v, q)]
        nrm = N.fn('sqrt', _dot(v, v, f), f)
        Q.append([N.div(vi, nrm, f) for vi in v])
    return Q


def loss_of_orthogonality(Q):
    return max(abs(sum((Fr(a) * Fr(b) for a, b in zip(Q[i], Q[j])), Fr(0))) for i in range(len(Q)) for j in range(i))


def p2_gram_schmidt(r, fmt, k):
    f = fmt
    e = N.round_to(Fr(1, 10 ** k), f)
    cols = [[1.0, e, 0.0, 0.0], [1.0, 0.0, e, 0.0], [1.0, 0.0, 0.0, e]]
    loss = {m: loss_of_orthogonality(gram_schmidt(cols, f, m)) for m in ('cgs', 'mgs', 'cgs2')}
    need(N.digits_real(loss['mgs']) - N.digits_real(loss['cgs']) >= 2 and N.digits_real(loss['cgs2']) - N.digits_real(loss['mgs']) >= 2, 'not clearly ordered')
    ch, ans = magnitude(r, loss['cgs'], lo=-20, hi=0)
    kept = N.sub(N.add(1.0, N.mul(e, e, f), f), 1.0, f)
    if kept == 0:
        lost = f'ε² = {N.pow10(-2 * k)} is lost entirely when 1 + ε² is rounded, so to {f} the three columns look almost identical.'
    else:
        lost = f'ε² = {N.pow10(-2 * k)} keeps only {_digits_word(N.rel_error(kept, Fr(e) ** 2))} when 1 + ε² is rounded, so to {f} the three columns look nearly identical.'
    q1 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'After classical Gram-Schmidt in {f}, about how big is the largest |qᵢᵀqⱼ| for i ≠ j? (Exactly orthogonal vectors give 0.)', 'choices': ch, 'answer': ans,
        'explanation': f'About {N.sci(loss["cgs"])}, computed from the {f} vectors: q₂ and q₃ are far from orthogonal. {lost}',
    }
    cl = ['for j in range(3):', '    c = Q[:, :j].T @ A[:, j]      # all at once', '    v = A[:, j] - Q[:, :j] @ c', '    Q[:, j] = v / np.linalg.norm(v)']
    ml = ['for j in range(3):', '    v = A[:, j]', '    for i in range(j):            # one at a time', '        v = v - (Q[:, i] @ v) * Q[:, i]', '    Q[:, j] = v / np.linalg.norm(v)']
    ch2, ans2, shown = _versions(r, ml, cl)
    q2 = {
        'label': 'Stability', 'kind': 'version', 'format': f,
        'prompt': f'Which keeps q₁, q₂, q₃ closer to orthogonal in {f}?', 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}, modified Gram-Schmidt. Computed in {f}: its largest |qᵢᵀqⱼ| is {N.sci(loss["mgs"])}, against {N.sci(loss["cgs"])} for classical. Projecting the updated vector, one direction at a time, removes the error each step leaves.',
    }
    ch3, ans3 = magnitude(r, loss['cgs2'], lo=-20, hi=0)
    q3 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'Classical Gram-Schmidt with reorthogonalization (every projection done twice) in {f}: about how big is the largest |qᵢᵀqⱼ| now?', 'choices': ch3, 'answer': ans3,
        'explanation': f'About {N.sci(loss["cgs2"])}, computed: {"at or below" if loss["cgs2"] <= N.unit_roundoff(f) else "near"} the unit roundoff of {f}, {N.sci(N.unit_roundoff(f))}. "Twice is enough": the second pass removes what the first left behind, which is why Krylov solvers such as GMRES reorthogonalize.',
    }
    names = {'float64': 'Python floats (float64)', 'float32': 'float32'}
    return {'concept': 'stability', 'context': {'kind': 'matrix', 'title': f'Orthonormalizing the columns of A in {f}, with ε = {N.pow10(-k)}: two versions of Gram-Schmidt.', 'matrices': [{'name': 'A', 'rows': [['1', '1', '1'], [N.pow10(-k), '0', '0'], ['0', N.pow10(-k), '0'], ['0', '0', N.pow10(-k)]]}],
                                                'lines': shown, 'note': f'Every operation is rounded to {f}; the norm is a correctly rounded square root. qᵢ is column i of Q.'},
            'parts': [q1, q2, q3], 'moral': 'Classical Gram-Schmidt loses orthogonality; modified or repeated Gram-Schmidt keeps it.', 'inputs': {'size': 12}}


def p2_euler(r, lam, h_text, hs):
    f = 'float64'
    h = N.round_to(Fr(h_text), f)
    L = float(lam)
    def run(hh, implicit=False, steps=50):
        y, peak = 1.0, Fr(1)
        for _ in range(steps):
            y = N.div(y, N.add(1.0, N.mul(hh, L, f), f), f) if implicit else N.sub(y, N.mul(N.mul(hh, L, f), y, f), f)
            peak = max(peak, abs(Fr(y)))
        return y, peak
    ye, _ = run(h)
    yi, _ = run(h, True)
    ch, ans = magnitude(r, abs(Fr(ye)), lo=-40, hi=40)
    q1 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'Explicit Euler with h = {h_text}, 50 steps from y₀ = 1, in float64: about how big is |y₅₀|? (The exact solution has decayed to e⁻{str(round(lam * Fr(h_text) * 50)).translate(N.SUPERSCRIPT)}.)', 'choices': ch, 'answer': ans,
        'explanation': f'About {N.sci(abs(Fr(ye)))}, computed in float64. Each step multiplies y by 1 − hλ = {N.sci(N.sub(1.0, N.mul(h, L, f), f))}, whose size is above 1, so the numerical solution grows while the true one decays.',
    }
    ch2, ans2, shown = _versions(r, ['y = 1.0', 'for k in range(50):', '    y = y / (1 + h * lam)     # implicit Euler'],
                                 ['y = 1.0', 'for k in range(50):', '    y = y - h * lam * y       # explicit Euler'])
    q2 = {
        'label': 'Stability', 'kind': 'version', 'format': f,
        'prompt': f'With h = {h_text}, which version stays bounded, like the true solution, in float64?', 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}, implicit Euler. Computed in float64: after 50 steps it gives {N.sci(Fr(yi))}, decaying like the true solution. Implicit Euler divides by 1 + hλ, which is above 1 for every positive h.',
    }
    ok = {x: run(N.round_to(Fr(x), f))[1] <= 1 for x in hs}
    passing = [x for x in hs if ok[x]]
    need(passing and all(ok[x] for x in hs[:hs.index(passing[-1]) + 1]), 'stability limit unclear')
    best = passing[-1]
    need(Fr(best) == Fr(2) / lam, 'limit not 2/λ')
    q3 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': 'For explicit Euler on this problem, what is the largest of these steps h for which |yₖ| never grows, in float64?',
        'choices': [{'label': f'h = {x}'} for x in hs], 'answer': hs.index(best),
        'explanation': f'h = {best}, which is 2/λ. Computed: 50 steps in float64 at each h; |1 − hλ| ≤ 1 exactly when h ≤ 2/λ. Stiff problems (large λ) force tiny explicit steps.',
    }
    return {'concept': 'stability', 'context': {'kind': 'code', 'title': f'The decay equation y′ = −λy with λ = {lam}, y(0) = 1, stepped two ways with step h, in float64.', 'lines': [f'lam, h = {lam}, {h_text}', *shown],
                                                'note': 'Every operation is rounded to float64. yₖ is y after k steps.'},
            'parts': [q2, q1, q3], 'moral': 'An explicit method is stable only for small enough steps; an implicit one can take any step.', 'inputs': {'size': 3}}


def p2_poly(r, c, m, k):
    f = 'float64'
    x = N.round_to(Fr(c) + Fr(1, 10 ** k), f)
    coeffs = [math.comb(m, i) * (-c) ** i for i in range(m + 1)]  # highest power first
    ref = (Fr(x) - c) ** m
    def horner(xx):
        p = float(coeffs[0])
        for a in coeffs[1:]:
            p = N.add(N.mul(p, xx, f), float(a), f)
        return p
    fac = 1.0
    d0 = N.sub(x, float(c), f)
    for _ in range(m):
        fac = N.mul(fac, d0, f)
    ee, ef = N.rel_error(horner(x), ref), N.rel_error(fac, ref)
    need(N.digits_real(ef) - N.digits_real(ee) >= 2, 'expanded not clearly worse')
    ch, ans, d = digit_choices(r, min(ee, Fr(1)), f)
    poly = ' '.join(_term(a, m - i) for i, a in enumerate(coeffs)).lstrip('+ ').strip()
    q1 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'At x = {c} + {N.pow10(-k)}, about how many correct digits does the expanded form (by Horner\'s rule) give in float64? (Relative error, against the exact value at the stored x.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in float64: {digits_text(ee)}, against the exact value ≈ {N.sci(ref)}. The terms are as large as {N.sci(max(abs(a) * Fr(x) ** (m - i) for i, a in enumerate(coeffs)))} and nearly cancel; their rounding errors, near u times that, swamp the tiny answer. {DIGITS_RULE}',
    }
    hl = ['p = 0.0', f'for a in {coeffs}:', '    p = p * x + a']
    ch2, ans2, shown = _versions(r, [f'(x - {c})**{m}'], hl)
    q2 = {
        'label': 'Stability', 'kind': 'version', 'format': f,
        'prompt': f'Both compute (x − {c})^{m} in float64 near x = {c}. Which is safe?'.replace(f'^{m}', str(m).translate(N.SUPERSCRIPT)), 'choices': ch2, 'answer': ans2,
        'explanation': f'Version {ans2 + 1}, the factored form. Computed in float64: {digits_text(ef)}. x − {c} is exact here, and multiplying small numbers loses nothing.',
    }
    return {'concept': 'stability', 'context': {'kind': 'code', 'title': f'Two ways to evaluate (x − {c}){str(m).translate(N.SUPERSCRIPT)} = {poly}, in float64, at x = {c} + {N.pow10(-k)}.', 'lines': [f'x = {c} + 1e-{k}', *shown],
                                                'note': 'Every operation is rounded to float64.'},
            'parts': [q2, q1], 'moral': 'Expanded polynomials cancel near their roots; keep the factored form when you have it.', 'inputs': {'size': m}}


def _term(a, p):
    sign = '−' if a < 0 else '+'
    a = abs(a)
    coef = '' if a == 1 and p > 0 else str(a)
    var = '' if p == 0 else ('x' if p == 1 else 'x' + str(p).translate(N.SUPERSCRIPT))
    return f'{sign} {coef}{var}'


# ---------------------------------------------------------------- Phase 2 Saturday: convergence
def _measured_factor(errs, lo=1e-13):
    e = [float(v) for v in errs if float(v) > lo]
    need(len(e) >= 4, 'too few errors')
    return (e[-1] / e[0]) ** (1 / (len(e) - 1))


def p2_bisection(r, p, a, lo, hi):
    f = 'float64'
    xstar = Fr(_nth_root(Fr(a), p))
    def g(x):
        v = x
        for _ in range(p - 1):
            v = N.mul(v, x, f)
        return N.sub(v, float(a), f)
    L, H = float(lo), float(hi)
    xs, errs = [], []
    for _ in range(60):
        m = N.mul(0.5, N.add(L, H, f), f)
        xs.append(m)
        errs.append(abs(Fr(m) - xstar))
        if g(m) > 0:
            H = m
        else:
            L = m
    shape = classify(errs, 1e-14)
    need(shape == 'settles', 'bisection shape')
    spd = _steps_per_digit(errs)
    ch2, a2 = _steps_choice(spd, [1, 3, 10, 30])
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': 'About how many bisection steps does each tenfold drop in the relative error (one more correct digit) take?', 'choices': ch2, 'answer': a2,
        'explanation': f'About {math.log2(10):.1f}: each step halves the interval, and 2ⁿ = 10 for n = log₂ 10 ≈ 3.3. Measured over the run: {spd:.1f} steps per digit.',
    }
    final = min(e for e in errs if e > 0)
    x, steps = float(hi), 0
    while abs(Fr(x) - xstar) > max(final, Fr(xstar) * N.epsilon(f)) and steps < 50:
        v = g(x)
        dv = float(p)
        for _ in range(p - 1):
            dv = N.mul(dv, x, f)
        x = N.sub(x, N.div(v, dv, f), f)
        steps += 1
    labels = ['Fewer than 10', 'Between 10 and 30', 'More than 30']
    got = 0 if steps < 10 else (1 if steps <= 30 else 2)
    need(steps <= 8, 'Newton count too near a bracket edge')
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': f'Newton\'s method on the same equation, from x₀ = {hi}: about how many steps does it take to get as close to x* as bisection ever gets?', 'choices': [{'label': l} for l in labels], 'answer': got,
        'explanation': f'{steps} steps, computed in float64, against about {len([e for e in errs if e > final]) + 1} for bisection. Bisection gains a fixed amount per step; Newton doubles its digits.',
    }
    eq = f'x{str(p).translate(N.SUPERSCRIPT)} = {a}'
    base = _conv_puzzle(r, f'Bisection for {eq} on [{lo}, {hi}] in float64: each step keeps the half of the interval where x{str(p).translate(N.SUPERSCRIPT)} − {a} changes sign, and xₖ is its midpoint. x* is the exact root, ≈ {float(xstar):.6f}.',
                        [f'lo, hi = {lo}.0, {hi}.0', 'for k in range(60):', '    x = (lo + hi) / 2', f'    if x**{p} - {a} > 0: hi = x', '    else: lo = x'], xs, errs, f, 1e-14,
                        'Bisection is slow but sure: a fixed digit every 3.3 steps.', (q2, q3))
    return dict(base, concept='convergence')


def _sweep(A, b, x, f, seidel):
    n = len(A)
    new = list(x)
    src = new if seidel else x
    for i in range(n):
        s = float(b[i])
        for j in range(n):
            if j != i:
                s = N.sub(s, N.mul(float(A[i][j]), src[j], f), f)
        new[i] = N.div(s, float(A[i][i]), f)
    return new


def p2_gauss_seidel(r, A, labels):
    f = 'float64'
    n = len(A)
    b = [sum(row) for row in A]
    xstar = [Fr(1)] * n
    def run(seidel, steps=250):
        x = [0.0] * n
        xs, errs = [x], [N.vec_rel_error(x, xstar)]
        for _ in range(steps):
            x = _sweep(A, b, x, f, seidel)
            xs.append(x)
            errs.append(N.vec_rel_error(x, xstar))
        return xs, errs
    xs, errs = run(True)
    _, errs_j = run(False)
    spd, spd_j = _steps_per_digit(errs), _steps_per_digit(errs_j)
    ch2, a2 = _steps_choice(spd, labels)
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': 'About how many Gauss-Seidel steps does each tenfold drop in the relative error (one more correct digit) take?', 'choices': ch2, 'answer': a2,
        'explanation': f'Measured over the run: {spd:.1f} steps per digit (the error shrinks by about {_measured_factor(errs):.3f} per step).',
    }
    ratio = spd_j / spd
    opts = [(1, 'About the same'), (2, 'About twice as many'), (10, 'About ten times as many')]
    got = min(range(3), key=lambda i: abs(math.log(ratio / opts[i][0])))
    need(abs(math.log(ratio / opts[got][0])) < math.log(1.4), 'ratio unclear')
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': 'Jacobi\'s method on the same system (each step uses only the old entries): how many steps per digit does it need, compared with Gauss-Seidel?', 'choices': [{'label': o[1]} for o in opts], 'answer': got,
        'explanation': f'Measured: Jacobi takes {spd_j:.1f} steps per digit, {ratio:.1f} times as many. For matrices like this one, Gauss-Seidel\'s spectral radius is the square of Jacobi\'s, so it gains twice the digits per step.',
    }
    shown = [x[0] for x in xs]
    rows = '[' + ', '.join('[' + ', '.join(str(v) for v in row) + ']' for row in A) + ']'
    base = _conv_puzzle(r, f'Gauss-Seidel for Ax = b in float64, from x₀ = 0: each step solves row i for xᵢ, using the entries already updated in this step. b is chosen so the exact solution x* is all ones.',
                        [f'A = {rows}', f'b = {b}', f'x = [0.0] * {n}', 'for k in range(250):', f'    for i in range({n}):', f'        x[i] = (b[i] - sum(A[i][j] * x[j] for j in range({n}) if j != i)) / A[i][i]'],
                        shown, errs, f, 1e-14, 'Using each new entry at once, Gauss-Seidel doubles Jacobi\'s pace here.', (q2, q3))
    base['parts'][0]['prompt'] = 'Run on in float64, what does the relative error ‖xₖ − x*‖ / ‖x*‖ do?'
    base['context']['table'] = {'head': ['k', 'xₖ'], 'rows': [[str(i), '(' + ', '.join(N.short(v) for v in x) + ')'] for i, x in enumerate(xs[:5])]}
    need(base['shape'] == 'settles', 'GS shape')
    return dict(base, concept='convergence')


def p2_power(r, A, lams, B, blams, labels):
    f = 'float64'
    def run(M, lam1, steps):
        v = [1.0, 0.0]
        mus, errs = [], []
        for _ in range(steps):
            w = [_dot(row, v, f) for row in [[float(x) for x in row] for row in M]]
            scale = max(abs(x) for x in w)
            v = [N.div(x, scale, f) for x in w]
            Av = [_dot([float(x) for x in row], v, f) for row in M]
            mu = N.div(_dot(v, Av, f), _dot(v, v, f), f)
            mus.append(mu)
            errs.append(abs(Fr(mu) - lam1) / lam1)
        return mus, errs
    mus, errs = run(A, Fr(lams[0]), 40)
    fac = _measured_factor(errs, 1e-14)
    q = Fr(lams[1], lams[0])
    opts = [(q, f'About {frac_text(q)}'), (q * q, f'About {frac_text(q * q)}'), (Fr(1, 2), 'About 1/2')]
    got = min(range(3), key=lambda i: abs(math.log(fac / float(opts[i][0]))))
    need(got == 1 and abs(math.log(fac / float(q * q))) < math.log(1.3), 'factor unclear')
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': f'Each step cuts the relative error of μₖ by about what factor? (A\'s eigenvalues are {lams[0]} and {lams[1]}.)', 'choices': [{'label': o[1]} for o in opts], 'answer': got,
        'explanation': f'About {frac_text(q * q)}: measured, the error shrinks by {fac:.3f} per step. The vector loses its second component like ({lams[1]}/{lams[0]})ᵏ, and for a symmetric matrix the Rayleigh quotient\'s error is the square of that.',
    }
    _, errs_b = run(B, Fr(blams[0]), 400)
    spd = _steps_per_digit(errs_b)
    ch3, a3 = _steps_choice(spd, labels)
    brows = '[' + ', '.join('[' + ', '.join(str(v) for v in row) + ']' for row in B) + ']'
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': f'For B = {brows}, whose eigenvalues {blams[0]} and {blams[1]} are close, about how many steps does each tenfold drop in the relative error of μₖ take?', 'choices': ch3, 'answer': a3,
        'explanation': f'Measured: {spd:.1f} steps per digit, run in float64. The factor per step is about ({blams[1]}/{blams[0]})² ≈ {float(Fr(blams[1]) / Fr(blams[0])) ** 2:.3f}, close to 1: nearly equal eigenvalues make the power method crawl.',
    }
    rows = '[' + ', '.join('[' + ', '.join(str(v) for v in row) + ']' for row in A) + ']'
    base = _conv_puzzle(r, f'The power method for the largest eigenvalue of A = {rows} (λ₁ = {lams[0]}), in float64, from v = (1, 0). Each step multiplies v by A and rescales; μₖ = vᵀAv / vᵀv is the estimate after k + 1 steps.',
                        [f'A = np.array({rows})', 'v = np.array([1.0, 0.0])', 'for k in range(40):', '    v = A @ v; v = v / abs(v).max()', '    mu = (v @ A @ v) / (v @ v)'],
                        mus, errs, f, 1e-14, 'The power method\'s pace is set by the ratio of the top two eigenvalues.', (q2, q3), symbol='μ')
    base['parts'][0]['prompt'] = f'Run on in float64, what does the relative error |μₖ − {lams[0]}| / {lams[0]} do?'
    base['parts'][0]['explanation'] = f'It settles. Measured over 40 steps in float64: the relative error of μₖ falls steadily until ' + (f'μₖ equals {lams[0]} exactly in float64.' if errs[-1] == 0 else f'it reaches float64\'s rounding level, {N.sci(errs[-1])}.')
    need(base['shape'] == 'settles', 'power shape')
    return dict(base, concept='convergence')


def p2_newton_multiple(r, c, m):
    f = 'float64'
    coeffs = [math.comb(m, i) * (-c) ** i for i in range(m + 1)]
    dco = [a * (m - i) for i, a in enumerate(coeffs[:-1])]
    def horner(cs, x):
        p = float(cs[0])
        for a in cs[1:]:
            p = N.add(N.mul(p, x, f), float(a), f)
        return p
    x = float(c + 1)
    xs, errs = [x], [abs(Fr(x) - c)]
    for _ in range(80):
        d = horner(dco, x)
        if d != 0:
            x = N.sub(x, N.div(horner(coeffs, x), d, f), f)
        xs.append(x)
        errs.append(abs(Fr(x) - c))
    # Rate, from the steps before roundoff takes over.
    early = [float(e) for e in errs[:12]]
    ratios = [early[i + 1] / early[i] for i in range(len(early) - 1)]
    fac = Fr(m - 1, m)
    need(all(abs(q - float(fac)) < 0.02 for q in ratios[:8]), 'not the linear factor')
    q2 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': 'Before roundoff takes over, does it converge linearly (a fixed factor per step) or quadratically (digits double each step)?', 'choices': [{'label': 'Linearly'}, {'label': 'Quadratically'}], 'answer': 0,
        'explanation': f'Linearly: measured, each error is {float(fac):.3f} times the one before, which is (m − 1)/m for a root of multiplicity m = {m}. Newton doubles digits only at a simple root, where f′ is not zero.',
    }
    fx, true_f = horner(coeffs, xs[-1]), (Fr(xs[-1]) - c) ** m
    need(abs(Fr(fx) - true_f) >= true_f / 2, 'f still accurate at the end')
    tail = [float(e) for e in errs[-20:]]
    need(min(tail) > 1e-14, 'reaches full accuracy')
    ch, ans, d = digit_choices(r, min(errs[-1] / c, Fr(1)), f)
    q3 = {
        'label': 'Convergence', 'kind': 'pick', 'format': f,
        'prompt': f'After 80 steps in float64, about how many correct digits of the root {c} does x₈₀ have? (Relative error.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(errs[-1] / c)}. At x₈₀ the expanded form gives f = {N.show(fx)}, but the true value (x − {c}){str(m).translate(N.SUPERSCRIPT)} there is {N.sci(true_f, 2)}: once the true f is as small as the rounding error of the expanded form, the computed f no longer points toward the root. {DIGITS_RULE}',
    }
    poly = ' '.join(_term(a, m - i) for i, a in enumerate(coeffs)).lstrip('+ ').strip()
    base = _conv_puzzle(r, f'Newton\'s method for f(x) = {poly} = (x − {c}){str(m).translate(N.SUPERSCRIPT)}, in float64, from x₀ = {c + 1}, with f and f′ evaluated in the expanded form. x* = {c}, a root of multiplicity {m}.',
                        [f'x = {c + 1}.0', 'for k in range(80):', '    x = x - f(x) / fprime(x)   # expanded, by Horner\'s rule'], xs, errs, f, 1e-14,
                        'At a multiple root Newton slows to linear, and roundoff limits how close it can get.', (q2, q3))
    need(base['shape'] == 'stalls', f'newton multiple shape {base["shape"]}')
    base['parts'][0]['explanation'] = 'It stalls. Measured over 80 steps in float64: the error falls steadily at first, then stops well short of zero and stays there.'
    return dict(base, concept='convergence')


# ---------------------------------------------------------------- Phase 2 Sunday: the capstones
def p2_mixed_ir(r, low, steps, kmin, kmax):
    for _ in range(400):
        A = [[Fr(r.randint(-5, 5)) for _ in range(3)] for _ in range(3)]
        if N.det_exact(A) == 0:
            continue
        k = N.cond2(A)
        if kmin <= k <= kmax:
            break
    else:
        raise Skip('no matrix')
    b = [Fr(r.randint(-9, 9)) for _ in range(3)]
    need(any(b), 'zero b')
    xt = N.solve_exact(A, b)
    x0, LU, perm = N.solve_gepp(A, b, low)
    e0 = N.vec_rel_error(x0, xt)
    x = list(x0)
    hist = [e0]
    for _ in range(steps):
        res = N.residual(A, x, b, 'float64')
        d = N.lu_solve(LU, perm, res, 'float64')
        x = [N.add(a, c, 'float64') for a, c in zip(x, d)]
        hist.append(N.vec_rel_error(x, xt))
    e_ir = hist[-1]
    x64, _, _ = N.solve_gepp(A, b, 'float64')
    e64 = N.vec_rel_error(x64, xt)
    need(N.digits_real(e0) < 5 and N.digits_real(e_ir) >= 13, 'refinement did not reach float64')
    ch, ans, d = digit_choices(r, e0, 'float64')
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': low,
        'prompt': f'Solving Ax = b entirely in {low} (Gaussian elimination with partial pivoting): about how many correct digits does x have? (Relative error in the 2-norm.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e0)}. {low} keeps only about {N.FULL_DIGITS[low]} decimal digits, and a solve can keep no more. {SOLVE_MODEL} {DIGITS_RULE}',
    }
    ch, ans, d = digit_choices(r, e_ir, 'float64')
    q2 = {
        'label': 'Stability', 'kind': 'pick', 'format': f'{low} and float64',
        'prompt': f'Now {steps} steps of iterative refinement, keeping the {low} factors: each step computes the residual b − Ax in float64, solves for the correction d with the same {low} factors (in float64 arithmetic), and sets x = x + d. About how many correct digits? (Relative error in the 2-norm.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e_ir)}. Step by step: ' + ', '.join(_digits_word(e) for e in hist) + f'. Each step multiplies the error by at most about κ times {low}\'s unit roundoff, well below 1 here. {DIGITS_RULE}',
    }
    better = N.digits_real(e64) - N.digits_real(e_ir) >= 1
    c3, a3 = yes_no(better)
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': 'float64',
        'prompt': 'Would a plain float64 solve (Gaussian elimination with partial pivoting, no low precision at all) keep at least one more correct digit than the refined answer? (Relative error in the 2-norm.)', 'choices': c3, 'answer': a3,
        'explanation': f'{"Yes" if better else "No"}. Computed: the float64 solve gives {digits_text(e64)}, the refined one {digits_text(e_ir)}. Refinement converges to about the float64 rounding of the exact x, so it can match or even edge out a plain float64 solve. The slow, expensive part (the factorization) ran in {low}, yet the answer has float64 accuracy.',
    }
    need(not better and N.correct_digits(e64) <= N.correct_digits(e_ir), 'float64 better')
    return {'concept': 'capstone', 'context': {'kind': 'matrix', 'title': f'A 3 × 3 system Ax = b of whole numbers, condition number κ₂(A) ≈ {N.sci(k, 2)} in the 2-norm, b = ({", ".join(frac_text(v) for v in b).replace("-", "−")}). x is the exact solution.',
                                              'matrices': [grid('A', [[int(v) for v in row] for row in A])]},
            'parts': [q1, q2, q3], 'moral': 'Factor in low precision, refine in high precision: fast hardware, accurate answers.', 'inputs': {'size': 9}}


def p2_split(r, x_text, x_val, y_text, y_val, piece, pieces, prod_fmt):
    def split(v):
        out, rest = [], Fr(v)
        for _ in range(pieces):
            s = N.round_to(rest, piece)
            out.append(s)
            rest -= Fr(s)
        return out
    xs, ys = split(x_val), split(y_val)
    e1 = N.rel_error(xs[0], x_val)
    eall = N.rel_error(sum(Fr(v) for v in xs), x_val)
    p = N.FORMATS[piece][0]
    ch, ans, d = digit_choices(r, e1, 'float64')
    q1 = {
        'label': 'Precision', 'kind': 'pick', 'format': piece,
        'prompt': f'About how many correct digits of x does the first piece, s₁ = {piece}(x), have? (Relative error.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(e1)}. {piece} keeps {p} significant bits. {DIGITS_RULE}',
    }
    ch, ans, d = digit_choices(r, eall, 'float64')
    plus = ' + '.join(f's{str(i + 1).translate(SUB)}' for i in range(pieces))
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': piece,
        'prompt': f'And the sum of {"both" if pieces == 2 else "all " + str(pieces)} pieces, {plus}, added exactly: about how many correct digits of x? (Relative error.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed: {digits_text(eall)}. Each piece holds the leading {p} bits of what is left, so {pieces} pieces carry at least {pieces} × {p} = {pieces * p} significant bits (the sign of each remainder adds a little more). {DIGITS_RULE}',
    }
    prod = N.mul(xs[0], ys[0], prod_fmt)
    exact_prod = Fr(xs[0]) * Fr(ys[0])
    c3, a3 = yes_no(Fr(prod) == exact_prod)
    need(a3 == 0, 'product not exact')
    q3 = {
        'label': 'Precision', 'kind': 'yesno', 'format': f'{piece} and {prod_fmt}',
        'prompt': f'Is the product s₁ × t₁ of the leading pieces of x and y exact in {prod_fmt}?', 'choices': c3, 'answer': a3,
        'explanation': (f'Yes: computed, the {prod_fmt} product equals the exact one. Two {p}-bit numbers multiply to at most {2 * p} bits, and {prod_fmt} keeps {N.FORMATS[prod_fmt][0]}: '
                        'so products of pieces, summed in higher precision, give accurate results on low-precision hardware.') if a3 == 0 else
                       (f'No: computed, the exact product has more bits than {prod_fmt}\'s {N.FORMATS[prod_fmt][0]}, so it is rounded (relative error {N.sci(N.rel_error(prod, exact_prod))}). '
                        f'Two {p}-bit numbers can need {2 * p} bits: emulation methods accumulate the products in a wider format.'),
    }
    lines = [f'# x = {x_text} and y = {y_text}, exactly', f's1 = {piece}(x); s2 = {piece}(x - s1)' + (f'; s3 = {piece}(x - s1 - s2)' if pieces == 3 else ''), f't1 = {piece}(y)   # and so on for y', f'p = {prod_fmt}(s1) * {prod_fmt}(t1)']
    return {'concept': 'capstone', 'context': {'kind': 'code', 'title': f'Precision emulation: x = {x_text} and y = {y_text} each split into {pieces} {piece} pieces, the way Ozaki-style methods run high-precision products on low-precision hardware.', 'lines': lines,
                                              'note': f'Each piece is the exact remainder rounded once to {piece}.'},
            'parts': [q1, q2, q3], 'moral': 'Split numbers into low-precision pieces, and exact products of pieces rebuild high precision.', 'inputs': {'size': 3}}


def p2_euler_low(r, fmt, k, big_k, lam=1):
    f = fmt
    exact = N.ref('exp', -Fr(lam))
    def run(fm, kk):
        h = N.round_to(Fr(1, 10 ** kk), fm)
        L = N.round_to(lam, fm)
        y = 1.0
        for _ in range(10 ** kk):
            y = N.sub(y, N.mul(N.mul(h, L, fm), y, fm), fm)
        return y
    y64 = run('float64', k)
    e64 = N.rel_error(y64, exact)
    ch, ans, d = digit_choices(r, e64, 'float64')
    lamtxt = str(lam).translate(N.SUPERSCRIPT)
    q1 = {
        'label': 'Convergence', 'kind': 'pick', 'format': 'float64',
        'prompt': f'In float64, with h = {N.pow10(-k)} ({10 ** k:,} steps), about how many correct digits of y(1) = e⁻{lamtxt} does Euler give? (Relative error.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in float64: {digits_text(e64)}. Euler\'s error shrinks in proportion to h; here it is about {N.sci(e64, 2)}, relative. {DIGITS_RULE}',
    }
    ylow = run(f, k)
    need(ylow == 1.0, 'no stagnation')
    hy = 'h·y' if lam == 1 else f'h·{lam}·y'
    ch, ans = _picks(r, N.short(ylow), [f'{float(exact):.4f}', '0.0'])
    q2 = {
        'label': 'Precision', 'kind': 'pick', 'format': f,
        'prompt': f'The same {10 ** k:,} steps in {f}: what is y at the end?', 'choices': ch, 'answer': ans,
        'explanation': f'{N.short(ylow)}: computed in {f}. Each step subtracts {hy} ≈ {N.sci(Fr(lam, 10 ** k))}, less than half the gap between 1 and the {f} number below it (the gap is {N.sci(N.unit_roundoff(f))}, half of it {N.sci(N.unit_roundoff(f) / 2)}), so y − {hy} rounds back to 1 every time.',
    }
    ybig = run(f, big_k)
    eb, el = N.rel_error(ybig, exact), N.rel_error(ylow, exact)
    better = N.digits_real(eb) - N.digits_real(el) >= 1 and N.correct_digits(eb) >= N.correct_digits(el) + 1
    c3, a3 = yes_no(better)
    q3 = {
        'label': 'Convergence', 'kind': 'yesno', 'format': f,
        'prompt': f'In {f}, would the much larger step h = {N.pow10(-big_k)} ({10 ** big_k:,} steps) give at least one more correct digit? (Relative error.)', 'choices': c3, 'answer': a3,
        'explanation': f'{"Yes" if better else "No"}. Computed in {f}: y = {N.short(ybig)}, {digits_text(eb)}, against {_digits_word(min(el, Fr(1)))} with the small step. In low precision a smaller step can lose everything: the updates fall below the rounding.',
    }
    need(better, 'larger step not better')
    tn = 'np.float64' if f == 'float64' else ('np.float16' if f == 'float16' else 'bfloat16')
    eq = 'y′ = −y' if lam == 1 else f'y′ = −{lam}y'
    return {'concept': 'capstone', 'context': {'kind': 'code', 'title': f'Explicit Euler for {eq}, y(0) = 1, from t = 0 to t = 1 with step h, in float64 and in {f}.', 'lines': [f'h, y = 1e-{k}, dtype(1)', f'for k in range({10 ** k}):', f'    y = y - h * {"" if lam == 1 else str(lam) + " * "}y'],
                                              'note': 'Every operation is rounded to the format named (dtype). The exact answer is y(1) = e⁻' + ('' if lam == 1 else str(lam).translate(N.SUPERSCRIPT)) + f' ≈ {float(exact):.6f}.'},
            'parts': [q1, q2, q3], 'moral': 'In low precision, a smaller step can make the answer worse.', 'inputs': {'size': 3}}


def p2_normal_eq(r, fmt, k, xt):
    f = fmt
    dl = Fr(1, 10 ** k)
    A = [[Fr(1), Fr(1)], [dl, Fr(0)], [Fr(0), dl]]
    xt = [Fr(v) for v in xt]
    b = [sum(A[i][j] * xt[j] for j in range(2)) for i in range(3)]
    AtA = [[sum(A[t][i] * A[t][j] for t in range(3)) for j in range(2)] for i in range(2)]
    kn = N.cond2(AtA)
    ka = math.sqrt(kn)
    Af = N.round_matrix(A, f)
    bf = [N.round_to(v, f) for v in b]
    G = [[_dot([Af[t][i] for t in range(3)], [Af[t][j] for t in range(3)], f) for j in range(2)] for i in range(2)]
    c = [_dot([Af[t][i] for t in range(3)], bf, f) for i in range(2)]
    try:
        xn, _, _ = N.solve_gepp(G, c, f)
        en = N.vec_rel_error(xn, xt) if not any(math.isinf(v) for v in xn) else Fr(1)
    except ZeroDivisionError:
        raise Skip('the float32 normal equations are exactly singular')
    en = min(en, Fr(1))
    need(en > 0, 'the normal equations happen to be exact')
    # Least squares by modified Gram-Schmidt on [A b]: R's last column is Qᵀb.
    cols = [[Af[t][0] for t in range(3)], [Af[t][1] for t in range(3)], bf]
    R = [[0.0] * 3 for _ in range(3)]
    V = [list(col) for col in cols]
    Qs = []
    for j in range(3):
        v = V[j]
        for i, q in enumerate(Qs):
            R[i][j] = _dot(q, v, f)
            v = [N.sub(a, N.mul(R[i][j], qq, f), f) for a, qq in zip(v, q)]
        R[j][j] = N.fn('sqrt', _dot(v, v, f), f)
        Qs.append([N.div(a, R[j][j], f) if R[j][j] else 0.0 for a in v])
    x2 = N.div(R[1][2], R[1][1], f)
    x1 = N.div(N.sub(R[0][2], N.mul(R[0][1], x2, f), f), R[0][0], f)
    eq = N.vec_rel_error([x1, x2], xt)
    dlf = N.round_to(dl, f)
    kept = N.sub(N.add(1.0, N.mul(dlf, dlf, f), f), 1.0, f)
    ch, ans = magnitude(r, kn, lo=0, hi=40)
    q1 = {
        'label': 'Conditioning', 'kind': 'pick', 'format': f,
        'prompt': f'κ₂(A) ≈ {N.sci(ka, 2)} in the 2-norm. About how large is κ₂(AᵀA), the condition number of the normal-equations matrix in the 2-norm? (Exact, with no floating point.)', 'choices': ch, 'answer': ans,
        'explanation': f'κ₂(AᵀA) ≈ {N.sci(kn)}, computed exactly: the square of κ₂(A). Forming AᵀA squares the condition number.',
    }
    dn = N.digits_real(en)
    need(dn < 0.7 or dn - math.floor(dn) <= 0.9, 'normal digits')
    ch, ans, d = digit_choices(r, min(en, Fr(1)), f)
    q2 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'Forming AᵀA and Aᵀb in {f} and solving the normal equations AᵀA x = Aᵀb by Gaussian elimination with partial pivoting: about how many correct digits does x have? (Relative error in the 2-norm.)', 'choices': ch, 'answer': ans,
        'explanation': f'Computed in {f}: {digits_text(min(en, Fr(1)))}. Rule of thumb: {f}\'s {N.FULL_DIGITS[f]} digits less log₁₀ κ₂(AᵀA). Here forming 1 + δ² already keeps only {_digits_word(N.rel_error(kept, Fr(dlf) ** 2)) if kept else "none of the digits"} of δ². {DIGITS_RULE}',
    }
    need(N.digits_real(eq) - N.digits_real(min(en, Fr(1))) >= 2, 'QR not clearly better')
    labels = ['The normal equations', 'QR (modified Gram-Schmidt)']
    q3 = {
        'label': 'Stability', 'kind': 'pick', 'format': f,
        'prompt': f'The same least-squares problem by QR instead, in {f} (modified Gram-Schmidt on A with b as an extra column, then back substitution): which is more accurate? (Relative error in the 2-norm.)', 'choices': [{'label': l} for l in labels], 'answer': 1,
        'explanation': f'QR. Computed in {f}: QR gives {digits_text(eq)}, the normal equations {_digits_word(min(en, Fr(1)))}. QR works with A itself, so its error grows with κ₂(A), not with κ₂(A)².',
    }
    dt = N.pow10(-k)
    return {'concept': 'capstone', 'context': {'kind': 'matrix', 'title': f'Least squares: find x minimizing ‖Ax − b‖ for this 3 × 2 matrix A with δ = {dt}, and b = Ax for the exact solution x = ({", ".join(frac_text(v) for v in xt).replace("-", "−")}).',
                                              'matrices': [{'name': 'A', 'rows': [['1', '1'], [dt, '0'], ['0', dt]]}], 'note': f'Every operation is rounded to {f}.'},
            'parts': [q1, q2, q3], 'moral': 'The normal equations square the condition number; QR does not.', 'inputs': {'size': 6}}


# ---------------------------------------------------------------- Phase 2: what each week draws
PHASE2_WEEKS = 12
PHASE2 = {
    'shapes': [
        [lambda r: p2_outer(r, 3, 4), lambda r: p2_outer(r, 5, 2), lambda r: p2_outer(r, 4, 3)],
        [lambda r: p2_gram(r, 4, 2), lambda r: p2_gram(r, 5, 3), lambda r: p2_gram(r, 3, 2)],
        [lambda r: p2_wide(r, 3, 4), lambda r: p2_wide(r, 3, 5), lambda r: p2_wide(r, 2, 4)],
        [lambda r: p2_triangular(r, 4), lambda r: p2_triangular(r, 3), lambda r: p2_triangular(r, 5)],
    ],
    'precision': [
        [lambda r: p2_integers(r, 'float32', 0), lambda r: p2_integers(r, 'float64', 0), lambda r: p2_integers(r, 'float32', 1)],
        [lambda r: p2_underflow(r, 'float32', 30, 5), lambda r: p2_underflow(r, 'float16', 4, 1), lambda r: p2_underflow(r, 'float64', 200, 100)],
        [lambda r: p2_tenth_loop(r, '0.1', 10), lambda r: p2_tenth_loop(r, '0.01', 100), lambda r: p2_tenth_loop(r, '0.1', 100)],
        [lambda r: p2_cast_back(r, 1, 3), lambda r: p2_cast_back(r, 1, 10), lambda r: p2_cast_back(r, 1, 7, 'bfloat16')],
    ],
    'cancellation': [
        [lambda r: p2_variance(r, 'float64', 10 ** 8, (4, 7, 13, 16)), lambda r: p2_variance(r, 'float32', 10 ** 4, (2, 4, 6, 8)), lambda r: p2_variance(r, 'float64', 10 ** 9, (1, 2, 3, 4, 5))],
        [lambda r: p2_derivative(r, 'exp_fwd'), lambda r: p2_derivative(r, 'sin_ctr'), lambda r: p2_derivative(r, 'log_fwd')],
        [lambda r: p2_series(r, 'exp', 20, 'float64', 100), lambda r: p2_series(r, 'exp', 10, 'float32', 60), lambda r: p2_series(r, 'sin', 20, 'float64', 60)],
        [lambda r: p2_counter(r, 'float16', 1, 5000), lambda r: p2_counter(r, 'bfloat16', 1, 1000), lambda r: p2_counter(r, 'float16', 0.5, 4000)],
    ],
    'conditioning': [
        [lambda r: p2_vandermonde(r, [1, 2, 3, 4]), lambda r: p2_vandermonde(r, [1, 2, 3, 4, 5]), lambda r: p2_vandermonde(r, [2, 3, 4, 5])],
        [lambda r: p2_eigen(r, 2, 10, 2), lambda r: p2_eigen(r, 3, 9, 1), lambda r: p2_eigen(r, 4, 12, 3)],
        [lambda r: p2_det_trap(r, 0), lambda r: p2_det_trap(r, 1), lambda r: p2_det_trap(r, 2)],
        [lambda r: p2_near_singular(r, 'sum', 10), lambda r: p2_near_singular(r, 'combo', 6), lambda r: p2_near_singular(r, 'diff', 8)],
    ],
    'stability': [
        [lambda r: p2_hypot(r, 'float64', (3, 4), 200), lambda r: p2_hypot(r, 'float32', (3, 4), -25), lambda r: p2_hypot(r, 'float32', (5, 12), 20)],
        [lambda r: p2_gram_schmidt(r, 'float64', 8), lambda r: p2_gram_schmidt(r, 'float32', 4), lambda r: p2_gram_schmidt(r, 'float64', 7)],
        [lambda r: p2_euler(r, 100, '0.03', ['0.002', '0.02', '0.2', '2']), lambda r: p2_euler(r, 50, '0.05', ['0.004', '0.04', '0.4', '4']), lambda r: p2_euler(r, 20, '0.12', ['0.01', '0.1', '1', '10'])],
        [lambda r: p2_poly(r, 1, 7, 2), lambda r: p2_poly(r, 2, 5, 3), lambda r: p2_poly(r, 1, 6, 3)],
    ],
    'convergence': [
        [lambda r: p2_bisection(r, 3, 2, 1, 2), lambda r: p2_bisection(r, 2, 5, 2, 3), lambda r: p2_bisection(r, 3, 10, 2, 3)],
        [lambda r: p2_gauss_seidel(r, [[10, 9], [9, 10]], [1, 3, 10, 30]), lambda r: p2_gauss_seidel(r, [[4, -1, 0], [-1, 4, -1], [0, -1, 4]], [1, 3, 10, 30]), lambda r: p2_gauss_seidel(r, [[5, 4], [4, 5]], [1, 5, 20, 80])],
        [lambda r: p2_power(r, [[2, 1], [1, 2]], (3, 1), [['2.95', '0.05'], ['0.05', '2.95']], ('3', '2.9'), [1, 3, 10, 30]),
         lambda r: p2_power(r, [[5, 2], [2, 2]], (6, 1), [['5.85', '0.15'], ['0.15', '5.85']], ('6', '5.7'), [1, 3, 10, 30]),
         lambda r: p2_power(r, [[4, 1], [1, 4]], (5, 3), [['4.9', '0.1'], ['0.1', '4.9']], ('5', '4.8'), [1, 3, 10, 30])],
        [lambda r: p2_newton_multiple(r, 1, 2), lambda r: p2_newton_multiple(r, 1, 3), lambda r: p2_newton_multiple(r, 2, 4)],
    ],
    'capstone': [
        [lambda r: p2_mixed_ir(r, 'float16', 4, 3, 30), lambda r: p2_mixed_ir(r, 'bfloat16', 8, 3, 30), lambda r: p2_mixed_ir(r, 'float16', 6, 30, 300)],
        [lambda r: p2_split(r, '1/3', Fr(1, 3), '1/7', Fr(1, 7), 'bfloat16', 3, 'float32'),
         lambda r: p2_split(r, '2/3', Fr(2, 3), '1/9', Fr(1, 9), 'float16', 2, 'float32'),
         lambda r: p2_split(r, '1/√3', _sqrt60(Fr(1, 3)), '2/7', Fr(2, 7), 'bfloat16', 3, 'float32')],
        [lambda r: p2_euler_low(r, 'float16', 4, 2), lambda r: p2_euler_low(r, 'bfloat16', 3, 1), lambda r: p2_euler_low(r, 'float16', 4, 2, lam=2)],
        [lambda r: p2_normal_eq(r, 'float32', 3, (3, -1)), lambda r: p2_normal_eq(r, 'float64', 6, (3, -1)), lambda r: p2_normal_eq(r, 'float64', 7, (2, 5))],
    ],
}


def phase2(theme, week):
    return PHASE2[theme][week % 4][week // 4]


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


def make(theme, seed, variant, pick=None, edition=1):
    level, f = THEMES[theme]
    if pick:
        f = PICKS[pick]
    if edition == 2:  # the Phase 2 weeks: variant is the week, counted from 2027-01-04
        f = lambda r, v: phase2(theme, v)(r)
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
    out = {'days': [make(d['theme'], d['seed'], d.get('variant', 0), d.get('pick'), d.get('edition', 1)) for d in req.get('days', [])],
           'unlimited': [make(u['theme'], u['seed'], u.get('variant', 0)) for u in req.get('unlimited', [])],
           'orders': [make_order(o['kind'], o['seed']) for o in req.get('orders', [])]}
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()

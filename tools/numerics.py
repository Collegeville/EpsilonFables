"""EpsilonFables: the arithmetic every puzzle is computed with. Standard library only.

Floating point is emulated exactly: every operation is done in exact rational arithmetic and
rounded once to the puzzle's format (IEEE 754 round to nearest, ties to even), which is what the
hardware does for +, -, *, / and sqrt. That holds for float64, float32, float16 and bfloat16
alike, and gives the same answers on every machine (no BLAS, no fused multiply-add, no libm
differences). Functions such as log1p and exp are modeled as correctly rounded: the exact value,
rounded once.

Reference values come from exact fractions or 60-digit decimals, never from float64.
"""
import math
from decimal import Decimal, localcontext
from fractions import Fraction as Fr

# significand bits (with the hidden bit), smallest normal exponent, largest exponent
FORMATS = {
    'float64': (53, -1022, 1023),
    'float32': (24, -126, 127),
    'float16': (11, -14, 15),
    'bfloat16': (8, -126, 127),
}
# Decimal digits a format can carry, for "how many digits" questions.
FULL_DIGITS = {'float64': 16, 'float32': 7, 'float16': 3, 'bfloat16': 2}
PREC = 60


def unit_roundoff(fmt):
    """u = 2^-p: the largest relative error of one rounding."""
    return Fr(1, 2 ** FORMATS[fmt][0])


def epsilon(fmt):
    """Machine epsilon: the gap between 1 and the next number, 2^(1-p)."""
    return Fr(2, 2 ** FORMATS[fmt][0])


def largest(fmt):
    p, _, emax = FORMATS[fmt]
    return Fr(2 ** p - 1, 2 ** (p - 1)) * Fr(2) ** emax


def _floor_log2(a):
    """floor(log2(a)) for a positive Fraction."""
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fr(2) ** e > a:
        e -= 1
    elif Fr(2) ** (e + 1) <= a:
        e += 1
    return e


def round_to(q, fmt):
    """Round an exact value (int, Fraction, Decimal or float) to the format; returns a float."""
    if isinstance(q, float):
        if math.isinf(q) or math.isnan(q):
            return q
    q = Fr(q)
    if q == 0:
        return 0.0
    p, emin, emax = FORMATS[fmt]
    sign = -1 if q < 0 else 1
    a = abs(q)
    e = max(_floor_log2(a), emin)  # below the normal range, the spacing stays that of emin
    scale = Fr(2) ** (p - 1 - e)
    m = a * scale
    n = m.numerator // m.denominator
    r = m - n
    if r > Fr(1, 2) or (r == Fr(1, 2) and n % 2 == 1):
        n += 1
    val = n / scale
    if val >= Fr(2) ** (emax + 1):
        return sign * math.inf
    return sign * float(val)


def exact(x):
    return Fr(x)


# ---------------------------------------------------------------- operations in a format
def add(a, b, fmt):
    if math.isinf(a) or math.isinf(b):
        return a + b
    return round_to(Fr(a) + Fr(b), fmt)


def sub(a, b, fmt):
    if math.isinf(a) or math.isinf(b):
        return a - b
    return round_to(Fr(a) - Fr(b), fmt)


def mul(a, b, fmt):
    if math.isinf(a) or math.isinf(b):
        return a * b
    return round_to(Fr(a) * Fr(b), fmt)


def div(a, b, fmt):
    if math.isinf(a) or math.isinf(b):
        return a / b
    return round_to(Fr(a) / Fr(b), fmt)


def dec(x):
    """An exact value as a 60-digit decimal."""
    with localcontext() as c:
        c.prec = PREC
        q = Fr(x)
        return Decimal(q.numerator) / Decimal(q.denominator)


def _dec_fn(name, x):
    with localcontext() as c:
        c.prec = PREC + 10
        d = dec(x)
        if name == 'sqrt':
            return d.sqrt()
        if name == 'exp':
            return d.exp()
        if name == 'log':
            return d.ln()
        if name == 'log1p':
            return (1 + d).ln()
        if name == 'expm1':
            return d.exp() - 1
        if name in ('cos', 'sin'):
            return _trig(name, d)
        raise ValueError(name)


def _trig(name, d):
    """cos or sin by Taylor series, for the small and moderate arguments the puzzles use."""
    with localcontext() as c:
        c.prec = PREC + 20
        x2 = d * d
        term = Decimal(1) if name == 'cos' else d
        total = term
        k = 0 if name == 'cos' else 1
        while True:
            term = -term * x2 / ((k + 1) * (k + 2))
            k += 2
            if abs(term) < Decimal(10) ** -(PREC + 15):
                break
            total += term
        return total


def fn(name, x, fmt):
    """A function rounded once to the format (a correctly rounded library)."""
    return round_to(Fr(_dec_fn(name, x)), fmt)


def ref(name, x):
    """The exact value of a function, to 60 digits."""
    return _dec_fn(name, x)


# ---------------------------------------------------------------- errors and digits
def rel_error(computed, reference):
    """|computed - reference| / |reference|, exactly (as a Fraction or Decimal)."""
    if isinstance(computed, float) and (math.isinf(computed) or math.isnan(computed)):
        return math.inf
    r = Fr(reference) if not isinstance(reference, Decimal) else Fr(reference)
    return abs(Fr(computed) - r) / abs(r)


def digits_real(relerr):
    """-log10 of the relative error: the real-valued count of correct digits (inf if exact)."""
    if relerr == 0:
        return math.inf
    if relerr == math.inf:
        return -math.inf
    return -float(dec(relerr).log10()) if relerr < 1 else -math.log10(float(relerr))


def correct_digits(relerr):
    """Correct digits as the puzzles count them: -log10(relative error), rounded down, never below 0."""
    d = digits_real(relerr)
    if d == math.inf:
        return None  # exact
    return max(0, math.floor(d))


def log10(x):
    x = Fr(x)
    if x <= 0:
        raise ValueError('log10 of a non-positive number')
    return float(dec(x).log10())


# ---------------------------------------------------------------- exact linear algebra
def mat(rows):
    return [[Fr(v) for v in row] for row in rows]


def matmul_exact(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), Fr(0)) for j in range(len(B[0]))] for i in range(len(A))]


def rank_exact(A):
    M = [row[:] for row in mat(A)]
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c] / M[r][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        r += 1
        if r == rows:
            break
    return r


def det_exact(A):
    M = [row[:] for row in mat(A)]
    n = len(M)
    det = Fr(1)
    for c in range(n):
        piv = next((i for i in range(c, n) if M[i][c] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            det = -det
        det *= M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return det


def solve_exact(A, b):
    """x with A x = b, exactly (A square and invertible)."""
    n = len(A)
    M = [list(row) + [bv] for row, bv in zip(mat(A), [Fr(v) for v in b])]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def norm2_vec(v):
    with localcontext() as c:
        c.prec = PREC
        return sum((dec(x) ** 2 for x in v), Decimal(0)).sqrt()


def cond2(A):
    """The 2-norm condition number: sqrt(largest / smallest eigenvalue of A^T A), from an exact
    A^T A and Jacobi eigenvalue sweeps in 60-digit decimals."""
    A = mat(A)
    n = len(A)
    AtA = [[sum((A[k][i] * A[k][j] for k in range(n)), Fr(0)) for j in range(n)] for i in range(n)]
    with localcontext() as c:
        c.prec = PREC + 20
        S = [[dec(v) for v in row] for row in AtA]
        for _ in range(100):
            off = sum(S[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
            if off < Decimal(10) ** -(2 * PREC):
                break
            for p in range(n):
                for q in range(p + 1, n):
                    if S[p][q] == 0:
                        continue
                    theta = (S[q][q] - S[p][p]) / (2 * S[p][q])
                    t = (1 if theta >= 0 else -1) / (abs(theta) + (theta * theta + 1).sqrt())
                    cs = 1 / (t * t + 1).sqrt()
                    sn = t * cs
                    for k in range(n):
                        skp, skq = S[k][p], S[k][q]
                        S[k][p] = cs * skp - sn * skq
                        S[k][q] = sn * skp + cs * skq
                    for k in range(n):
                        spk, sqk = S[p][k], S[q][k]
                        S[p][k] = cs * spk - sn * sqk
                        S[q][k] = sn * spk + cs * sqk
        eig = sorted(S[i][i] for i in range(n))
        if eig[0] <= 0:
            return math.inf
        return float((eig[-1] / eig[0]).sqrt())


# ---------------------------------------------------------------- linear algebra in a format
def round_matrix(A, fmt):
    return [[round_to(Fr(v), fmt) for v in row] for row in A]


def solve_gepp(A, b, fmt):
    """Gaussian elimination with partial pivoting, every operation rounded to the format (no fused
    multiply-add). A and b are first stored in the format. Returns (x, LU, perm) so the same
    factors can be reused, as iterative refinement does."""
    n = len(A)
    M = round_matrix(A, fmt)
    perm = list(range(n))
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(M[i][c]))
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            perm[c], perm[piv] = perm[piv], perm[c]
        for i in range(c + 1, n):
            f = div(M[i][c], M[c][c], fmt)
            M[i][c] = f
            for j in range(c + 1, n):
                M[i][j] = sub(M[i][j], mul(f, M[c][j], fmt), fmt)
    x = lu_solve(M, perm, [round_to(Fr(v), fmt) for v in b], fmt)
    return x, M, perm


def lu_solve(LU, perm, b, fmt):
    n = len(LU)
    y = [b[perm[i]] for i in range(n)]
    for i in range(n):
        for j in range(i):
            y[i] = sub(y[i], mul(LU[i][j], y[j], fmt), fmt)
    x = [0.0] * n
    for i in reversed(range(n)):
        s = y[i]
        for j in range(i + 1, n):
            s = sub(s, mul(LU[i][j], x[j], fmt), fmt)
        x[i] = div(s, LU[i][i], fmt)
    return x


def residual(A, x, b, fmt):
    """r = b - A x with every operation rounded to the format (A and b stored in the format)."""
    Af = round_matrix(A, fmt)
    bf = [round_to(Fr(v), fmt) for v in b]
    out = []
    for i in range(len(A)):
        s = bf[i]
        for j in range(len(x)):
            s = sub(s, mul(Af[i][j], round_to(Fr(x[j]), fmt), fmt), fmt)
        out.append(s)
    return out


def vec_rel_error(x, xref):
    """Relative error in the 2-norm: ||x - xref|| / ||xref||."""
    num = norm2_vec([Fr(a) - Fr(b) for a, b in zip(x, xref)])
    den = norm2_vec(xref)
    with localcontext() as c:
        c.prec = PREC
        return Fr(num / den)


# ---------------------------------------------------------------- display
SUPERSCRIPT = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def pow10(k):
    """10 to the k as players read it: 10⁻⁸, 10⁴, 1."""
    if k == 0:
        return '1'
    return '10' + str(k).translate(SUPERSCRIPT)


def pow2(k):
    return '2' + str(k).translate(SUPERSCRIPT)


def sci(x, sig=3):
    """A value in plain words for explanations: 1.11 × 10⁻¹⁶, or 0.25, or 65,504."""
    x = float(x)
    if x == 0:
        return '0'
    if math.isinf(x):
        return 'infinity' if x > 0 else '−infinity'
    ax = abs(x)
    if 1e-3 <= ax < 1e6:
        if ax >= 1000:
            return f'{x:,.0f}'.replace('-', '−')
        g = f'{x:.{sig}g}'
        if 'e' not in g:
            return g.replace('-', '−')
    k = math.floor(math.log10(ax))
    m = x / 10 ** k
    if round(abs(m), sig - 1) >= 10:
        k += 1
        m = x / 10 ** k
    ms = f'{m:.{sig - 1}f}'.rstrip('0').rstrip('.')
    return f'{ms} × {pow10(k)}'.replace('-', '−', 1) if m < 0 else f'{ms} × {pow10(k)}'


def show(x):
    """A float as Python prints it, but with a superscript exponent instead of e-notation."""
    s = short(x)
    if 'e' not in s or math.isinf(x):
        return s
    m, e = s.split('e')
    return f'{m} × {pow10(int(e))}'


def short(x):
    """A float as Python would print it (shortest round-trip), with a real minus sign."""
    if math.isinf(x):
        return 'inf' if x > 0 else '-inf'
    return repr(float(x))

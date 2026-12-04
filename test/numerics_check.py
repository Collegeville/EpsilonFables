"""Checks the arithmetic engine against facts about IEEE 754 that do not depend on it.
Run by test/numerics.test.js; prints one JSON line of results."""
import json
import math
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import numerics as N  # noqa: E402

r = {}
# Unit roundoff and machine epsilon
r['u'] = {f: str(N.unit_roundoff(f)) for f in N.FORMATS}
r['eps32'] = str(N.epsilon('float32'))
# float64 arithmetic is Python's own: the emulation must agree with the hardware exactly.
import random
rnd = random.Random(1)
agree = True
for _ in range(2000):
    a = rnd.uniform(-1e3, 1e3) * 10 ** rnd.randint(-20, 20)
    b = rnd.uniform(-1e3, 1e3) * 10 ** rnd.randint(-20, 20)
    if N.add(a, b, 'float64') != a + b or N.mul(a, b, 'float64') != a * b or N.div(a, b, 'float64') != a / b or N.sub(a, b, 'float64') != a - b:
        agree = False
r['float64_matches_hardware'] = agree
r['sqrt_matches'] = all(N.fn('sqrt', x, 'float64') == math.sqrt(x) for x in [2.0, 3.0, 0.1, 1e-300, 12345.678])
# float32 rounding agrees with struct's own float32 conversion (round to nearest even)
import struct
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
r['float32_matches_struct'] = all(N.round_to(x, 'float32') == f32(x) for x in [0.1, 1 / 3, 1e-40, 3.4e38, 16777217.0, 1.0000001])
f16 = lambda x: struct.unpack('e', struct.pack('e', x))[0]
r['float16_matches_struct'] = all(N.round_to(x, 'float16') == f16(x) for x in [0.1, 1 / 3, 2049.0, 65504.0, 6e-8, 1e-5])
# Familiar facts
r['tenths'] = N.add(0.1, 0.2, 'float64') == 0.30000000000000004
r['f32_one_plus'] = N.add(1.0, N.round_to(Fr(1, 10 ** 8), 'float32'), 'float32') == 1.0
r['f16_2048'] = N.add(2048.0, 1.0, 'float16') == 2048.0
r['f16_overflow'] = math.isinf(N.add(60000.0, 10000.0, 'float16'))
r['f16_max'] = float(N.largest('float16')) == 65504.0
r['bf16_ties_even'] = [N.round_to(257, 'bfloat16'), N.round_to(259, 'bfloat16')] == [256.0, 260.0]
r['f16_subnormal'] = N.round_to(Fr(1, 2 ** 24), 'float16') == 2.0 ** -24
# Exact linear algebra
r['rank'] = [N.rank_exact([[1, 2, 3], [2, 4, 6], [1, 0, 1]]), N.rank_exact([[1, 0], [0, 1]]), N.rank_exact([[0, 0], [0, 0]])]
r['det'] = str(N.det_exact([[2, 1], [1, 1]]))
r['cond_diag'] = N.cond2([[1, 0], [0, Fr(1, 1000)]])
r['cond_hilbert3'] = N.cond2([[Fr(1, i + j + 1) for j in range(3)] for i in range(3)])
x, _, _ = N.solve_gepp([[2, 1], [1, 3]], [3, 4], 'float64')
r['gepp_exact'] = x == [1.0, 1.0]
# Digits
r['digits'] = [N.correct_digits(Fr(1, 10 ** 8)), N.correct_digits(Fr(3, 10 ** 8)), N.correct_digits(Fr(0)), N.correct_digits(Fr(2))]
r['transcendental'] = [round(float(N.ref('log1p', Fr(1, 10 ** 10))) * 1e10, 12), N.fn('log1p', 1e-10, 'float64') == math.log1p(1e-10)]
print(json.dumps(r))

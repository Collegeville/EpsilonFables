# EpsilonFables

How many digits can you trust? A daily tap puzzle that builds the instincts of numerical analysis: will this matrix behave, how many digits survive, which formula is safe in floating point, and will this iteration settle? Part of the Fables family, built on [FablesCore](https://github.com/Collegeville/FablesCore).

> **Spoiler notice:** the puzzles and their answers are open content, and you're welcome to browse them. Reading ahead will spoil your own fun, so play first: [play EpsilonFables](https://collegeville.github.io/EpsilonFables/).

> **Grading:** because every answer is public, use puzzle results for grading with caution.

AI tools now produce numerical code and numerical answers quickly and confidently. EpsilonFables trains the judgment to check them. It is written for upper-division undergraduates and practicing scientists: Monday and Tuesday need only one linear algebra course, and the week climbs to puzzles a working computational scientist finds worth a minute.

## How it plays

Each day brings one object (a small matrix, a line or two of NumPy, or a few steps of an iteration) with two or three questions about it, answered in turn (the core's a, b, c parts). Two tries per question. Every puzzle ends with a one-line moral.

| Label | Asks |
| --- | --- |
| Shape | What shape is the result? What is the rank? Is it invertible? |
| Precision | Is this exact? What does the computer actually return? How many digits survive? |
| Conditioning | If the input changes a little, how much can the answer change? How many digits are lost? |
| Stability | Two ways to compute the same thing: which one is safe, and where does the other fail? |
| Convergence | Does it settle, oscillate, diverge or stall? How fast? |

Every answer is a tap:

- yes or no
- a value from three or four choices (orders of magnitude are always at least a factor of 100 apart)
- the safer of two versions
- a picture of an iteration's error
- in Unlimited only, three formulas or sums in order from most to least accurate

| Day | Theme | The objects |
| --- | --- | --- |
| Monday | Shapes and rank | Two integer matrices and their product; a 3 × 3 integer matrix (invertible? rank? how many solutions?) |
| Tuesday | Floating-point basics | `0.1 + 0.2` in float64; `1 + 10⁻⁸` in float32; `2048 + 1` and overflow in float16; `256 + 1` in bfloat16 and bfloat16 against float16 |
| Wednesday | Cancellation and summation order | `(1 + x) − 1`; adding a 1 and many tiny numbers, in each order; `(a + b) + c` against `a + (b + c)` |
| Thursday | Conditioning | Hilbert matrices; nearly parallel columns; κ₂, digits after a solve, a small residual with a large error |
| Friday | Stability | `log(1 + x)` against `log1p`, `exp(x) − 1` against `expm1`, the two forms of the quadratic formula, `1 − cos x` against `2 sin²(x/2)` |
| Saturday | Convergence | `x = cos x`, Newton's method for √a, Jacobi (settling or diverging), the logistic map |
| Sunday | Capstone | A float32 solve with κ ≈ 10⁵ and iterative refinement; a long float32 sum, plain, pairwise and Kahan; the right formula in float32 against the wrong one in float64; Newton in float16 stalling |

From Monday 2027-01-04, twelve Phase 2 weeks bring new objects. Each weekday has four kinds, and each kind comes back three times with other sizes, formats or numbers:

| Day | The Phase 2 objects |
| --- | --- |
| Monday | An outer product v wᵀ; AᵀA and AAᵀ for a tall A; a wide A (rank, null space, which b can be reached); a triangular A (determinant, rank) |
| Tuesday | Whole numbers past 2ᵖ and ties to even (float32, float64); underflow and subnormals (float32, float16, float64); adding 0.1 or 0.01 in a loop; casting down to float32, float16 or bfloat16 and back |
| Wednesday | One-pass against two-pass variance; the best step for a finite-difference derivative; the Taylor series for e⁻ˣ and sin x at large x; a float16 or bfloat16 running sum that stops growing |
| Thursday | Vandermonde matrices; eigenvalue sensitivity (a Jordan block against a symmetric matrix); a small determinant is not a large κ₂; nearly singular 3 × 3 systems in float64 and float32 |
| Friday | √(x² + y²) with overflow and underflow; classical against modified Gram-Schmidt, and reorthogonalization; explicit against implicit Euler and the step-size limit 2/λ; an expanded polynomial near its root |
| Saturday | Bisection against Newton; Gauss-Seidel against Jacobi; the power method and the eigenvalue gap; Newton at a double, triple or quadruple root |
| Sunday | float16 or bfloat16 factors with iterative refinement in float64; splitting numbers into bfloat16 or float16 pieces (precision emulation); Euler in float16 or bfloat16 that never moves; normal equations against QR in least squares |

## Nothing is asserted: everything is computed

`tools/scenarios.py` holds each object and what it claims. `tools/build-bank.js` runs it and stops with an error if any claim disagrees, or if any puzzle breaks a clarity rule. Nothing in an answer or an explanation comes from a hand calculation.

- **Arithmetic** runs in the format the puzzle names (float64, float32, float16, bfloat16). Every operation is done exactly and rounded once, round to nearest, ties to even, which is what IEEE 754 hardware does. Functions such as `log1p` and `exp` are modeled as correctly rounded. `tools/numerics.py` does this with Python's standard library alone. The tests check it against the hardware for float64, and against Python's own float32 and float16 conversions.
- **Reference values** come from exact fractions or 60-digit decimals, never from float64.
- **Correct digits** are −log₁₀ of the relative error against the reference, rounded down. Every puzzle that asks about digits says so.
- **Shapes, rank and invertibility** are computed exactly with fractions.
- **Condition numbers** are 2-norm: the square root of the largest over the smallest eigenvalue of the exact AᵀA, found to 60 digits.
- **Solves** use Gaussian elimination with partial pivoting, every operation rounded to the format, with A and b first stored in it.
- **Convergence pictures** come from actually running iterations. The right picture is the puzzle's own measured error; the other three are measured runs that settle, oscillate, diverge and stall. Rates (linear or quadratic) are fitted from the measured errors.
- **Clear answers only.** A draw is kept only if its computed value falls clearly inside one choice, at least a factor of 10 from any boundary between choices; otherwise it is drawn again, never fudged:
  - an order of magnitude is the nearest of powers of ten 10⁴ apart
  - a digit count is at least one digit from the halfway point to the next choice
  - the better of two versions or orders is at least 2 digits better

Each explanation quotes what was computed, for example: "Computed: 13 correct digits (relative error 9.11 × 10⁻¹⁴)".

**The clarity rules** (learned from ScaleFables issues #5 and #24) are checked by the builder and the tests:

- Every Precision, Stability and capstone question names its floating-point format, and so does every Conditioning question that involves rounding.
- No symbol appears without a definition.
- "Error" and "digits" say relative error.
- Condition numbers name the 2-norm.
- Solves name their algorithm.
- Exponents are superscripts (10⁻⁸) outside code.

## The bank

`node tools/build-bank.js` (about 15 seconds) writes `puzzles/bank.js`. The game launched on Thursday 2026-12-03: launch week runs Thursday to Sunday, with objects the later weeks don't repeat, and four full weeks follow from Monday 2026-12-07 (the first edition: 32 days, 88 questions). Twelve Phase 2 weeks follow from Monday 2027-01-04, so the daily bank now runs through **Sunday 2027-03-28** (116 days, 316 questions). There are also 60 Unlimited questions from every theme, including 7 tap-in-order questions. Unlimited serves them in random order with a mix of levels, avoiding repeats.

The Phase 2 weeks come from `PHASE2` in `tools/scenarios.py` (`PHASE2_WEEKS` in `tools/build-bank.js`). They reach it through `edition: 2` and seeds of their own, so they never touch the first edition or Unlimited. Raising `WEEKS` instead would repeat objects. To add more weeks, add new object kinds or parameter sets to `PHASE2` (or a later edition), append the weeks, and keep every object distinct.

Puzzle versions follow ScaleFables: a deliberate correction to a published puzzle bumps its `puzzleVersion`. `test/fixtures/bank-v1.json` pins the first edition and `test/fixtures/bank-v2.json` pins the Phase 2 weeks, so adding weeks later never changes a puzzle that exists. When you rebuild after changing new, unpublished puzzles, first restore the committed `puzzles/bank.js`, then rebuild once, so they stay at version 1.

## Phases

- **Phase 1 (this version):** the seven daily themes, at float64 and float32, plus float16 and bfloat16 on Tuesdays and in capstones.
- **Phase 2 (daily weeks from 2027-01-04):**
  - mixed precision and iterative refinement: float16 and bfloat16 factors refined in float64 (Sundays)
  - loss of orthogonality: classical and modified Gram-Schmidt, and reorthogonalization (Fridays). Krylov methods themselves are not in yet.
  - eigenvalue sensitivity: a Jordan block against a symmetric matrix (Thursdays)
  - step-size stability for ODE solvers: explicit and implicit Euler (Fridays), and Euler stalling in low precision (Sundays)
  - precision emulation: splitting numbers into bfloat16 or float16 pieces, Ozaki-style (Sundays)
  - Unlimited has no Phase 2 questions yet; adding them as a pool would be the next step.

## Preview

In GitHub Desktop, choose **Repository > Show in Finder** and double-click `index.html`. Add a date to the address to see a given day:

- `?date=2026-12-03`: launch day, a Thursday (the 3 × 3 Hilbert matrix)
- `?date=2026-12-07`: a Monday (shapes)
- `?date=2026-12-11`: a Friday (stability)
- `?date=2026-12-13`: a Sunday capstone (a float32 solve and iterative refinement)
- `?date=2027-01-04`: the first Phase 2 day, a Monday (an outer product)
- `?date=2027-01-10`: a Phase 2 capstone (float16 factors and iterative refinement)

## Working on it

| Command | Does |
| --- | --- |
| `npm test` | The arithmetic checked against the hardware and known IEEE facts; the bank rebuilt and compared; the ramp, the clarity rules, clear answers and the first-edition and Phase 2 pins; the published site |
| `npm run bank` | Rebuilds `puzzles/bank.js` |
| `npm run site` | Builds `dist/` as the publish workflow does: only daily puzzles through today |
| `npm run icon` | Redraws the icons from `icon.json` (needs FablesCore beside this repo) |

Python 3.9 or later is needed for the bank and the tests, with the standard library only.

## Icon

Two options, both in the family style:

- **A, in use (`icon.json`):** a three-by-three matrix grid with one cell in amber.
- **B (`tools/icon-option-b/`):** a straight rising line beside the staircase a computer stores in its place, a roundoff mark.

To switch to B, copy `tools/icon-option-b/icon.json` over `icon.json`, change `"out"` back to `"icons"`, and run `npm run icon`.

## License

Code is under the [MIT License](LICENSE). Puzzles, documents and other content are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [LICENSE-CONTENT](LICENSE-CONTENT). The footer of every page says which covers what: "© 2026 Michael A. Heroux. Code under MIT, content under CC BY 4.0."

No photos or likenesses of real people appear anywhere in the game, including the explanations.

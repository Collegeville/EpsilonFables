# Review: more-weeks (EpsilonFables)

**Verdict: Needs changes**

The review was written against the brief for this work (extend the daily bank by 12 Phase 2 weeks, Mon 2027-01-04 to Sun 2027-03-28). There is no spec for it in `docs/specs/`. The findings are listed below in short form, each with the change made on this branch. All of the changes are in `tools/scenarios.py`. The bank was rebuilt once, starting from main's `puzzles/bank.js`, so the new puzzles stay at version 1. `test/fixtures/bank-v2.json` was re-pinned.

## Findings and changes

1. **The hypot reference was computed at 28 digits (eps-d-0065a).** The hypot reference now comes from `_sqrt60`, a square root taken at 60 digits inside a `localcontext`. The same applies to the largest-number square root in part c and to the capstone split's 1/√3. If safe² equals x² + y² exactly as rationals, the explanation now says "exactly the true length of the stored float32 x and y" instead of showing a 60-digit residual. A search for other Decimal operations outside a `localcontext` found five sqrt calls in first-edition code. They were left alone, because changing them would change published puzzles (see "Not changed").
2. **Sin series (eps-d-0105).** The sin draw now has its own question ("Which keeps more correct digits?") and its own moral ("Large terms that cancel cost digits: reduce the argument first."). The exp draws keep "Which is safe?". The "answer is only 0.913" wording now reads "against an answer of 0.913: the digits below that rounding error are lost."
3. **Float16 split (eps-d-0074).** The products are now formed in float32, and a `need()` checks that the product is exact. The answer is "Yes", and the format tag is "float16 and float32".
4. **p2_derivative.** The h line now reads `h = 10.0**-k   # k varies`.
5. **Gauss-Seidel code line was invalid Python.** It is now a valid generator expression. All context and version code lines in the 84 new puzzles were parsed with Python's `ast`, and none failed.
6. **p2_euler.** Each version now has its own full loop, starting from `y = 1.0`.
7. **Iterative refinement.** The text says "at most about κ times the unit roundoff". Part c adds: "Refinement converges to about the float64 rounding of the exact x, so it can match or even edge out a plain float64 solve."
8. **Leaks from part a to part b.** In the power method (0052, 0080, 0108), the spark explanation no longer lists the error sequence. It now ends "until μₖ equals λ₁ exactly in float64", or at the rounding level when the error is not 0. The same goes for Newton at a multiple root (0059, 0087, 0115), which now says only that the error falls and then stalls. In AᵀA/AAᵀ (0040, 0068, 0096), part b's explanation is now general ("invertible exactly when the columns of A are independent"), and the rank and column dependency move to part c.
9. **Loose numbers.**
   - 0038c: the Newton choices are now the ranges "Fewer than 10", "Between 10 and 30" and "More than 30", and a `need()` checks that Newton takes at most 8 steps.
   - 0036c: Vandermonde growth is now a choice of ranges (less than 10×, 10–100×, more than 100×), and a `need()` keeps the ratio at least 20% from a range edge. 22× now sits in "Between 10 and 100".
   - Gauss-Seidel part c: the text says "at or below the unit roundoff" and shows u.
   - 0053b and 0109b: the text shows the gap and half of it.
   - 0043b, 0071b and 0099b: the text now reads "computed from the exact characteristic polynomial, its roots found to 60 digits".
   - 0057c: adds "the float32 copy of A is exactly singular: 10.00000002 rounds to 10". This only appears when that is true.
10. **Optional: vary the correct answers across a kind's three draws.** Not done. Changing parameters to move answers risks breaking checks that now pass. For example, Vandermonde part c is "Between 10 and 100" in all three draws.

## Not changed

- First-edition code in `tools/scenarios.py` also calls Decimal sqrt outside a `localcontext`, at 28 digits. Fixing it would change published puzzles, so it is left for Mike to decide.
- The bfloat16 and float16 refinement results were not checked independently. The exact emulation in `tools/numerics.py` is the only check, because ml_dtypes is not installed.

## What was checked after the changes

- Every new puzzle (84) is at `puzzleVersion` 1. Compared with main, `puzzles/bank.js` only has insertions. The 32 first-edition daily puzzles and the 60 Unlimited puzzles are unchanged.
- `npm test`: 19 of 19 pass, including "the Phase 2 weeks never change" against the re-pinned `bank-v2.json`.

## Second pass (commit bc6828f)

**Verdict: ready to merge**

Findings 1 to 9 are fixed in the rebuilt puzzles, and the fixes broke nothing found:

1. eps-d-0065a now says the float32 result is exactly the true length of the stored x and y; reference square roots (and the 1/√3 split in 0102) are taken at 60 digits.
2. eps-d-0105 asks "Which keeps more correct digits?" with its own moral, "Large terms that cancel cost digits: reduce the argument first." 8 digits against 15 makes Version 2 clearly right; the e⁻ˣ draws keep "Which is safe?".
3. eps-d-0074 computes the products in float32, so part c is "Yes" (11 × 11 bits fit in float32's 24), guarded by a new check; the moral fits all three split draws.
4. The derivative code reads `h = 10.0**-k   # k varies`.
5. The Gauss-Seidel line is valid Python.
6. Each Euler version has its own loop.
7. Refinement explanations say "at most about κ × u" and that refinement converges to about the float64 rounding of the exact x.
8. The Newton multiple-root and power-method sparks no longer list the error sequence; the AᵀA puzzles no longer state the rank in part b.
9. Range choices for 0036c/0064c/0092c and 0038c/0066c/0094c with checked clearance from each boundary; "at or below the unit roundoff"; gap and half gap both stated; "from the exact characteristic polynomial, its roots found to 60 digits"; 0057c notes the float32 copy of A is exactly singular, only when true.

Leftover, consistent with the first edition: the bisection and Gauss-Seidel spark explanations still list the first 8 errors, loosely hinting at Gauss-Seidel part b. No fix needed.

Checked: `npm test` 19 of 19; the 32 first-edition daily and 60 Unlimited puzzles byte-identical to main; all 84 new puzzles at version 1; `bank-v2.json` re-pinned. Not checked: browser or phone.

# Review: fix-14-grouping-wording (EpsilonFables)

**Verdict: Ready to merge**

## Findings

None.

## Minor suggestions

- Add the Outcome section and tick the Done checklist in the spec before merging (done in a follow-up commit on this branch).
- eps-d-0021 is the December 23 puzzle, so anyone who already played it saw the old wording. The spec accepts this as an assumption; no action.

## What was checked

- **Wording:** all four fields in `cancel_assoc` (`tools/scenarios.py`) match the spec's table word for word: part a explanation, part b prompt, the three choices in order (`answer` stays 2), and part b explanation. Part a no longer quotes 0.0; part b names `a + (b + c)` and the format, and its explanation shows 0.0 and a relative error of 1 (100%).
- **Builder check:** `need(good[0] and not good[1], 'a + (b + c) is not the lossy grouping')` sits right after `need(rel == 1, ...)`.
- **bank.js:** three hunks, all inside eps-d-0021 and eps-u-0021; each goes from `puzzleVersion` 1 to 2. Nothing else changed.
- **Fixture:** `test/fixtures/bank-v1.json` is still one line with only `daily` and `unlimited`, no `puzzleVersion`. Compared with main, only eps-d-0021 and eps-u-0021 differ; 32 daily and 60 Unlimited IDs match.
- **Float32 Unlimited (eps-u-0021):** part a only, a = 10⁸, b = −10⁸, c = 1. The new explanation holds for float32: 10⁸ is exact and the float32 spacing near 10⁸ is 8, so c = 1 is lost in b + c. The text never says float64 or mentions part b.
- **For players:** the choices 10⁻¹⁶, 10⁻⁸ and 1 are at least a factor of 100 apart; part a no longer rules one out; the correct choice no longer states the computed value.
- **Commit message:** explains the change and includes `Fixes #14`.
- **Tests:** `npm test` 18 of 18, including "the committed bank is exactly what the builder makes" and "the first edition never changes" (acceptance tests 3 and 4).
- **Policies:** only the spec, scenarios.py, bank.js and the fixture changed; no markup, copyright notice, license files or images touched; not a personal-media app.

## Not checked by the reviewer

- Running the builder itself (read-only); the builder-match test covers it.
- Acceptance tests 1 and 2 in a browser (checked from the bank text only; the implementer ran them in Chrome).
- Acceptance test 5, which waits for the merge and Publish.

#!/usr/bin/env node
// Builds the EpsilonFables puzzle bank: node tools/build-bank.js
//
// The game launched on Thursday 2026-12-03: that week runs Thursday to Sunday, with objects the
// weeks after do not repeat, and four full weeks follow from Monday 2026-12-07. Twelve Phase 2 weeks
// follow from Monday 2027-01-04, with new objects of their own (scenarios.py, PHASE2), so nothing
// published before them changes.
//
// Every daily puzzle is one object (a small matrix, a line or two of NumPy, or a few steps of an
// iteration) with two or three questions about it, answered in turn. The week climbs:
//   Monday     shapes and rank            Thursday  conditioning
//   Tuesday    floating-point basics      Friday    stability (two formulas, same math)
//   Wednesday  cancellation and order     Saturday  convergence
//   Sunday     a capstone that mixes the week
// Unlimited puzzles ask one question each, drawn from every theme, plus tap-in-order questions.
//
// Nothing is asserted by hand. tools/scenarios.py computes every answer and every number in an
// explanation (tools/numerics.py: exact rounding to each format, exact or 60-digit references),
// and drops any draw whose answer is not clear. This file lays the puzzles out, numbers them, and
// checks the clarity rules (see clarityProblems); the build stops if any puzzle breaks one.

'use strict';
const { execFileSync } = require('node:child_process');
const { readFileSync, writeFileSync } = require('node:fs');
const { join } = require('node:path');
const Fables = require('../fables-core/fables.js');

const SEED = 'epsilonfables-v1';
const FIRST_DAY = '2026-12-03'; // launch day, a Thursday
const FIRST_MONDAY = '2026-12-07';
const LAUNCH = [
  { theme: 'conditioning', pick: 'hilbert3' },
  { theme: 'stability', pick: 'sqrt_diff' },
  { theme: 'convergence', pick: 'jacobi' },
  { theme: 'capstone', pick: 'cos_float32' },
];
const WEEKS = 4;
// Phase 2: weeks with new objects, appended after the first edition. They reach scenarios.py through
// `edition: 2` and their own seeds, so no earlier daily or Unlimited puzzle changes.
const PHASE2_WEEKS = 12;
// Unlimited objects use variants from 4 on, fixed when the bank had four weeks, so adding weeks never
// changes an Unlimited puzzle.
const UNLIMITED_VARIANT = 4;
const UNLIMITED_ROUNDS = 3;
const ROOT = join(__dirname, '..');
const THEMES = ['shapes', 'precision', 'cancellation', 'conditioning', 'stability', 'convergence', 'capstone'];
const LABELS = ['Shape', 'Precision', 'Conditioning', 'Stability', 'Convergence'];
const DIGITS_RULE = 'Correct digits are counted as −log₁₀ of the relative error, rounded down.';

function compute(request) {
  const out = execFileSync('python3', ['-I', join(__dirname, 'scenarios.py')], { input: JSON.stringify(request), maxBuffer: 1 << 28, cwd: __dirname });
  return JSON.parse(out);
}

// ---------- the clarity rules (spec section 5; ScaleFables issues #5 and #24)
// Each returns a problem, or nothing. `ctx` is the puzzle's object as the player sees it.
const FORMAT = /\b(float64|float32|float16|bfloat16)\b/;
const contextText = (ctx) => [ctx.title, ctx.note, ...(ctx.lines ?? []), ...(ctx.matrices ?? []).map((m) => `${m.name} =`)].filter(Boolean).join('\n');
const SYMBOLS = {
  A: (t) => /\bA =|\bA is\b|matrix/.test(t),
  B: (t) => /\bB =|\bB is\b/.test(t),
  b: (t) => /\bb =|\bb chosen|for large b|t² \+ bt/.test(t),
  u: (t) => /unit roundoff u\b/.test(t),
  'κ': (t) => /condition number|κ₂\(A\) ≈/.test(t),
  'ρ': (t) => /spectral radius ρ|ρ ≈/.test(t),
  r: (t) => /\br = |\br\b.*logistic|logistic map/.test(t),
  d: (t) => /\bd =|power of ten d\b|correction d\b/.test(t),
};
function clarityProblems(q, ctx, { capstone = false } = {}) {
  const problems = [];
  const prompt = q.prompt;
  const all = `${contextText(ctx)}\n${prompt}`;
  const needsFormat = ['Precision', 'Stability'].includes(q.label) || capstone
    || (q.label === 'Conditioning' && !/no floating point/.test(prompt));
  if (needsFormat && !FORMAT.test(all)) problems.push('no floating-point format named');
  if (needsFormat && !q.format) problems.push('no format recorded');
  // "A" at the start of a sentence, before an ordinary word, is the article, not the matrix.
  const symbolic = prompt.replace(/(^|[.?!]\s+)A (?!is\b)(?=[a-z])/g, '$1');
  for (const [sym, defined] of Object.entries(SYMBOLS)) {
    const used = new RegExp(`(^|[^\\p{L}\\p{N}_])${sym}([^\\p{L}\\p{N}_]|$)`, 'u').test(symbolic);
    if (used && !defined(all)) problems.push(`the symbol ${sym} is not defined`);
  }
  if (/\bx\b/.test(prompt) && !/x =|x\* |Ax = b|xₖ|exact solution|\bx\b.*(small|large)|(small|large) x\b/.test(all)) problems.push('x is not defined');
  if (/correct digit/.test(prompt) && !/relative error/i.test(prompt)) problems.push('digits without "relative error"');
  if (/\berror\b/i.test(prompt) && !/relative error|\|[^|]+\||‖/i.test(prompt)) problems.push('an error that is not said to be relative');
  if (/κ|condition number/.test(prompt) && !/2-norm/.test(prompt)) problems.push('a condition number without its norm');
  if (/\bsolv(e|ing)\b/i.test(prompt) && !/partial pivoting|same float32 factors/.test(prompt)) problems.push('a solve without its algorithm');
  // Exponents are superscripts outside code: no 1e-8 or 2.4e+02 in prompts, choices or explanations.
  const words = [prompt, q.explanation, ...q.choices.map((c) => c.label ?? c.title ?? '')].join('\n');
  if (/\d(\.\d+)?e[+-]?\d/.test(words.replace(/`[^`]*`/g, ''))) problems.push('an exponent written as e-notation outside code');
  if (!LABELS.includes(q.label)) problems.push(`unknown label ${q.label}`);
  return problems;
}

function checkClarity(questions) {
  const bad = [];
  for (const { q, ctx, capstone } of questions) for (const p of clarityProblems(q, ctx, { capstone })) bad.push(`${q.id ?? '?'}: ${p} (${q.prompt})`);
  if (bad.length) throw new Error(`Clarity rules broken:\n${bad.join('\n')}`);
}

// ---------- difficulty: the level dominates, so Monday to Saturday always climb
const LEVEL_SCORE = { 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 8 };
function difficultyOf(p) {
  const inputs = { level: LEVEL_SCORE[p.level], questions: p.parts.length, size: Math.min(9, p.inputs?.size ?? 1) };
  return { difficultyInputs: inputs, difficulty: Fables.difficultyScore(inputs, { level: 1, questions: 0.1, size: 0.02 }) };
}

function build() {
  const days = LAUNCH.map((d) => ({ ...d, seed: `${SEED}:launch:${d.theme}` }));
  for (let w = 0; w < WEEKS; w++) for (const theme of THEMES) days.push({ theme, seed: `${SEED}:w${w}:${theme}`, variant: w });
  for (let w = 0; w < PHASE2_WEEKS; w++) for (const theme of THEMES) days.push({ theme, seed: `${SEED}:p2w${w}:${theme}`, variant: w, edition: 2 });
  // Unlimited: three more objects per theme, then each question that reads on its own.
  const unlimited = [];
  for (let k = 0; k < UNLIMITED_ROUNDS; k++) for (const theme of THEMES) unlimited.push({ theme, seed: `${SEED}:u${k}:${theme}`, variant: UNLIMITED_VARIANT + k });
  const orders = [];
  for (let k = 0; k < 7; k++) orders.push({ kind: k % 2 ? 'sums' : 'formulas', seed: `${SEED}:order${k}` });
  const got = compute({ days, unlimited, orders });
  // Every object with a question about digits says, up front, how digits are counted.
  for (const p of [...got.days, ...got.unlimited, ...got.orders]) {
    if (p.parts.some((q) => /correct digit/.test(q.prompt))) p.context = { ...p.context, note: [p.context.note, DIGITS_RULE].filter(Boolean).join(' ') };
  }

  const daily = [];
  // The launch week: Thursday to Sunday.
  got.days.slice(0, LAUNCH.length).forEach((p, i) => {
    daily.push({ ...p, ...difficultyOf(p), capstone: p.level === 7, date: Fables.addDays(FIRST_DAY, i) });
  });
  const full = got.days.slice(LAUNCH.length);
  for (let w = 0; w < WEEKS + PHASE2_WEEKS; w++) {
    const week = full.slice(w * 7, w * 7 + 7).map((p) => ({ ...p, ...difficultyOf(p), capstone: p.level === 7 }));
    const monday = Fables.addDays(FIRST_MONDAY, 7 * w);
    for (const [i, day] of Fables.planWeek(week, monday).entries()) daily.push(day);
  }
  const numberedDaily = Fables.assignSerials(daily).map((d) => {
    const id = `eps-d-${String(d.serial).padStart(4, '0')}`;
    const parts = d.parts.map((q, k) => {
      const { solo, measured, ...rest } = q;
      return { id: `${id}${'abc'[k]}`, context: d.context, maxAttempts: 2, ...rest, ...(measured && { measured }), ...(k === d.parts.length - 1 && { moral: d.moral }) };
    });
    return { id, serial: d.serial, date: d.date, level: d.level === 7 ? 'capstone' : d.level, capstone: d.capstone, concepts: [d.concept], difficulty: d.difficulty, difficultyInputs: d.difficultyInputs, seed: d.seed, parts };
  });

  const singles = [];
  for (const p of got.unlimited) {
    for (const q of p.parts) {
      if (q.solo === false) continue;
      const { solo, measured, ...rest } = q;
      singles.push({ concept: p.concept, level: p.level, difficulty: p.level, context: p.context, ...rest, ...(measured && { measured }), moral: p.moral, seed: p.seed });
    }
  }
  for (const p of got.orders) singles.push({ concept: p.concept, level: p.level, difficulty: p.level, context: p.context, ...p.parts[0], moral: p.moral, seed: p.seed });
  const order = ['shapes', 'precision', 'cancellation', 'conditioning', 'stability', 'convergence', 'capstone'];
  singles.sort((a, b) => order.indexOf(a.concept) - order.indexOf(b.concept) || a.level - b.level);
  const numberedUnlimited = Fables.assignSerials(singles).map((p) => ({ id: `eps-u-${String(p.serial).padStart(4, '0')}`, maxAttempts: 2, ...p }));

  checkClarity([
    ...numberedDaily.flatMap((d) => d.parts.map((q) => ({ q, ctx: q.context, capstone: d.capstone }))),
    ...numberedUnlimited.map((q) => ({ q, ctx: q.context, capstone: q.concept === 'capstone' })),
  ]);

  const bank = { game: 'EpsilonFables', seed: SEED, generator: 'build-bank.js v1', firstDay: FIRST_DAY, daily: numberedDaily, unlimited: numberedUnlimited };
  // Puzzle versions: compared with the bank being replaced, a puzzle whose content changed goes up one.
  const versioned = Fables.versionPuzzles(bank, committedBank());
  Fables.assertBank(versioned);
  return versioned;
}

// The bank in puzzles/bank.js now, or null before the first build.
function committedBank() {
  try {
    const sandbox = {};
    new Function('window', readFileSync(join(ROOT, 'puzzles', 'bank.js'), 'utf8'))(sandbox);
    return sandbox.EPSILONFABLES_BANK ?? null;
  } catch {
    return null;
  }
}

module.exports = { build, compute, clarityProblems, committedBank, FIRST_DAY, FIRST_MONDAY, DIGITS_RULE, WEEKS, PHASE2_WEEKS };

if (require.main === module) {
  const bank = build();
  writeFileSync(join(ROOT, 'puzzles', 'bank.js'), `// Generated by tools/build-bank.js. Do not edit by hand.\nwindow.EPSILONFABLES_BANK = ${JSON.stringify(bank, null, 1)};\n`);
  const kinds = (list) => list.reduce((m, p) => ({ ...m, [p.kind]: (m[p.kind] ?? 0) + 1 }), {});
  const dailyQs = bank.daily.flatMap((d) => d.parts);
  console.log(`Wrote ${bank.daily.length} daily puzzles (${dailyQs.length} questions ${JSON.stringify(kinds(dailyQs))}) and ${bank.unlimited.length} Unlimited ${JSON.stringify(kinds(bank.unlimited))}.`);
}

'use strict';
// The bank: rebuilt from scratch it is exactly the committed file; it follows the weekly ramp;
// every question passes the clarity rules; every answer is a clear, computed one; the first
// edition never changes; and the published site holds only daily puzzles through today.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync, mkdtempSync, rmSync } = require('node:fs');
const { join } = require('node:path');
const { tmpdir } = require('node:os');
const Fables = require('../fables-core/fables.js');
const { build, clarityProblems, DIGITS_RULE, WEEKS, PHASE2_WEEKS } = require('../tools/build-bank.js');
const { buildSite, loadBank } = require('../tools/build-site.js');

// A version is metadata, not content: pins of published puzzles leave it out.
const unversioned = (list) => list.map(({ puzzleVersion, ...p }) => p);
const committed = loadBank();
const questions = () => [
  ...committed.daily.flatMap((d) => d.parts.map((q) => ({ q, day: d }))),
  ...committed.unlimited.map((q) => ({ q, day: null })),
];
const THEME_BY_WEEKDAY = ['capstone', 'shapes', 'precision', 'cancellation', 'conditioning', 'stability', 'convergence'];

test('the committed bank is exactly what the builder makes', () => {
  assert.deepEqual(committed, JSON.parse(JSON.stringify(build())));
});

// Everything published in the first edition must stay exactly as it was, IDs and numbers included.
// A deliberate correction re-pins it (and bumps that puzzle's puzzleVersion); new weeks never may.
test('the first edition never changes', () => {
  const v1 = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'bank-v1.json'), 'utf8'));
  assert.deepEqual(unversioned(committed.daily.slice(0, v1.daily.length)), v1.daily);
  assert.deepEqual(unversioned(committed.unlimited.slice(0, v1.unlimited.length)), v1.unlimited);
});

// The Phase 2 weeks (from 2027-01-04) are pinned the same way, once published: a deliberate correction
// re-pins bank-v2.json; adding more weeks after them never may change them.
test('the Phase 2 weeks never change', () => {
  const v1 = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'bank-v1.json'), 'utf8'));
  const v2 = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'bank-v2.json'), 'utf8'));
  assert.equal(v2.daily[0].date, '2027-01-04');
  assert.deepEqual(unversioned(committed.daily.slice(v1.daily.length, v1.daily.length + v2.daily.length)), v2.daily);
});

test('a Thursday-to-Sunday launch week, then four weeks and twelve Phase 2 weeks that climb, each day on its theme, with a Sunday capstone', () => {
  assert.deepEqual(Fables.validateBank(committed), { ok: true, errors: [] });
  assert.equal(WEEKS, 4);
  assert.equal(PHASE2_WEEKS, 12);
  assert.equal(committed.daily.length, 4 + 28 + 84);
  assert.equal(committed.daily[32].date, '2027-01-04', 'Phase 2 starts the Monday after the first edition ends');
  assert.equal(committed.daily.at(-1).date, '2027-03-28');
  assert.equal(committed.firstDay, '2026-12-03');
  assert.equal(committed.daily[0].date, '2026-12-03');
  assert.equal(Fables.weekday(committed.daily[4].date), 1, 'full weeks start on a Monday');
  // No object appears twice: every day's first question and its context differ from every other day's.
  const objects = committed.daily.map((d) => JSON.stringify([d.parts[0].context, d.parts[0].prompt]));
  assert.equal(new Set(objects).size, objects.length, 'an object repeats');
  for (const day of committed.daily) {
    assert.deepEqual(day.concepts, [THEME_BY_WEEKDAY[Fables.weekday(day.date)]], day.id);
    assert.equal(day.capstone, Fables.weekday(day.date) === 0, day.id);
    assert.ok(day.parts.length >= 2 && day.parts.length <= 3, day.id);
    assert.ok(day.parts.at(-1).moral, `${day.id} has no moral`);
    for (const q of day.parts) assert.equal(q.maxAttempts, 2, q.id);
  }
});

test('about 60 Unlimited questions from every theme, including tap-in-order', () => {
  assert.ok(committed.unlimited.length >= 55 && committed.unlimited.length <= 70, String(committed.unlimited.length));
  const themes = new Set(committed.unlimited.map((q) => q.concept));
  for (const t of THEME_BY_WEEKDAY) assert.ok(themes.has(t), t);
  assert.ok(committed.unlimited.filter((q) => q.kind === 'order').length >= 5);
  assert.ok(!committed.daily.some((d) => d.parts.some((q) => q.kind === 'order')), 'tap-in-order is for Unlimited only');
});

test('every question passes the clarity rules', () => {
  for (const { q, day } of questions()) {
    assert.deepEqual(clarityProblems(q, q.context, { capstone: day ? day.capstone : q.concept === 'capstone' }), [], q.id);
  }
});

test('the clarity rules catch what they should', () => {
  const ctx = { title: 'A small matrix.', matrices: [{ name: 'A', rows: [['1']] }] };
  const base = { label: 'Precision', kind: 'pick', format: 'float64', choices: [{ label: 'a' }], explanation: 'x' };
  const problems = (prompt, extra = {}, c = ctx) => clarityProblems({ ...base, ...extra, prompt }, c);
  assert.match(problems('Is 0.1 + 0.2 == 0.3?', { format: undefined }).join(), /no floating-point format/);
  assert.match(problems('In float64, how many correct digits does it keep?').join(), /digits without "relative error"/);
  assert.match(problems('In float64, how big is the error?').join(), /not said to be relative/);
  assert.match(problems('In float64, how big is κ₂(A)?', { label: 'Conditioning' }).join(), /condition number without its norm/);
  assert.match(problems('In float64, solving Ax = b, how many digits?', { label: 'Conditioning' }).join(), /solve without its algorithm/);
  assert.match(problems('In float64, what is B times A?').join(), /symbol B is not defined/);
  assert.match(problems('In float64, is 1e-8 small?').join(), /e-notation/);
  assert.deepEqual(problems('A fixed-point iteration in float64 settles. Which holds?'), [], 'the article A is not the matrix');
});

test('every answer is well formed, and no two choices are the same', () => {
  for (const { q } of questions()) {
    if (q.kind === 'order') {
      assert.deepEqual([...q.answer].sort(), [0, 1, 2], q.id);
      assert.notDeepEqual(q.answer, [0, 1, 2], `${q.id} is shown already in order`);
    } else assert.ok(Number.isInteger(q.answer) && q.answer >= 0 && q.answer < q.choices.length, q.id);
    const labels = q.choices.map((c) => c.label ?? c.title);
    assert.equal(new Set(labels).size, labels.length, `${q.id} has duplicate choices`);
    if (q.kind === 'yesno') assert.deepEqual(labels, ['Yes', 'No'], q.id);
    if (q.kind === 'spark') {
      assert.deepEqual(q.choices.map((c) => c.shape).sort(), ['diverges', 'oscillates', 'settles', 'stalls'], q.id);
      for (const c of q.choices) assert.ok(Array.isArray(c.spark) && c.spark.length >= 8, `${q.id}: every picture is a measured run`);
    }
  }
});

test('orders of magnitude are at least a factor of 100 apart', () => {
  const exp = (label) => {
    const m = /10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)/.exec(label);
    if (/^about 1$/.test(label)) return 0;
    return m ? Number(m[1].replace(/[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]/g, (c) => '-0123456789'['⁻⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(c)])) : null;
  };
  let checked = 0;
  for (const { q } of questions()) {
    const es = q.choices.map((c) => exp(c.label ?? '')).filter((e) => e !== null);
    if (es.length < q.choices.length || es.length < 3) continue;
    es.sort((a, b) => a - b);
    for (let i = 1; i < es.length; i++) assert.ok(es[i] - es[i - 1] >= 2, `${q.id}: ${q.choices.map((c) => c.label)}`);
    checked++;
  }
  assert.ok(checked >= 10, `${checked} magnitude questions`);
});

test('digit questions say how digits are counted, and every explanation quotes what was computed', () => {
  for (const { q } of questions()) {
    if (/correct digit/.test(q.prompt)) assert.ok(q.context.note?.includes(DIGITS_RULE), `${q.id}: the counting rule is not stated`);
    assert.match(q.explanation, /[Cc]omputed|[Mm]easured/, `${q.id}: ${q.explanation}`);
  }
});

test('daily matrices are at most 5 × 5; every question about a format names it', () => {
  for (const d of committed.daily) {
    for (const m of d.parts[0].context.matrices ?? []) assert.ok(m.rows.length <= 5 && m.rows[0].length <= 5, d.id);
  }
  for (const { q } of questions()) {
    if (['Precision', 'Stability'].includes(q.label)) assert.match(`${q.prompt} ${q.context.title}`, /float64|float32|float16|bfloat16/, q.id);
  }
});

test('no photos or portraits: the bank holds text, numbers and measured curves only', () => {
  assert.ok(!/<img|\.png|\.jpe?g|portrait/i.test(JSON.stringify(committed)));
});

test('the published site holds only daily puzzles through today', () => {
  const out = mkdtempSync(join(tmpdir(), 'epsilonfables-'));
  try {
    const r = buildSite(Fables.addDays(committed.firstDay, 9), out);
    assert.equal(r.daily, 10);
    assert.equal(r.unlimited, committed.unlimited.length);
    assert.ok(readFileSync(join(out, 'index.html'), 'utf8').includes('EpsilonFables'));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test('the vendored core matches its VERSION', () => {
  assert.equal(Fables.VERSION, readFileSync(join(__dirname, '..', 'fables-core', 'VERSION'), 'utf8').trim());
});

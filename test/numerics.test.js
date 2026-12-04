'use strict';
// The arithmetic every answer depends on: exact rounding to each format, checked against the
// hardware (float64), Python's own float32 and float16 conversions, and known facts.
const test = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { join } = require('node:path');

const r = JSON.parse(execFileSync('python3', ['-I', join(__dirname, 'numerics_check.py')], { encoding: 'utf8' }));

test('unit roundoff and machine epsilon of each format', () => {
  assert.deepEqual(r.u, { float64: '1/9007199254740992', float32: '1/16777216', float16: '1/2048', bfloat16: '1/256' });
  assert.equal(r.eps32, '1/8388608');
});

test('float64 emulation matches the hardware exactly, and float32 and float16 match Python’s conversions', () => {
  assert.equal(r.float64_matches_hardware, true);
  assert.equal(r.sqrt_matches, true);
  assert.equal(r.float32_matches_struct, true);
  assert.equal(r.float16_matches_struct, true);
});

test('familiar facts: 0.1 + 0.2, absorption, float16 range, bfloat16 ties to even, subnormals', () => {
  for (const k of ['tenths', 'f32_one_plus', 'f16_2048', 'f16_overflow', 'f16_max', 'bf16_ties_even', 'f16_subnormal']) assert.equal(r[k], true, k);
});

test('exact rank, determinant and condition numbers', () => {
  assert.deepEqual(r.rank, [2, 2, 0]);
  assert.equal(r.det, '1');
  assert.ok(Math.abs(r.cond_diag - 1000) < 1e-9);
  assert.ok(Math.abs(r.cond_hilbert3 - 524.0567775860644) < 1e-9, String(r.cond_hilbert3));
  assert.equal(r.gepp_exact, true);
});

test('correct digits: −log10 of the relative error, rounded down; exact has none to count', () => {
  assert.deepEqual(r.digits, [8, 7, null, 0]);
  assert.equal(r.transcendental[1], true, 'log1p is correctly rounded, like the platform library here');
});

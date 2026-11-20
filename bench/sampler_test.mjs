// Unit checks for the engine's token picker (src/engine.mjs makePicker). No model needed; runs in CI.
// Usage: node bench/sampler_test.mjs
import assert from 'assert/strict';
import { makePicker, GREEDY, RECOMMENDED_SAMPLING } from '../src/engine.mjs';

const V = 248320;                                   // Qwen3.5's vocabulary: the size the picker must be fast at
const lg = new Float32Array(V);
for (let i = 0; i < V; i++) lg[i] = Math.sin(i * 12.9898) * 2;   // deterministic noise in [-2, 2]
lg[7] = 12; lg[9] = 11.5; lg[11] = 11;

assert.equal(makePicker(GREEDY).pick(lg), 7, 'greedy picks the argmax');

const pen = makePicker({ ...GREEDY, presencePenalty: 2 }); pen.note(7);
assert.equal(pen.pick(lg), 9, 'presence penalty moves greedy off a token already generated');
assert.equal(lg[7], 12, 'the penalty must not write into the caller\'s logits');

const a = makePicker({ temperature: 1, seed: 42 }), b = makePicker({ temperature: 1, seed: 42 });
for (let i = 0; i < 20; i++) assert.equal(a.pick(lg), b.pick(lg), 'a seed makes sampling repeatable');

// Frequencies follow the softmax over the survivors: logits 12 / 11.5 / 11 at T=0.7.
const counts = new Map(), p = makePicker({ temperature: 0.7, topK: 20, topP: 1, seed: 1 }), N = 3000;
for (let i = 0; i < N; i++) { const id = p.pick(lg); counts.set(id, (counts.get(id) ?? 0) + 1); }
const w = [0, -0.5, -1].map(d => Math.exp(d / 0.7)), z = w.reduce((x, y) => x + y);
[7, 9, 11].forEach((id, k) => {
  const got = (counts.get(id) ?? 0) / N, want = w[k] / z;
  assert.ok(Math.abs(got - want) < 0.04, `token ${id}: sampled ${got.toFixed(3)}, softmax ${want.toFixed(3)}`);
});

// top-p 0.5 keeps only the single most likely token here (it alone carries ~58% of the mass).
const nucleus = makePicker({ temperature: 0.7, topK: 20, topP: 0.5, seed: 3 });
for (let i = 0; i < 50; i++) assert.equal(nucleus.pick(lg), 7, 'top-p keeps the smallest prefix reaching p');

const t0 = performance.now(), fast = makePicker(RECOMMENDED_SAMPLING.qwen3.thinking);
for (let i = 0; i < 100; i++) fast.pick(lg);
const ms = (performance.now() - t0) / 100;
assert.ok(ms < 10, `a pick over ${V} logits took ${ms.toFixed(2)} ms`);
console.log(`sampler ok: greedy, presence penalty, seeding, softmax frequencies, top-p; ${ms.toFixed(2)} ms per pick`);

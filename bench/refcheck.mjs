// Teacher-force an engine through a bench/native_ref.py conversation and score top-1 agreement at every
// position the native reference generated, turn by turn. Shared by bench/check_ref.mjs (Node) and the
// workbench worker (browser, so the browser path is checked the same way).
//
// The engine must be created with keepLogits: true, so a miss can report its logit margin: a converted
// model that requantizes the embedding/lm_head (Qwen2.5, Qwen3) is expected to flip near-ties, not tokens
// it was sure about.
export async function scoreReference(eng, ref, decode, { minAgree = 0.95, turnMin = 0.8 } = {}) {
  eng.reset();
  const scored = new Set(ref.scored);
  // Which turn each scored position belongs to, from the per-turn generated counts.
  const turnOf = new Map();
  { let k = 0, left = ref.turns[0].generated.length;
    for (const p of ref.scored) { while (left === 0) left = ref.turns[++k].generated.length; turnOf.set(p, k); left--; } }
  const per = ref.turns.map(() => ({ n: 0, ok: 0, first: -1 })), misses = [];
  let p = 0; const t0 = performance.now();
  for (const c of ref.chunks) {
    const { next, logits } = await eng.step(ref.tokens.slice(p, p + c));
    p += c;
    if (!scored.has(p)) continue;
    const s = per[turnOf.get(p)]; s.n++;
    if (next === ref.tokens[p]) { s.ok++; continue; }
    if (s.first < 0) s.first = s.n - 1;
    const margin = logits ? (logits[next] - logits[ref.tokens[p]]).toFixed(3) : 'n/a';
    misses.push(`turn ${turnOf.get(p) + 1}: chose ${JSON.stringify(decode([next]))} over the reference's ` +
      `${JSON.stringify(decode([ref.tokens[p]]))} by a logit margin of ${margin}`);
  }
  eng.reset();
  let n = 0, ok = 0, laterTurnCollapsed = false;
  const lines = per.map((s, k) => {
    n += s.n; ok += s.ok;
    if (k > 0 && s.ok / s.n < turnMin) laterTurnCollapsed = true;
    return `turn ${k + 1}: top-1 ${s.ok}/${s.n}${s.first >= 0 ? ` (first miss at generated token ${s.first})` : ''}  ` +
      JSON.stringify(ref.turns[k].text.slice(0, 70));
  });
  const agreement = ok / n;
  return { agreement, ok, n, lines, misses, ms: performance.now() - t0,
           pass: agreement >= minAgree && !laterTurnCollapsed };
}

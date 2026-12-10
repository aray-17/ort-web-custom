// Deliberate misuses, each marked @ts-expect-error. If a declaration quietly widens to `any`, or a
// readonly or a literal union is lost, the corresponding directive stops firing and tsc fails with
// "Unused '@ts-expect-error' directive" -- which is the point. A types file that only has to *compile*
// proves nothing; this is the half that proves it rejects things.
import { createEngine, ropeTables, type OrtLike, type TokenizerLike, type ModelConfig } from '../../src/engine.mjs';

declare const ort: OrtLike;
declare const tok: TokenizerLike;
declare const cfg: ModelConfig;
const bytes = () => new Uint8Array(0);

async function bad(): Promise<void> {
  // @ts-expect-error ep is 'wasm' | 'webgpu'
  await createEngine(ort, tok, { model: bytes(), data: bytes(), ep: 'cuda' });
  // @ts-expect-error model and data are required
  await createEngine(ort, tok, { ep: 'wasm' });
  // @ts-expect-error kvDtype is a fixed set
  await createEngine(ort, tok, { model: bytes(), data: bytes(), ep: 'wasm', kvDtype: 'bfloat16' });
  // @ts-expect-error maxContext is a number
  await createEngine(ort, tok, { model: bytes(), data: bytes(), ep: 'wasm', maxContext: '4096' });

  const e = await createEngine(ort, tok, { model: bytes(), data: bytes(), ep: 'wasm' });
  // @ts-expect-error trimKV is async
  const n: number = e.trimKV();
  // @ts-expect-error cacheLen is readonly
  e.cacheLen = 5;
  // @ts-expect-error canTrim is readonly
  e.canTrim = true;
  // @ts-expect-error stopped is one of three literals
  const s: 'done' = (await e.chatTurn('x', 4)).stopped;
  // @ts-expect-error no such member
  e.trimEverything();
  // @ts-expect-error chatTurn needs a token budget
  await e.chatTurn('x');
  // @ts-expect-error inv is not reachable without narrowing on reason
  const f: Float64Array[] = ropeTables(cfg, 28, 128).inv;
  void n; void s; void f;
}
void bad;

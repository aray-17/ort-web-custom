// Exercises every export of src/engine.mjs through its declarations, so the types are checked for
// usability and not merely for presence. Nothing here runs; it only has to compile under strict mode.
import {
  createEngine, chatFormat, ropeTables, makePicker, cacheNames, kvBytesPerToken,
  hookWasmMemory, heapMB, wasmMems, GREEDY, RECOMMENDED_SAMPLING,
  KV_BYTES_PER_TOKEN, DEFAULT_MAX_CONTEXT,
  type OrtLike, type TokenizerLike, type ModelConfig, type Engine, type Family,
} from '../../src/engine.mjs';

declare const ort: OrtLike;
declare const tok: TokenizerLike;
declare const cfg: ModelConfig;

hookWasmMemory();
const mb: number = heapMB();
const mems: WebAssembly.Memory[] = wasmMems;
const perTok: number = kvBytesPerToken(28, 8, 128);
const legacy: number = KV_BYTES_PER_TOKEN;
const cap: number = DEFAULT_MAX_CONTEXT;
const names: string[] = cacheNames(24, ['linear_attention', 'full_attention']);

// ropeTables is a discriminated union: narrowing on `reason` must give `inv`.
const rope = ropeTables(cfg, 28, 128);
if (rope.reason === undefined) {
  const first: Float64Array = rope.inv[0]!;
  const freq: number = first[0]!;
  void freq;
} else {
  const why: string = rope.reason;
  void why;
}

const fmt = chatFormat(tok, { config: cfg, thinking: true, date: '2026-12-09' });
const fam: Family = fmt.family;
const prompt: string = fmt.start + fmt.user('hello', true) + fmt.open;
const think: [string, string] | null = fmt.think;

const picker = makePicker({ temperature: 0.7, topP: 0.9, seed: 7 });
const chosen: number = picker.pick(new Float32Array(8));
picker.note(chosen);

async function main(): Promise<void> {
  const eng: Engine = await createEngine(ort, tok, {
    model: new Uint8Array(0),
    data: [{ path: 'model.onnx_data', data: new Uint8Array(0) }],
    ep: 'wasm',
    config: cfg,
    maxContext: 4096,
    autoTrim: true,
    sinkTokens: 32,
    kvDtype: 'auto',
    sampling: RECOMMENDED_SAMPLING.qwen3.instruct,
  });

  const turn = await eng.chatTurn('hello', 64, (id: number) => void id);
  const text: string = turn.text;
  const stopped: 'eos' | 'length' | 'context' = turn.stopped;
  void text; void stopped;

  const gen = await eng.generate(eng.turnIds('hi', true), 8);
  const ids: number[] = gen.tokens;
  const logits: number[] | null = gen.firstLogits;
  void ids; void logits;

  const r = await eng.step([1, 2, 3]);
  void r.next;

  if (eng.canTrim) {
    const dropped: number = await eng.trimKV({ sink: 32, recent: 512 });
    void dropped;
  } else {
    const why: string | null = eng.trimBlocked;
    void why;
  }

  const kv = eng.cacheTensor('past_key_values.0.key');
  const heads: number | undefined = kv?.dims[1];
  void heads;

  eng.sampling = GREEDY;
  const split = eng.splitReply(gen.tokens);
  void (split.text + split.thinking + eng.decode(gen.tokens));
  void (eng.layers + eng.cacheLen + eng.ctx + eng.kvMB + eng.kvBytesPerToken + eng.loadMs + eng.maxContext);
  void (eng.hybrid && eng.thinking);
  void (eng.family satisfies Family);
  void eng.closeIds(5);
  void eng.eos;
  void eng.kvDtype;
  void eng.recommendedSampling;
  eng.reset();
  await eng.dispose();
}
void main; void mb; void mems; void perTok; void legacy; void cap; void names; void fam; void prompt; void think;

# ort-web-custom

Run small language models entirely in the browser on [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web)
1.30.0, on the CPU through WebAssembly, at usable speed. Nothing leaves the device.

The work is the runtime, not any one model: a quantized matrix kernel that WebAssembly was missing, plus
the conversion and decode glue each architecture needs. Ten models from five families run on it today
&mdash; Aion, Gemma 3, LFM3, Llama 3.2 and Qwen 2.5/3/3.5 &mdash; and the list is open-ended.

> **Status: research prototype, actively developed here.** Every number below is measured, on the hardware
> named beside it. Issues and pull requests are both welcome &mdash;
> [CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the gates a change has to keep passing, and the
> gotchas that cost the most time to find.

Stock onnxruntime-web cannot do this usefully on the CPU. It has no quantized matrix kernel for
WebAssembly, so every 4-bit weight is expanded to fp32 on every call -- the whole model, once per token.
This repository adds a WASM SIMD `MatMulNBits` kernel to onnxruntime.

Against stock on the same machine and the same thread count, decoding gets **6.8x to 15.3x faster on every
one of the nine models measured, across all five architectures** (median 10.7x), the per-token heap spike
disappears, and the answers hold: top-1 agreement with native onnxruntime is exact on six of those nine
models (Aion and Qwen2.5 1.5B against fp32 references) and at least 97.8% on the other three
([Results](#results)). Single-threaded, where the kernel is not sharing ORT's thread pool with stock's
dequantize, the gap on Qwen2.5 1.5B is 0.20 to 5.39 tokens/s, 27x.

What is here:

- **The kernel** (`custom/matmul_nbits_wasm_simd.h`), spliced into onnxruntime's `MatMulNBits`. It reads
  4-bit and 8-bit weights in place with WASM SIMD, with or without zero points, split across threads.
  It ships prebuilt in `vendor/`, so trying it needs no build.
- **The onnxruntime build** (`custom/`): the patch, an anchor-checked applier, and a build script pinned
  to the v1.30.0 source, carried as a submodule of upstream `microsoft/onnxruntime` at that tag.
- **A converter** (`tools/convert.py --model ...`) that fixes packaging faults in the published exports
  that keep them from fitting a browser.
- **A small decode engine** (`src/engine.mjs`): cache carried across turns, hybrid models (Qwen3.5's linear
  attention, LFM3's convolutions), the chat formats of five model families, KV trimming with per-layer RoPE
  re-rotation, sampling with the model cards' settings, a thinking mode.
- **A workbench**, a local web app to load a converted model and chat, with the WASM heap plotted per
  token, a prefill-and-decode measurement, and a kernel selector that runs the stock-against-custom
  comparison in your own browser.
- **Correctness gates**: every model is checked token by token against native onnxruntime before it is
  listed, its chat format is checked against the model's own template, and long conversations are checked
  for heap growth.

## Results

| Model | Weights | Runtime | Decode | Prefill | Agreement with native ORT |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 0.52 GiB | WASM | 27.0 tok/s | 107 tok/s | 114/114 |
| Qwen3 1.7B | 1.20 GiB | WASM | 12.0 tok/s | 33 tok/s | 83/84 (one near-tie) |
| Qwen2.5 1.5B Instruct | 1.07 GiB | WASM / WebGPU | 18.6 / 25.5 tok/s | 48 tok/s | 32/32 vs an exact fp32 reference |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | WASM / WebGPU | 11.4 / 22.5 tok/s | | |
| Gemma 3 270M | 0.26 GiB | WASM | 52.5 tok/s | 155 tok/s | 85/85 |
| Gemma 3 1B | 0.73 GiB | WASM | 23.8 tok/s | 59 tok/s | 84/84 |
| Llama 3.2 1B Instruct | 0.90 GiB | WASM | 17.5 tok/s | 36 tok/s | 91/93 |
| LFM3 1.7B | 1.11 GiB | WASM | 16.4 tok/s | 42 tok/s | 133/135 |
| Aion 1.0 Instruct 2.3B | 1.34 GiB | WASM | 7.2 tok/s | 19 tok/s | 80/80 † |
| Llama 3.2 3B Instruct | 2.16 GiB | WASM | 6.4 tok/s | 14 tok/s | 97/97 |

† Against native onnxruntime computing in fp32. Aion's only ONNX export computes in fp16, which the
converter widens to fp32 for the CPU kernel; against the fp16 original it agrees on 72 of 84 tokens, a
precision gap rather than an error ([FINDINGS 9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).

Measured on an Apple M1 Pro (8 cores, 16 GB) in Chromium 153, 6 threads, greedy decoding. Decode is
measured over up to 128 tokens after a 440-token prompt, and prefill over that prompt (`bench/check_ref_browser.py
--speed`); the non-Qwen models wrap the same prompt in their own chat format and stop after 66 to 121
tokens. Each figure is the best of two or more isolated runs; [FINDINGS 8](docs/FINDINGS.md#8-qwen3-and-qwen35) and [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) list every run. The
Coder 3B row and the WebGPU figures are older measurements made in Node and on WebGPU, at short context.
Agreement is top-1 over every token of a 4-turn conversation recorded from native onnxruntime on the
original export (`bench/native_ref.py`). The fourth turn asks for two facts planted in the first, so a
broken cache shows up as a collapsed turn rather than one wrong token.

The same converted files also run on **WebGPU** with the same agreement: Qwen3.5 0.8B at 34.6 tok/s and
Qwen3 1.7B at 29.1 tok/s. The Llama, Gemma, LFM3 and Aion conversions have been measured on the CPU path
only. The CPU path is this project's focus because it runs everywhere, including machines whose GPU or
browser lacks WebGPU.

### Head to head

Three comparisons, each reproducible here.

**The custom kernel against stock onnxruntime-web.** This is the claim the project rests on. Same model,
same source, same converted files; the only difference is which `MatMulNBits` runs. Like for like, in Node
at one thread ([FINDINGS 5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable)):

| Qwen2.5 1.5B, WASM CPU, 1 thread | Stock 1.30.0 | This repository |
|---|---|---|
| Decode | 0.20 tok/s | **5.39 tok/s** (27x) |
| One decode step | 5,248 ms | **230 ms** (23x) |
| `MatMulNBits` share of that step | 5,193.7 ms (99.3%) | **203.3 ms** (91.5%) |
| `lm_head` alone | 980 ms | **30 ms** (33x) |
| Heap growth on the first decode step | about +890 MB | **0 MB** |

A third figure is worth keeping separate from both. End to end, what a user actually feels is 0.20 tok/s on
stock at one thread against 20.8 tok/s on the custom build at six &mdash; about 100x. That bundles the
kernel's gain with threading, which is why the opening leads with the equal-thread comparison instead, and
why the 27x above isolates the kernel at a single thread. All three are real; they answer different
questions.

**Every architecture gains, which is the point.** The kernel was written against Qwen and the obvious
worry is that it was tuned for it. `bench/speed_matrix_all.sh` measures prefill and decode for every
converted model on both runtimes, six threads on each side, so the ratio is the kernel's:

| Model | Decode, custom | Decode, stock | Speedup | Prefill, custom | Prefill, stock | Speedup |
|---|---|---|---|---|---|---|
| LFM3 1.7B | 18.74 | 1.223 | **15.3x** | 41.2 | 45.18 | 0.9x |
| Llama 3.2 3B | 8.06 | 0.552 | **14.6x** | 19.1 | 17.09 | 1.1x |
| Qwen2.5 1.5B | 15.60 | 1.191 | **13.1x** | 40.7 | 40.26 | 1.0x |
| Llama 3.2 1B | 19.65 | 1.718 | **11.4x** | 47.8 | 54.60 | 0.9x |
| Qwen3 1.7B | 13.27 | 1.236 | **10.7x** | 34.2 | 39.87 | 0.9x |
| Aion 2.3B | 10.50 | 0.988 | **10.6x** | 30.4 | 27.71 | 1.1x |
| Gemma 3 1B | 20.00 | 1.944 | **10.3x** | 58.5 | 59.29 | 1.0x |
| Qwen3.5 0.8B | 19.18 | 2.402 | **8.0x** | 103.3 | 105.22 | 1.0x |
| Gemma 3 270M | 45.57 | 6.681 | **6.8x** | 159.3 | 182.53 | 0.9x |

Tokens per second, higher is better; 128-token prompt, 8 generated, six threads, M1 Pro. Reproduce with
`THREADS=6 bench/speed_matrix_all.sh 128 8`. Every run records whether the kernel announced itself, and
the stock side uses the npm originals rather than `node_modules`, which `custom/install.sh` may have
overwritten.

The Qwen models sit in the middle of the range, not at the top. The spread tracks how much of a model's
decode step is quantized matrix multiply: Gemma 3 270M gains least because its body is small next to its
262k-token embedding and the fixed per-step overhead, and LFM3 gains most.

**Prefill is unchanged, and that is the expected result rather than a disappointment.** Stock pays its
dequantize cost once per call, so a 128-token prompt amortises it over 128 rows and stock is already
competitive. Decoding calls the same matrix with a single row, and stock expands the entire weight matrix
to produce one token. The kernel's win is specifically the memory-bound M=1 case, which is also the case
that decides whether a chat is usable.

Per operator, `custom/kernel_test.mjs` measures the kernel against the fallback it replaces: 24.9x on
`gate_proj`/`up_proj`, 26.6x on `down_proj`, 31.6x on the 8-bit `lm_head`. The workbench's **Kernel**
selector runs the same head-to-head in your own browser.

**The CPU path against WebGPU.** Same converted files, same agreement:

| Model | WASM CPU | WebGPU |
|---|---|---|
| Qwen3.5 0.8B | 27.0 tok/s | 34.6 tok/s |
| Qwen3 1.7B | 12.0 tok/s | 29.1 tok/s |

### Does the conversion or the kernel change the answers?

Not measurably, and this is the measurement that makes the speed numbers worth anything: a kernel that
changes the answers is not a faster kernel, it is a different model. Both halves of the pipeline are in
scope here, because a model is converted before it is run, and the conversion is the part that touches
precision. See [the speed comparison](#head-to-head) for what the kernel buys.

**What the conversion actually changes.** `tools/convert.py` has four modes, and only two of them can cost
anything:

| Mode | Models | What it does | Precision |
|---|---|---|---|
| `tie8` | Qwen2.5 1.5B, Qwen3 1.7B, Llama 3.2 1B and 3B | the fp32 embedding becomes one 8-bit block-quantized tensor, shared with `lm_head` | **lossy** |
| `embed-only` | Qwen2.5 Coder 3B | quantizes the embedding; the `lm_head` is already 4-bit | **lossy** |
| `keep` | Qwen3.5 0.8B, Gemma 3, LFM3 | shrinks the rotary tables, shares a tied embedding the export stored twice | lossless |
| `fp32` | Aion 2.3B | widens an fp16 export to fp32 for the CPU kernel | precision *gained* |

Grouped-query conversion is not among them: no model here has its attention rewritten.

**The agreement gate measures conversion and kernel together, against the original.**
`bench/native_ref.py` records a four-turn conversation from native onnxruntime running the *original,
unconverted* export. `bench/check_ref.mjs` then teacher-forces the *converted* model through that exact
token stream in the browser runtime. So agreement is a direct test of everything this repository does to a
model: 114/114 on Qwen3.5 0.8B, 97/97 on Llama 3.2 3B, 85/85 on Gemma 3 270M, 84/84 on Gemma 3 1B, 32/32 on
Qwen2.5 1.5B. A conversion that damaged a model, or a kernel with a systematic bias, could not match 114
consecutive argmaxes over a 150,000-token vocabulary.

**The few disagreements are decided by hundredths of a logit, and quantization is not what causes them.**
Every miss is reported with the margin by which the reference's token lost:

| Model | Mode | Agreement | Misses, with margin |
|---|---|---|---|
| Qwen3 1.7B | `tie8` (lossy) | 83/84 | one, in a haiku: ` broken` over ` beneath` by **0.029** |
| LFM3 1.7B | `keep` (lossless) | 133/135 | two: ` and` over ` I` by **0.361**, ` soft` over ` to` by **0.023** |

The lossy conversion produces *fewer* disagreements than the lossless one, which is the point: the misses
do not track quantization, they track how open-ended the position is. Both of LFM3's and the single Qwen3
miss fall in a haiku or an opening greeting, where many continuations are near-equally likely. Where the
answer is determined, both models are exact &mdash; including the fourth turn, which asks for two facts
planted in the first, and which both reproduce perfectly (16/16 and 30/30). Fact recall through a
requantized embedding is unaffected.

**It reproduces the stock runtime exactly.** `bench/evals_check.mjs` replays scored benchmark prompts
through the WASM runtime. Run on the same slice through the custom kernel and through unmodified
onnxruntime-web, the two return *identical* answers: the same 12 of 20 agreeing with native, the same eight
items differing, the same letters chosen. Whatever the browser does differently from native Python, the
custom kernel does not add to it.

**Where the browser and native Python do differ, it tracks the model's confidence, not the kernel.**
On a 40-item-per-task slice of Gemma 3 1B, 75 of 100 answers match native:

| Task | Agreement with native |
|---|---|
| GSM8K (generated) | **10/10** |
| SQuAD (generated) | **10/10** |
| ARC-Challenge (multiple choice) | 32/40 |
| MMLU (multiple choice) | 23/40 |

Generated answers agree perfectly, because the next token usually wins by a wide margin and no plausible
numerical difference flips it. Multiple choice on a small model is the opposite: the four option logits are
often nearly tied, so a difference in the last decimal decides the letter. Native Python quantizes
activations to int8 on the CPU EP where the WASM path keeps fp32, and on a near-tie that is enough.
[docs/EVALS.md](docs/EVALS.md) has the method.

So the honest claim is that quality is held **intact, not improved**: the kernel is numerically faithful to
stock, and the browser-against-native gap is a property of the two runtimes that exists with or without it.

What is *not* proven: agreement is measured over specific conversations, a few hundred positions per model.
It shows that nothing is systematically broken, not that no near-tie anywhere ever flips. The multiple-choice
result above is the honest illustration of that limit &mdash; where a model is near guessing, the last
decimal decides, whichever runtime you use.

### Where each number comes from

Every figure above is measured, and every one has a tool that reproduces it.

| Metric | Reproduce with | Recorded in |
|---|---|---|
| Decode tok/s | the workbench's **Measure prefill + decode**, or `bench/check_ref_browser.py <model> <ref> --speed` | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable), [8](docs/FINDINGS.md#8-qwen3-and-qwen35), [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Prefill tok/s | the same measurement | [8](docs/FINDINGS.md#8-qwen3-and-qwen35), [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Agreement with native ORT | `bench/native_ref.py` to record, then `bench/check_ref.mjs` to check | [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Flat heap across a conversation | `bench/reliability.py`, or watch the workbench ribbon | [6](docs/FINDINGS.md#6-reliability-over-a-long-conversation) |
| KV-trim re-rotation correctness | `bench/kv_trim.mjs <model> --rotation` | [6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations) |
| KV trimming across every model | `bench/kv_trim_all.sh` | [6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations) |
| The declarations match the module | `bench/types_check.sh` | [module API reference](docs/INTEGRATE.md#module-api-reference) |
| Per-operator kernel speedup | `custom/kernel_test.mjs` | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
| Whether the custom kernel is active | `bench/kernel_active.mjs`, or the workbench status line | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
| Whether conversion or the kernel changed the output | `bench/native_ref.py` on the original export, then `bench/check_ref.mjs` on the converted one; misses print their logit margin | the agreement column above |
| Whether the kernel changes benchmark answers | `bench/evals_check.mjs`, on prompts written by `bench/evals.py --slice` | [EVALS](docs/EVALS.md) |
| Custom against stock, decode and prefill, every model | `THREADS=6 bench/speed_matrix_all.sh 128 8` | the head-to-head table, and `bench/speed_matrix.jsonl` |
| Why the published export needed fixing | `tools/convert.py --model <name>` | [1](docs/FINDINGS.md#1-the-published-q4-model-does-not-fit-for-a-reason-unrelated-to-ort-web), [2](docs/FINDINGS.md#2-the-fix-one-shared-8-bit-tensor-for-embedding-and-lm_head) |
| Why stock WASM is unusable | `bench/profile_wasm.mjs` | [4](docs/FINDINGS.md#4-wasm-cpu-correct-but-unusable-one-missing-kernel) |

## Quick start

```sh
npm install                                   # onnxruntime-web 1.30.0, @huggingface/tokenizers
pip install onnx numpy
python3 tools/convert.py --model qwen3.5-0.8b # downloads the export and writes model-qwen3.5-0.8b/
python3 serve.py                              # a static server with the COOP/COEP headers threads need
```

Open <http://localhost:8765/workbench/> in Chrome, Edge or Firefox, pick the model and **WASM CPU**, and
load. `python3 tools/convert.py --list` shows every preset. Models you have not converted appear greyed
out in the workbench.

The workbench runs the prebuilt runtime in `vendor/` directly, so there is no build or install step. It
offers the model card's sampling settings or greedy decoding, a thinking mode for Qwen3, Qwen3.5 and LFM3,
**Verify output** (checks the first turn against the native reference), and a heap ribbon that should stay
flat across turns.

**Measure prefill + decode** runs the same fixed-prompt measurement that produced the figures above, and
records the result next to this README's published number for that model. **Kernel** switches between
`vendor/ort-custom` and the stock runtime in `node_modules`, which is how you reproduce the stock-against-
custom comparison on your own hardware: measure one, change the selector, reload the page and measure again.
A WASM runtime cannot be swapped inside a loaded page, so the reload is required; measurements persist in
the browser across it. Stock is measured over 8 tokens rather than 128, because at about 0.2 tok/s a
128-token decode would take ten minutes.

## Using the workbench

The workbench is the quickest way to see what this repository does, and it is where the published figures
can be reproduced. It needs no build or install step: it loads the prebuilt runtime from `vendor/` directly.

```sh
pip install onnx numpy
python3 tools/convert.py --model gemma-3-270m   # the smallest at 0.26 GiB; --list shows every preset
python3 serve.py                                # http://localhost:8765/workbench/
```

`serve.py` is not interchangeable with any static server. WASM threads need `SharedArrayBuffer`, which
browsers only grant to a cross-origin-isolated page, so the server must send `Cross-Origin-Opener-Policy:
same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. `serve.py` sends both.

![The workbench metrics panel after loading Qwen3.5 0.8B, measuring, and one conversation turn: adapter, weight bytes, load time, live heap, heap drift, context, decode and prefill rates, this README's published figure for the model, and its bits-per-byte quality score.](docs/img/workbench-metrics.png)

### The controls

| Control | What it does |
|---|---|
| **Model** | Which converted model to load. Models you have not converted are greyed out and labelled, so the list shows what you actually have. |
| **Thinking** | Lets Qwen3, Qwen3.5 and LFM3 reason before answering. Slow on a CPU: these models can reason for thousands of tokens. |
| **Decoding** | The model card's sampling settings, or greedy. Greedy is repeatable and is what **Verify output** uses. |
| **Execution provider** | WASM CPU with the custom kernel, or WebGPU. |
| **Kernel** | `vendor/ort-custom` or the stock runtime in `node_modules`. This is the head-to-head. |
| **Runtime bundle** | Which onnxruntime-web bundle to load. Kept in step with the EP automatically, because a mismatch silently runs stock kernels rather than failing. |
| **Verify output** | An 8-token greedy smoke test of turn 1 against the native reference for that model. It answers "is the kernel emitting the right tokens at all", not "how accurate is this model" &mdash; the published agreement figure comes from all four turns via `bench/check_ref.mjs`. |
| **Measure prefill + decode** | Runs the fixed-prompt measurement that produced the figures in Results, and records it next to the published number. |
| **Clear conversation** | Clears context and resets the heap-drift baseline. |

### What to watch

- **The facts panel** &mdash; adapter, weight bytes, load time, live heap, heap drift, context length, decode
  and prefill rates, and what this README publishes for the selected model.
- **The heap ribbon** &mdash; sampled every token. It should stay flat across turns. Growth means a leaked
  tensor or a kernel dequantizing weights on every call, which is exactly what stock onnxruntime-web does.
- **Per turn** &mdash; prefill and decode rates, time to first token, context and heap drift for each turn,
  so a slow leak is visible as a trend rather than a single number.
- **Head to head** &mdash; every measurement you take, with this machine's own custom-against-stock ratio and
  the published figure beside it. Rows persist in the browser.

![Per-turn table after a two-turn conversation: prompt tokens, prefill rate, time to first token, generated tokens, decode rate, context, heap and drift per turn, with drift at 0 MB.](docs/img/workbench-turns.png)

### A five-minute tour

1. Convert `gemma-3-270m`, start `serve.py`, open the page.
2. **Load model.** Watch load time and weight bytes.
3. **Verify output.** Expect 8 of 8 against the native reference.
4. **Measure prefill + decode.** Compare what you get with **Published (README)** in the facts panel. Your
   hardware and thread count differ from the M1 Pro at six threads, so the numbers will differ too.
5. Ask three or four questions. Open **Per turn** and check that drift stays near zero while context grows.
6. Switch **Kernel** to stock, reload the page, load the same model and measure again. The head-to-head
   table now has both rows and the ratio between them. Stock is measured over 8 tokens rather than 128
   because at roughly 0.2 tok/s the longer run takes about ten minutes.

   One trap: "stock" means the artifact in `node_modules`, and `custom/install.sh` copies the custom one
   over it. If you have ever run that script, stock is not stock. `custom/install.sh status` says which is
   installed and `custom/install.sh restore` puts the npm originals back. The workbench also catches this
   by itself: if a run labelled stock reports the custom kernel as active, the row is marked and excluded
   from the ratio.

Step 6 is the one worth doing. Everything else in this repository is an argument that the kernel matters;
step 6 is the demonstration, on your own hardware.

## Using it in your own app

[docs/INTEGRATE.md](docs/INTEGRATE.md) covers what to host, the serving headers, the bundle trap below,
memory limits, and carrying the patch across onnxruntime upgrades. `tools/package.sh` assembles a drop-in
bundle: the runtime, the engine and the converter.

```js
import { createEngine } from './engine.mjs';
ort.env.wasm.wasmPaths = { mjs: '/runtime/ort-wasm-simd-threaded.mjs', wasm: '/runtime/ort-wasm-simd-threaded.wasm' };
const engine = await createEngine(ort, tokenizer, { model, data, ep: 'wasm', config });
engine.sampling = engine.recommendedSampling;          // or GREEDY, or your own { temperature, topP, ... }
const ids = [];
const turn = await engine.chatTurn('Hello!', 512, id => { ids.push(id); render(engine.splitReply(ids)); });
console.log(turn.text, `${turn.tokPerS.toFixed(1)} tok/s`);   // splitReply gives { text, thinking }
```

Two things to get right:

- **Bundle and runtime must match.** For the CPU path, import `ort.wasm.min.mjs`. Each onnxruntime-web
  bundle loads a differently named `.wasm`, and the CPU EP runs fine inside the default (JSPI) one. Get it
  wrong and you silently run the stock kernel at 0.2 tok/s. The workbench refuses that combination, and
  `bench/kernel_active.mjs` asserts the custom kernel ran.
- **Serve with COOP/COEP headers**, or WASM threads fall back to one (about 4x slower). GitHub Pages cannot
  set them; a service-worker shim can.

## Extending it

This began as a Qwen project and now runs five families, so the extension points below are the ones that
were actually used rather than ones imagined in advance. Three surfaces, in rising cost:

| To add | Touch | Verify with |
|---|---|---|
| A RoPE variant — which is what decides whether a model can trim its KV cache | one branch in `ropeTables()` | `node bench/kv_trim.mjs <model> --rotation` |
| A model family | a `chatFormat()` branch, the same branch in `bench/native_ref.py`, and a `tools/convert.py` preset only if that export has a packaging fault | `node bench/check_ref.mjs <model> refs/<model>.json` |
| Your own C++ in the runtime | a `.cpp` in MLAS's `wasm_simd/` glob needs no cmake change; a JS-callable symbol needs two cmake anchors | `WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active`, after a rebuild |

Everything else is read off the session rather than configured: which cache tensors exist, their shapes and
dtype, whether the model wants `position_ids` or `num_logits_to_keep`, and the RoPE layout. That was not
free — going from one family to five cost +180/-63 lines in `src/engine.mjs`, which is where hybrid cache
layouts, session-derived shapes and `ropeTables()` came from. What it bought is that the model-specific
surface is now the three rows above rather than the decode loop. `src/engine.d.mts` declares the whole
surface, so an editor can tell you what an extension has to return.

### A worked example: teaching it a RoPE variant

`ropeTables()` has the clearest contract in the codebase. Per attention layer it returns the inverse
frequencies to rotate by — or the reason it cannot, which is a value and not an exception:

```ts
ropeTables(cfg, numLayers, headDim, fallbackTheta?): { inv: Float64Array[] } | { reason: string }
```

A new schedule is one branch. This is the `llama3` one, which is what makes Llama 3.2 trimmable — it
rescales the low frequencies and interpolates across a band, reading the parameters from `config.json`:

```js
if (type === 'llama3') {
  const { factor, low_freq_factor: lo, high_freq_factor: hi, original_max_position_embeddings: orig } = p;
  const loWave = orig / lo, hiWave = orig / hi;
  for (let j = 0; j < half; j++) {
    const wave = 2 * Math.PI / inv[j];
    if (wave > loWave) inv[j] /= factor;                       // long waves: pure interpolation
    else if (wave >= hiWave) {                                 // the band between: blend
      const s = (orig / wave - lo) / (hi - lo);
      inv[j] = (1 - s) * inv[j] / factor + s * inv[j];
    }
  }                                                            // short waves: left alone
} else if (type !== 'default') {
  return { reason: `layer ${i} uses ${type} RoPE scaling` };
}
```

Then prove it, which takes one command. `--rotation` prefills, trims, and compares layer 0's keys against a
fresh prefill of exactly the retained tokens — a real check, because layer-0 keys depend only on token and
position, so the re-rotated cache has to reproduce them to rounding:

```
$ node bench/kv_trim.mjs model-llama-3.2-3b --rotation
rotation        91 tokens -> 4+24, layer-0 keys vs fresh prefill: max rel err 1.24e-6 ok
```

Two variants are deliberately **not** implemented, and they are the obvious next extensions: YaRN, which is
what stops Aion trimming, and partial rotary, which stops LFM3. Both schedules are deterministic, so both
are addable; `bench/kv_trim_all.sh` would show a model move from refused to trimmable.

**The refusal branch matters more than the arithmetic.** A wrong rotation does not throw — it returns
plausible keys that are quietly scrambled, and surfaces as a model that has subtly lost the plot several
turns later. That is why an unsupported schedule returns a `reason` instead of an approximation.

It is also why `--rotation` has a companion that must fail. Run this first when adding a schedule, because
a check that cannot discriminate passes exactly as happily as a correct one:

```
$ node bench/kv_trim.mjs model-gemma-3-270m --negative
negative        sliding base set to the global 1000000
                max rel err 4.24e-1, 424x the 1e-3 bar -- the check correctly FAILS, so --rotation discriminates
```

`--negative` rebuilds the engine with a RoPE base that is wrong on purpose — for Gemma 3 it gives the
sliding layers the global base, which is the realistic mistake of reading one base from `config.json` and
using it everywhere. So the two numbers bracket your work: a correct schedule lands near 1e-6, a wrong one
near 1, and there is no quiet middle where it looks fine and is not.

## How it works, briefly

- **The kernel** is spliced into onnxruntime's `MatMulNBits` at the point where the WASM build would
  otherwise dequantize every weight to fp32. Native onnxruntime never reaches that path, because MLAS has a
  quantized GEMM for every CPU family except WebAssembly. [FINDINGS 5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable).
- **The converter** fixes packaging problems in the published exports. Qwen2.5's, Qwen3's and Llama 3.2's
  fp32 embedding, which onnxruntime also constant-folds into a second copy, becomes one shared 8-bit tensor
  for the embedding and the lm_head (Llama 3.2 3B: 3.17 to 2.16 GiB). Gemma 3's twice-stored tied
  embedding is stored once, and Aion's fp16 graph moves to fp32. [FINDINGS 1](docs/FINDINGS.md#1-the-published-q4-model-does-not-fit-for-a-reason-unrelated-to-ort-web), [2](docs/FINDINGS.md#2-the-fix-one-shared-8-bit-tensor-for-embedding-and-lm_head) and [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion).
- **Qwen3.5 and LFM3 are hybrids.** Many of their layers carry a fixed-size state instead of a growing KV
  cache: Gated DeltaNet linear attention in three of every four Qwen3.5 layers, short convolutions in half
  of LFM3's. The engine reads that layout from the session. Qwen3.5's state is also why its conversation
  cannot be trimmed, only cleared: a Gated DeltaNet accumulator has no sequence axis to slice. LFM3's
  short-convolution state does not have that problem -- it refuses for an unrelated reason, partial rotary
  ([FINDINGS 6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations), [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).
- **Each family has its own chat format.** The engine recognises it from the tokenizer's special tokens.
  `bench/native_ref.py` renders each model's own chat template to check the format, and `bench/check_ref.mjs`
  checks the engine produces the reference's prompts token for token ([FINDINGS 9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).

## Rebuilding the runtime

```sh
git submodule update --init third_party/onnxruntime/src   # onnxruntime v1.30.0 source, ~250 MB, once
custom/build_ort_wasm.sh custom                           # ~20 min on an 8-core M1 Pro -> vendor/ort-custom/
```

The source is the submodule `third_party/onnxruntime/src`, which points at upstream
`microsoft/onnxruntime` at tag `v1.30.0`. The build script patches a copy of it, never the submodule, and
refuses any source whose trees are not v1.30.0's. See [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md).

## Documentation

| | |
|---|---|
| [docs/EVALS.md](docs/EVALS.md) | evidence that the kernel and the conversion do not change the answers |
| [docs/FINDINGS.md](docs/FINDINGS.md) | every measurement, with method: what failed, why, and what fixed it |
| [docs/INTEGRATE.md](docs/INTEGRATE.md) | using the engine and runtime in another app |
| [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md) | the onnxruntime build, step by step |
| [CONTRIBUTING.md](CONTRIBUTING.md) | the correctness gates, rebuilding, and the gotchas |

## Layout

```
src/engine.mjs            decode engine: cache across turns, hybrid models, sampling, thinking, KV trimming
src/engine.d.mts          its TypeScript declarations, checked against the live object
workbench/                index.html (UI) + worker.mjs (onnxruntime, tokenizer, engine in a Web Worker)
tools/convert.py          model presets: download an export and make it browser-sized
tools/shard_external.py   split weights into files a browser will fetch (< 2 GB each)
tools/package.sh          drop-in bundle for another project
custom/                   the kernel, the onnxruntime patch, the build script
vendor/ort-custom/        the prebuilt runtime (provenance and sha256 in vendor/README.md)
third_party/onnxruntime/  submodule: the onnxruntime v1.30.0 source, only needed to rebuild
refs/                     native onnxruntime references the gates compare against
bench/check_ref.mjs       agreement gate in Node; check_ref_browser.py runs it in Chromium (+ --speed)
bench/native_ref.py       records a reference conversation from native onnxruntime
bench/reliability.py      long conversations with the heap sampled per token (the leak gate)
```

## Licence and citation

Copyright 2026 Aninda Ray ([ORCID 0009-0007-3029-8265](https://orcid.org/0009-0007-3029-8265)).
Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). To cite this work, use [CITATION.cff](CITATION.cff)
(GitHub shows it as "Cite this repository"). The prebuilt runtime in `vendor/` is compiled
onnxruntime with this project's kernel added. onnxruntime is MIT licensed by Microsoft, and that licence
still applies to it. Its licence and third-party notices are in `vendor/` and travel with
`tools/package.sh` bundles. This project is not affiliated with Microsoft, Alibaba Cloud, Google, Meta or Liquid AI.

No model weights are included; the converter downloads them from Hugging Face, and each model keeps its
own licence. Qwen3.5, Qwen3 and Qwen2.5 1.5B are Apache 2.0, and Aion is MIT. The rest are not open source
licences, so read them before using those models: **Qwen2.5 Coder 3B** is under Qwen's own licence,
**Gemma 3** under Google's Gemma Terms of Use, **Llama 3.2** under the Llama 3.2 Community License and its
Acceptable Use Policy, and **LFM3** under Liquid AI's LFM Open License v1.0.

Nothing here ships weights, and converter output is not redistributed either. That output is a *modified*
derivative of the original model (4-bit requantisation, fp16-to-fp32 widening, rotary-table trimming,
`lm_head` unfolding), so it stays under that model's licence rather than this repository's Apache 2.0.
`.gitignore` keeps weight artefacts out of commits, and they are excluded from release assets and
`tools/package.sh` bundles. If you convert a model, its terms are yours to honour.

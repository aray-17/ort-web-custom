# ort-web-custom

Run small language models in the browser, on the CPU, with
[onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) 1.30.0. Everything runs locally and no
data leaves the device.

Stock onnxruntime-web has no quantized matrix kernel for WebAssembly. It expands every 4-bit weight to fp32
on every call, which means the whole model once per token. This repository adds a WASM SIMD `MatMulNBits`
kernel that reads the quantized weights in place, plus the converter and decode engine needed to run ten
models from five families: Aion, Gemma 3, LFM3, Llama 3.2 and Qwen 2.5/3/3.5.

Across the nine models measured on both runtimes, decoding is **6.8x to 15.3x faster than stock** at the same
thread count (median 10.7x). Top-1 agreement with native onnxruntime is exact on six of the nine and at least
97.8% on the other three.

This is a research prototype under active development. Issues and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

What is here:

- **The kernel** (`custom/matmul_nbits_wasm_simd.h`): 4-bit and 8-bit weights, with or without zero points,
  split across threads. A prebuilt runtime is in `vendor/`, so no build is needed to try it.
- **The onnxruntime build** (`custom/`): the patch, a script that applies it, and a build script pinned to the
  v1.30.0 source.
- **A converter** (`tools/convert.py`) that fixes the packaging faults that stop some published exports from
  fitting in a browser.
- **A decode engine** (`src/engine.mjs`): a cache kept across turns, hybrid models, five chat formats, KV
  trimming with RoPE re-rotation, sampling and a thinking mode.
- **A workbench**: a local web app for chatting with a converted model, measuring it, and comparing the custom
  kernel with stock in your own browser.
- **Correctness checks** against native onnxruntime for every model that has a reference conversation.

## Results

| Model | Weights | Runtime | Decode | Prefill | Agreement with native ORT |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 0.52 GiB | WASM | 27.0 tok/s | 107 tok/s | 114/114 |
| Qwen3 1.7B | 1.20 GiB | WASM | 12.0 tok/s | 33 tok/s | 83/84 |
| Qwen2.5 1.5B Instruct | 1.07 GiB | WASM / WebGPU | 18.6 / 25.5 tok/s | 48 tok/s | 32/32 (fp32 reference) |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | WASM / WebGPU | 11.4 / 22.5 tok/s | | |
| Gemma 3 270M | 0.26 GiB | WASM | 52.5 tok/s | 155 tok/s | 85/85 |
| Gemma 3 1B | 0.73 GiB | WASM | 23.8 tok/s | 59 tok/s | 84/84 |
| Llama 3.2 1B Instruct | 0.90 GiB | WASM | 17.5 tok/s | 36 tok/s | 91/93 |
| LFM3 1.7B | 1.11 GiB | WASM | 16.4 tok/s | 42 tok/s | 133/135 |
| Aion 1.0 Instruct 2.3B | 1.34 GiB | WASM | 7.2 tok/s | 19 tok/s | 80/80 † |
| Llama 3.2 3B Instruct | 2.16 GiB | WASM | 6.4 tok/s | 14 tok/s | 97/97 |

† Against native onnxruntime computing in fp32. Aion's only ONNX export computes in fp16, and the converter
widens it to fp32 for the CPU kernel. Against the fp16 original it agrees on 72 of 84 tokens
([FINDINGS 9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).

**Speed** was measured on an Apple M1 Pro (8 cores, 16 GB) in Chromium 153, with 6 threads and greedy decoding.
Prefill is over a 440-token prompt and decode is over up to 128 tokens after it. The non-Qwen models wrap the
same prompt in their own chat format and stop after 66 to 121 tokens. Each figure is the best of two or more
isolated runs; FINDINGS [8](docs/FINDINGS.md#8-qwen3-and-qwen35) and
[9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) list every run. The Coder 3B row and the
Qwen2.5 WebGPU figures are older measurements at short context.

**Agreement** is top-1 over every token of a four-turn conversation recorded from native onnxruntime on the
original export. The fourth turn asks for two facts given in the first, so a broken cache fails a whole turn.
Qwen2.5 1.5B uses a 32-token greedy continuation instead.

The converted files also run on WebGPU, with the same agreement where it was measured:

| Model | WASM CPU | WebGPU |
|---|---|---|
| Qwen3.5 0.8B | 27.0 tok/s | 34.6 tok/s |
| Qwen3 1.7B | 12.0 tok/s | 29.1 tok/s |

The Llama, Gemma, LFM3 and Aion conversions have been measured on the CPU only.

### Custom kernel against stock

Same model, same converted files, six threads on each side. Tokens per second on the M1 Pro, with a 128-token
prompt and 8 generated tokens:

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

Reproduce with `THREADS=6 bench/speed_matrix_all.sh 128 8`. The gain depends on how much of a model's decode
step is quantized matrix multiply. Gemma 3 270M gains least because its body is small next to its 262k-token
embedding and the fixed cost of each step.

Prefill does not get faster. Stock expands the weights once per call, so a 128-token prompt spreads that cost
over 128 rows. Decoding makes the same call for a single row.

One thread isolates the kernel from ORT's thread pool. For Qwen2.5 1.5B in Node
([FINDINGS 5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable)):

| Qwen2.5 1.5B, WASM CPU, 1 thread | Stock 1.30.0 | This repository |
|---|---|---|
| Decode | 0.20 tok/s | **5.39 tok/s** (27x) |
| One decode step | 5,248 ms | **230 ms** (23x) |
| `MatMulNBits` share of that step | 5,193.7 ms (99.3%) | **203.3 ms** (91.5%) |
| `lm_head` alone | 980 ms | **30 ms** (33x) |
| Heap growth on the first decode step | about +890 MB | **0 MB** |

### Accuracy

Two things could change a model's answers: the conversion and the kernel. The agreement column above tests both
together, because the reference comes from the original, unconverted export.

`tools/convert.py` has four modes, and two of them lose precision:

| Mode | Models | What it does | Precision |
|---|---|---|---|
| `tie8` | Qwen2.5 1.5B, Qwen3 1.7B, Llama 3.2 1B and 3B | turns the fp32 embedding into one 8-bit tensor shared with `lm_head` | lossy |
| `embed-only` | Qwen2.5 Coder 3B | quantizes the embedding; the `lm_head` is already 4-bit | lossy |
| `keep` | Qwen3.5 0.8B, Gemma 3, LFM3 | shrinks the rotary tables and shares a tied embedding the export stored twice | lossless |
| `fp32` | Aion 2.3B | widens an fp16 export to fp32 for the CPU kernel | widened |

`bench/check_ref.mjs` prints each miss with the logit margin by which the reference's token lost. Two examples:

| Model | Mode | Agreement | Misses, with margin |
|---|---|---|---|
| Qwen3 1.7B | `tie8` | 83/84 | ` broken` over ` beneath` by 0.029 |
| LFM3 1.7B | `keep` | 133/135 | ` and` over ` I` by 0.361, ` soft` over ` to` by 0.023 |

These misses fall in a haiku or an opening greeting, where several continuations are almost equally likely. Both
models answer the recall turn exactly (16/16 and 30/30).

Benchmark prompts give a second check. On Gemma 3 1B, 100 of 100 answers match native onnxruntime: 80 multiple-choice (MMLU
and ARC-Challenge) and 20 generated (GSM8K and SQuAD). [docs/EVALS.md](docs/EVALS.md) has the method.

Agreement is measured over a few hundred positions per model. It would show a systematic fault, but it does not
rule out an occasional different token on a near-tie.

### Reproducing the numbers

| Metric | Reproduce with | Recorded in |
|---|---|---|
| Decode and prefill speed | **Measure prefill + decode** in the workbench, or `bench/check_ref_browser.py <model> <ref> --speed` | FINDINGS [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable), [8](docs/FINDINGS.md#8-qwen3-and-qwen35), [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Custom against stock, every model | `THREADS=6 bench/speed_matrix_all.sh 128 8` | `bench/speed_matrix.jsonl` |
| Agreement with native ORT | `bench/native_ref.py` to record, `bench/check_ref.mjs` to check | FINDINGS [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Benchmark answers | `bench/evals.py --slice`, then `bench/evals_check.mjs` | [EVALS](docs/EVALS.md) |
| Heap over a long conversation | `bench/reliability.py` | FINDINGS [6](docs/FINDINGS.md#6-reliability-over-a-long-conversation) |
| KV trimming | `bench/kv_trim.mjs <model> --rotation`, or `bench/kv_trim_all.sh` | FINDINGS [6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations) |
| Kernel speed per operator | `custom/kernel_test.mjs` | FINDINGS [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
| Whether the custom kernel is running | `bench/kernel_active.mjs` | FINDINGS [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
| Where stock spends its time | `bench/profile_wasm.mjs` | FINDINGS [4](docs/FINDINGS.md#4-wasm-cpu-correct-but-unusable-one-missing-kernel) |

## Quick start

You need git, Node 22 or later and Python 3.12 or later.

```sh
git clone https://github.com/aray-17/ort-web-custom
cd ort-web-custom
npm install                                     # onnxruntime-web 1.30.0, @huggingface/tokenizers
python3 -m venv .venv && . .venv/bin/activate
pip install onnx numpy
python3 tools/convert.py --model gemma-3-270m   # the smallest: downloads ~330 MB; --list shows every preset
python3 serve.py
```

Open <http://localhost:8765/workbench/> in Chrome, Edge or Firefox, pick the model and **WASM CPU**, and load.
The workbench runs the prebuilt runtime in `vendor/`, so there is nothing to build.

Use `serve.py` rather than another static server. WASM threads need `SharedArrayBuffer`, which browsers only
allow on a page served with `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`. `serve.py` sends both headers.

## The workbench

![The workbench metrics panel after loading Qwen3.5 0.8B, measuring, and one conversation turn: adapter, weight bytes, load time, live heap, heap drift, context, decode and prefill rates, and this README's published figure for the model.](docs/img/workbench-metrics.png)

| Control | What it does |
|---|---|
| **Model** | The converted model to load. Models you have not converted are greyed out. |
| **Thinking** | Lets Qwen3, Qwen3.5 and LFM3 reason before answering. This can take thousands of tokens, which is slow on a CPU. |
| **Decoding** | The model card's sampling settings, or greedy. |
| **Execution provider** | WASM CPU or WebGPU. |
| **Kernel** | The custom runtime in `vendor/ort-custom`, or the stock one in `node_modules`. |
| **Runtime bundle** | Which onnxruntime-web bundle to load. It follows the execution provider. |
| **Verify output** | Checks 8 greedy tokens of the first turn against the native reference. The published agreement figures cover all four turns and come from `bench/check_ref.mjs`. |
| **Measure prefill + decode** | Runs the measurement behind the Results table and shows it next to the published figure. |
| **Clear conversation** | Clears the context and resets the heap-drift baseline. |

The heap ribbon is sampled on every token and should stay flat across turns. **Per turn** lists speed, time to
first token, context and heap drift for each turn. **Head to head** keeps every measurement you take, in the
browser, with your machine's own custom-against-stock ratio.

![Per-turn table after a two-turn conversation: prompt tokens, prefill rate, time to first token, generated tokens, decode rate, context, heap and drift per turn, with drift at 0 MB.](docs/img/workbench-turns.png)

To compare the kernels on your own hardware:

1. Load a model and run **Verify output**. Expect 8 of 8.
2. Run **Measure prefill + decode**.
3. Switch **Kernel** to stock and reload the page. A WASM runtime cannot be swapped inside a loaded page.
4. Load the same model and measure again. Stock is measured over 8 tokens instead of 128, because at about
   0.2 tok/s the longer run would take ten minutes.

`custom/install.sh` copies the custom runtime over the stock one in `node_modules`. If you have run it,
`custom/install.sh status` shows which is installed and `custom/install.sh restore` puts the npm files back. The
workbench marks a run labelled stock that reports the custom kernel, and leaves it out of the ratio.

## Using it in your own app

`tools/package.sh` assembles a bundle with the runtime, the engine and the converter.
[docs/INTEGRATE.md](docs/INTEGRATE.md) covers hosting, serving headers, memory limits and onnxruntime upgrades.

```js
import { createEngine } from './engine.mjs';
ort.env.wasm.wasmPaths = { mjs: '/runtime/ort-wasm-simd-threaded.mjs', wasm: '/runtime/ort-wasm-simd-threaded.wasm' };
const engine = await createEngine(ort, tokenizer, { model, data, ep: 'wasm', config });
engine.sampling = engine.recommendedSampling;          // or GREEDY, or your own { temperature, topP, ... }
const ids = [];
const turn = await engine.chatTurn('Hello!', 512, id => { ids.push(id); render(engine.splitReply(ids)); });
console.log(turn.text, `${turn.tokPerS.toFixed(1)} tok/s`);   // splitReply gives { text, thinking }
```

Two mistakes cost most of the speed without raising an error:

- **The wrong bundle.** For the CPU path, import `ort.wasm.min.mjs`. The JSPI bundle loads a different `.wasm` file
  and runs the stock kernel at 0.2 tok/s. `bench/kernel_active.mjs` checks that the custom kernel ran.
- **Missing COOP/COEP headers.** WASM threads fall back to one, which is about 4x slower. GitHub Pages cannot set
  these headers; a service-worker shim can.

## Extending it

| To add | Change | Check with |
|---|---|---|
| A RoPE variant, which decides whether a model can trim its KV cache | one branch in `ropeTables()` | `node bench/kv_trim.mjs <model> --rotation` |
| A model family | a `chatFormat()` branch, the same branch in `bench/native_ref.py`, and a `tools/convert.py` preset if the export has a packaging fault | `node bench/check_ref.mjs <model> refs/<model>.json` |
| Your own C++ in the runtime | a `.cpp` in MLAS's `wasm_simd/` directory needs no cmake change; a function called from JavaScript needs two cmake edits | `WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active`, after a rebuild |

The engine reads everything else from the session and `config.json`: the cache tensors, their shapes and dtype,
whether the model takes `position_ids` or `num_logits_to_keep`, and the RoPE layout. `src/engine.d.mts` declares
the full API.

### Example: adding a RoPE variant

For each attention layer, `ropeTables()` returns the inverse frequencies to rotate by, or a reason it cannot:

```ts
ropeTables(cfg, numLayers, headDim, fallbackTheta?): { inv: Float64Array[] } | { reason: string }
```

This is the `llama3` branch, which makes Llama 3.2 trimmable. It rescales the low frequencies and blends across a
band, with parameters from `config.json`:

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

A wrong rotation raises no error. It returns plausible keys, and the model's answers get worse a few turns later.
An unsupported schedule therefore returns a `reason` instead of an approximation, and a new one needs two checks.

First confirm that the check can fail. `--negative` rebuilds the engine with a RoPE base that is wrong on purpose:

```
$ node bench/kv_trim.mjs model-gemma-3-270m --negative
negative        sliding base set to the global 1000000
                max rel err 4.24e-1, 424x the 1e-3 bar -- the check correctly FAILS, so --rotation discriminates
```

Then run the real check. `--rotation` prefills, trims, and compares layer 0's keys with a fresh prefill of the
retained tokens. Those keys depend only on token and position, so they must match to rounding:

```
$ node bench/kv_trim.mjs model-llama-3.2-3b --rotation
rotation        91 tokens -> 4+24, layer-0 keys vs fresh prefill: max rel err 1.24e-6 ok
```

YaRN and partial rotary are not implemented. They are what stop Aion and LFM3 from trimming, and both schedules
are deterministic, so both could be added.

## How it works

- **The kernel** is inserted into onnxruntime's `MatMulNBits` where the WASM build would otherwise expand the
  weights to fp32. Native onnxruntime does not reach that path, because MLAS has a quantized kernel for every CPU
  family except WebAssembly. [FINDINGS 5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable).
- **The converter** fixes packaging faults. Qwen2.5, Qwen3 and Llama 3.2 ship an fp32 embedding that onnxruntime
  also expands into a second copy; it becomes one 8-bit tensor shared with the lm_head (Llama 3.2 3B: 3.17 to
  2.16 GiB). Gemma 3 stores its tied embedding twice, and the converter keeps one copy.
  FINDINGS [1](docs/FINDINGS.md#1-the-published-q4-model-does-not-fit-for-a-reason-unrelated-to-ort-web),
  [2](docs/FINDINGS.md#2-the-fix-one-shared-8-bit-tensor-for-embedding-and-lm_head) and
  [9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion).
- **Qwen3.5 and LFM3 are hybrids.** Three of every four Qwen3.5 layers use Gated DeltaNet linear attention and
  half of LFM3's use short convolutions, so those layers carry a fixed-size state instead of a growing KV cache.
  The Gated DeltaNet state has no per-token entries, so a Qwen3.5 conversation can be cleared but not trimmed.
  [FINDINGS 6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations).
- **Each family has its own chat format**, recognised from the tokenizer's special tokens.
  `bench/native_ref.py` checks it against the model's own chat template.
  [FINDINGS 9](docs/FINDINGS.md#9-beyond-qwen-llama-32-gemma-3-lfm3-and-aion).

## Rebuilding the runtime

```sh
git submodule update --init third_party/onnxruntime/src   # onnxruntime v1.30.0 source, ~250 MB, once
custom/build_ort_wasm.sh custom                           # ~20 min on an 8-core M1 Pro -> vendor/ort-custom/
```

The build script patches a copy of the submodule and refuses any source that is not v1.30.0. See
[docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md).

## Documentation

| | |
|---|---|
| [docs/INTEGRATE.md](docs/INTEGRATE.md) | using the engine and runtime in another app |
| [docs/FINDINGS.md](docs/FINDINGS.md) | every measurement, with its method |
| [docs/EVALS.md](docs/EVALS.md) | whether the kernel or the conversion changes the answers |
| [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md) | the onnxruntime build, step by step |
| [CONTRIBUTING.md](CONTRIBUTING.md) | setup, checks and known pitfalls |

## Layout

```
src/engine.mjs            decode engine: cache across turns, hybrid models, sampling, thinking, KV trimming
src/engine.d.mts          its TypeScript declarations, checked against the live object
workbench/                index.html (UI) + worker.mjs (onnxruntime, tokenizer, engine in a Web Worker)
tools/convert.py          model presets: download an export and make it browser-sized
tools/shard_external.py   split weights into files a browser will fetch (< 2 GB each)
tools/package.sh          bundle for another project
custom/                   the kernel, the onnxruntime patch, the build script
vendor/ort-custom/        the prebuilt runtime (provenance and sha256 in vendor/README.md)
third_party/onnxruntime/  submodule: the onnxruntime v1.30.0 source, only needed to rebuild
refs/                     native onnxruntime references the checks compare against
bench/check_ref.mjs       agreement check in Node; check_ref_browser.py runs it in Chromium (+ --speed)
bench/native_ref.py       records a reference conversation from native onnxruntime
bench/reliability.py      long conversations with the heap sampled per token
```

## Licence and citation

Copyright 2026 Aninda Ray ([ORCID 0009-0007-3029-8265](https://orcid.org/0009-0007-3029-8265)).
Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). To cite this work, use [CITATION.cff](CITATION.cff)
(GitHub shows it as "Cite this repository"). The prebuilt runtime in `vendor/` is compiled onnxruntime with this
project's kernel added. onnxruntime is MIT licensed by Microsoft, and that licence still applies to it. Its
licence and third-party notices are in `vendor/` and are copied into `tools/package.sh` bundles. This project is
not affiliated with Microsoft, Alibaba Cloud, Google, Meta or Liquid AI.

No model weights are included. The converter downloads them from Hugging Face, and each model keeps its own
licence. Qwen3.5, Qwen3 and Qwen2.5 1.5B are Apache 2.0, and Aion is MIT. The rest are not open source licences,
so read them before using those models: **Qwen2.5 Coder 3B** is under Qwen's own licence, **Gemma 3** under
Google's Gemma Terms of Use, **Llama 3.2** under the Llama 3.2 Community License and its Acceptable Use Policy,
and **LFM3** under Liquid AI's LFM Open License v1.0.

Converted weights are a modified derivative of the original model (4-bit requantisation, fp16-to-fp32 widening,
rotary-table trimming, `lm_head` unfolding), so they stay under that model's licence and not this repository's
Apache 2.0. They are not redistributed here: `.gitignore` keeps them out of commits, and release assets and
`tools/package.sh` bundles exclude them.

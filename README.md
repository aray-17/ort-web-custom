# ort-web-custom

Run small language models entirely in the browser on [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web)
1.30.0, on the CPU through WebAssembly, at usable speed: Qwen 2.5, 3 and 3.5, Llama 3.2, Gemma 3, LFM3 and
Aion, ten models from five families. Nothing leaves the device.

> **Status: research prototype, published as a reference.** It works and every number below is measured,
> but it is not actively developed here and pull requests are not being merged. Issues are welcome.

Stock onnxruntime-web cannot do this usefully on the CPU. It has no quantized matrix kernel for WebAssembly,
so every 4-bit weight is expanded to fp32 on every call: **0.20 tokens/s** and a ~900 MB heap spike per
token on Qwen2.5 1.5B. This repository adds a WASM SIMD `MatMulNBits` kernel to onnxruntime and takes the
same model to **20.8 tokens/s with a flat heap**, about 100x, with output that matches native onnxruntime
token for token.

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
| **Qwen3.5 0.8B** | 0.52 GiB | WASM | 27.0 tok/s | 107 tok/s | 114/114 |
| Qwen3 1.7B | 1.20 GiB | WASM | 12.0 tok/s | 33 tok/s | 83/84 (one near-tie) |
| Qwen2.5 1.5B Instruct | 1.07 GiB | WASM / WebGPU | 18.6 / 25.5 tok/s | 48 tok/s | 32/32 vs an exact fp32 reference |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | WASM / WebGPU | 11.4 / 22.5 tok/s | | |
| **Gemma 3 270M** | 0.26 GiB | WASM | 52.5 tok/s | 155 tok/s | 85/85 |
| Gemma 3 1B | 0.73 GiB | WASM | 23.8 tok/s | 59 tok/s | 84/84 |
| Llama 3.2 1B Instruct | 0.90 GiB | WASM | 17.5 tok/s | 36 tok/s | 91/93 |
| LFM3 1.7B | 1.11 GiB | WASM | 16.4 tok/s | 42 tok/s | 133/135 |
| Aion 1.0 Instruct 2.3B | 1.34 GiB | WASM | 7.2 tok/s | 19 tok/s | 80/80 ‡ |
| Llama 3.2 3B Instruct | 2.16 GiB | WASM | 6.4 tok/s | 14 tok/s | 97/97 |
| Qwen3.5 2B † | 1.24 GiB | WASM | 12.8 tok/s | 42 tok/s | 88/88 |
| Qwen3.5 4B † | 2.66 GiB | WASM | 4.2 tok/s | 10.6 tok/s | 94/94 |
| Qwen3.5 9B † | 5.41 GiB | WASM, 64-bit heap | 2.2 tok/s | 5.1 tok/s | 99/99 |

† Measured on the same kernel and engine, using conversion passes and a 64-bit (memory64) runtime that are
not published in this repository. See "What is not in this repository" below.
‡ Against native onnxruntime computing in fp32. Aion's only ONNX export computes in fp16, which the
converter widens to fp32 for the CPU kernel; against the fp16 original it agrees on 72 of 84 tokens, a
precision gap rather than an error ([FINDINGS 10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).

Measured on an Apple M1 Pro (8 cores, 16 GB) in Chromium 153, 6 threads, greedy decoding. Decode is
measured over up to 128 tokens after a 440-token prompt, and prefill over that prompt (`bench/check_ref_browser.py
--speed`); the non-Qwen models wrap the same prompt in their own chat format and stop after 66 to 121
tokens. Each figure is the best of two or more isolated runs; [FINDINGS 9](docs/FINDINGS.md#9-qwen3-qwen35-and-a-64-bit-heap) and [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) list every run. The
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

The ~100x in the opening paragraph is the end-to-end figure a user actually gets: 0.20 tok/s on stock at one
thread against 20.8 tok/s on the custom build at six. It therefore bundles the kernel's gain with threading,
which the 27x above isolates. Both are real; they answer different questions.

Per operator, `custom/kernel_test.mjs` measures the kernel against the fallback it replaces: 24.9x on
`gate_proj`/`up_proj`, 26.6x on `down_proj`, 31.6x on the 8-bit `lm_head`. The workbench's **Kernel**
selector runs the same head-to-head in your own browser.

**The CPU path against WebGPU.** Same converted files, same agreement:

| Model | WASM CPU | WebGPU |
|---|---|---|
| Qwen3.5 0.8B | 27.0 tok/s | 34.6 tok/s |
| Qwen3 1.7B | 12.0 tok/s | 29.1 tok/s |

**One model against another.** Greedy-token matching cannot compare two different models, because there is
no shared reference continuation; cross-entropy on the same held-out text can. `bench/compare_models.mjs`
teacher-forces three passages through both. Qwen2.5 1.5B against Coder 3B: mean cross-entropy 2.237 against
2.119, about 12% lower perplexity for double the weights and roughly half the speed.
[FINDINGS 6d](docs/FINDINGS.md#6d-quality-qwen25-15b-against-qwen25-coder-3b) keeps the caveats, including that the 3B has *lower* top-1 on prose despite the
better cross-entropy, which matters if you decode greedily.

### Where each number comes from

Every figure above is measured, and every one has a tool that reproduces it.

| Metric | Reproduce with | Recorded in |
|---|---|---|
| Decode tok/s | the workbench's **Measure prefill + decode**, or `bench/check_ref_browser.py <model> <ref> --speed` | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable), [9](docs/FINDINGS.md#9-qwen3-qwen35-and-a-64-bit-heap), [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Prefill tok/s | the same measurement | [9](docs/FINDINGS.md#9-qwen3-qwen35-and-a-64-bit-heap), [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Agreement with native ORT | `bench/native_ref.py` to record, then `bench/check_ref.mjs` to check | [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion) |
| Quality, cross-entropy and perplexity | `bench/compare_models.mjs` | [6d](docs/FINDINGS.md#6d-quality-qwen25-15b-against-qwen25-coder-3b) |
| Flat heap across a conversation | `bench/reliability.py`, or watch the workbench ribbon | [6](docs/FINDINGS.md#6-reliability-over-a-long-conversation) |
| KV-trim re-rotation correctness | `bench/kv_trim.mjs <model> --rotation` | [6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations) |
| Per-operator kernel speedup | `custom/kernel_test.mjs` | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
| Whether the custom kernel is active | `bench/kernel_active.mjs`, or the workbench status line | [5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable) |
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

## How it works, briefly

- **The kernel** is spliced into onnxruntime's `MatMulNBits` at the point where the WASM build would
  otherwise dequantize every weight to fp32. Native onnxruntime never reaches that path, because MLAS has a
  quantized GEMM for every CPU family except WebAssembly. [FINDINGS 5](docs/FINDINGS.md#5-the-custom-build-the-wasm-cpu-path-becomes-usable).
- **The converter** fixes packaging problems in the published exports. Qwen2.5's, Qwen3's and Llama 3.2's
  fp32 embedding, which onnxruntime also constant-folds into a second copy, becomes one shared 8-bit tensor
  for the embedding and the lm_head (Llama 3.2 3B: 3.17 to 2.16 GiB). Gemma 3's twice-stored tied
  embedding is stored once, and Aion's fp16 graph moves to fp32. [FINDINGS 1](docs/FINDINGS.md#1-the-published-q4-model-does-not-fit-for-a-reason-unrelated-to-ort-web), [2](docs/FINDINGS.md#2-the-fix-one-shared-8-bit-tensor-for-embedding-and-lm_head) and [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion).
- **Qwen3.5 and LFM3 are hybrids.** Many of their layers carry a fixed-size state instead of a growing KV
  cache: Gated DeltaNet linear attention in three of every four Qwen3.5 layers, short convolutions in half
  of LFM3's. The engine reads that layout from the session. The same fixed state is why a hybrid
  conversation cannot be trimmed, only cleared, while the attention-only models support `trimKV()` with
  RoPE re-rotation ([FINDINGS 6b](docs/FINDINGS.md#6b-kv-cache-trimming-for-long-conversations), [10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).
- **Each family has its own chat format.** The engine recognises it from the tokenizer's special tokens.
  `bench/native_ref.py` renders each model's own chat template to check the format, and `bench/check_ref.mjs`
  checks the engine produces the reference's prompts token for token ([FINDINGS 10](docs/FINDINGS.md#10-beyond-qwen-llama-32-gemma-3-lfm3-and-aion)).

## Rebuilding the runtime

```sh
git submodule update --init third_party/onnxruntime/src   # onnxruntime v1.30.0 source, ~250 MB, once
custom/build_ort_wasm.sh custom                           # ~20 min on an 8-core M1 Pro -> vendor/ort-custom/
```

The source is the submodule `third_party/onnxruntime/src`, which points at upstream
`microsoft/onnxruntime` at tag `v1.30.0`. The build script patches a copy of it, never the submodule, and
refuses any source whose trees are not v1.30.0's. See [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md).

## What is not in this repository

Some of the work behind the results above is kept out of this repository:

- the conversion passes for the Qwen3.5 2B and 4B vision-language exports and the fp16 Qwen3.5 9B export;
- the 64-bit (memory64) onnxruntime-web runtime that the 9B needs;
- an MLAS-dispatch variant of the kernel (measured slower; [FINDINGS 5b](docs/FINDINGS.md#5b-the-mlas-dispatch-implemented-and-measurably-worse-here));
- later work on decode speed at long context.

The results are reported here as measured. Everything needed to reproduce every other row is included.

## Documentation

| | |
|---|---|
| [docs/FINDINGS.md](docs/FINDINGS.md) | every measurement, with method: what failed, why, and what fixed it |
| [docs/INTEGRATE.md](docs/INTEGRATE.md) | using the engine and runtime in another app |
| [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md) | the onnxruntime build, step by step |
| [CONTRIBUTING.md](CONTRIBUTING.md) | the correctness gates, rebuilding, and the gotchas |

## Layout

```
src/engine.mjs            decode engine: cache across turns, hybrid models, sampling, thinking, KV trimming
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

# ort-web-custom

Run Qwen language models entirely in the browser on [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web)
1.30.0, on the CPU through WebAssembly, at usable speed. Nothing leaves the device.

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
  to the v1.30.0 source, which is included as a submodule because upstream's GitHub repository is offline.
- **A converter** (`tools/convert.py --model ...`) that fixes packaging faults in the published exports
  that keep them from fitting a browser.
- **A small decode engine** (`src/engine.mjs`): cache carried across turns, Qwen3.5's hybrid linear
  attention, KV trimming with RoPE re-rotation, sampling with the model cards' settings, a thinking mode.
- **A workbench**, a local web app to load a converted model and chat, with the WASM heap plotted per token.
- **Correctness gates**: every model is checked token by token against native onnxruntime before it is
  listed, and long conversations are checked for heap growth.

## Results

| Model | Weights | Runtime | Decode | Prefill | Agreement with native ORT |
|---|---|---|---|---|---|
| **Qwen3.5 0.8B** | 0.52 GiB | WASM | 27.0 tok/s | 107 tok/s | 114/114 |
| Qwen3 1.7B | 1.20 GiB | WASM | 12.0 tok/s | 33 tok/s | 83/84 (one near-tie) |
| Qwen2.5 1.5B Instruct | 1.07 GiB | WASM / WebGPU | 18.6 / 25.5 tok/s | 48 tok/s | 32/32 vs an exact fp32 reference |
| Qwen2.5 Coder 3B Instruct | 2.14 GB | WASM / WebGPU | 11.4 / 22.5 tok/s | | |
| Qwen3.5 2B † | 1.24 GiB | WASM | 12.8 tok/s | 42 tok/s | 88/88 |
| Qwen3.5 4B † | 2.66 GiB | WASM | 4.2 tok/s | 10.6 tok/s | 94/94 |
| Qwen3.5 9B † | 5.41 GiB | WASM, 64-bit heap | 2.2 tok/s | 5.1 tok/s | 99/99 |

† Measured on the same kernel and engine, using conversion passes and a 64-bit (memory64) runtime that are
not published in this repository. See "What is not in this repository" below.

Measured on an Apple M1 Pro (8 cores, 16 GB) in Chromium 153, 6 threads, greedy decoding. Decode is
measured over 128 tokens after a 440-token prompt, and prefill over that prompt (`bench/check_ref_browser.py
--speed`). Each figure is the best of two or more isolated runs; FINDINGS.md section 9 lists every run. The
Coder 3B row and the WebGPU figures are older measurements made in Node and on WebGPU, at short context.
Agreement is top-1 over every token of a 4-turn conversation recorded from native onnxruntime on the
original export (`bench/native_ref.py`). The fourth turn asks for two facts planted in the first, so a
broken cache shows up as a collapsed turn rather than one wrong token.

The same converted files also run on **WebGPU** with the same agreement: Qwen3.5 0.8B at 34.6 tok/s and
Qwen3 1.7B at 29.1 tok/s. The CPU path is this project's focus because it runs everywhere, including
machines whose GPU or browser lacks WebGPU.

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
offers the model card's sampling settings or greedy decoding, a thinking mode for Qwen3 and Qwen3.5,
**Verify output** (checks the first turn against the native reference), and a heap ribbon that should stay
flat across turns.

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
  quantized GEMM for every CPU family except WebAssembly. FINDINGS.md section 5.
- **The converter** fixes packaging problems in the published exports: Qwen2.5's fp32 embedding, which
  onnxruntime also constant-folds into a second copy, becomes one shared 8-bit tensor for the embedding
  and the lm_head. FINDINGS.md sections 1-2.
- **Qwen3.5 is a hybrid.** Three of every four layers are Gated DeltaNet linear attention, carrying a
  fixed-size state instead of a growing KV cache. The engine reads that layout from the session. The same
  fixed state is why a Qwen3.5 conversation cannot be trimmed, only cleared, while the attention-only
  models support `trimKV()` with RoPE re-rotation (FINDINGS.md 6b).

## Rebuilding the runtime

```sh
git submodule update --init third_party/onnxruntime/src   # onnxruntime v1.30.0 source, ~250 MB, once
custom/build_ort_wasm.sh custom                           # ~20 min on an 8-core M1 Pro -> vendor/ort-custom/
```

`github.com/microsoft/onnxruntime` has returned 404 since about 2026-11-18, so the source is a submodule of
an unmodified mirror. The build script patches a copy of it, never the submodule, and refuses any source
whose trees are not v1.30.0's. See [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md).

## What is not in this repository

Some of the work behind the results above is kept out of this repository:

- the conversion passes for the Qwen3.5 2B and 4B vision-language exports and the fp16 Qwen3.5 9B export;
- the 64-bit (memory64) onnxruntime-web runtime that the 9B needs;
- an MLAS-dispatch variant of the kernel (measured slower; FINDINGS.md 5b);
- later work on decode speed at long context.

The results are reported here as measured. Everything needed to reproduce the published rows (Qwen3.5 0.8B,
Qwen3 1.7B, Qwen2.5 1.5B and Coder 3B) is included.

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
`tools/package.sh` bundles. This project is not affiliated with Microsoft or Alibaba Cloud.

No model weights are included; the converter downloads them from Hugging Face. Qwen3.5, Qwen3 and
Qwen2.5 1.5B are Apache 2.0. **Qwen2.5 Coder 3B is under Qwen's own licence**, which is not Apache;
read it before using that model.

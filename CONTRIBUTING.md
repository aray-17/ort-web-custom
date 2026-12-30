# Contributing

This repository is a research prototype and it is developed here. Issues and pull requests are both
welcome: bug reports, questions, results on hardware this has never run on, a model family it does not
yet handle, a RoPE schedule it refuses. Forks are welcome too, under the licence.

One house rule, and it is the only unusual one: **a claim about speed or correctness arrives with the
command that reproduces it.** Every number in the README has a tool next to it for that reason, and
[docs/FINDINGS.md](docs/FINDINGS.md) carries the evidence behind each one. A patch that makes something
faster is welcome; a patch that makes something faster *and* says which gate proves it did not change the
answers is mergeable.

## Setting up

Node 22 and Python 3.12 are what CI uses. You do not need to build onnxruntime to work on most of this:
`vendor/ort-custom/` is committed, so the engine, the converter, the workbench and every gate below run
against the prebuilt runtime.

```sh
git clone --recurse-submodules https://github.com/aray-17/ort-web-custom
cd ort-web-custom
npm install                                      # onnxruntime-web 1.30.0, @huggingface/tokenizers
pip install onnx numpy                           # what CI installs; enough for the converter and the gates
python3 tools/convert.py --model gemma-3-270m    # the smallest model, ~290 MB converted
node bench/kv_trim.mjs model-gemma-3-270m --rotation
python3 serve.py                                 # then open http://localhost:8765/workbench/
```

The submodule is only needed to rebuild the runtime; `--recurse-submodules` is cheap to skip if you are
not touching `custom/`. Two optional extras, both only for benches that are not in the default path:
`pip install playwright psutil 'tokenizers<1'` and `playwright install chromium` for the browser-driven checks
(`bench/check_ref_browser.py`, `bench/headless.py`) and the heap-reliability runs (`bench/reliability.py`).

Models are never committed and never redistributed &mdash; `.gitignore` enforces it. `tools/convert.py
--list` shows every preset; the smallest is Gemma 3 270M and the largest needs 2.2 GB of RAM in the
browser, so start small.

## Sending a pull request

`main` is protected: every change reaches it through a pull request whose `kernel-test` and `reference`
checks have passed on an up-to-date branch. Only the maintainer can merge, so opening a pull request is
all a contributor needs to do.

1. Branch off `main`.
2. Run the gates your change touches, from the table below. They are cheap, and they are the review:
   a green gate is a much better argument than a description of why the change should work.
3. Open the PR. `kernel` and `reference` run on pull requests, including from forks, so CI will repeat the
   two cheapest gates for you &mdash; but not the ones that need a model or a browser, which is why step 2
   is yours.
4. Say what you measured and on what. "20.8 tok/s on an M1 Pro at 6 threads" is useful; "faster" is not,
   because nobody can tell later whether it still is.

Two things that will be asked of a change, so they are worth knowing before you write it. If it touches
the kernel or the engine's numerics, the agreement gate has to still pass &mdash; this project's central
claim is that the custom kernel does not change the output distribution, and that claim is only as good as
the gate behind it. And if it adds a RoPE schedule, run `--negative` first: a rotation check that cannot
discriminate passes exactly as happily as a correct one.

New to the codebase and looking for somewhere to start: the README's
[Extending it](README.md#extending-it) names the three seams and what each costs, and two RoPE schedules
(YaRN, partial rotary) are unimplemented and would each unblock a real model &mdash; Aion and LFM3.

## The gates

Every change has to keep these passing. They are cheap; run the ones your change touches.

| Change touches | Run | Passes when |
|---|---|---|
| `src/engine.mjs` sampling | `node bench/sampler_test.mjs` | prints `sampler ok` |
| engine, converter, a model | `THREADS=6 node bench/check_ref.mjs model-qwen3.5-0.8b refs/qwen3.5-0.8b.json` | `PASS`: the chat format reproduces the reference's prompts, and top-1 agreement with native onnxruntime is >= 0.95 overall and >= 0.8 in every later turn |
| KV trimming, RoPE | `node bench/kv_trim.mjs <model> --rotation` | `ok`: re-rotated layer-0 keys match a fresh prefill, or `n/a` with the reason the model cannot be trimmed |
| a RoPE schedule in `ropeTables()` | `node bench/kv_trim.mjs <model> --negative`, then `--rotation` | the negative run FAILS the check (proving it discriminates), then the real run passes |
| KV trimming, every model | `bench/kv_trim_all.sh > bench/kv_trim.jsonl` | six models trim and three refuse, each with the same reason as before |
| `src/engine.mjs` exports or signatures | `bench/types_check.sh` | `types_check: ok`: the declarations match the live module, compile under `--strict`, and still reject every deliberate misuse |
| the kernel (`custom/`) | `python3 bench/make_tiny_nbits.py && WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active`, then the check_ref line | `ACTIVE`, then `PASS` |
| the workbench | `python3 bench/check_ref_browser.py <model> <ref> --ep wasm` and a manual chat | `PASS`, and the heap ribbon stays flat |
| long conversations | `python3 bench/reliability.py --ep wasm --turns 16 --reset-each-turn` | no sustained heap growth |

`bench/check_ref.mjs` replays a 4-turn conversation recorded from native onnxruntime on the **original**
export (`bench/native_ref.py`). Turn 1 plants two facts and turn 4 asks for them back, so a cache that does
not survive a turn boundary collapses a whole turn rather than flipping one token. For a new model, record a
reference first:

```sh
python3 bench/native_ref.py --src cache/<model>/model_q4.onnx --tok model-<name> --out refs/<name>.json
```

Adding a model, in order:

1. A preset in `tools/convert.py` (repo, files, cache, out, mode). Inspect the export first: an fp32
   embedding means `tie8` or `embed-only`, fp16 activations mean `fp32`, anything already 4-bit is `keep`.
2. If the tokenizer's special tokens are a new family, a branch in `chatFormat()` (`src/engine.mjs`) and the
   same one in `chat_format()` (`bench/native_ref.py`), written from the model's `chat_template`.
3. `bench/native_ref.py`. With `pip install jinja2` it renders the model's own template and stops if the
   hand-written format differs. Add `--exact` if the export's MatMulNBits carry `accuracy_level=4` and the
   comparison is noisy (FINDINGS.md section 9).
4. `bench/check_ref.mjs`, `bench/kv_trim.mjs --rotation`, then `bench/check_ref_browser.py --speed`.
5. A workbench entry and a README row, with the measured numbers.

The CI workflow `reference` runs the sampler checks and the Qwen3.5 0.8B agreement check on every change
to the engine, converter, references or runtimes; `kernel` runs the standalone kernel test and checks
that the ORT patches still apply.

## Rebuilding the runtimes

`vendor/` holds prebuilt runtimes, so most changes never need this. When the kernel or the ORT patch
changes:

```sh
git submodule update --init third_party/onnxruntime/src   # the onnxruntime v1.30.0 source, once
custom/build_ort_wasm.sh custom                # ~20 min at --parallel 6 on an 8-core M1 Pro, 16 GB
python3 bench/make_tiny_nbits.py && WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active   # must print ACTIVE
```

**The onnxruntime source.** The source is the submodule `third_party/onnxruntime/src`, which points at
upstream `microsoft/onnxruntime` at tag `v1.30.0`. The build script clones it, patches the
copy, and refuses to build unless the `onnxruntime/` tree is v1.30.0's. `ORT_REPO` points it at any other
clone; in CI, set the repository variable `ORT_REPO`. The npm package
`onnxruntime-web@1.30.0` and the PyPI wheels are unaffected, so nothing but a rebuild needs the source.
Details: [docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md).

Two traps make a stock run look like a successful custom one:

- Each npm bundle loads a differently named `.wasm`. Only `ort.wasm.min.mjs` (and `ort.node.min.mjs`)
  request the un-suffixed `ort-wasm-simd-threaded.wasm` this repo builds. The CPU EP runs fine inside the
  JSPI artifact, so EP `wasm` under the default JSPI bundle silently executes stock kernels. The worker
  refuses that combination.
- ORT's WASM logs to the process file descriptors, not through `console`, so the kernel's activation line
  cannot be caught by hooking `console.warn` in Node. `bench/kernel_active.mjs` forks for that reason.

## Gotchas learned the hard way

- A browser will not fetch a single ~2 GB file. `tools/convert.py` shards anything over 1.9 GB.
- Fetch weights with `arrayBuffer()`, not as Blobs: Blobs accumulate against a storage quota, and 2.14 GB
  of them failed on the *third and smallest* shard.
- Node's `readFileSync` caps at 2 GiB; onnxruntime-web streams external data when handed a path instead.
- A `Reshape` of a shared initializer is not free: ORT constant-folds it into a full second copy at
  session creation.
- `MatMulNBits` PrePack rejects a B initializer whose shape is not `[N, K/block, blob]`, even though the
  kernel only reads the bytes.
- Each session owns its weights. Call `engine.dispose()`; three live 1.5B sessions throw `std::bad_alloc`
  in a 4 GiB heap.
- A `WebAssembly.Memory` only grows. The heap figure is a high-water mark; test for leaks with context held
  constant (`bench/reliability.py --reset-each-turn`).
- A worker can initialise one WASM runtime. Switching between the WASM and WebGPU runtimes needs a page
  reload; the worker says so instead of silently keeping the first.
- `build.py` installs emsdk from ORT's own submodule and ignores `$EMSDK`. ccache does nothing without
  `--use_cache`. A truncated emsdk download loops on "Damaged tar archive": delete `downloads/` and
  `upstream/` and retry.
- macOS has no `sha256sum` and ships bash 3.2, where `"${arr[@]}"` on an empty array trips `set -u`.
- The original Qwen2.5 1.5B export OOMs native ORT in 4 GB. `tools/verify.py` builds its reference through
  `np.memmap`; do not simplify it into `onnx.load`.

## Versions

`onnxruntime-web` 1.30.0, `@huggingface/tokenizers` 0.2.0, Python `onnxruntime` 1.30.0, onnx 1.23.0,
Node 22.23.3, emsdk 4.0.23 (ORT v1.30.0's pinned default), CMake 4.4.3, Ninja 1.13.2, Playwright Chromium
153. Built and measured on macOS 26.6, Apple M1 Pro, 16 GB.

## Style

Comments say *why*, with the measurement that justified a choice, because most of the code here exists to
work around something non-obvious. Numbers in docs come from a command someone can rerun; say which.

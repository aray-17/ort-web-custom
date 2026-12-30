# Contributing

Issues and pull requests are welcome: bug reports, questions, results on other hardware, a new model family, a RoPE
schedule the engine does not support yet.

**A claim about speed or correctness needs the command that reproduces it.** A change that makes something faster
should also say which check shows that the answers did not change. [docs/FINDINGS.md](docs/FINDINGS.md) holds the
evidence behind the numbers in the README.

## Setting up

CI uses Node 22 and Python 3.12. `vendor/ort-custom/` is committed, so you can work on the engine, the converter and
the workbench without building onnxruntime.

```sh
git clone https://github.com/aray-17/ort-web-custom
cd ort-web-custom
npm install                                      # onnxruntime-web 1.30.0, @huggingface/tokenizers
python3 -m venv .venv && . .venv/bin/activate
pip install onnx numpy                           # enough for the converter and most checks
python3 tools/convert.py --model gemma-3-270m    # the smallest model, ~290 MB converted
node bench/kv_trim.mjs model-gemma-3-270m --rotation
python3 serve.py                                 # then open http://localhost:8765/workbench/
```

The browser checks (`bench/check_ref_browser.py`, `bench/headless.py`) and the heap test (`bench/reliability.py`) also
need `pip install playwright psutil 'tokenizers<1'` and `playwright install chromium`.

Do not commit model weights; `.gitignore` blocks them. The largest preset needs 2.2 GB of RAM in the browser, so
start with a small one.

## Sending a pull request

`main` is protected. Every change goes through a pull request whose `kernel-test` and `reference` checks have passed on
an up-to-date branch, and only the maintainer can merge.

1. Branch off `main`.
2. Run the checks your change touches, from the table below. CI repeats the kernel test and the agreement check on two
   small models. It does not run the browser checks or the other models.
3. Open the pull request, and say what you measured and on what: "20.8 tok/s on an M1 Pro at 6 threads", not "faster".

Good places to start are in the README under [Extending it](README.md#extending-it). YaRN and partial rotary are not
implemented; adding them would let Aion and LFM3 trim their caches.

## The checks

| Change touches | Run | Passes when |
|---|---|---|
| `src/engine.mjs` sampling | `node bench/sampler_test.mjs` | prints `sampler ok` |
| engine, converter, a model | `THREADS=6 node bench/check_ref.mjs model-qwen3.5-0.8b refs/qwen3.5-0.8b.json` | `PASS`: the chat format reproduces the reference's prompts, and top-1 agreement with native onnxruntime is >= 0.95 overall and >= 0.8 in every later turn |
| KV trimming, RoPE | `node bench/kv_trim.mjs <model> --rotation` | `ok`: re-rotated layer-0 keys match a fresh prefill, or `n/a` with the reason the model cannot be trimmed |
| a RoPE schedule in `ropeTables()` | `node bench/kv_trim.mjs <model> --negative`, then `--rotation` | the negative run fails the check, which shows the check works, then the real run passes |
| KV trimming, every model | `bench/kv_trim_all.sh > bench/kv_trim.jsonl` | six models trim and three refuse, each with the same reason as before |
| `src/engine.mjs` exports or signatures | `bench/types_check.sh` | `types_check: ok`: the declarations match the live module, compile under `--strict`, and still reject every deliberate misuse |
| the kernel (`custom/`) | `python3 bench/make_tiny_nbits.py && WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active`, then the check_ref line | `ACTIVE`, then `PASS` |
| the workbench | `python3 bench/check_ref_browser.py <model> <ref> --ep wasm` and a manual chat | `PASS`, and the heap ribbon stays flat |
| long conversations | `python3 bench/reliability.py --ep wasm --turns 16 --reset-each-turn` | no sustained heap growth |

`bench/check_ref.mjs` replays a four-turn conversation recorded from native onnxruntime on the original export
(`bench/native_ref.py`). Turn 1 gives two facts and turn 4 asks for them, so a cache that does not survive a turn
boundary fails a whole turn.

## Adding a model

1. Add a preset in `tools/convert.py` (repo, files, cache, out, mode). Inspect the export first: an fp32 embedding means
   `tie8` or `embed-only`, fp16 activations mean `fp32`, and an export that is already 4-bit is `keep`.
2. If the tokenizer's special tokens belong to a new family, add a branch in `chatFormat()` (`src/engine.mjs`) and the
   same one in `chat_format()` (`bench/native_ref.py`), written from the model's `chat_template`.
3. Record a reference:

   ```sh
   python3 bench/native_ref.py --src cache/<model>/model_q4.onnx --tok model-<name> --out refs/<name>.json
   ```

   With `pip install jinja2` it also renders the model's own template and stops if the hand-written format differs. Add
   `--exact` if the export's MatMulNBits carry `accuracy_level=4` and the comparison is noisy (FINDINGS.md section 9).
4. Run `bench/check_ref.mjs`, `bench/kv_trim.mjs --rotation`, then `bench/check_ref_browser.py --speed`.
5. Add a workbench entry and a README row with the measured numbers.

## Rebuilding the runtime

Needed only when the kernel or the onnxruntime patch changes:

```sh
git submodule update --init third_party/onnxruntime/src   # the onnxruntime v1.30.0 source, once
custom/build_ort_wasm.sh custom                # ~20 min at --parallel 6 on an 8-core M1 Pro, 16 GB
python3 bench/make_tiny_nbits.py && WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active   # must print ACTIVE
```

[docs/CUSTOM_BUILD.md](docs/CUSTOM_BUILD.md) has the details, including how to use another copy of the source.

## Known pitfalls

Running the stock kernel by accident:

- Each npm bundle loads a differently named `.wasm`. Only `ort.wasm.min.mjs` and `ort.node.min.mjs` load the
  `ort-wasm-simd-threaded.wasm` this repo builds. The CPU EP also runs under the JSPI bundle, with stock kernels and no
  error. The workbench worker refuses that combination.
- ORT's WASM logs to the process file descriptors, not through `console`, so hooking `console.warn` in Node does not
  catch the kernel's activation line. `bench/kernel_active.mjs` runs a child process for that reason.

Loading weights:

- A browser will not fetch a single ~2 GB file. `tools/convert.py` shards anything over 1.9 GB.
- Fetch weights with `arrayBuffer()`, not as Blobs. Blobs count against a storage quota, and 2.14 GB of them failed on
  the third and smallest shard.
- Node's `readFileSync` stops at 2 GiB. onnxruntime-web streams external data when given a path instead.

Memory:

- Each session owns its weights. Call `engine.dispose()`; three live 1.5B sessions throw `std::bad_alloc` in a 4 GiB
  heap.
- A `WebAssembly.Memory` only grows, so the heap figure is a high-water mark. Test for leaks with the context held
  constant (`bench/reliability.py --reset-each-turn`).
- A worker can initialise one WASM runtime. Switching between the WASM and WebGPU runtimes needs a page reload.
- The original Qwen2.5 1.5B export runs native ORT out of memory in 4 GB. `tools/verify.py` builds its reference through
  `np.memmap` for that reason; do not simplify it to `onnx.load`.

onnxruntime:

- ORT constant-folds a `Reshape` of a shared initializer into a full second copy at session creation.
- `MatMulNBits` PrePack rejects a B initializer whose shape is not `[N, K/block, blob]`, even though the kernel only
  reads the bytes.

Building:

- `build.py` installs emsdk from ORT's own submodule and ignores `$EMSDK`. ccache does nothing without `--use_cache`. A
  truncated emsdk download loops on "Damaged tar archive"; delete `downloads/` and `upstream/` and retry.
- macOS has no `sha256sum` and ships bash 3.2, where `"${arr[@]}"` on an empty array trips `set -u`.

## Versions

`onnxruntime-web` 1.30.0, `@huggingface/tokenizers` 0.2.0, Python `onnxruntime` 1.30.0, onnx 1.23.0,
Node 22.23.3, emsdk 4.0.23 (ORT v1.30.0's pinned default), CMake 4.4.3, Ninja 1.13.2, Playwright Chromium
153. Built and measured on macOS 26.6, Apple M1 Pro, 16 GB.

## Style

Comments explain why the code is the way it is, with the measurement behind the choice where there is one. Numbers in
docs come from a command someone can rerun; name the command.

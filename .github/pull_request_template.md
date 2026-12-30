<!-- Keep this short. The gates are the review; this is just so the next reader knows what you ran. -->

## What this changes

## What you ran

Tick the gates your change touches (`CONTRIBUTING.md` has the commands, and what each one proves):

- [ ] `node bench/sampler_test.mjs` — sampling
- [ ] `node bench/check_ref.mjs <model> refs/<model>.json` — engine, converter, chat format, agreement with native onnxruntime
- [ ] `node bench/kv_trim.mjs <model> --rotation` — KV trimming and RoPE (add `--negative` first if you added a schedule)
- [ ] `bench/types_check.sh` — `src/engine.mjs` exports or signatures
- [ ] `python3 bench/make_tiny_nbits.py && WASM_DIR=vendor/ort-custom node bench/kernel_active.mjs --expect-active` — the kernel
- [ ] Not applicable — docs only

## What you measured, and on what

<!-- Only if this touches speed or memory. Name the hardware and the thread count: "20.8 tok/s, M1 Pro,
     6 threads" can be checked later; "faster" cannot. Delete this section if it does not apply. -->

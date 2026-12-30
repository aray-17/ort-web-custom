# Does the runtime change the answers?

Two checks compare this runtime with native onnxruntime:

1. **Token agreement.** `bench/check_ref.mjs` feeds the model a four-turn conversation recorded from native
   onnxruntime and scores top-1 agreement at every generated position. Per-model figures are in the
   [Results table](../README.md#results).
2. **Benchmark answers.** `bench/evals_check.mjs` runs benchmark prompts through the WASM runtime and counts how
   many answers match native onnxruntime's. The benchmarks are only a source of varied prompts: the comparison is
   between runtimes, not models.

## The kernel (measured 2026-12-29)

Gemma 3 1B through the custom kernel, 40 multiple-choice items per task and 10 generated answers per task, against the
native answers in `refs/evals/gemma-3-1b.json`:

| Task | Agreement with native |
|---|---|
| MMLU (multiple choice) | 40/40 |
| ARC-Challenge (multiple choice) | 40/40 |
| GSM8K (generated) | 10/10 |
| SQuAD (generated) | 10/10 |
| **Total** | **100/100** |

Unmodified onnxruntime-web gives the same 80 multiple-choice answers.

Exports that set `accuracy_level=4` (Llama 3.2, LFM3, Aion) can differ on near-ties. Native onnxruntime then quantizes
activations to int8 on the CPU, while the WASM path keeps fp32 (FINDINGS.md section 9). Gemma 3's export does not set it.

To reproduce:

```sh
pip install onnxruntime==1.30.0 'tokenizers<1'
python bench/evals.py --model model-gemma-3-1b --slice 40 --out cache/evals/slice-gemma-3-1b.json
WASM_DIR=vendor/ort-custom THREADS=6 node bench/evals_check.mjs model-gemma-3-1b \
  cache/evals/slice-gemma-3-1b.json refs/evals/gemma-3-1b.json --gen 10
```

For the stock side, first make sure `node_modules` holds the npm files. `custom/install.sh` copies the custom runtime
over them; `custom/install.sh status` shows which is installed and `custom/install.sh restore` undoes it.

## The conversion (measured 2026-12-09)

`bench/native_ref.py` records its reference from the original, unconverted export, so the agreement figures cover the
conversion and the kernel together. Each miss prints the logit margin by which the reference's token lost:

```
Qwen3 1.7B  (tie8, lossy)     83/84   miss in a haiku: " broken" over " beneath", margin 0.029
LFM3 1.7B   (keep, lossless)  133/135 " and" over " I" margin 0.361; " soft" over " to" margin 0.023
```

All three misses are at open-ended positions, in a haiku or an opening greeting. Turn 4 asks for two facts given in
turn 1, and both models reproduce it exactly (16/16 and 30/30).

These checks cover a few hundred positions per model. They would show a systematic fault, but they do not rule out an
occasional different token on a near-tie.

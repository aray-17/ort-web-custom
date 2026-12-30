# Does the runtime change the answers?

A performance claim is only worth as much as the evidence that it did not cost accuracy. Two checks, both
against native onnxruntime:

1. **Token agreement.** `bench/check_ref.mjs` teacher-forces a four-turn conversation recorded from native
   onnxruntime and scores top-1 agreement at every generated position. Per-model figures are in the
   [Results table](../README.md#results).
2. **Benchmark answers.** `bench/evals_check.mjs` replays benchmark prompts through the WASM runtime and
   counts how many answers match the ones native onnxruntime gave. The benchmarks are used only as a source
   of varied prompts: what is compared is the runtime, not the model.

## Does the custom kernel change the answers? (measured 2026-12-09)

`bench/evals_check.mjs` on Gemma 3 1B, 40 items per task, against the native scores in
`refs/evals/gemma-3-1b.json`. To reproduce:

```sh
pip install onnxruntime==1.30.0 'tokenizers<1'
python bench/evals.py --model model-gemma-3-1b --slice 40 --out cache/evals/slice-gemma-3-1b.json
WASM_DIR=vendor/ort-custom THREADS=6 node bench/evals_check.mjs model-gemma-3-1b \
  cache/evals/slice-gemma-3-1b.json refs/evals/gemma-3-1b.json --gen 10
```

```
gemma-3-1b: mmlu 23/40, arc 32/40, gsm8k 10/10, squad 10/10; 75/100 answers match native onnxruntime
```

Generated answers agree perfectly; multiple choice does not. To find out whether the custom kernel was
responsible, the same 10-item-per-task slice was replayed through the custom kernel and through unmodified
onnxruntime-web:

| Runtime | MMLU | ARC | Total | Wall clock |
|---|---|---|---|---|
| Custom kernel (`vendor/ort-custom`) | 3/10 | 9/10 | 12/20 | 34 s |
| Stock onnxruntime-web (npm original) | 3/10 | 9/10 | 12/20 | 43 s |

Identical: the same eight items differ, with the same letters chosen. The custom kernel reproduces stock
exactly, so the browser-against-native gap is a property of onnxruntime-web on WASM, not of this kernel.

The gap itself tracks the model's confidence. Generated answers (GSM8K, SQuAD) agree 20/20 because the next
token wins by a wide margin. Multiple choice on a small model is often decided by nearly tied option logits,
so the last decimal picks the letter; native Python quantizes activations to int8 on the CPU EP where the
WASM path keeps fp32.

**A trap when reproducing this.** `custom/install.sh` copies the custom artifact over `node_modules`, so
"stock" is only stock if that script has not been run, or has been undone. The first attempt at the
comparison above was invalid for exactly this reason: both runs loaded the custom artifact and returned
byte-identical results in identical time. Check with `custom/install.sh status` and undo with
`custom/install.sh restore`. The workbench detects the same mistake by cross-checking the kernel's
activation log line against the selected kernel.

## Did the conversion cost anything? (measured 2026-12-09)

`bench/native_ref.py` records its reference from the **original, unconverted** export, so the agreement
scored by `bench/check_ref.mjs` covers the conversion and the kernel together rather than the kernel alone.
Each miss prints the logit margin by which the reference's token lost:

```
Qwen3 1.7B  (tie8, lossy)     83/84   miss in a haiku: " broken" over " beneath", margin 0.029
LFM3 1.7B   (keep, lossless)  133/135 " and" over " I" margin 0.361; " soft" over " to" margin 0.023
```

The lossy conversion disagrees less often than the lossless one. The misses track how open-ended the
position is -- a haiku, an opening greeting -- not whether the embedding was requantized. Turn 4 of the
reference asks for two facts planted in turn 1, and both models reproduce it exactly (16/16 and 30/30), so
recall through a requantized embedding is intact.

Limit: this is a few hundred positions per model. It demonstrates that nothing is systematically broken,
not that no near-tie anywhere ever flips.

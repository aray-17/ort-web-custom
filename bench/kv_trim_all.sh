#!/bin/bash
# Does KV-cache trimming hold up on every converted model, or only on the one it was written against?
#
#   bench/kv_trim_all.sh [--rotation] > bench/kv_trim.jsonl
#
# The mechanism is model-specific in exactly one place -- the RoPE frequencies the retained keys are
# re-rotated by -- so the check that matters per model is `rotation`: prefill, trim, and compare layer-0
# keys against a fresh prefill of the kept tokens. A wrong frequency does not throw, it quietly scrambles
# every key, so this is the gate. --rotation runs only that, which is one session load per model instead
# of four and is what you want in CI.
#
# Models that refuse to trim are a result, not a skip: a model moving between refused and trimmable, or
# keeping its status while changing its reason, is a regression worth seeing. THREADS defaults to 6.
set -u
cd "$(dirname "$0")/.."
ROT=${1:-}
for dir in model model-*/; do
  dir=${dir%/}
  [ -f "$dir/model.onnx" ] && [ -f "$dir/config.json" ] || continue
  out=$(THREADS=${THREADS:-6} node bench/kv_trim.mjs "$dir" $ROT 2>&1)
  line=$(printf '%s' "$out" | grep '^RESULT ' | head -1 | cut -d' ' -f2-)
  if [ -n "$line" ]; then printf '%s\n' "$line"
  else printf '{"model":"%s","error":true,"last":"%s"}\n' "$dir" "$(printf '%s' "$out" | tail -1 | tr -d '"\\')"; fi
done

"""Multi-turn greedy reference from native onnxruntime, for any Qwen export this repo runs.

Plays a short conversation through the *original* export with the CPU EP, feeding tokens in exactly the
chunks src/engine.mjs's chatTurn uses (prompt in one call, one call per generated token, then the
turn-close [last, <|im_end|>?, "\\n"] in one call), and records the whole token stream. bench/check_ref.mjs
then teacher-forces the converted model through that stream in the browser runtime and scores top-1
agreement at every position the reference generated.

The conversation plants two facts in turn 1 and asks for them back in the last turn, so anything wrong
with how cache state crosses a turn boundary -- KV for attention layers, conv + recurrent state for
Qwen3.5's linear-attention layers -- shows up as agreement collapsing after turn 1, not as one bad token.

For an export split into embed_tokens and a decoder that takes inputs_embeds, pass --embed as well: the
reference then runs the original two graphs.

Usage:
  python bench/native_ref.py --src cache/qwen3-1.7b/model_q4.onnx  --tok model-qwen3-1.7b  --out refs/qwen3-1.7b.json
  python bench/native_ref.py --src cache/qwen35-0.8b/model_q4.onnx --tok model-qwen3.5-0.8b --out refs/qwen3.5-0.8b.json
"""
import argparse, json, re, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

TURNS = [
    "My name is Priya and my favourite number is 17. Reply with one short sentence.",
    "Explain in two sentences why the sky is blue.",
    "Write a haiku about the sea.",
    "What is my name, and what is my favourite number?",
]
QWEN25_SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="original export (the unconverted model_q4.onnx)")
    ap.add_argument("--tok", required=True, help="directory holding tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", default=None, help="embed_tokens graph, for a decoder that takes inputs_embeds")
    ap.add_argument("--max-new", type=int, default=40)
    a = ap.parse_args()

    tok = Tokenizer.from_file(f"{a.tok}/tokenizer.json")
    tid = lambda s: tok.token_to_id(s)
    IM_END, EOT, THINK = tid("<|im_end|>"), tid("<|endoftext|>"), tid("<think>")
    EOS = {t for t in (IM_END, EOT) if t is not None}
    # Same template choices as the engine's defaults: Qwen2.5 gets its default system prompt; Qwen3 and
    # Qwen3.5 get none, with thinking off (an empty <think></think> block after the assistant header).
    sys_prompt = f"<|im_start|>system\n{QWEN25_SYS}<|im_end|>\n" if THINK is None else ""
    assistant = "<|im_start|>assistant\n" + ("" if THINK is None else "<think>\n\n</think>\n\n")
    nl = tok.encode("\n", add_special_tokens=False).ids

    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(a.src, so, providers=["CPUExecutionProvider"])
    ins = {i.name: i for i in sess.get_inputs()}
    embed = ort.InferenceSession(a.embed, so, providers=["CPUExecutionProvider"]) if a.embed else None
    if ("inputs_embeds" in ins) != bool(embed):
        raise SystemExit("a decoder that takes inputs_embeds needs --embed, and only such a decoder")
    mrope = "position_ids" in ins and len(ins["position_ids"].shape) == 3
    states = [n for n in ins if n.startswith("past_")]
    present = {n: re.sub(r"^past_", "present_", n.replace("past_key_values.", "present.")) for n in states}
    np_t = {"tensor(float)": np.float32, "tensor(float16)": np.float16}

    def initial(n):
        shp = [1 if i == 0 else (0 if not isinstance(d, int) else d) for i, d in enumerate(ins[n].shape)]
        return np.zeros(shp, np_t[ins[n].type])

    past = {n: initial(n) for n in states}
    cache_len = 0

    def feed(ids):
        nonlocal past, cache_len
        n = len(ids)
        f = {"attention_mask": np.ones((1, cache_len + n), np.int64), **past}
        if embed:
            f["inputs_embeds"] = embed.run(None, {"input_ids": np.array([ids], np.int64)})[0]
        else:
            f["input_ids"] = np.array([ids], np.int64)
        if "position_ids" in ins:
            pos = np.arange(cache_len, cache_len + n, dtype=np.int64)[None]
            # Text tokens sit at the same position on all three mRoPE axes (temporal, height, width).
            f["position_ids"] = np.broadcast_to(pos, (3, 1, n)).copy() if mrope else pos
        if "num_logits_to_keep" in ins:
            f["num_logits_to_keep"] = np.array(1, np.int64)
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, f)))
        past = {s: outs[present[s]] for s in states}
        cache_len += n
        return int(np.argmax(outs["logits"][0, -1]))

    S, chunks, scored, turns = [], [], [], []
    t0 = time.time()
    for k, user in enumerate(TURNS):
        ids = tok.encode((sys_prompt if k == 0 else "") + f"<|im_start|>user\n{user}<|im_end|>\n" + assistant,
                         add_special_tokens=False).ids
        pred = feed(ids); S += ids; chunks.append(len(ids))
        gen = []
        for i in range(a.max_new):
            t = pred; scored.append(len(S)); gen.append(t)
            if t in EOS or i == a.max_new - 1:
                break
            pred = feed([t]); S.append(t); chunks.append(1)
        close = [gen[-1]] + ([] if gen[-1] in EOS else [IM_END]) + nl
        feed(close); S += close; chunks.append(len(close))
        text = tok.decode([t for t in gen if t not in EOS])
        turns.append({"user": user, "generated": gen, "text": text})
        print(f"turn {k + 1}: +{len(gen)}  {text!r}")
    print(f"{len(S)} tokens, {len(scored)} scored positions, {time.time() - t0:.1f}s")

    json.dump({"note": "native onnxruntime CPU EP, greedy, on the unmodified export; see bench/native_ref.py",
               "src": a.src, "embed": a.embed, "ort": ort.__version__, "tokens": S, "chunks": chunks, "scored": scored,
               "turns": turns}, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

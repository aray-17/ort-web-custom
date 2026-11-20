"""Multi-turn greedy reference from native onnxruntime, for any export this repo runs.

Plays a short conversation through the *original* export with the CPU EP, feeding tokens in exactly the
chunks src/engine.mjs's chatTurn uses (prompt in one call, one call per generated token, then the
turn close [last, end-of-turn?, text after it] in one call), and records the whole token stream. bench/check_ref.mjs
then teacher-forces the converted model through that stream in the browser runtime and scores top-1
agreement at every position the reference generated.

The conversation plants two facts in turn 1 and asks for them back in the last turn, so anything wrong
with how cache state crosses a turn boundary -- KV for attention layers, conv + recurrent state for
Qwen3.5's linear-attention layers -- shows up as agreement collapsing after turn 1, not as one bad token.

The prompts follow the same per-family chat formats as chatFormat() in src/engine.mjs (Qwen, LFM3,
Llama 3, Gemma 3, Aion). When jinja2 is installed and the model directory has the model's chat template
(chat_template.jinja, or chat_template in tokenizer_config.json), the conversation is also rendered with
that template and compared, so a hand-written format that drifts from the model's own is caught here;
bench/check_ref.mjs then checks the engine against the token stream recorded below.

Templates that print a date (Llama 3.2, Aion) get --date, which is recorded so the check can reproduce it.

For an export split into embed_tokens and a decoder that takes inputs_embeds, pass --embed as well: the
reference then runs the original two graphs.

--exact clears MatMulNBits' accuracy_level before the run. accuracy_level=4 lets native CPU quantize
activations to int8, which the WASM kernel never does; for most exports the difference only flips
near-ties, but for one whose original computes in fp16 (Aion) the reference is taken from the fp32-widened
graph with fp32 math, and that is the only like-for-like comparison (docs/FINDINGS.md section 10).

Usage:
  python bench/native_ref.py --src cache/qwen3-1.7b/model_q4.onnx  --tok model-qwen3-1.7b  --out refs/qwen3-1.7b.json
  python bench/native_ref.py --src cache/qwen35-0.8b/model_q4.onnx --tok model-qwen3.5-0.8b --out refs/qwen3.5-0.8b.json
"""
import argparse, json, os, re, time
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

TURNS = [
    "My name is Priya and my favourite number is 17. Reply with one short sentence.",
    "Explain in two sentences why the sky is blue.",
    "Write a haiku about the sea.",
    "What is my name, and what is my favourite number?",
]
QWEN25_SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def chat_format(tok, model_type, hybrid, date):
    """Mirror of chatFormat() in src/engine.mjs, defaults only (no system prompt, thinking off)."""
    has = lambda s: tok.token_to_id(s) is not None
    y, m, d = (int(x) for x in date.split("-"))
    if has("<|start_header_id|>"):
        return dict(family="llama3", end="<|eot_id|>", after="", eos=["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"],
                    start="<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: "
                          f"December 2023\nToday Date: {d:02d} {MONTHS[m - 1]} {y}\n\n<|eot_id|>",
                    user=lambda u, first: f"<|start_header_id|>user<|end_header_id|>\n\n{u.strip()}<|eot_id|>",
                    open="<|start_header_id|>assistant<|end_header_id|>\n\n")
    if has("<start_of_turn>"):
        return dict(family="gemma3", end="<end_of_turn>", after="\n", eos=["<end_of_turn>", "<eos>"], start="<bos>",
                    user=lambda u, first: f"<start_of_turn>user\n{u.strip()}<end_of_turn>\n", open="<start_of_turn>model\n")
    if has("<|assistant|>") and has("<|end|>") and has("<|system|>"):
        return dict(family="aion", end="<|end|>", after="", eos=["<|end|>", "<|endoftext|>"],
                    start="<|system|>You are Aion Instruct, a large language model trained by Microsoft.\n"
                          f"Knowledge cutoff: 2025-12\nCurrent date: {date}<|end|>",
                    user=lambda u, first: f"<|user|>{u}<|end|>", open="<|assistant|>")
    think = has("<think>") and has("</think>")
    base = dict(end="<|im_end|>", after="\n", eos=[t for t in ("<|im_end|>", "<|endoftext|>") if has(t)],
                think=("<think>", "</think>") if think else None,
                user=lambda u, first: f"<|im_start|>user\n{u}<|im_end|>\n")
    if str(model_type).startswith("lfm") or has("<|startoftext|>"):
        return dict(base, family="lfm3", start="<|startoftext|>",
                    open="<|im_start|>assistant\n" + ("<think></think>" if think else ""))
    return dict(base, family="qwen3.5" if hybrid else "qwen3" if think else "qwen2.5",
                start="" if think else f"<|im_start|>system\n{QWEN25_SYS}<|im_end|>\n",
                open="<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if think else ""))


def template_check(tok_dir, turns, fmt, date):
    """Render the conversation with the model's own chat template and compare it with the hand-written
    format's text. Returns None when it cannot run (no jinja2, no template), else a list of differences."""
    try:
        import jinja2
        from jinja2.ext import Extension
    except ImportError:
        return None
    tmpl = None
    if os.path.exists(f"{tok_dir}/chat_template.jinja"):
        tmpl = open(f"{tok_dir}/chat_template.jinja").read()
    elif os.path.exists(f"{tok_dir}/tokenizer_config.json"):
        tmpl = json.load(open(f"{tok_dir}/tokenizer_config.json")).get("chat_template")
    if not isinstance(tmpl, str):
        return None

    class Generation(Extension):          # transformers' {% generation %} marks assistant text; render as-is
        tags = {"generation"}
        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja2.nodes.Scope(body, lineno=lineno)

    def raise_exception(msg):
        raise ValueError(msg)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v, indent=None, **k: json.dumps(v, indent=indent, ensure_ascii=False)
    import datetime
    when = datetime.datetime.strptime(date, "%Y-%m-%d")
    t = env.from_string(tmpl)
    tc = json.load(open(f"{tok_dir}/tokenizer_config.json")) if os.path.exists(f"{tok_dir}/tokenizer_config.json") else {}
    tokstr = lambda v: v.get("content") if isinstance(v, dict) else v
    msgs, ours, diffs = [], fmt["start"], []
    for k, (user, reply) in enumerate(turns):
        if k and fmt.get("think") and fmt["think"][1] in turns[k - 1][1]:
            # Templates drop everything before </think> when they render an earlier assistant turn; the
            # engine keeps every turn in its cache exactly as generated. From here on the two differ by
            # design, not because the format is wrong.
            print(f"template check: stops at turn {k + 1}, after a reply containing {fmt['think'][1]} "
                  "(the template strips reasoning from history; the engine keeps turns as generated)")
            break
        msgs.append({"role": "user", "content": user})
        ours += fmt["user"](user, k == 0) + fmt["open"]
        theirs = t.render(messages=msgs, add_generation_prompt=True, bos_token=tokstr(tc.get("bos_token")) or "",
                          eos_token=tokstr(tc.get("eos_token")) or "", raise_exception=raise_exception,
                          strftime_now=when.strftime, enable_thinking=False)
        if theirs != ours:
            i = next((j for j in range(min(len(ours), len(theirs))) if ours[j] != theirs[j]), min(len(ours), len(theirs)))
            diffs.append(f"turn {k + 1} prompt differs at char {i}: ours {ours[max(0, i - 40):i + 40]!r} "
                         f"vs template {theirs[max(0, i - 40):i + 40]!r}")
        msgs.append({"role": "assistant", "content": reply})
        ours += reply + fmt["end"] + fmt["after"]
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="original export (the unconverted model_q4.onnx)")
    ap.add_argument("--tok", required=True, help="directory holding tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", default=None, help="embed_tokens graph, for a decoder that takes inputs_embeds")
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--date", default="2026-01-15", help="the date templates print (Llama 3.2, Aion); recorded in the output")
    ap.add_argument("--exact", action="store_true", help="clear MatMulNBits accuracy_level, so native CPU keeps fp32 activations")
    a = ap.parse_args()

    tok = Tokenizer.from_file(f"{a.tok}/tokenizer.json")
    tid = lambda s: tok.token_to_id(s)
    cfg = json.load(open(f"{a.tok}/config.json")) if os.path.exists(f"{a.tok}/config.json") else {}
    model_type = (cfg.get("text_config") or cfg).get("model_type", "")
    so = ort.SessionOptions(); so.log_severity_level = 3
    src = a.src
    if a.exact:
        import onnx
        m = onnx.load(a.src, load_external_data=False)
        cleared = 0
        for node in m.graph.node:
            for att in [x for x in node.attribute if node.op_type == "MatMulNBits" and x.name == "accuracy_level"]:
                node.attribute.remove(att); cleared += 1
        # Next to the original, so its external data resolves (onnxruntime rejects paths outside the model's
        # directory); removed once the session holds it.
        src = os.path.join(os.path.dirname(os.path.abspath(a.src)), ".exact." + os.path.basename(a.src))
        onnx.save(m, src)
        print(f"--exact: accuracy_level cleared on {cleared} MatMulNBits")
    try:
        sess = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    finally:
        if src != a.src:
            os.remove(src)
    ins = {i.name: i for i in sess.get_inputs()}
    embed = ort.InferenceSession(a.embed, so, providers=["CPUExecutionProvider"]) if a.embed else None
    if ("inputs_embeds" in ins) != bool(embed):
        raise SystemExit("a decoder that takes inputs_embeds needs --embed, and only such a decoder")
    mrope = "position_ids" in ins and len(ins["position_ids"].shape) == 3
    states = [n for n in ins if n.startswith("past_")]
    present = {n: re.sub(r"^past_", "present_", n.replace("past_key_values.", "present.")) for n in states}
    np_t = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
    # The same template choices as the engine's defaults: no system prompt beyond what the template adds
    # itself (Qwen2.5's default, Llama's and Aion's header), thinking off.
    hybrid = any(not re.match(r"past_key_values\.", n) for n in states)
    fmt = chat_format(tok, model_type, hybrid, a.date)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    EOS = {tid(t) for t in fmt["eos"]}
    END = tid(fmt["end"])
    after = enc(fmt["after"]) if fmt["after"] else []
    print(f"chat format: {fmt['family']}")

    tcfg = cfg.get("text_config") or cfg
    head_dim = tcfg.get("head_dim") or (tcfg["hidden_size"] // tcfg["num_attention_heads"] if "hidden_size" in tcfg else None)

    def initial(n):
        # Symbolic dims: batch -> 1, past sequence -> 0, and a symbolic head size (onnxruntime-genai WebGPU
        # exports, e.g. Aion's kv_cache_head_size) -> config.json's head_dim.
        shp = [1 if i == 0 else d if isinstance(d, int) else head_dim if (i == 3 and "head" in str(d)) else 0
               for i, d in enumerate(ins[n].shape)]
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
        outs["logits"] = outs["logits"].astype(np.float32)
        past = {s: outs[present[s]] for s in states}
        cache_len += n
        return int(np.argmax(outs["logits"][0, -1]))

    S, chunks, scored, turns = [], [], [], []
    t0 = time.time()
    for k, user in enumerate(TURNS):
        ids = enc((fmt["start"] if k == 0 else "") + fmt["user"](user, k == 0) + fmt["open"])
        pred = feed(ids); S += ids; chunks.append(len(ids))
        gen = []
        for i in range(a.max_new):
            t = pred; scored.append(len(S)); gen.append(t)
            if t in EOS or i == a.max_new - 1:
                break
            pred = feed([t]); S.append(t); chunks.append(1)
        close = [gen[-1]] + ([] if gen[-1] in EOS else [END]) + after
        feed(close); S += close; chunks.append(len(close))
        text = tok.decode([t for t in gen if t not in EOS])
        turns.append({"user": user, "generated": gen, "text": text})
        print(f"turn {k + 1}: +{len(gen)}  {text!r}")
    print(f"{len(S)} tokens, {len(scored)} scored positions, {time.time() - t0:.1f}s")
    diffs = template_check(a.tok, [(t["user"], t["text"]) for t in turns], fmt, a.date)
    if diffs is None:
        print("template check skipped (needs jinja2 and the model's chat template in --tok)")
    elif diffs:
        for d in diffs:
            print("  " + d)
        raise SystemExit("the hand-written chat format does not match the model's chat template")
    else:
        print("template check: the chat format matches the model's own template on every turn compared")

    json.dump({"note": "native onnxruntime CPU EP, greedy, " + ("fp32 activations (--exact), " if a.exact else "") +
                       "on " + ("the unmodified export" if os.path.abspath(a.src).find(os.sep + "cache" + os.sep) >= 0 else a.src) +
                       "; see bench/native_ref.py", "exact": a.exact,
               "src": a.src, "embed": a.embed, "family": fmt["family"], "date": a.date, "ort": ort.__version__, "tokens": S, "chunks": chunks, "scored": scored,
               "turns": turns}, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

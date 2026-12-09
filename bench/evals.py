"""Answer quality of every model this repo runs, measured on the converted weights the browser loads.

bench/check_ref.mjs shows the browser runtime computes what native onnxruntime computes. This asks the
next question: how good are the answers? It runs four small, fixed samples of public benchmarks through
the *converted* model (model.onnx + model.onnx_data, the bytes the workbench downloads) on native
onnxruntime's CPU EP, with the same chat format and defaults as the engine (thinking off, greedy):

  mmlu    knowledge, 4-way multiple choice. 10 questions from each of the 57 subjects (570).
  arc     grade-school science reasoning, ARC-Challenge, 3-5 way multiple choice (500).
  gsm8k   multi-step arithmetic word problems, free-form reasoning then a number (100).
  squad   reading comprehension: answer from a given passage (SQuAD 2.0, answerable questions only, 200).
          The closest of the four to retrieval-augmented answering.

Multiple choice is scored zero-shot. The reply is started for the model with "The answer is" and the
option letter with the highest next-token logit wins. Scoring the very first reply token instead penalises
models that preface their answer whatever the prompt says: Llama 3.2 1B never puts a letter first, and
first-token scoring left it picking "A" two thirds of the time. That first-token accuracy is recorded too
(`first_token`), with how often the unconstrained top first token was a letter at all (`letter_first`), as
a measure of how literally a model follows "answer with the letter only". gsm8k and squad are generated
greedily and scored on the text.

The samples are drawn with a fixed seed from the Hugging Face copies of each dataset, so every model sees
the same items. The datasets are downloaded into cache/evals/ and not redistributed here; only scores and
per-item predictions (by index) are written.

Per item the script records prompt and generated token counts. bench/evals_report.py turns those into
what an answer costs in the browser, using the measured WASM prefill and decode rates.

Native onnxruntime quantizes MatMulNBits activations to int8 (accuracy_level=4) where the WASM kernel does
not; that flips near-ties (docs/FINDINGS.md section 10). `--slice N` writes the token ids of the first N
items of each task to cache/evals/, and bench/evals_check.mjs runs them through the browser engine itself
and reports how many of its answers match the ones recorded here.

Not to be confused with bench/quality.mjs, which scores the custom kernel's logits against an fp32
reference: that asks whether the runtime is faithful to the model, this asks how good the model is.

Usage:
  python bench/evals.py --model model-gemma-3-1b --out refs/evals/gemma-3-1b.json
  python bench/evals.py --model model-gemma-3-1b --tasks mmlu,arc --limit 50 --out /tmp/q.json
  python bench/evals.py --model model-gemma-3-1b --slice 40 --out cache/evals/slice-gemma-3-1b.json
"""
import argparse, json, os, random, re, string, sys, time, urllib.request
from collections import Counter
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_ref import chat_format  # noqa: E402

SEED = 0
DATASETS = {   # (repo, config, split) of the Hugging Face parquet conversion
    "mmlu": ("cais/mmlu", "all", "test"),
    "arc": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "squad": ("rajpurkar/squad_v2", "squad_v2", "validation"),
}
MAX_NEW = {"gsm8k": 512, "squad": 48}
LETTERS = "ABCDE"
MC_PREFIX = "The answer is"   # bump with any change to multiple-choice scoring: finished tasks are redone


def load_rows(name, cache):
    import pyarrow.parquet as pq
    repo, config, split = DATASETS[name]
    d = os.path.join(cache, name)
    os.makedirs(d, exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}") as r:
        urls = json.load(r)
    rows = []
    for i, u in enumerate(urls):
        p = os.path.join(d, f"{split}-{i}.parquet")
        if not os.path.exists(p):
            urllib.request.urlretrieve(u, p + ".part"); os.rename(p + ".part", p)
        rows += pq.read_table(p).to_pylist()
    return rows


def sample(name, rows):
    rng = random.Random(SEED)
    if name == "mmlu":
        by = {}
        for i, r in enumerate(rows):
            by.setdefault(r["subject"], []).append(i)
        idx = [i for s in sorted(by) for i in sorted(rng.sample(by[s], 10))]
    elif name == "squad":
        ok = [i for i, r in enumerate(rows) if r["answers"]["text"]]
        idx = sorted(rng.sample(ok, 200))
    else:
        idx = sorted(rng.sample(range(len(rows)), {"arc": 500, "gsm8k": 100}[name]))
    return idx


def item(name, r):
    """(user message, gold) for one dataset row."""
    if name == "mmlu":
        subj = r["subject"].replace("_", " ")
        opts = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(r["choices"]))
        return (f"The following is a multiple choice question about {subj}. Answer with the letter of the correct "
                f"option only.\n\n{r['question'].strip()}\n{opts}"), LETTERS[r["answer"]], len(r["choices"])
    if name == "arc":
        ch = r["choices"]
        opts = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(ch["text"]))
        gold = LETTERS[ch["label"].index(r["answerKey"])]
        return (f"The following is a multiple choice science question. Answer with the letter of the correct option "
                f"only.\n\n{r['question'].strip()}\n{opts}"), gold, len(ch["text"])
    if name == "gsm8k":
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        return (f"{r['question'].strip()}\n\nSolve the problem step by step, then write the final answer on its own "
                f"line as \"Answer: <number>\"."), gold, None
    if name == "squad":
        return ("Answer the question using only the passage. Reply with a short phrase copied from the passage, "
                f"nothing else.\n\nPassage: {r['context'].strip()}\n\nQuestion: {r['question'].strip()}"), \
            list(r["answers"]["text"]), None


def norm_answer(s):   # SQuAD's official normalisation
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm_answer(pred).split(), norm_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def gsm_pred(text):
    m = re.findall(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*(" + NUM + ")", text, re.I)
    nums = m or re.findall(NUM, text)
    if not nums:
        return None
    return nums[-1].replace(",", "").replace("$", "").rstrip(".")


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


class Model:
    """The converted export on the CPU EP, one sequence at a time, cache reset per item."""

    def __init__(self, d, threads, date):
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        cfg = json.load(open(f"{d}/config.json"))
        tcfg = cfg.get("text_config") or cfg
        so = ort.SessionOptions(); so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(f"{d}/model.onnx", so, providers=["CPUExecutionProvider"])
        self.ins = {i.name: i for i in self.sess.get_inputs()}
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.states = [n for n in self.ins if n.startswith("past_")]
        self.present = {n: re.sub(r"^past_", "present_", n.replace("past_key_values.", "present.")) for n in self.states}
        hybrid = any(not n.startswith("past_key_values.") for n in self.states)
        self.fmt = chat_format(self.tok, tcfg.get("model_type", ""), hybrid, date)
        self.head_dim = tcfg.get("head_dim") or tcfg["hidden_size"] // tcfg["num_attention_heads"]
        self.eos = {self.tok.token_to_id(t) for t in self.fmt["eos"]}
        # Option letters at the start of a reply: "A" and, for tokenizers that would prefer it, " A".
        self.letter_ids = []
        for L in LETTERS:
            ids = {self.enc(L)[0], self.enc(" " + L)[-1]}
            self.letter_ids.append(sorted(ids))

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def reset(self):
        np_t = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
        def z(n):
            shp = [1 if i == 0 else d if isinstance(d, int) else self.head_dim if (i == 3 and "head" in str(d)) else 0
                   for i, d in enumerate(self.ins[n].shape)]
            return np.zeros(shp, np_t[self.ins[n].type])
        self.past = {n: z(n) for n in self.states}
        self.n = 0

    def feed(self, ids):
        k = len(ids)
        f = {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, self.n + k), np.int64), **self.past}
        if "position_ids" in self.ins:
            pos = np.arange(self.n, self.n + k, dtype=np.int64)[None]
            f["position_ids"] = np.broadcast_to(pos, (3, 1, k)).copy() if len(self.ins["position_ids"].shape) == 3 else pos
        if "num_logits_to_keep" in self.ins:
            f["num_logits_to_keep"] = np.array(1, np.int64)
        o = dict(zip(self.outs, self.sess.run(None, f)))
        self.past = {s: o[self.present[s]] for s in self.states}
        self.n += k
        return o["logits"][0, -1].astype(np.float32)

    def prompt(self, user):
        f = self.fmt
        return self.enc(f["start"] + f["user"](user, True) + f["open"])

    def generate(self, ids, max_new):
        self.reset()
        logits, out = self.feed(ids), []
        for _ in range(max_new):
            t = int(np.argmax(logits))
            if t in self.eos:
                return out, True
            out.append(t)
            logits = self.feed([t])
        return out, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="converted model directory (model.onnx, tokenizer.json, config.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="name recorded in the output (default: the directory name)")
    ap.add_argument("--tasks", default="mmlu,arc,gsm8k,squad")
    ap.add_argument("--limit", type=int, default=0, help="first N items of each sample, for a quick look")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--date", default="2026-01-15")
    ap.add_argument("--cache", default="cache/evals")
    ap.add_argument("--slice", type=int, default=0, help="write the first N prompts of each task for bench/evals_check.mjs, then stop")
    a = ap.parse_args()

    m = Model(a.model, a.threads, a.date)
    if a.slice:
        out = {"letter_ids": m.letter_ids, "mc_prefix": m.enc(MC_PREFIX), "eos": sorted(m.eos), "max_new": MAX_NEW, "items": []}
        for name in a.tasks.split(","):
            rows = load_rows(name, a.cache)
            for i in sample(name, rows)[:a.slice]:
                user, gold, nopt = item(name, rows[i])
                out["items"].append({"task": name, "i": i, "ids": m.prompt(user), "nopt": nopt})
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"))
        print(f"wrote {len(out['items'])} prompts to {a.out}")
        return
    res = {"model": a.name or os.path.basename(os.path.normpath(a.model)), "family": m.fmt["family"], "ort": ort.__version__,
           "seed": SEED, "date": a.date, "thinking": False, "tasks": {}}
    partial = {}
    if os.path.exists(a.out):     # resume: keep finished tasks, and pick up a task from its last checkpoint
        old = json.load(open(a.out))
        if old.get("model") == res["model"] and not a.limit:
            partial = {k: v for k, v in old.get("partial", {}).items() if k not in ("mmlu", "arc") or v.get("mc_prefix") == MC_PREFIX}
            res["tasks"] = {k: v for k, v in old["tasks"].items() if not a.limit and v.get("n") == v.get("n_planned")
                            and v.get("mc_prefix", MC_PREFIX) == MC_PREFIX and (k not in ("mmlu", "arc") or "mc_prefix" in v)}
    print(f"{res['model']}: chat format {m.fmt['family']}")
    for name in a.tasks.split(","):
        if name in res["tasks"]:
            print(f"  {name}: done earlier, {res['tasks'][name]['score']:.3f}"); continue
        rows = load_rows(name, a.cache)
        idx = sample(name, rows)
        planned = len(idx)
        if a.limit:
            idx = idx[:a.limit]
        resumed = partial.get(name, {"items": [], "seconds": 0})
        items, t0 = resumed["items"], time.time() - resumed["seconds"]
        done = {x["i"] for x in items}
        if items:
            print(f"  {name}: resuming at {len(items)}/{len(idx)}")
        for j, i in enumerate(idx):
            if i in done:
                continue
            user, gold, nopt = item(name, rows[i])
            ids = m.prompt(user)
            rec = {"i": i, "prompt": len(ids)}
            if nopt:
                m.reset()
                pick = lambda lg: LETTERS[int(np.argmax([max(lg[t] for t in m.letter_ids[k]) for k in range(nopt)]))]
                lg = m.feed(ids)
                first, top = pick(lg), int(np.argmax(lg))
                pred = pick(m.feed(m.enc(MC_PREFIX)))
                rec.update(pred=pred, ok=pred == gold, gen=1, first=first, first_ok=first == gold,
                           letter_first=any(top in m.letter_ids[k] for k in range(nopt)))
            else:
                out, stopped = m.generate(ids, MAX_NEW[name])
                text = m.tok.decode(out)
                rec.update(gen=len(out), stopped=stopped)
                if name == "gsm8k":
                    p = gsm_pred(text)
                    rec.update(pred=p, ok=same_number(p, gold))
                else:
                    ans = text.strip().split("\n")[0]
                    rec.update(pred=ans, f1=max(f1(ans, g) for g in gold),
                               ok=max(norm_answer(ans) == norm_answer(g) for g in gold))
            items.append(rec)
            if (j + 1) % 50 == 0:
                print(f"  {name} {j + 1}/{len(idx)} acc {np.mean([x['ok'] for x in items]):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
                if not a.limit:   # checkpoint, so a stopped run loses at most 50 items
                    partial[name] = {"items": items, "seconds": time.time() - t0, "mc_prefix": MC_PREFIX}
                    res["partial"] = partial
                    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                    json.dump(res, open(a.out, "w"))
        acc = float(np.mean([x["ok"] for x in items]))
        t = {"n": len(items), "n_planned": planned, "score": acc, "seconds_native": round(time.time() - t0, 1),
             "mean_prompt": float(np.mean([x["prompt"] for x in items])), "mean_gen": float(np.mean([x["gen"] for x in items])),
             "items": items}
        if name == "squad":
            t["f1"] = float(np.mean([x["f1"] for x in items])); t["metric"] = "exact match (f1 also given)"
        elif name == "gsm8k":
            t["metric"] = "final number correct"; t["truncated"] = sum(not x["stopped"] for x in items)
        else:
            t["metric"] = f"accuracy, best option letter after the reply prefix {MC_PREFIX!r}"
            t["mc_prefix"] = MC_PREFIX
            t["first_token"] = float(np.mean([x["first_ok"] for x in items]))
            t["letter_first"] = float(np.mean([x["letter_first"] for x in items]))
        res["tasks"][name] = t
        partial.pop(name, None)
        res["partial"] = partial
        extra = f" f1 {t['f1']:.3f}" if "f1" in t else ""
        print(f"  {name}: {acc:.3f}{extra} over {len(items)} in {t['seconds_native']:.0f}s, "
              f"prompt {t['mean_prompt']:.0f} tok, reply {t['mean_gen']:.0f} tok", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"))
    res.pop("partial", None)
    json.dump(res, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

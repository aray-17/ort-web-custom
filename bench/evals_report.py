"""Put bench/evals.py's quality scores next to what each model costs in the browser.

Reads refs/evals/<model>.json (scores, per-item token counts) and refs/evals/browser.json (measured WASM
prefill and decode rates, heap, download size, characters per token), prints the tables in docs/EVALS.md
and writes the chart docs/evals.svg.

  python bench/evals_report.py --speed-log gemma-3-1b=logs/gemma-3-1b.txt ...   # record browser speed runs
  python bench/evals_report.py --measure                                        # sizes, chars per token
  python bench/evals_report.py                                                  # tables + chart

A speed log is the output of `python bench/check_ref_browser.py <modelDir> - --speed`.

Browser seconds per answer are estimated from the measured rates: prompt tokens / prefill rate +
generated tokens / decode rate, with each task's mean token counts. Tokenizers differ (Gemma's has 262k
entries, Llama's 128k, Qwen's 151k), so tokens per second is converted to characters per second with
each tokenizer's characters per token on the same English text (the 200 SQuAD passages).
"""
import argparse, json, math, os, re

MODELS = [  # name, directory, label, family
    ("gemma-3-270m", "model-gemma-3-270m", "Gemma 3 270M", "gemma"),
    ("qwen3.5-0.8b", "model-qwen3.5-0.8b", "Qwen3.5 0.8B", "qwen"),
    ("gemma-3-1b", "model-gemma-3-1b", "Gemma 3 1B", "gemma"),
    ("llama-3.2-1b", "model-llama-3.2-1b", "Llama 3.2 1B", "llama"),
    ("qwen2.5-1.5b", "model", "Qwen2.5 1.5B", "qwen"),
    ("qwen3-1.7b", "model-qwen3-1.7b", "Qwen3 1.7B", "qwen"),
    ("lfm3-1.7b", "model-lfm3-1.7b", "LFM3 1.7B", "lfm"),
    ("aion-2.3b", "model-aion-2.3b", "Aion 2.3B", "aion"),
    ("llama-3.2-3b", "model-llama-3.2-3b", "Llama 3.2 3B", "llama"),
]
TASKS = ["mmlu", "arc", "gsm8k", "squad"]
REPLY_CHARS = 800   # a typical few-paragraph reply, for the chart's cost axis
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROWSER = os.path.join(ROOT, "refs/evals/browser.json")


def load_browser():
    return json.load(open(BROWSER)) if os.path.exists(BROWSER) else {"models": {}}


def save_browser(b):
    b["note"] = ("WASM CPU EP in Chromium through the workbench worker (bench/check_ref_browser.py --speed), "
                 "6 threads, Apple M1 Pro 16 GB; download = model.onnx + external data + tokenizer files; "
                 "chars_per_token over the 200 SQuAD passages bench/evals.py samples")
    os.makedirs(os.path.dirname(BROWSER), exist_ok=True)
    json.dump(b, open(BROWSER, "w"), indent=1)


def measure(b):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from evals import load_rows, sample
    from tokenizers import Tokenizer
    rows = load_rows("squad", os.path.join(ROOT, "cache/evals"))
    text = "\n\n".join(dict.fromkeys(rows[i]["context"] for i in sample("squad", rows)))
    for name, d, *_ in MODELS:
        d = os.path.join(ROOT, d)
        files = ["model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json"] + json.load(open(f"{d}/model.json"))["externalData"]
        tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        m = b["models"].setdefault(name, {})
        m["download_bytes"] = sum(os.path.getsize(f"{d}/{f}") for f in files if os.path.exists(f"{d}/{f}"))
        m["chars_per_token"] = round(len(text) / len(tok.encode(text, add_special_tokens=False).ids), 3)
        cfg = json.load(open(f"{d}/config.json")); cfg = cfg.get("text_config") or cfg
        m["vocab"] = cfg.get("vocab_size")
        print(f"{name:14} {m['download_bytes'] / 2**30:.2f} GiB, {m['chars_per_token']:.2f} chars/token, vocab {m['vocab']}")


def speed_log(b, spec):
    name, path = spec.split("=", 1)
    line = [l for l in open(path) if l.startswith("speed:")][-1]
    p = re.search(r"prefill ([\d.]+) tok/s over (\d+) tokens, decode ([\d.]+) tok/s over (\d+) tokens, (\d+) threads, heap (\d+) MB", line)
    m = b["models"].setdefault(name, {})
    m.update(prefill=float(p[1]), prefill_tokens=int(p[2]), decode=float(p[3]), decode_tokens=int(p[4]),
             threads=int(p[5]), heap_mb=int(p[6]))
    if "NOT active" in line:
        raise SystemExit(f"{path}: the custom kernel was not active; the run does not count")
    print(f"{name}: prefill {m['prefill']} decode {m['decode']} heap {m['heap_mb']}")


def ci(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else 0


def rows():
    b = load_browser()["models"]
    out = []
    for name, d, label, fam in MODELS:
        p = os.path.join(ROOT, f"refs/evals/{name}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))["tasks"]
        if not all(t in r for t in TASKS):
            continue
        c = b.get(name, {})
        row = dict(name=name, label=label, fam=fam, r=r, c=c)
        row["score"] = {t: r[t]["f1"] if t == "squad" else r[t]["score"] for t in TASKS}
        row["mean"] = sum(row["score"].values()) / len(TASKS)
        if "decode" in c:
            row["sec"] = {t: r[t]["mean_prompt"] / c["prefill"] + r[t]["mean_gen"] / c["decode"] for t in TASKS}
            row["chars_s"] = c["decode"] * c["chars_per_token"]
            row["reply_s"] = REPLY_CHARS / row["chars_s"]
        out.append(row)
    return out


def tables(rs):
    pct = lambda x: f"{100 * x:.1f}"
    print("### Quality\n")
    print("| Model | MMLU | ARC-C | GSM8K | SQuAD EM / F1 | Mean | Letter first |")
    print("|---|---|---|---|---|---|---|")
    for x in rs:
        r = x["r"]
        cell = lambda t: f"{pct(r[t]['score'])} ± {pct(ci(r[t]['score'], r[t]['n']))}"
        lf = (r["mmlu"]["letter_first"] * r["mmlu"]["n"] + r["arc"]["letter_first"] * r["arc"]["n"]) / (r["mmlu"]["n"] + r["arc"]["n"])
        print(f"| {x['label']} | {cell('mmlu')} | {cell('arc')} | {cell('gsm8k')} | {pct(r['squad']['score'])} / "
              f"{pct(r['squad']['f1'])} | **{pct(x['mean'])}** | {pct(lf)}% |")
    n = rs[0]["r"] if rs else {}
    if n:
        print(f"\nn = {n['mmlu']['n']} MMLU, {n['arc']['n']} ARC-Challenge, {n['gsm8k']['n']} GSM8K, {n['squad']['n']} SQuAD; "
              "± is the 95% interval. Mean averages MMLU, ARC, GSM8K and SQuAD F1.\n")
    print("### Cost in the browser\n")
    print("| Model | Download | Heap | Prefill | Decode | Chars/token | Decode chars/s | 800-char reply | GSM8K reply | s per GSM8K answer | s per correct GSM8K answer |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rs:
        c, r = x["c"], x["r"]
        if "sec" not in x:
            print(f"| {x['label']} | | | | | | | | | | |"); continue
        g = r["gsm8k"]
        print(f"| {x['label']} | {c['download_bytes'] / 2**30:.2f} GiB | {c['heap_mb']:,} MB | {c['prefill']:.0f} tok/s | "
              f"{c['decode']:.1f} tok/s | {c['chars_per_token']:.2f} | {x['chars_s']:.0f} | {x['reply_s']:.0f} s | "
              f"{g['mean_gen']:.0f} tok | {x['sec']['gsm8k']:.0f} s | "
              + (f"{x['sec']['gsm8k'] / g['score']:.0f} s |" if g["score"] else "— |"))
    print()


def svg(rs, path):
    rs = [x for x in rs if "reply_s" in x]
    if not rs:
        return
    W, H, L, R, T, B = 720, 440, 64, 24, 52, 56
    xmax = max(x["reply_s"] for x in rs) * 1.12
    ymax = max(60, math.ceil(max(x["mean"] for x in rs) * 10 + 0.5) * 10)
    X = lambda v: L + v / xmax * (W - L - R)
    Y = lambda v: H - B - v / ymax * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         'aria-label="Answer quality against browser reply time for each model">',
         '<style>svg{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--grid:#e4e3df;--s1:#2a78d6;--s2:#eb6834}'
         '@media (prefers-color-scheme: dark){svg{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#3a3a37;--s1:#3987e5;--s2:#d95926}}'
         'text{fill:var(--ink2);font-size:12px}.t{fill:var(--ink);font-size:15px;font-weight:600}.l{fill:var(--ink);font-size:12px}</style>',
         f'<rect width="{W}" height="{H}" fill="var(--bg)"/>',
         f'<text class="t" x="{L}" y="24">Answer quality vs. time to write an {REPLY_CHARS}-character reply in the browser</text>',
         f'<text x="{L}" y="42">Mean of MMLU, ARC-Challenge, GSM8K and SQuAD F1 (%). WASM CPU, M1 Pro, 6 threads. Up and to the left is better.</text>']
    step = 5 if xmax <= 40 else 10
    for v in range(0, int(xmax) + 1, step):
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T}" y2="{H - B}" stroke="var(--grid)"/>')
        o.append(f'<text x="{X(v):.1f}" y="{H - B + 18}" text-anchor="middle">{v}</text>')
    for v in range(0, ymax + 1, 10):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v / 100):.1f}" y2="{Y(v / 100):.1f}" stroke="var(--grid)"/>')
        o.append(f'<text x="{L - 8}" y="{Y(v / 100) + 4:.1f}" text-anchor="end">{v}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 14}" text-anchor="middle">seconds for an {REPLY_CHARS}-character reply (decode only)</text>')
    for x in rs:
        cx, cy = X(x["reply_s"]), Y(x["mean"])
        col = "var(--s2)" if x["fam"] == "gemma" else "var(--s1)"
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="var(--bg)" stroke-width="2">'
                 f'<title>{x["label"]}: {100 * x["mean"]:.1f}% mean, {x["reply_s"]:.0f} s per reply</title></circle>')
        dx, anchor = (10, "start") if cx < W - 150 else (-10, "end")
        o.append(f'<text class="l" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}">{x["label"]}</text>')
    lx = W - R - 170
    o.append(f'<circle cx="{lx}" cy="{H - B - 34}" r="6" fill="var(--s2)"/><text x="{lx + 12}" y="{H - B - 30}">Gemma 3</text>')
    o.append(f'<circle cx="{lx}" cy="{H - B - 14}" r="6" fill="var(--s1)"/><text x="{lx + 12}" y="{H - B - 10}">other families</text>')
    o.append("</svg>")
    open(path, "w").write("\n".join(o) + "\n")
    print(f"wrote {os.path.relpath(path, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed-log", nargs="*", default=[], help="name=path of a check_ref_browser.py --speed output")
    ap.add_argument("--measure", action="store_true", help="record download sizes and characters per token")
    ap.add_argument("--svg", default=os.path.join(ROOT, "docs/evals.svg"))
    a = ap.parse_args()
    if a.speed_log or a.measure:
        b = load_browser()
        for s in a.speed_log:
            speed_log(b, s)
        if a.measure:
            measure(b)
        save_browser(b)
        return
    rs = rows()
    tables(rs)
    svg(rs, a.svg)


if __name__ == "__main__":
    main()

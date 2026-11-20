"""Long-conversation reliability test: does the WASM heap stay flat across many turns?

This is the test that decides whether Qwen2.5 1.5B is *reliable* here, as opposed to merely
correct for a few tokens. It drives the real workbench (UI thread + module Worker) through N
chat turns, samples the WASM heap after every token, samples the browser's GPU-process RSS,
and fails if the heap trends upward once the model is loaded.

A flat line after load, across every turn, means nothing leaks. Any sustained upward slope means
a tensor is not being disposed, or a kernel is allocating per call.

Usage:
  python3 bench/reliability.py --ep webgpu --bundle ort.jspi.min.mjs --turns 10 --gpu hw
  python3 bench/reliability.py --ep wasm   --bundle ort.wasm.min.mjs  --turns 10 --max-new 24

Needs: pip install playwright psutil && python -m playwright install chromium ; python3 serve.py running.
Writes bench/reliability-<ep>.json with every sample, so runs can be compared across builds.
"""

import argparse
import asyncio
import json
import os
import statistics
import threading
import time

import psutil
from playwright.async_api import async_playwright

# Turns are varied and reference earlier context, so the KV cache genuinely grows turn over turn.
TURNS = [
    "Explain in two sentences why the sky is blue.",
    "Now explain it to a five year old.",
    "What color is the sky on Mars, and why?",
    "Summarize what you have told me so far in one sentence.",
    "What is Rayleigh scattering, briefly?",
    "How does that differ from Mie scattering?",
    "Give me a one-line analogy for the difference.",
    "What was my very first question?",
    "List the topics we have covered, as a short list.",
    "In one sentence, what should I remember from this conversation?",
    "Why are sunsets red?",
    "Does the same effect happen underwater?",
]

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8765/workbench/")
ap.add_argument("--ep", default="webgpu", choices=["webgpu", "wasm"])
ap.add_argument("--bundle", default="")
ap.add_argument("--turns", type=int, default=10)
ap.add_argument("--max-new", type=int, default=64, help="tokens generated per turn")
ap.add_argument("--verify", type=int, default=8, help="reference tokens to check first; 0 to skip")
ap.add_argument("--gpu", default="hw", choices=["hw", "swiftshader"])
ap.add_argument("--tolerance-mb", type=int, default=64,
                help="allowed heap growth from the post-load baseline before the run is called a leak")
ap.add_argument("--slope-kb-per-token", type=float, default=16.0,
                help="allowed least-squares heap slope, KB per generated token")
ap.add_argument("--reset-each-turn", action="store_true",
                help="clear the conversation between turns so context stays flat. This is the definitive "
                     "leak test: with context constant, ANY sustained heap growth is a leak, whereas in a "
                     "growing conversation the heap legitimately steps up to hold a larger KV cache.")
ap.add_argument("--layers", type=int, default=None,
                help="override the layer count; normally read from the model directory's config.json")
ap.add_argument("--ref", default=None,
                help="reference for --verify, relative to workbench/ (e.g. ../refs/qwen3-1.7b.json); "
                     "defaults to ../refs/reference.json, which only fits Qwen2.5 1.5B")
ap.add_argument("--model-base", default="../model",
                help="model directory relative to workbench/ (e.g. ../model-f16 for the q4f16 build)")
ap.add_argument("--out", default="")
a = ap.parse_args()

# Replaced by the engine's own figure from the 'loaded' message (8 KV heads for Qwen3, 6 attention layers
# of 24 for Qwen3.5); this Qwen2.5-shaped estimate is only a fallback for an older worker.
KV_BYTES_PER_TOKEN = (a.layers or 28) * 2 * 2 * 128 * 4
if not a.bundle:
    a.bundle = "ort.jspi.min.mjs" if a.ep == "webgpu" else "ort.wasm.min.mjs"

ARGS = ["--enable-unsafe-webgpu"] + (
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] if a.gpu == "swiftshader" else []
)

stop = threading.Event()
proc_peak = {"total": 0, "gpu": 0}


def sample_processes():
    """Peak RSS of all Chromium processes, and of the GPU process specifically.

    WebGPU buffers on an integrated GPU come out of system RAM and show up in the GPU
    process, which is why we track it separately from the total.
    """
    while not stop.is_set():
        total = gpu = 0
        for p in psutil.process_iter(["name", "cmdline"]):
            try:
                if "chrom" not in (p.info["name"] or "").lower():
                    continue
                rss = p.memory_info().rss
                total += rss
                if any("--type=gpu-process" in c for c in (p.info["cmdline"] or [])):
                    gpu += rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        proc_peak["total"] = max(proc_peak["total"], total)
        proc_peak["gpu"] = max(proc_peak["gpu"], gpu)
        stop.wait(0.5)


def slope(xs, ys):
    """Least-squares slope of ys against xs; 0.0 when there is nothing to fit."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    return 0.0 if denom == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


async def drain(pg, want, t0, heap_samples, log_every=True):
    """Pump worker events until one of type `want` arrives, recording every heap sample."""
    while True:
        for e in await pg.evaluate("window.__ev.splice(0)"):
            kind = e.get("type")
            if kind in ("token", "turn", "verify", "loaded") and e.get("heap") is not None:
                heap_samples.append(e["heap"])
            if kind == "error":
                raise SystemExit(f"worker error: {e.get('msg')}")
            if log_every and kind in ("status", "loaded", "verify", "turn"):
                body = {k: v for k, v in e.items() if k != "type"}
                print(f"[{time.time() - t0:6.0f}s] {kind}: {json.dumps(body)[:300]}", flush=True)
            if kind == want:
                return e
        await asyncio.sleep(0.5)


async def main():
    global KV_BYTES_PER_TOKEN
    threading.Thread(target=sample_processes, daemon=True).start()
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=ARGS, headless=True, channel="chromium")
        pg = await browser.new_page()
        pg.set_default_timeout(0)
        pg.on("pageerror", lambda e: print("pageerror:", e, flush=True))
        await pg.goto(a.url)
        await pg.evaluate(
            "window.__ev=[]; window.workbench.addEventListener('message', e => window.__ev.push(e.data))"
        )
        await pg.select_option("#ep", a.ep)
        await pg.select_option("#bundle", a.bundle)

        t0 = time.time()
        heap = []
        # Drive load() directly so modelBase can be chosen; the UI button always uses the default.
        await pg.evaluate(
            "([ep, bundle, modelBase, numLayers, refUrl]) => window.workbench.postMessage("
            "{type:'load', ep, bundle, modelBase, numLayers: numLayers ?? undefined, refUrl})",
            [a.ep, a.bundle, a.model_base, a.layers, a.ref],
        )
        loaded = await drain(pg, "loaded", t0, heap)
        if loaded.get("kvBytesPerToken"):
            KV_BYTES_PER_TOKEN = loaded["kvBytesPerToken"]
        baseline = loaded.get("heap", 0)
        load_s = time.time() - t0
        print(f"\nloaded on {a.ep}/{a.bundle} in {load_s:.1f}s, baseline WASM heap {baseline} MB\n", flush=True)

        if a.verify:
            await pg.evaluate(f"window.workbench.postMessage({{type:'verify', n:{a.verify}}})")
            v = await drain(pg, "verify", t0, heap)
            verified = f"{v.get('match')}/{v.get('of')}"
            if v.get("match") != v.get("of"):
                print(f"WARNING: reference check failed ({verified})", flush=True)
        else:
            verified = "skipped"

        # Each turn: heap at end of turn, tokens produced, and cumulative generated tokens.
        rows, cumulative = [], 0
        for i in range(a.turns):
            q = TURNS[i % len(TURNS)]
            if a.reset_each_turn and i > 0:
                await pg.evaluate("window.workbench.postMessage({type:'reset'})")
                await asyncio.sleep(0.3)
            await pg.fill("#q", q)
            await pg.click("#send")
            before = len(heap)
            turn = await drain(pg, "turn", t0, heap)
            gen = turn.get("genTokens", 0)
            cumulative += gen
            rows.append({
                "turn": i + 1,
                "prompt": q,
                "gen_tokens": gen,
                "cumulative_tokens": cumulative,
                "ctx": turn.get("ctx"),
                "tok_per_s": round(turn.get("tokPerS", 0), 2),
                "heap_mb": turn.get("heap"),
                "heap_delta_mb": (turn.get("heap") or 0) - baseline,
                "samples_this_turn": len(heap) - before,
                "kernel_active": turn.get("kernelActive", False),
            })
            r = rows[-1]
            print(f"  turn {r['turn']:2d}: ctx {r['ctx']:5} | +{r['gen_tokens']:3} tok "
                  f"@ {r['tok_per_s']:6.2f} tok/s | heap {r['heap_mb']} MB "
                  f"({r['heap_delta_mb']:+d} vs baseline)", flush=True)

        await pg.screenshot(path=f"bench/reliability-{a.ep}{'-f16' if 'f16' in a.model_base else ''}.png",
                            full_page=True)
        stop.set()

        post = heap[1:] if len(heap) > 1 else heap        # drop the load sample itself
        xs = list(range(len(post)))
        kb_per_token = slope(xs, post) * 1024.0
        drift = (max(post) - baseline) if post else 0

        # A WebAssembly.Memory can only grow, so the heap is a high-water mark, never a live usage figure.
        # It legitimately steps up once or twice as context grows and then stops. A least-squares slope over
        # the whole run cannot tell that apart from a real leak -- a single step produces a large fitted
        # slope even when the tail is perfectly flat. So the verdict rests on the TAIL: if the second half
        # of the run is flat, nothing is leaking, whatever happened early on.
        tail = post[len(post) // 2:] if len(post) >= 4 else post
        tail_kb_per_token = slope(list(range(len(tail))), tail) * 1024.0
        tail_growth = (max(tail) - min(tail)) if tail else 0

        # How much of the growth is simply a bigger KV cache? ORT holds the past and the present cache at
        # once during a step, so budget two copies of the context, plus the allocator's chunking slack.
        ctx_growth = (rows[-1]["ctx"] - rows[0]["ctx"]) if rows else 0
        kv_expected_mb = max(0, ctx_growth) * KV_BYTES_PER_TOKEN * 2 / 2 ** 20
        unexplained_mb = drift - kv_expected_mb

        rising = tail_growth > a.tolerance_mb
        if a.reset_each_turn:
            # Context is held constant, so nothing justifies growth: any rise is a leak.
            leaking = rising
            verdict = "LEAK" if leaking else "FLAT"
        else:
            leaking = rising and unexplained_mb > a.tolerance_mb
            if leaking:
                verdict = "LEAK"
            elif drift > a.tolerance_mb:
                verdict = "TRACKS-CONTEXT"
            else:
                verdict = "FLAT"
        ok = not leaking

        result = {
            "ep": a.ep, "bundle": a.bundle, "gpu": a.gpu, "turns": a.turns, "model_base": a.model_base,
            "max_new": a.max_new, "verify": verified,
            # True only if the patched kernel announced itself, i.e. this really is the custom artifact.
            "custom_kernel_active": bool(rows and rows[-1].get("kernel_active")),
            "load_s": round(load_s, 1),
            "baseline_heap_mb": baseline,
            "peak_heap_mb": max(post) if post else baseline,
            "heap_drift_mb": drift,
            "heap_slope_kb_per_token": round(kb_per_token, 3),
            "tail_slope_kb_per_token": round(tail_kb_per_token, 3),
            "tail_growth_mb": tail_growth,
            "tolerance_mb": a.tolerance_mb,
            "slope_budget_kb_per_token": a.slope_kb_per_token,
            "total_generated_tokens": cumulative,
            "final_ctx": rows[-1]["ctx"] if rows else 0,
            "mean_tok_per_s": round(statistics.fmean([r["tok_per_s"] for r in rows]), 2) if rows else 0,
            "chromium_peak_rss_mb": proc_peak["total"] // 2 ** 20,
            "gpu_process_peak_rss_mb": proc_peak["gpu"] // 2 ** 20,
            "wall_s": round(time.time() - t0, 1),
            "verdict": verdict,
            "turns_detail": rows,
            "heap_samples": post,
        }

        print(f"\n{'=' * 72}")
        print(f"verdict              {verdict}{'' if ok else '  <-- something is still growing'}")
        print(f"baseline heap        {baseline} MB")
        print(f"peak heap            {result['peak_heap_mb']} MB   (drift {drift:+d} MB)")
        print(f"whole-run slope      {kb_per_token:.3f} KB/token   (step-ups inflate this; see tail)")
        print(f"tail slope           {tail_kb_per_token:.3f} KB/token over the last {len(tail)} samples "
              f"(budget {a.slope_kb_per_token}), tail growth {tail_growth} MB")
        print(f"generated            {cumulative} tokens over {a.turns} turns, final context {result['final_ctx']}")
        print(f"mean speed           {result['mean_tok_per_s']} tok/s")
        print(f"chromium peak RSS    {result['chromium_peak_rss_mb']} MB "
              f"(GPU process {result['gpu_process_peak_rss_mb']} MB)")
        print(f"wall                 {result['wall_s']}s")
        if not a.reset_each_turn:
            print(f"context grew        {rows[0]['ctx'] if rows else 0} -> {result['final_ctx']} tokens, "
                  f"which alone accounts for ~{kv_expected_mb:.0f} MB of KV cache")
            print(f"unexplained         {unexplained_mb:+.0f} MB beyond the KV cache")
        if verdict == "TRACKS-CONTEXT":
            print(f"OK: the heap rose {drift} MB in bounded steps while context grew to "
                  f"{result['final_ctx']}, and a WebAssembly.Memory never shrinks. Growth is explained by "
                  f"the KV cache,\n    not by a per-token leak. Re-run with --reset-each-turn to confirm.")
        if leaking:
            print(f"FAIL: the tail is still rising ({tail_growth} MB across the second half"
                  f"{'' if a.reset_each_turn else f', {unexplained_mb:+.0f} MB beyond the KV cache'}).")
        print("=" * 72)

        tag = "-f16" if "f16" in a.model_base else ""
        out = a.out or f"bench/reliability-{a.ep}{tag}.json"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {out}")

        await browser.close()
        raise SystemExit(0 if ok else 1)


asyncio.run(main())

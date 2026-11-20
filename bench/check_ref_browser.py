"""bench/check_ref.mjs, in headless Chromium: teacher-forced agreement with a native reference, run through
the real workbench worker, so the check covers the browser path itself and WebGPU.

  python3 bench/check_ref_browser.py model-qwen3.5-0.8b refs/qwen3.5-0.8b.json --speed
  python3 bench/check_ref_browser.py model-qwen3-1.7b refs/qwen3-1.7b.json --ep webgpu

--ballast loads another model first and keeps it resident, so the model under test is loaded into an
already-occupied heap.

Starts its own serve.py on a free port. Needs: pip install playwright && python -m playwright install chromium
"""
import argparse, asyncio, json, os, socket, subprocess, sys, time
from playwright.async_api import async_playwright

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("ref", help="a bench/native_ref.py reference, or '-' to only measure speed")
ap.add_argument("--ep", default="wasm", choices=["wasm", "webgpu"])
ap.add_argument("--ballast", help="model directory to load first and keep resident")
ap.add_argument("--gpu", default="hw", help="'hw' or 'swiftshader' (WebGPU only)")
ap.add_argument("--speed", action="store_true", help="also measure prefill and greedy decode throughput")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = "ort.jspi.min.mjs" if a.ep == "webgpu" else "ort.wasm.min.mjs"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


async def until(pg, kind, t0):
    while True:
        for e in await pg.evaluate("window.__ev.splice(0)"):
            if e["type"] in ("status", "error", "loaded"):
                print(f"[{time.time() - t0:5.0f}s] {e['type']}: " +
                      json.dumps({k: v for k, v in e.items() if k != "type"})[:300], flush=True)
            if e["type"] == "error":
                raise SystemExit(1)
            if e["type"] == kind:
                return e
        await asyncio.sleep(0.5)


async def main():
    port = free_port()
    server = subprocess.Popen([sys.executable, os.path.join(ROOT, "serve.py"), str(port)], stdout=subprocess.DEVNULL)
    try:
        args = ["--enable-unsafe-webgpu"] + (["--use-webgpu-adapter=swiftshader"] if a.gpu == "swiftshader" else [])
        async with async_playwright() as p:
            b = await p.chromium.launch(args=args, headless=True, channel="chromium")
            pg = await b.new_page(); pg.set_default_timeout(0)
            pg.on("pageerror", lambda e: print("pageerror:", e, flush=True))
            for _ in range(50):
                try:
                    await pg.goto(f"http://localhost:{port}/workbench/"); break
                except Exception:
                    await asyncio.sleep(0.2)
            await pg.evaluate("window.__ev = []; window.workbench.addEventListener('message', e => window.__ev.push(e.data))")
            t0 = time.time()
            load = "([ep, bundle, modelBase, keep]) => window.workbench.postMessage({type: 'load', ep, bundle, modelBase, keep, keepLogits: true})"
            if a.ballast:
                await pg.evaluate(load, [a.ep, BUNDLE, f"../{a.ballast}", False])
                ballast = await until(pg, "loaded", t0)
                print(f"ballast {a.ballast} resident, heap {ballast['heap']} MB", flush=True)
            await pg.evaluate(load, [a.ep, BUNDLE, f"../{a.model}", bool(a.ballast)])
            loaded = await until(pg, "loaded", t0)
            r = None
            if a.ref != "-":
                await pg.evaluate("(refUrl) => window.workbench.postMessage({type: 'refcheck', refUrl})", f"../{a.ref}")
                r = await until(pg, "refcheck", t0)
            sp = None
            if a.speed or r is None:
                await pg.evaluate("() => window.workbench.postMessage({type: 'speed'})")
                sp = await until(pg, "speed", t0)
            await b.close()
    finally:
        server.terminate()
    if r is None:
        print(f"speed: prefill {sp['prefillTokPerS']:.1f} tok/s over {sp['promptTokens']} tokens, decode "
              f"{sp['decodeTokPerS']:.1f} tok/s over {sp['genTokens']} tokens, {sp['threads']} threads, heap {sp['heap']} MB, "
              f"kernel {'active' if sp['kernelActive'] else 'NOT active'}")
        return
    for line in r["lines"]:
        print(line)
    for m in r["misses"]:
        print("  miss,", m)
    print(f"overall top-1 agreement {r['agreement']:.4f} ({r['ok']}/{r['n']}) vs native ORT {r['ort']}, "
          f"{a.ep}, {r['layers']} layers{' hybrid' if r['hybrid'] else ''}, heap {r['heap']} MB"
          f"{f' with {a.ballast} resident' if a.ballast else ''}, kernel {'active' if r['kernelActive'] else 'NOT active'}, "
          f"{r['ms'] / 1000:.1f}s")
    if sp:
        print(f"speed: prefill {sp['prefillTokPerS']:.1f} tok/s over {sp['promptTokens']} tokens, decode "
              f"{sp['decodeTokPerS']:.1f} tok/s over {sp['genTokens']} tokens, {sp['threads']} threads, heap {sp['heap']} MB")
    print("PASS" if r["pass"] else "FAIL")
    sys.exit(0 if r["pass"] else 1)


asyncio.run(main())

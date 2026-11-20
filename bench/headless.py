"""Drive the real workbench (UI thread + module Worker) in headless Chromium and record what the Worker reports.
Without a GPU, Chromium's SwiftShader adapter validates correctness only; speed numbers are meaningless.

Usage: python3 bench/headless.py [--bundle ort.jspi.min.mjs] [--ep webgpu] [--verify 4] [--chat "question"] [--gpu hw]
Needs: pip install playwright psutil && python -m playwright install chromium ; python3 serve.py running.
"""
import argparse, asyncio, json, threading, time
import psutil
from playwright.async_api import async_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8765/workbench/")
ap.add_argument("--bundle", default="ort.jspi.min.mjs"); ap.add_argument("--ep", default="webgpu")
ap.add_argument("--verify", type=int, default=4); ap.add_argument("--chat", default="")
ap.add_argument("--gpu", default="swiftshader", help="'swiftshader' (software) or 'hw' (use the machine's GPU)")
a = ap.parse_args()
ARGS = ["--enable-unsafe-webgpu"] + (["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] if a.gpu == "swiftshader" else [])
peak = [0]; done = [False]

def sample():
    while not done[0]:
        tot = sum(p.memory_info().rss for p in psutil.process_iter(["name"]) if "chrom" in (p.info["name"] or "").lower())
        peak[0] = max(peak[0], tot); time.sleep(0.5)

async def wait_for(pg, kind, t0):
    while True:
        ev = await pg.evaluate("window.__ev.splice(0)")
        for e in ev:
            if e["type"] in ("status", "error", "loaded", "verify", "turn"):
                print(f"[{time.time()-t0:6.0f}s] {e['type']}: " + json.dumps({k: v for k, v in e.items() if k != 'type'})[:400], flush=True)
            if e["type"] == "error": raise SystemExit(1)
            if e["type"] == kind: return e
        await asyncio.sleep(1)

async def main():
    threading.Thread(target=sample, daemon=True).start()
    async with async_playwright() as p:
        b = await p.chromium.launch(args=ARGS, headless=True, channel="chromium")
        pg = await b.new_page(); pg.set_default_timeout(0)
        pg.on("pageerror", lambda e: print("pageerror:", e, flush=True))
        await pg.goto(a.url)
        await pg.evaluate("window.__ev=[]; window.workbench.addEventListener('message', e => window.__ev.push(e.data))")
        await pg.select_option("#ep", a.ep); await pg.select_option("#bundle", a.bundle)
        t0 = time.time(); await pg.click("#load"); await wait_for(pg, "loaded", t0)
        if a.verify:
            await pg.evaluate(f"window.workbench.postMessage({{type:'verify', n:{a.verify}}})"); await wait_for(pg, "verify", t0)
        if a.chat:
            await pg.fill("#q", a.chat); await pg.click("#send"); await wait_for(pg, "turn", t0)
        await pg.screenshot(path="bench/workbench.png", full_page=True)
        done[0] = True
        print(f"wall {time.time()-t0:.0f}s, chromium peak RSS {peak[0] // 2**20} MB", flush=True)
        await b.close()

asyncio.run(main())

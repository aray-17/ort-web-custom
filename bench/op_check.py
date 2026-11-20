"""Run op-level micro-model checks on a real GPU, across EPs and dtypes.

Answers "which operator is wrong on which execution provider", which a full-model run cannot: a model that
emits garbage tells you something is broken, not what. FINDINGS.md section 3 used this approach for the
fp32 ops on a software adapter; this drives the same idea on real hardware and adds the fp16 cases, after
the q4f16 model produced garbage on WebGPU while being numerically exact under native CPU onnxruntime.

Usage: python3 bench/op_check.py            # default matrix
       python3 bench/op_check.py --gpu swiftshader
Needs: python3 serve.py running.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys

from playwright.async_api import async_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8765/bench/op_check.html")
ap.add_argument("--gpu", default="hw", choices=["hw", "swiftshader"])
ap.add_argument("--python", default=sys.executable)
a = ap.parse_args()

ARGS = ["--enable-unsafe-webgpu"] + (
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan"] if a.gpu == "swiftshader" else []
)

# (label, generator args, bundle, ep)
CASES = []
for op in ("matmulnbits", "gatherblockquantized"):
    for bits in (4, 8):
        for f16 in (False, True):
            gen = ["--op", op, "--bits", str(bits)]
            if f16:
                gen += ["--f16"]
            if op == "gatherblockquantized":
                gen += ["--m", "8"]
            label = f"{op} {bits}-bit {'fp16' if f16 else 'fp32'}"
            CASES.append((label, gen, "ort.jspi.min.mjs", "webgpu"))
# The same ops on the CPU EP, as a control: if fp32 passes on WASM but fails on WebGPU, it is the EP.
for bits in (4, 8):
    CASES.append((f"matmulnbits {bits}-bit fp32 [wasm]", ["--op", "matmulnbits", "--bits", str(bits)],
                  "ort.wasm.min.mjs", "wasm"))


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=ARGS, headless=True, channel="chromium")
        pg = await browser.new_page()
        pg.set_default_timeout(0)
        pg.on("pageerror", lambda e: print("pageerror:", e, flush=True))
        await pg.goto(a.url)

        rows, failures = [], 0
        for idx, (label, gen, bundle, ep) in enumerate(CASES):
            # A unique filename per case. Reusing one path lets the browser serve a cached model and
            # sidecar for every later case, which silently runs the first model ten times and reports ten
            # passes -- exactly the false green this harness exists to avoid.
            stem = f"bench/op_tmp_{idx}"
            subprocess.run([a.python, "bench/make_tiny_nbits.py", "--out", f"{stem}.onnx"] + gen,
                           check=True, capture_output=True)
            try:
                r = await pg.evaluate(
                    "o => window.runCheck(o)",
                    {"model": f"/{stem}.onnx", "bundle": bundle, "ep": ep},
                )
                # Guard against the same class of mistake returning: the model the page actually loaded
                # must match what this case asked for.
                want_f16 = "--f16" in gen
                want_bits = int(gen[gen.index("--bits") + 1])
                want_op = gen[gen.index("--op") + 1]
                if r["f16"] != want_f16 or r["bits"] != want_bits or r["op"] != want_op:
                    raise RuntimeError(f"loaded {r['op']} {r['bits']}-bit f16={r['f16']}, "
                                       f"expected {want_op} {want_bits}-bit f16={want_f16}")
                status = "pass" if r["pass"] else "FAIL"
                extra = f", {r['nonFinite']} non-finite" if r["nonFinite"] else ""
                print(f"{label:42} {ep:7} rel {r['rel']:.3e} (tol {r['tol']:.0e}){extra}  {status}", flush=True)
                if not r["pass"]:
                    failures += 1
                    print(f"    got  {r['sampleGot']}", flush=True)
                    print(f"    want {r['sampleWant']}", flush=True)
                rows.append({"label": label, **r})
            except Exception as exc:                                  # a session that refuses to build
                msg = str(exc).split("\n")[0][:160]
                print(f"{label:42} {ep:7} ERROR  {msg}", flush=True)
                failures += 1
                rows.append({"label": label, "ep": ep, "error": msg})

        for idx in range(len(CASES)):
            for ext in (".onnx", ".json"):
                try:
                    os.remove(f"bench/op_tmp_{idx}{ext}")
                except OSError:
                    pass
        with open("bench/op_check.json", "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\n{len(rows) - failures}/{len(rows)} passed; wrote bench/op_check.json")
        await browser.close()
        raise SystemExit(1 if failures else 0)


asyncio.run(main())

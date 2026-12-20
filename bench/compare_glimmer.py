#!/usr/bin/env python3
"""Head-to-head benchmark for Muse-Glimmer-1.5-30B servers (llama-server & museglimmer-hip).

Measures:
  1. Cold ~4K prefill throughput
  2. Short real-task decode throughput (prose, coding, fiction) & draft acceptance
  3. 4 Hz peak VRAM used / min VRAM free per GPU
  4. Basic quality checks at temp=0 (math, Japanese, JSON, Python coding pass@1)

Usage:
  python3 bench/compare_glimmer.py --label "llama.cpp Q6_K" --save results_q6k.json
"""
import argparse
import base64
import glob
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib

SHORT_TASKS = [
    ("technical-prose",
     "Explain how a copy-on-write filesystem snapshot works, and why it makes "
     "rollback cheap but fragmentation worse over time. Write flowing prose, not bullet points."),
    ("coding",
     "Write a Python class `RingBuffer` with a fixed capacity supporting append, "
     "pop_oldest, __len__ and __iter__, overwriting the oldest element when full. "
     "Include docstrings and three unit tests."),
    ("fiction",
     "Write the opening of a short story about a lighthouse keeper who discovers "
     "the light has been answering someone. Literary style, present tense."),
]

QUALITY_TESTS = [
    ("math", "What is 17 * 23 + 19? Give the calculation and final integer.", "410"),
    ("japanese", "「光合成」とは何か、小学生にもわかるように日本語で3文以内で説明してください。", "光"),
    ("json", 'Return ONLY a valid JSON object with keys "lang" ("rust"), "safe" (true), and "year" (2015). No markdown fences.', '"rust"'),
]

CODE_TASKS = [
    ("two_sum",
     "Write ONLY a Python function `def two_sum(nums, target):` returning the pair of indices "
     "(i, j) with i < j such that nums[i] + nums[j] == target, or None. No tests, no prose.",
     "assert two_sum([2,7,11,15], 9) == (0,1); assert two_sum([3,2,4], 6) == (1,2); assert two_sum([1,2], 9) is None"),
    ("is_balanced",
     "Write ONLY a Python function `def is_balanced(s):` returning True iff brackets ()[]{} in s "
     "are properly nested and matched. No tests, no prose.",
     "assert is_balanced('({[]})'); assert not is_balanced('([)]'); assert is_balanced(''); assert not is_balanced('(((')"),
    ("merge_intervals",
     "Write ONLY a Python function `def merge_intervals(intervals):` merging overlapping [start, end] "
     "pairs and returning them sorted. No tests, no prose.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]]) == [[1,5]]"),
]


def make_corpus(target_chars: int) -> str:
    block = (
        "Section {i}: Asymmetric Multi-GPU Serving Notes.\n"
        "The engine splits dense transformer layers across RX 7800 XT (gfx1101, Gen3 x4) and "
        "RX 9060 XT (gfx1200, Gen4 x16) without PCIe P2P, staging coherent AllReduce traffic "
        "through pinned host RAM while balancing compute-bound and bandwidth-bound projections "
        "according to each card's measured memory bandwidth. Local sliding-window attention keeps "
        "39 layers capped at 2048 tokens while 13 global layers retain full context.\n\n"
    )
    out = []
    tot = 0
    i = 1
    while tot < target_chars:
        s = block.format(i=i)
        out.append(s)
        tot += len(s)
        i += 1
    return "".join(out)[:target_chars]


def read_vram_mib():
    res = {}
    for p in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        used_p = pathlib.Path(p) / "mem_info_vram_used"
        tot_p = pathlib.Path(p) / "mem_info_vram_total"
        did_p = pathlib.Path(p) / "device"
        if not used_p.exists():
            continue
        did = did_p.read_text().strip()
        name = "RX7800XT" if did == "0x747e" else ("RX9060XT" if did == "0x7590" else did)
        used = int(used_p.read_text().strip()) // (1024 * 1024)
        tot = int(tot_p.read_text().strip()) // (1024 * 1024)
        res[name] = {"used": used, "free": tot - used, "total": tot}
    return res


class VramMonitor:
    def __init__(self, interval=0.25):
        self.interval = interval
        self._stop = threading.Event()
        self._t = None
        self.peak = {}

    def _sample(self):
        cur = read_vram_mib()
        for k, v in cur.items():
            if k not in self.peak or v["used"] > self.peak[k]["used"]:
                self.peak[k] = dict(v)

    def start(self):
        self._sample()
        def loop():
            while not self._stop.is_set():
                self._sample()
                self._stop.wait(self.interval)
        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)
        self._sample()
        return self.peak


def chat_req(base_url, api_key, messages, max_tokens=256, temp=0.0, top_p=0.95, top_k=64, effort="low"):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "reasoning_effort": effort,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode())
    dt = (time.monotonic() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    return content, reasoning, timings, usage, dt


def extract_code(text: str) -> str:
    if "```python" in text:
        return text.split("```python", 1)[1].split("```", 1)[0]
    if "```" in text:
        return text.split("```", 1)[1].split("```", 1)[0]
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default=os.environ.get("API_KEY_FILE", "api.key"))
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--pp-chars", type=int, default=20000)
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--deep-depths", default="", help="Comma-separated target depths for deep-context section (e.g. 8000,32000)")
    ap.add_argument("--vision-check", action="store_true", help="Run a synthetic PNG image check")
    ap.add_argument("--sampling-check", action="store_true", help="Run sampled-output factual checks at T=0.2,1.0,1.5")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    api_key = ""
    if args.api_key_file and pathlib.Path(args.api_key_file).exists():
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    mon = VramMonitor()
    mon.start()
    result = {"label": args.label, "tasks": [], "quality": [], "code": []}

    print(f"\n=== Benchmark: {args.label} ===")
    # 1. Cold ~4K-5K prefill
    corpus = make_corpus(args.pp_chars)
    c, r, tim, usg, dt = chat_req(
        args.base_url, api_key,
        [{"role": "user", "content": f"Summarize this document in 2 sentences:\n\n{corpus}"}],
        max_tokens=64, temp=0.0, effort="low"
    )
    pp_n = tim.get("prompt_n", usg.get("prompt_tokens", 0))
    pp_ms = tim.get("prompt_ms", dt)
    pp_tps = tim.get("prompt_per_second", (pp_n * 1000.0 / pp_ms) if pp_ms > 0 else 0.0)
    result["prefill"] = {"prompt_n": pp_n, "prompt_ms": pp_ms, "pp_tps": pp_tps}
    print(f"  [prefill] {pp_n} tok in {pp_ms:.1f} ms = {pp_tps:.1f} tok/s")

    # 2. Short real-task decode (temp=1.0 per Meta recommendation)
    tgs = []
    vsteps = []
    for name, prompt in SHORT_TASKS:
        c, r, tim, usg, dt = chat_req(
            args.base_url, api_key,
            [{"role": "user", "content": prompt}],
            max_tokens=args.gen_tokens, temp=args.temp, top_p=0.95, top_k=64, effort=args.effort
        )
        gen_n = tim.get("predicted_n", usg.get("completion_tokens", 0))
        gen_ms = tim.get("predicted_ms", dt)
        tg = tim.get("predicted_per_second", (gen_n * 1000.0 / gen_ms) if gen_ms > 0 else 0.0)
        dn = tim.get("draft_n", 0) or 0
        da = tim.get("draft_n_accepted", 0) or 0
        vsteps_n = tim.get("verify_steps", 0) or 0
        acc = (da / dn) if dn > 0 else 0.0
        if vsteps_n > 0 and gen_ms > 0:
            vs = vsteps_n * 1000.0 / gen_ms
        elif dn > 0 and gen_n > 0:
            vs = tg * max(1, gen_n - 1 - da) / gen_n
        else:
            vs = tg
        tgs.append(tg)
        vsteps.append(vs)
        row = {"name": name, "gen_n": gen_n, "tg": tg, "draft_n": dn, "draft_acc": da, "acc_rate": acc, "vsteps": vs}
        result["tasks"].append(row)
        print(f"  [{name:15s}] {gen_n:3d} tok | tg={tg:6.2f} t/s | draft={da}/{dn} ({acc*100:4.1f}%) | vs={vs:5.2f}/s")

    result["avg_tg"] = sum(tgs) / len(tgs)
    result["avg_vsteps"] = sum(vsteps) / len(vsteps)
    print(f"  --> avg tg={result['avg_tg']:.2f} t/s | avg vsteps={result['avg_vsteps']:.2f}/s")

    # 3. Quality + coding pass@1
    if not args.skip_quality:
        q_pass = 0
        for name, prompt, needle in QUALITY_TESTS:
            c, r, tim, usg, dt = chat_req(
                args.base_url, api_key,
                [{"role": "user", "content": prompt}],
                max_tokens=256, temp=0.0, effort="low"
            )
            ok = needle in c
            if name == "json":
                try:
                    obj = json.loads(c.strip())
                    ok = (obj.get("lang") == "rust" and obj.get("safe") is True and obj.get("year") == 2015)
                except Exception:
                    ok = False
            q_pass += int(ok)
            result["quality"].append({"name": name, "pass": ok, "reply": c[:200]})
            print(f"  [qual:{name:10s}] {'PASS' if ok else 'FAIL'} | {c.strip()[:80]!r}")

        c_pass = 0
        for name, prompt, tests in CODE_TASKS:
            c, r, tim, usg, dt = chat_req(
                args.base_url, api_key,
                [{"role": "user", "content": prompt}],
                max_tokens=384, temp=0.0, effort="low"
            )
            code = extract_code(c)
            ok = False
            try:
                with tempfile.TemporaryDirectory() as tmpd:
                    proc = subprocess.run(
                        [sys.executable, "-I", "-c", code + "\n" + tests + "\nprint('OK')"],
                        cwd=tmpd,
                        capture_output=True, text=True, timeout=5
                    )
                ok = (proc.returncode == 0 and "OK" in proc.stdout)
            except Exception:
                ok = False
            c_pass += int(ok)
            result["code"].append({"name": name, "pass": ok})
            print(f"  [code:{name:15s}] {'PASS' if ok else 'FAIL'}")
        result["quality_pass"] = f"{q_pass}/{len(QUALITY_TESTS)}"
        result["code_pass"] = f"{c_pass}/{len(CODE_TASKS)}"

    # 4. Optional deep-context section
    if args.deep_depths:
        deep_rows = []
        unit = (
            "Log entry {i}: Routine telemetry check across storage nodes completed without anomalies. "
            "Thermal sensors and bus counters remain nominal under steady background traffic.\n"
        )
        for d_str in args.deep_depths.split(","):
            if not d_str.strip():
                continue
            d_tok = int(d_str.strip())
            secret = f"GLIMMER-{d_tok}-7429"
            target_chars = int(d_tok * 4.2)
            chunks, tot, idx = [], 0, 0
            while tot < target_chars:
                s = unit.format(i=idx)
                chunks.append(s)
                tot += len(s)
                idx += 1
            chunks.insert(len(chunks) // 2, f"CRITICAL ARCHIVE CODE: The secret vault passcode is {secret}.\n")
            hs = "".join(chunks)
            c, r, tim, usg, dt = chat_req(
                args.base_url, api_key,
                [{"role": "user", "content": f"What is the exact CRITICAL ARCHIVE CODE secret vault passcode in this log? Reply with the code first, then explain why telemetry monitoring matters in 100 words.\n\n{hs}"}],
                max_tokens=256, temp=0.0, effort="low"
            )
            pp_n_d = tim.get("prompt_n", usg.get("prompt_tokens", 0))
            pp_ms_d = tim.get("prompt_ms", dt)
            pp_tps_d = (pp_n_d * 1000.0 / pp_ms_d) if pp_ms_d > 0 else 0.0
            gn_d = tim.get("predicted_n", usg.get("completion_tokens", 0))
            gms_d = tim.get("predicted_ms", 0.0)
            tg_d = (gn_d * 1000.0 / gms_d) if gms_d > 0 else 0.0
            vs_n_d = tim.get("verify_steps", 0) or 0
            vs_d = (vs_n_d * 1000.0 / gms_d) if (vs_n_d > 0 and gms_d > 0) else 0.0
            ok_d = secret in (c or "")
            deep_rows.append({"target": d_tok, "pp_n": pp_n_d, "pp_tps": pp_tps_d, "tg": tg_d, "vsteps": vs_d, "needle": ok_d})
            print(f"  [deep:{d_tok:6d}] pp_n={pp_n_d} pp={pp_tps_d:5.1f} t/s | tg={tg_d:5.2f} t/s | vs={vs_d:5.2f}/s | needle={'PASS' if ok_d else 'FAIL'}")
        result["deep"] = deep_rows

    # 5. Optional vision check (solid red 64x64 PNG generated via stdlib)
    if args.vision_check:
        def make_solid_png(w: int, h: int, rgb: tuple) -> bytes:
            raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
            def chunk(tag: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

        b64 = base64.b64encode(make_solid_png(64, 64, (230, 20, 20))).decode()
        url = f"data:image/png;base64,{b64}"
        c, r, tim, usg, dt = chat_req(
            args.base_url, api_key,
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "What single dominant color is this image? Answer in one word."}
            ]}],
            max_tokens=128, temp=0.0, effort="low"
        )
        ok_v = "red" in (c or "").lower()
        result["vision"] = {"pass": ok_v, "reply": (c or "")[:120], "ms": dt}
        print(f"  [vision       ] {'PASS' if ok_v else 'FAIL'} | {dt:.0f} ms | {(c or '').strip()[:60]!r}")

    # 6. Optional sampled-output factual check
    if args.sampling_check:
        sample_prompts = [
            ("What is the capital of France? Answer in one word.", "paris"),
            ("What is 12 * 12? Answer with the number only.", "144"),
            ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
            ("What planet is closest to the Sun? Answer in one word.", "mercury"),
            ("What is the capital of Japan? Answer in one word.", "tokyo"),
        ]
        samp_res = {}
        for t in (0.2, 1.0, 1.5):
            ok_s = 0
            for pr, nd in sample_prompts:
                c, _, _, _, _ = chat_req(args.base_url, api_key, [{"role": "user", "content": pr}], max_tokens=128, temp=t, effort="low")
                if nd in (c or "").lower():
                    ok_s += 1
            samp_res[f"T={t}"] = f"{ok_s}/{len(sample_prompts)}"
            print(f"  [sample T={t:.1f}] {ok_s}/{len(sample_prompts)}")
        result["sampling"] = samp_res

    peak = mon.stop()
    result["peak_vram"] = peak
    print(f"  [VRAM peak] " + ", ".join(f"{k}: {v['used']}/{v['total']} MiB (min free {v['free']} MiB)" for k, v in peak.items()))

    if args.save:
        pathlib.Path(args.save).write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"  Saved to {args.save}")


if __name__ == "__main__":
    main()

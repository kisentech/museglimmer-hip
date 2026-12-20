#!/usr/bin/env python3
"""Measure prefill tok/s, decode tg, verify steps/s, and needle retrieval at configurable depths."""
import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request


def make_haystack(target_tokens: int, needle_pos: float, secret: str) -> str:
    # ~4.2 chars/token average for English prose
    target_chars = int(target_tokens * 4.2)
    unit = (
        "Log entry {i}: Routine telemetry check across storage nodes completed without anomalies. "
        "Thermal sensors and bus counters remain nominal under steady background traffic.\n"
    )
    needle = f"CRITICAL ARCHIVE CODE: The secret vault passcode is {secret}.\n"
    chunks = []
    tot = 0
    i = 1
    inserted = False
    while tot < target_chars:
        if not inserted and tot >= int(target_chars * needle_pos):
            chunks.append(needle)
            tot += len(needle)
            inserted = True
        s = unit.format(i=i)
        chunks.append(s)
        tot += len(s)
        i += 1
    if not inserted:
        chunks.append(needle)
    return "".join(chunks)


def send_req(base_url: str, api_key: str, prompt: str, max_tokens: int):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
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
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.loads(resp.read().decode())
    dt = (time.monotonic() - t0) * 1000.0
    content = data["choices"][0]["message"].get("content") or ""
    return content, data.get("timings", {}), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default=os.environ.get("API_KEY_FILE", "api.key"))
    ap.add_argument("--depths", default="8000,32000,64000,128000")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--needle", action="store_true", help="Also verify 5/50/95%% needle retrieval at each depth")
    args = ap.parse_args()

    api_key = ""
    if args.api_key_file and pathlib.Path(args.api_key_file).exists():
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    for d in depths:
        secret = f"GLIMMER-{d}-7429"
        hs = make_haystack(d, 0.5, secret)
        prompt = (
            f"Read the log below. First state the secret vault passcode, then write a detailed 120-word "
            f"technical summary of distributed telemetry monitoring.\n\n{hs}"
        )
        content, tim, _ = send_req(args.base_url, api_key, prompt, args.gen_tokens)
        pp_n = tim.get("prompt_n", 0)
        pp_tps = tim.get("prompt_per_second", 0.0)
        gen_n = tim.get("predicted_n", 0)
        gen_ms = tim.get("predicted_ms", 0.0)
        tg = tim.get("predicted_per_second", 0.0)
        vs_n = tim.get("verify_steps", 0)
        vsteps = (vs_n * 1000.0 / gen_ms) if (vs_n > 0 and gen_ms > 0) else 0.0
        step_ms = (gen_ms / vs_n) if vs_n > 0 else 0.0
        ok = secret in content
        print(
            f"[depth={d:6d}] pp_n={pp_n:6d} pp={pp_tps:6.1f} t/s | "
            f"gen={gen_n:3d} tg={tg:5.2f} t/s | vsteps={vsteps:5.2f}/s ({step_ms:5.1f} ms/step) | "
            f"needle50={'PASS' if ok else 'FAIL'}"
        )
        if args.needle:
            for pct in (0.05, 0.50, 0.95):
                sec = f"GLIMMER-{d}-{int(pct*100)}"
                hs2 = make_haystack(d, pct, sec)
                c2, _, _ = send_req(
                    args.base_url, api_key,
                    f"What is the exact CRITICAL ARCHIVE CODE secret vault passcode in this log? Reply with only the code.\n\n{hs2}",
                    256,
                )
                print(f"  [needle {int(pct*100):2d}%] {'PASS' if sec in c2 else 'FAIL'} ({c2.strip()[:60]!r})")


if __name__ == "__main__":
    main()

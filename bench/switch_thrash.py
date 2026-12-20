#!/usr/bin/env python3
"""Alternate two conversations (>= 64 tokens each, distinct first tokens) to stress snapshot restore."""
import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request


def make_prompt(tag: str, words: int = 120) -> str:
    body = " ".join(f"{tag}_token_{i}" for i in range(words))
    return f"{tag} conversation prefix: {body}\nReply with OK."


def send_req(base_url: str, api_key: str, text: str):
    payload = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 8,
        "temperature": 0.0,
        "reasoning_effort": "off",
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default=os.environ.get("API_KEY_FILE", "api.key"))
    ap.add_argument("--requests", type=int, default=2000)
    args = ap.parse_args()

    api_key = ""
    if args.api_key_file and pathlib.Path(args.api_key_file).exists():
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    p_a = make_prompt("ALPHA")
    p_b = make_prompt("BRAVO")
    t0 = time.monotonic()
    for i in range(args.requests):
        p = p_a if (i % 2 == 0) else p_b
        data = send_req(args.base_url, api_key, p)
        tim = data.get("timings", {})
        if i >= 2 and tim.get("cache_n", 0) == 0:
            print(f"FAIL at req {i}: cache_n=0 (expected restore/reuse)", file=sys.stderr)
            sys.exit(1)
        if (i + 1) % 100 == 0 or i + 1 == args.requests:
            el = time.monotonic() - t0
            print(f"[{i+1}/{args.requests}] elapsed={el:.1f}s last_cache_n={tim.get('cache_n', 0)}")
    print(f"PASS: {args.requests} alternating requests succeeded.")


if __name__ == "__main__":
    main()

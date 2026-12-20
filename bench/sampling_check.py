#!/usr/bin/env python3
"""Check sampling quality across temperatures T = 0.2, 0.5, 1.0, 1.5, 2.0 on 20 short factual prompts."""
import argparse
import json
import os
import pathlib
import sys
import urllib.request

PROMPTS = [
    ("What is the capital of France? Answer in one word.", "paris"),
    ("What is the capital of Japan? Answer in one word.", "tokyo"),
    ("What is the chemical symbol for gold? Answer with the symbol only.", "au"),
    ("What is the chemical symbol for water? Answer with the formula only.", "h2o"),
    ("What is 12 * 12? Answer with the number only.", "144"),
    ("What is 7 + 8? Answer with the number only.", "15"),
    ("How many continents are there on Earth? Answer with the number only.", "7"),
    ("What planet is closest to the Sun? Answer in one word.", "mercury"),
    ("Who wrote 'Romeo and Juliet'? Answer with the last name only.", "shakespeare"),
    ("What is the boiling point of water in Celsius at sea level? Answer with the number only.", "100"),
    ("What is the freezing point of water in Celsius? Answer with the number only.", "0"),
    ("How many days are in a standard non-leap year? Answer with the number only.", "365"),
    ("What is the largest ocean on Earth? Answer in one word.", "pacific"),
    ("What gas do plants absorb from the atmosphere for photosynthesis? Answer with the formula.", "co2"),
    ("What is the square root of 81? Answer with the number only.", "9"),
    ("What is the capital of Italy? Answer in one word.", "rome"),
    ("What is the capital of Germany? Answer in one word.", "berlin"),
    ("How many sides does a hexagon have? Answer with the number only.", "6"),
    ("What is the speed of light symbol in physics? Answer with one letter.", "c"),
    ("What is the binary representation of decimal 5? Answer with digits only.", "101"),
]


def ask(base_url, api_key, prompt, temp, top_k=64, top_p=0.95):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
        "temperature": temp,
        "top_k": top_k,
        "top_p": top_p,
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    return (data["choices"][0]["message"].get("content") or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default=os.environ.get("API_KEY_FILE", "api.key"))
    ap.add_argument("--temps", default="0.2,0.5,1.0,1.5,2.0")
    args = ap.parse_args()

    api_key = ""
    if args.api_key_file and pathlib.Path(args.api_key_file).exists():
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    all_ok = True
    for t in temps:
        passed = 0
        for prompt, needle in PROMPTS:
            ans = ask(args.base_url, api_key, prompt, t)
            if needle in ans.lower():
                passed += 1
        pct = 100.0 * passed / len(PROMPTS)
        print(f"[T={t:.1f}] {passed}/{len(PROMPTS)} ({pct:.0f}%)")
        if passed < int(0.95 * len(PROMPTS)):
            all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

"""Synthetic coding session with a stable prefix, a changed tool result and a retry."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--extended", action="store_true", help="append a tool round at ~55k tokens")
parser.add_argument("--compare", type=Path, help="compare against JSONL from a previous run")
args = parser.parse_args()
model = os.environ.get("MODEL_DIR", os.path.expanduser("~/ngram/Muse-Glimmer-1.5-30B-INT4"))
out = Path(os.environ.get("RESULT_DIR", "build/verify"))
out.mkdir(parents=True, exist_ok=True)
port = int(os.environ.get("BENCH_PORT", "18643"))
url = f"http://127.0.0.1:{port}"
binary = os.environ.get("BIN", "build/museglimmer-hip")


def source(n):
    return "\n".join(f"def test_cache_{i}(): assert lookup({i}) == records[{i}].value" for i in range(n))


def session(n, tail):
    messages = [
        {"role": "system", "content": "You are a coding agent. Inspect tests and explain failures."},
        {"role": "user", "content": "Read tests/cache.py and diagnose the failing test.\n" + source(610)},
    ]
    if n:
        messages += [
            {"role": "assistant", "content": "I will check the remaining tests and the pytest log."},
            {"role": "user", "content": "Remaining tests\n" + source(n) + "\npytest output\n" +
             f"FAILED test_cache_{tail}: expected {tail}, got None.\n" +
             "Explain the likely cause and propose a patch."},
        ]
    return messages


cases = [session(0, 0), session(1350, 12), session(1350, 43), session(1350, 43)]
if args.extended:
    for failure in (51, 91):
        cases.append(cases[2] + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_tests", "type": "function", "function": {
                    "name": "read_tests", "arguments": '{"path":"tests/extra.py"}'}}]},
            {"role": "tool", "name": "read_tests", "tool_call_id": "call_tests",
             "content": source(1040) + f"\nFAILED test_cache_{failure}: got None."},
            {"role": "user", "content": "What failed in the new file? Identify the failing test."},
        ])
expected = {}
failed = False
if args.compare:
    for line in args.compare.read_text().splitlines():
        row = json.loads(line)
        if row["stride"] == 0:
            expected[row["case"]] = row["sha256"]
for stride in ([8192] if args.compare else [0, 8192]):
    log = out / f"long-{stride}.log"
    records = []
    with log.open("w") as f:
        p = subprocess.Popen([binary, model, "--dflash", os.environ.get("DFLASH_DIR", model+"-assistant"),
            "--serve", "--host", "127.0.0.1", "--port", str(port), "--ctx", "65536",
            "--kv", "fq4", "--cache-ram-mb", "16384", "--cache-slots", "32"],
            env=dict(os.environ, MUSE_CACHE_INTERVAL=str(stride), MUSE_PROFILE_CACHE="1",
                     MUSE_PROFILE_DF2="1"), stdout=f, stderr=f)
        try:
            for _ in range(120):
                if p.poll() is not None:
                    raise RuntimeError(log)
                try:
                    with urllib.request.urlopen(url+"/health", timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(log)
            for i, messages in enumerate(cases):
                payload = dict(model="muse", messages=messages, temperature=0,
                               max_tokens=32, seed=42)
                req = urllib.request.Request(url+"/v1/chat/completions", json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=360) as r:
                    result = json.load(r)
                message = result["choices"][0]["message"]
                digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
                if not stride:
                    expected[i] = digest
                match = digest == expected[i] if i in expected else None
                failed |= match is False
                records.append(dict(stride=stride, case=i, seconds=time.monotonic()-start,
                                    **result["usage"], sha256=digest, match=match))
        finally:
            p.terminate()
            p.wait(timeout=20)

    stats = re.findall(r"\[req #\d+\] prompt=\d+ \(reused=(\d+), restore=([\d.]+) ms, pp=([\d.]+) ms", log.read_text())
    profiles = re.findall(r"\[DF2 n=\d+ ms/step\].*?verify=([\d.]+)", log.read_text())
    for row, (reused, restore, pp), verify in zip(records, stats, profiles, strict=True):
        row.update(reused=int(reused), restore_ms=float(restore), pp_ms=float(pp), verify_ms=float(verify))
        print(json.dumps(row), flush=True)
    if stride and records[2]["reused"] <= records[1]["reused"]:
        raise RuntimeError("No intermediate checkpoint reused")
if failed:
    raise RuntimeError("Greedy output changed; see match fields")

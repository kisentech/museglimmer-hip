"""Compare DFlash proposals on two GPUs. Run from the repository root."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cache", action="store_true", help="test intermediate snapshots and greedy agreement")
args = parser.parse_args()
model = os.environ.get("MODEL_DIR", os.path.expanduser("~/ngram/Muse-Glimmer-1.5-30B-INT4"))
out = Path(os.environ.get("RESULT_DIR", "build/perf"))
out.mkdir(parents=True, exist_ok=True)
port = int(os.environ.get("BENCH_PORT", "18642"))
url = f"http://127.0.0.1:{port}"
prompts = [
    "Implement a red-black tree in Python with tests. Explain each operation.",
    "Explain how a modern operating system implements virtual memory.",
    "Write a short story about a violin maker who is afraid of silence.",
]
cases = [(float(t), 0) for t in os.environ.get("DRAFT_TEMPS", "0 1 3").split()]
requests = [(prompt, seed) for prompt in prompts for seed in (42, 123)]
expected = []
if args.cache:
    cases = [(0, 0), (0, 2048)]
    requests = [(" hello" * 5100 + tail * 500, 42) for tail in ("A", "B")]
for temp, stride in cases:
    name = f"checkpoint-{stride}" if args.cache else f"proposal-{temp:g}"
    with (out / f"{name}.log").open("w") as log:
        server = subprocess.Popen([
            "build/museglimmer-hip", model, "--dflash", os.environ.get("DFLASH_DIR", model + "-assistant"),
            "--serve", "--host", "127.0.0.1", "--port", str(port), "--ctx", "16384",
            "--kv", "fq4", "--cache-ram-mb", "4096" if args.cache else "0",
        ], env=dict(os.environ, MUSE_DRAFT_TEMP=str(temp), MUSE_PROFILE_DF2="1",
                    MUSE_CACHE_INTERVAL=str(stride), MUSE_PROFILE_CACHE="1"), stdout=log, stderr=log)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited, see {log.name}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup timed out")
            for i, (prompt, seed) in enumerate(requests):
                data = dict(model="muse", messages=[dict(role="user", content=prompt)],
                            seed=seed, temperature=0 if args.cache else 1, max_tokens=8 if args.cache else 128)
                request = urllib.request.Request(url + "/v1/chat/completions",
                    json.dumps(data).encode(), {"Content-Type": "application/json"})
                start = time.monotonic()
                with urllib.request.urlopen(request, timeout=90) as response:
                    result = json.load(response)
                print(name, i, seed, time.monotonic() - start, result["usage"], flush=True)
                if args.cache:
                    message = result["choices"][0]["message"]
                    if not stride:
                        expected.append(message)
                    elif message != expected[i]:
                        raise RuntimeError(f"Greedy output changed for request {i}")
        finally:
            server.terminate()
            server.wait(timeout=20)
    if stride and "reused=4096" not in (out / f"{name}.log").read_text():
        raise RuntimeError("No intermediate checkpoint hit")

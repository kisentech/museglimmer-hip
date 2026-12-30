"""Paired greedy decode checks. Supply a baseline executable from before the changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline", type=Path)
parser.add_argument("--candidate", type=Path, default=Path("build/museglimmer-hip"))
parser.add_argument("--rounds", type=int, default=2)
args = parser.parse_args()
out = Path(os.environ.get("RESULT_DIR", "build/verify"))
out.mkdir(parents=True, exist_ok=True)
model = os.environ.get("MODEL_DIR", os.path.expanduser("~/ngram/Muse-Glimmer-1.5-30B-INT4"))
prompt = "Write a comprehensive Python implementation of a red black tree with insertion, deletion, tests and detailed comments.\\n"
cases = [("before", args.baseline, "0"), ("quant", args.candidate, "0"), ("both", args.candidate, "1")]
baseline = None
samples = {key: [] for key, _, _ in cases}
for n in range(args.rounds):
    for key, exe, group in cases[::1 if n % 2 == 0 else -1]:
        path = out / f"decode-{key}-{n}.log"
        with path.open("w") as log:
            subprocess.run([exe, model, "--dflash", os.environ.get("DFLASH_DIR", model+"-assistant"),
                            "--ctx", "65536", "--kv", "fq4", "--temp", "0", "--gen", "192",
                            "--prompt", prompt], env=dict(os.environ, MUSE_PROFILE_DF2="1",
                            MUSE_VERIFY_GROUPED=group), stdout=log, stderr=log, timeout=150, check=True)
        raw = path.read_text()
        body = raw.split("tokens): ", 1)[1].split("\n[DF2 n=")[0]
        body = re.sub(r"\[df2-sel [^\]]+\] ", "", body)
        digest = hashlib.sha256(body.encode()).hexdigest()
        steps, verify = re.search(r"\[DF2 n=(\d+) ms/step\].*?verify=([\d.]+)", raw).groups()
        tokens, speed = re.search(r"gen=(\d+) \([\d.]+ ms, ([\d.]+) t/s", raw).groups()
        if baseline is None:
            baseline = digest, steps
        row = dict(case=key, run=n, verify_ms=float(verify), tokens=int(tokens), steps=int(steps),
                   tps=float(speed), sha256=digest, match=baseline == (digest, steps))
        print(json.dumps(row), flush=True)
        if not row["match"] or row["tokens"] != 192:
            raise RuntimeError(f"Output or step count changed: {path}")
        samples[key].append(float(verify))
print(json.dumps({"median_verify_ms": {k: statistics.median(v) for k, v in samples.items()}}))

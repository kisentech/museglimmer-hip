"""Profile DFlash and inter-GPU verify waits on a reproducible coding prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name")
parser.add_argument("--binary", default="build/museglimmer-hip")
parser.add_argument("--lines", type=int, default=1960)
parser.add_argument("--tokens", type=int, default=256)
args = parser.parse_args()
out = Path(os.environ.get("RESULT_DIR", "build/balance"))
out.mkdir(parents=True, exist_ok=True)
model = os.environ.get("MODEL_DIR", os.path.expanduser("~/ngram/Muse-Glimmer-1.5-30B-INT4"))
prompt = "\n".join(f"def test_cache_{i}(): assert lookup({i}) == records[{i}].value" for i in range(args.lines))
prompt += "\nWrite a complete implementation of the cache with eviction, detailed comments and unit tests in Python.\n"
log = out / f"{args.name}.log"
with log.open("w") as f:
    subprocess.run([args.binary, model, "--dflash", os.environ.get("DFLASH_DIR", model+"-assistant"),
                    "--ctx", "65536", "--kv", "fq4", "--temp", "0", "--gen", str(args.tokens),
                    "--prompt", prompt], env=dict(os.environ, MUSE_PROFILE_DF2="1"),
                   stdout=f, stderr=f, timeout=360, check=True)
text = log.read_text()
body = text.split("tokens): ", 1)[1].split("\n[DF2 n=")[0]
body = re.sub(r"\[df2-sel [^\]]+\] ", "", body)
profile = re.search(r"\[DF2 n=(\d+) ms/step\](.*)", text)
pp, tokens, speed, accepted, drafted = re.search(
    r"stats: pp=(\d+).*gen=(\d+) \([\d.]+ ms, ([\d.]+) t/s\) .*draft=(\d+)/(\d+)", text).groups()
metrics = dict(name=args.name, prompt=int(pp), tokens=int(tokens), tps=float(speed),
               steps=int(profile[1]), accepted=int(accepted), drafted=int(drafted),
               sha256=hashlib.sha256(body.encode()).hexdigest())
metrics.update({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", profile[2])})
(out / f"{args.name}.json").write_text(json.dumps(metrics, indent=2)+"\n")
print(metrics)

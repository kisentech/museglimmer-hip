#!/usr/bin/env python3
"""Compare C++ museglimmer-hip tokenizer (--tokenize-stdin) against a Python oracle of tokenizer.json."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import unicodedata


def build_byte_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class OracleTokenizer:
    def __init__(self, model_dir: pathlib.Path):
        data = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab = dict(data["model"]["vocab"])
        self.specials = []
        for t in data.get("added_tokens", []):
            self.vocab[t["content"]] = t["id"]
            if t.get("special") or (len(t["content"]) >= 4 and t["content"].startswith("<|")):
                self.specials.append((t["content"], t["id"]))
        self.specials.sort(key=lambda x: -len(x[0]))
        self.bpe_ranks = {}
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = rank
        self.b2u = build_byte_to_unicode()
        self.bpe_cache = {}
        self._regex_mod = None
        try:
            import regex as _regex  # type: ignore
            pat = data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
            self._regex_mod = _regex.compile(pat)
        except Exception:
            self._regex_mod = None

    @staticmethod
    def _cat(ch: str) -> str:
        return unicodedata.category(ch)

    def _pretokenize_py(self, text: str):
        if self._regex_mod is not None:
            return self._regex_mod.findall(text)
        # Pure-stdlib unicodedata oracle of the exact o200k_base regex
        def is_nl(c): return c in ("\r", "\n")
        def is_ws(c): return c.isspace()
        def is_num(c): return unicodedata.category(c)[0] == "N"
        def is_L(c): return unicodedata.category(c)[0] == "L"
        def is_U(c): return unicodedata.category(c) in ("Lu", "Lt", "Lm", "Lo") or unicodedata.category(c)[0] == "M"
        def is_Lc(c): return unicodedata.category(c) in ("Ll", "Lm", "Lo") or unicodedata.category(c)[0] == "M"

        def match_contr(s, p):
            if p + 1 >= len(s) or s[p] != "'":
                return 0
            c1 = s[p + 1].lower()
            if c1 in ("s", "t", "m", "d"):
                return 2
            if p + 2 < len(s) and s[p + 1 : p + 3].lower() in ("re", "ve", "ll"):
                return 3
            return 0

        def match_alt1(s, st):
            j = st
            last_l = False
            while j < len(s) and is_U(s[j]):
                last_l = is_Lc(s[j])
                j += 1
            ls = j
            while j < len(s) and is_Lc(s[j]):
                j += 1
            if j > ls or (j > st and last_l):
                return j
            return -1

        def match_alt2(s, st):
            j = st
            while j < len(s) and is_U(s[j]):
                j += 1
            if j == st:
                return -1
            while j < len(s) and is_Lc(s[j]):
                j += 1
            return j

        out = []
        n = len(text)
        i = 0
        while i < n:
            c = text[i]
            can_pre = not is_nl(c) and not is_L(c) and not is_num(c)
            end = match_alt1(text, i + 1) if (can_pre and i + 1 < n) else -1
            if end < 0:
                end = match_alt1(text, i)
            if end >= 0:
                end += match_contr(text, end)
                out.append(text[i:end])
                i = end
                continue
            end = match_alt2(text, i + 1) if (can_pre and i + 1 < n) else -1
            if end < 0:
                end = match_alt2(text, i)
            if end >= 0:
                end += match_contr(text, end)
                out.append(text[i:end])
                i = end
                continue
            if is_num(c):
                j = i + 1
                while j < n and j - i < 3 and is_num(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if (c == " " and i + 1 < n and not is_ws(text[i + 1]) and not is_L(text[i + 1]) and not is_num(text[i + 1])) or (
                not is_ws(c) and not is_L(c) and not is_num(c)
            ):
                j = i + 1 if c == " " else i
                while j < n and not is_ws(text[j]) and not is_L(text[j]) and not is_num(text[j]):
                    j += 1
                while j < n and text[j] in ("\r", "\n", "/"):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if is_ws(c):
                j = i
                last_nl = -1
                prev = i
                wc = 0
                while j < n and is_ws(text[j]):
                    prev = j
                    if is_nl(text[j]):
                        last_nl = j + 1
                    j += 1
                    wc += 1
                if last_nl >= 0:
                    out.append(text[i:last_nl])
                    i = last_nl
                elif j < n and wc > 1:
                    out.append(text[i:prev])
                    i = prev
                else:
                    out.append(text[i:j])
                    i = j
                continue
            out.append(c)
            i += 1
        return out

    def _bpe(self, token: str):
        if token in self.bpe_cache:
            return self.bpe_cache[token]
        if token in self.vocab:
            res = [self.vocab[token]]
            self.bpe_cache[token] = res
            return res
        word = list(token)
        while len(word) > 1:
            best = None
            best_rank = 1 << 30
            for idx in range(len(word) - 1):
                r = self.bpe_ranks.get((word[idx], word[idx + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best = idx
            if best is None:
                break
            word[best] = word[best] + word[best + 1]
            del word[best + 1]
        res = [self.vocab[w] for w in word if w in self.vocab]
        self.bpe_cache[token] = res
        return res

    def encode(self, text: str):
        out = []
        pos = 0
        plain_start = 0
        n = len(text)
        while pos < n:
            matched = False
            if text[pos] == "<":
                for sp, sid in self.specials:
                    if text.startswith(sp, pos):
                        if pos > plain_start:
                            out.extend(self._encode_plain(text[plain_start:pos]))
                        out.append(sid)
                        pos += len(sp)
                        plain_start = pos
                        matched = True
                        break
            if not matched:
                pos += 1
        if plain_start < n:
            out.extend(self._encode_plain(text[plain_start:]))
        return out

    def _encode_plain(self, text: str):
        out = []
        for ch in self._pretokenize_py(text):
            mapped = "".join(self.b2u[b] for b in ch.encode("utf-8"))
            out.extend(self._bpe(mapped))
        return out


def collect_lines(repo_dir: pathlib.Path, model_dir: pathlib.Path):
    lines = []
    # Synthetic edge cases: camelCase, contractions, punctuation, Japanese, emoji, decomposed accents
    lines.extend([
        "don't stop I'm you've they'll we're it's he'd DON'T",
        "camelCase parseJSON getHTTPResponse hipMemcpyAsync kMaxBatch",
        "x = 1; y = (a + b) / c; foo({\"k\": [1, 2, 3]})",
        "path/to/file.cpp/// next",
        "光合成は植物が太陽の光を使って二酸化炭素と水から養分を作ることです。",
        "Emoji test: 🚀🔥✨👨‍👩‍👧‍👦 café e\u0301 na\u00efve a\u0308\u0323",
        "Numbers: 1 12 123 1234 12345 123456 ０１２３４５",
        "Spaces:   leading  two   three\tand\u00a0nbsp\u3000ideographic",
        "Specials: <|start|>user<|message|>hello<|eot|>",
    ])
    globs = [
        repo_dir.glob("src/**/*.cpp"),
        repo_dir.glob("src/**/*.hip"),
        repo_dir.glob("include/**/*.hpp"),
        repo_dir.glob("bench/*.py"),
        repo_dir.glob("*.sh"),
        repo_dir.glob("*.md"),
    ]
    for g in globs:
        for p in sorted(g):
            if p.name == "unicode_ranges.hpp":
                continue
            try:
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    lines.append(ln)
            except Exception:
                pass
    for extra in [model_dir / "chat_template.jinja", model_dir / "README.md"]:
        if extra.exists():
            lines.extend(extra.read_text(encoding="utf-8", errors="replace").splitlines())
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/museglimmer-hip")
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "./Muse-Glimmer-1.5-30B-INT4"))
    args = ap.parse_args()

    repo_dir = pathlib.Path(__file__).resolve().parent.parent
    model_dir = pathlib.Path(args.model_dir)
    oracle = OracleTokenizer(model_dir)
    lines = collect_lines(repo_dir, model_dir)
    print(f"Checking {len(lines)} lines (oracle={'regex' if oracle._regex_mod else 'unicodedata'})...")

    proc = subprocess.run(
        [str(repo_dir / args.bin), str(model_dir), "--tokenize-stdin"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    cpp_lines = proc.stdout.splitlines()
    if len(cpp_lines) != len(lines):
        print(f"FAIL: line count mismatch {len(cpp_lines)} != {len(lines)}", file=sys.stderr)
        sys.exit(1)

    diffs = 0
    tot_ref = 0
    tot_cpp = 0
    for idx, (line, cpp_s) in enumerate(zip(lines, cpp_lines)):
        ref_ids = oracle.encode(line)
        cpp_ids = [int(x) for x in cpp_s.split()] if cpp_s.strip() else []
        tot_ref += len(ref_ids)
        tot_cpp += len(cpp_ids)
        if ref_ids != cpp_ids:
            diffs += 1
            if diffs <= 10:
                print(f"DIFF line {idx}: {line!r}\n  ref={ref_ids}\n  cpp={cpp_ids}")

    print(f"Total tokens: ref={tot_ref}, cpp={tot_cpp} | Diff lines: {diffs}/{len(lines)}")
    sys.exit(0 if diffs == 0 else 1)


if __name__ == "__main__":
    main()

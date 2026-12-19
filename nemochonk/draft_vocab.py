#!/usr/bin/env python3
"""draft_vocab.py: build the token list for the pruned-vocabulary MTP draft head (nemochonk/patch_draft_vocab.py).

The draft head only proposes tokens; the full model verifies every one with its full 262,144-token head, so the list can
only change how many drafts are accepted, never the output. The list should hold the tokens Mistral 5 Nano actually writes.

  collect  (stdlib, anywhere that reaches the API): send a varied prompt mix (AtCoder statements, GSM8K questions, code
           edits over Python stdlib snippets, short agent-style tasks), effort `high`, card sampling, and save each
           response's reasoning + content. Prompts alternate between a train and a test split.
  build    (inside the nemochonk container, needs mistral_common): tokenize with the checkpoint's tekken.json, count train
           tokens, write the top-N ids (+ every control and byte token) as JSON, and report coverage on the test split
           (and on any extra text files), i.e. the share of generated tokens a pruned draft could still propose.

  nemochonk/draft_vocab.py collect --atc atc147.jsonl --gsm gsm8k_test.jsonl --code quality/corpus.jsonl --out gen.jsonl
  python draft_vocab.py build --gen gen.jsonl --tekken /model/tekken.json --sizes 16384,32768,65536 --out vocab
"""
import argparse, json, os, random, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

AGENT = [
    "You are a coding agent working in a Python repository. The test `tests/test_cache.py::test_ttl_expiry` fails with "
    "`AssertionError: expected None, got 'v'`. Explain how you would investigate, then write the fix for an LRU cache whose "
    "`get` forgets to check the entry's expiry time.",
    "Write a bash script that finds every `*.log` file older than 14 days under a directory given as the first argument, "
    "compresses them with gzip, and prints a summary of how much space was saved. Handle spaces in file names.",
    "Review this TypeScript function and rewrite it to be correct and idiomatic: `function sum(xs) { let t; for (i in xs) "
    "t += xs[i]; return t }`. Add types and a unit test with vitest.",
    "Design a small REST API in Go for a todo list (create, list, complete, delete) using only the standard library. Write "
    "the full main.go with handlers, an in-memory store guarded by a mutex, and JSON encoding.",
    "Explain the difference between a mutex and a semaphore, then implement a bounded blocking queue in Python with "
    "threading.Condition, with put/get timeouts, and show a producer/consumer example.",
    "A SQL query `SELECT * FROM orders o JOIN customers c ON o.customer_id = c.id WHERE c.country = 'CA' ORDER BY o.created_at "
    "DESC LIMIT 50` is slow on a 40M-row table. Propose indexes and rewrite it if useful; explain your reasoning.",
    "Write a Rust function that parses a semantic version string like `1.12.3-beta.2+build.5` into a struct, with errors "
    "for invalid input, and a few tests.",
    "Refactor a 300-line Python function that mixes HTTP calls, parsing and database writes into testable pieces. Describe "
    "the new structure, then write the skeleton with type hints and docstrings.",
]


def prompts(args):
    out = []
    atc = [json.loads(l) for l in open(args.atc)] if args.atc else []
    gsm = [json.loads(l) for l in open(args.gsm)] if args.gsm else []
    code = [json.loads(l) for l in open(args.code)] if args.code else []
    rnd = random.Random(7)
    for r in rnd.sample(atc, min(args.n_atc, len(atc))):
        out.append(("atc", "Solve this competitive programming problem in Python 3, reading stdin and writing stdout.\n\n"
                    + r["question"]))
    for r in rnd.sample(gsm, min(args.n_gsm, len(gsm))):
        out.append(("gsm8k", r["question"]))
    for r in rnd.sample(code, min(args.n_code, len(code))):
        snippet = r["text"][:4000]
        task = rnd.choice(["Explain what this code does, then point out one bug risk and fix it.",
                           "Add type hints and docstrings to this code and simplify anything that can be simplified.",
                           "Write pytest unit tests for the main functions in this code."])
        out.append(("code_edit", f"{task}\n\n```python\n{snippet}\n```"))
    for p in AGENT:
        out.append(("agent", p))
    rnd.shuffle(out)
    return [dict(i=i, split="train" if i % 2 == 0 else "test", kind=k, prompt=p) for i, (k, p) in enumerate(out)]


def collect(args):
    api, key = os.environ["API"].rstrip("/"), os.environ.get("API_KEY", "")
    items = prompts(args)
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["i"] for l in open(args.out)}
    lock = threading.Lock()

    def one(it):
        body = {"model": args.model, "messages": [{"role": "user", "content": it["prompt"]}], "reasoning_effort": "high",
                "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "max_tokens": args.max_tokens, "seed": it["i"]}
        req = urllib.request.Request(api + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
        d = json.load(urllib.request.urlopen(req, timeout=1800))
        m = d["choices"][0]["message"]
        rec = dict(it, reasoning=m.get("reasoning") or m.get("reasoning_content") or "", content=m.get("content") or "",
                   completion_tokens=d["usage"]["completion_tokens"])
        with lock, open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{it['i']:3d} {it['split']:5s} {it['kind']:9s} {rec['completion_tokens']:6d} tokens", flush=True)

    todo = [it for it in items if it["i"] not in done]
    print(f"{len(items)} prompts, {len(todo)} to do", flush=True)
    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))


def build(args):
    from collections import Counter
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tok = Tekkenizer.from_file(args.tekken)
    nspecial = tok.num_special_tokens
    vocab = tok.n_words
    enc = lambda s: tok.encode(s, bos=False, eos=False) if s else []
    recs = [json.loads(l) for l in open(args.gen)]
    split = {"train": [], "test": []}
    for r in recs:
        split[r["split"]].append(enc(r["reasoning"]) + enc(r["content"]))
    train = Counter(t for ids in split["train"] for t in ids)
    test_ids = [t for ids in split["test"] for t in ids]
    extra = {}
    for path in args.extra or []:
        extra[os.path.basename(path)] = [t for l in open(path) for t in enc(l)]
    print(f"vocab {vocab}, special {nspecial}; train tokens {sum(train.values())} ({len(train)} distinct), "
          f"test tokens {len(test_ids)}")
    always = set(range(nspecial + 256))  # control tokens and the 256 byte tokens
    ranked = [t for t, _ in train.most_common() if t not in always]
    if args.generic:  # then the rest by frequency in a large generic code + prose corpus (files or directories)
        gen_counts, budget = Counter(), args.generic_max_mb * 1_000_000
        exts = (".py", ".md", ".rst", ".txt", ".ts", ".js", ".go", ".rs", ".sh", ".c", ".h", ".cpp", ".java", ".json", ".jsonl", ".yaml", ".toml")
        files = []
        for root in args.generic:
            if os.path.isfile(root):
                files.append(root)
            for dp, _, fns in os.walk(root):
                files += [os.path.join(dp, f) for f in fns if f.endswith(exts)]
        random.Random(1).shuffle(files)
        used = 0
        for fp in files:
            try:
                text = open(fp, errors="ignore").read()
            except OSError:
                continue
            if used + len(text) > budget:
                continue
            used += len(text)
            for i in range(0, len(text), 200_000):
                gen_counts.update(enc(text[i:i + 200_000]))
        seen = set(ranked) | always
        ranked += [t for t, _ in gen_counts.most_common() if t not in seen]
        print(f"generic corpus: {used / 1e6:.1f} MB, {sum(gen_counts.values())} tokens, {len(gen_counts)} distinct")
    report = {}
    for n in [int(x) for x in args.sizes.split(",")]:
        if args.tp > 1:  # vocab-parallel head: rank r holds ids [r*V/tp, (r+1)*V/tp); a step waits for the busiest rank,
            q, shard = n // args.tp, vocab // args.tp  # so give every rank the same number of rows (its own top tokens)
            per = [[t for t in always if t // shard == r] for r in range(args.tp)]
            for t in ranked:
                r = t // shard
                if len(per[r]) < q:
                    per[r].append(t)
            keep = sorted(t for p in per for t in p)
        else:
            keep = sorted(always | set(ranked[: max(0, n - len(always))]))
        if len(keep) < n:  # fill up with the lowest-rank merges (tekken orders merges by frequency)
            have = set(keep)
            fill = [t for t in range(nspecial + 256, vocab) if t not in have][: n - len(have)]
            keep = sorted(have | set(fill))
        s = set(keep)
        cov = {"test": sum(t in s for t in test_ids) / max(1, len(test_ids))}
        for k, ids in extra.items():
            cov[k] = sum(t in s for t in ids) / max(1, len(ids))
        rank_s = set(range(n))  # baseline: the first n ids (merge rank only, no data)
        cov["test_first_n_ids"] = sum(t in rank_s for t in test_ids) / max(1, len(test_ids))
        report[n] = {k: round(v, 5) for k, v in cov.items()}
        print(n, report[n])
        with open(f"{args.out}{n // 1024}k.json", "w") as f:
            json.dump({"vocab_size": vocab, "n": len(keep), "source": os.path.basename(args.gen), "token_ids": keep}, f)
    with open(f"{args.out}-coverage.json", "w") as f:
        json.dump({"train_tokens": sum(train.values()), "test_tokens": len(test_ids), "coverage": report}, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--atc"); c.add_argument("--gsm"); c.add_argument("--code")
    c.add_argument("--n-atc", type=int, default=24); c.add_argument("--n-gsm", type=int, default=16)
    c.add_argument("--n-code", type=int, default=24)
    c.add_argument("--model", default="nemochonk-nano"); c.add_argument("--max-tokens", type=int, default=6000)
    c.add_argument("--concurrency", type=int, default=8); c.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gen", required=True); b.add_argument("--tekken", required=True)
    b.add_argument("--sizes", default="16384,32768,65536"); b.add_argument("--extra", nargs="*")
    b.add_argument("--generic", nargs="*", help="files/directories of code and prose for the fill-up ranking")
    b.add_argument("--generic-max-mb", type=int, default=60)
    b.add_argument("--tp", type=int, default=1, help="balance the list across this many vocab-parallel ranks")
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else build(a)


if __name__ == "__main__":
    main()

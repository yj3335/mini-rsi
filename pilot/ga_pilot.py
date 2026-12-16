"""Gate A pilot (plan §13.2, M3): sample edits with prompt v1 and write applied candidates to disk.

How it works: strip the vendored airbench94 (comments, docstrings, __main__ block), draw one edit
focus per sample, render the v1 prompt, sample with vLLM using one seed per request, then parse and
apply each completion to the stripped base. Writes `base.py` (the stripped control), one `<cid>.py` per
applied candidate, and `samples.json` with every completion and its parse/apply status.

Run on HPC with the venv:  PYTHONPATH=src python pilot/ga_pilot.py --out runs/ga_pilot --n 256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from minirsi.edits import apply_proposal, parse_proposal
from minirsi.task.prompts import build_messages, focus_weights, same_code, strip_source

UPSTREAM = Path(__file__).resolve().parents[1] / "src/minirsi/task/upstream/airbench94.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem", type=float, default=0.85)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--ref_time", type=float, default=4.92)  # measured cold, benchmark off, torch 2.14
    ap.add_argument("--ref_acc", type=float, default=0.940)
    a = ap.parse_args()

    original = UPSTREAM.read_text()
    base = strip_source(original)
    assert same_code(original, base), "stripping changed code"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "base.py").write_text(base)

    names, weights = focus_weights()
    rng = np.random.default_rng(a.seed)
    foci = [str(x) for x in rng.choice(names, size=a.n, p=weights)]
    seeds = [int(s) for s in np.random.SeedSequence(a.seed).generate_state(a.n)]

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=a.model, max_model_len=12288, gpu_memory_utilization=a.mem, seed=a.seed)
    load_s = time.time() - t0
    msgs = [build_messages(base, a.ref_time, a.ref_acc, f) for f in foci]
    params = [SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, seed=s) for s in seeds]
    t1 = time.time()
    outs = llm.chat(msgs, params)
    gen_s = time.time() - t1
    prompt_tokens = len(outs[0].prompt_token_ids)

    samples, stats = [], Counter()
    for i, (o, focus, seed) in enumerate(zip(outs, foci, seeds, strict=True)):
        c = o.outputs[0]
        prop = parse_proposal(c.text)
        res = apply_proposal(base, prop)
        stats[res.status] += 1
        cid = hashlib.sha256((focus + c.text).encode()).hexdigest()[:12]
        if res.status == "ok":
            (out / f"{cid}.py").write_text(res.source)
        samples.append(
            dict(i=i, cid=cid, focus=focus, seed=seed, status=res.status, match_modes=list(res.match_modes),
                 n_blocks=len(prop.blocks), tokens=len(c.token_ids), finish=c.finish_reason, text=c.text)
        )
    json.dump(samples, open(out / "samples.json", "w"), indent=1)
    summary = dict(model=a.model, n=a.n, load_s=round(load_s, 1), gen_s=round(gen_s, 1),
                   prompt_tokens=prompt_tokens, stats=dict(stats),
                   mean_tokens=float(np.mean([s["tokens"] for s in samples])),
                   truncated=sum(s["finish"] == "length" for s in samples),
                   distinct_candidates=len({s["cid"] for s in samples if s["status"] == "ok"}))
    json.dump(summary, open(out / "sample_summary.json", "w"), indent=1)
    print("SAMPLE_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

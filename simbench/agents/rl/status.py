"""Print a compact training status per task from logs/*.jsonl."""
import glob
import json
import sys

names = sys.argv[1:] or ["A", "B", "C"]
for n in names:
    rows = [json.loads(l) for f in glob.glob(f"/data/sonic/simbench/agents/rl/logs/{n}.jsonl") for l in open(f)]
    tasks = sorted({r["task"] for r in rows})
    for t in tasks:
        ev = [(r["step"] // 1000, r["eval_sr"]) for r in rows if r["task"] == t and "eval_sr" in r]
        tr = [r for r in rows if r["task"] == t and "train_sr" in r]
        last = tr[-1] if tr else {}
        print(f"{n} {t:26s} step {last.get('step', 0) // 1000}k train_sr {last.get('train_sr')} ret {last.get('train_ret') or 0:.0f} "
              f"q {last.get('q', 0):.0f} alpha {last.get('alpha', 0):.3f} | evals {ev[-8:]}")

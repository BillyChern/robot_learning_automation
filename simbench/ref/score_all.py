"""Held-out scores of every agent-written expert, with attempts and wall time from the harness log."""
import json, os, subprocess, sys
out = {}
root = "/data/sonic/simbench/agents"
for t in sorted(os.listdir(root)):
    d = f"{root}/{t}"
    if not os.path.exists(f"{d}/expert.py"): continue
    r = subprocess.run([sys.executable, "/data/sonic/simbench/ref/score.py", "expert:make", t], cwd=d, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "/data/sonic/simbench/ref"})
    res = json.loads(r.stdout.strip().splitlines()[-1])
    L = [json.loads(l) for l in open(f"{d}/bench_log.jsonl")]
    res.update(evals=len(L), minutes=round((L[-1]["t"] - L[0]["t"]) / 60, 1), lines=sum(1 for _ in open(f"{d}/expert.py")))
    out[t] = res; print(t, res["successes"], res["mean_steps_success"], res["evals"], res["minutes"], flush=True)
json.dump(out, open("/data/sonic/simbench/ref/expert_scores.json", "w"), indent=1)

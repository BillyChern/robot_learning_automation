"""Held-out scores of the accepted experts of an open-model run: score_open.py ROOT"""
import glob, json, os, subprocess, sys
root = sys.argv[1]; out = {}
for f in sorted(glob.glob(f"/data/sonic/simbench/agents_open/{root}/*/result.json")):
    r = json.load(open(f))
    if not r["accepted"]: continue
    d = os.path.dirname(f); subprocess.run(["rm", "-rf", d + "/__pycache__"])
    p = subprocess.run([sys.executable, "/data/sonic/simbench/ref/score.py", "expert:make", r["task"]], cwd=d, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "/data/sonic/simbench/ref"})
    s = json.loads(p.stdout.strip().splitlines()[-1]); out[r["task"]] = dict(successes=s["successes"], steps=s["mean_steps_success"], attempts=r["attempts"])
    print(root, r["task"], s["successes"], r["attempts"], flush=True)
json.dump(out, open(f"/data/sonic/simbench/ref/open_{root}.json", "w"), indent=1)
print(root, "tasks", len(out), "held-out", sum(v["successes"] for v in out.values()), "of", 100 * len(out))

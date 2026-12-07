"""Dev evaluation of the final policies and report/curves generation."""
import glob
import json
import os
import sys

import bench

HERE = os.path.dirname(os.path.abspath(__file__))


SKIP = json.load(open(f"{HERE}/skip_logs.json")) if os.path.exists(f"{HERE}/skip_logs.json") else {}


def curves():
    """Per task [env_steps, eval_success] points from the training logs of the final run lineage."""
    out = {t: [] for t in bench.TASKS}
    for f in sorted(glob.glob(f"{HERE}/logs/*.jsonl")):
        name = os.path.basename(f)[:-6]
        if "sanity" in f or "dbg" in f:
            continue
        for line in open(f):
            r = json.loads(line)
            if "eval_sr" in r and r["task"] in out and name not in SKIP.get(r["task"], []):
                out[r["task"]].append([r["step"], r["eval_sr"]])
    return {t: sorted(v) for t, v in out.items()}


def main(tasks, workers):
    os.chdir(HERE)
    rep = json.load(open("report.json")) if os.path.exists("report.json") else {"per_task": {}}
    for t in tasks:
        r = bench.evaluate("rl_policy:make", t, range(0, 200), workers=workers)
        import torch
        extra = json.load(open("extra_steps.json")).get(t, 0) if os.path.exists("extra_steps.json") else 0
        total = extra
        for f in glob.glob(f"ckpt/{t}*/full.pt"):  # every run on this task counts toward its budget
            ck = torch.load(f, weights_only=False)
            total += ck["steps"] + ck["eval_steps"]
        rep["per_task"][t] = {"dev_success_rate": r["success_rate"], "env_steps": int(total),
                              "mean_steps_success": r["mean_steps_success"]}
        print(t, rep["per_task"][t], flush=True)
        json.dump(rep, open("report.json", "w"), indent=1)
    json.dump(curves(), open("curves.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else list(bench.TASKS), int(sys.argv[2]) if len(sys.argv) > 2 else 8)

"""Pick the final checkpoint per task among candidate actor files by deterministic dev success."""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import bench

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(args):
    path, task, vs = args
    sys.path.insert(0, HERE)
    import rl_policy
    import torch
    torch.set_num_threads(1)
    p, env = rl_policy.Policy(path), bench.TaskEnv(task)
    return [bench.rollout(p, task, v, env=env)["success"] for v in vs]


def score(path, task, vs, workers):
    chunks = [vs[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        res = [s for part in ex.map(_run, [(path, task, c) for c in chunks]) for s in part]
    return sum(res) / len(res)


if __name__ == "__main__":
    task, workers, cands = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    vs = list(range(0, 200, 2))
    scores = {c: score(f"{HERE}/ckpt/{c}", task, vs, workers) for c in cands}
    print(task, json.dumps(scores), flush=True)
    best = max(cands, key=lambda c: scores[c])
    shutil.copy(f"{HERE}/ckpt/{best}", f"{HERE}/ckpt/{task}/final.pt")
    open(f"{HERE}/ckpt/{task}/final_src", "w").write(best + "\n")
    print("chose", best, flush=True)

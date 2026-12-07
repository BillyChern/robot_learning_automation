"""Generic imitation learning with DAgger: expert demos (with action noise), MLP behaviour cloning, expert take-over corrections."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import importlib.util
import json
import time
from multiprocessing import get_context

import numpy as np

import bench
from policy import HERE, Policy, features

N_DEMOS, ROUNDS, ROLLOUTS, TARGET = 100, 5, 50, 0.95
DEMO_NOISE = [0.0, 0.1, 0.2, 0.3]       # xyz action noise per demo, cycled; labels are always the clean expert action
RETRIES = 10                            # rollouts per round reserved for earlier hand-overs after a failed take-over
EVAL = range(100, 200)
ENSEMBLE = 5                            # MLPs averaged at run time
POST = 20                               # expert steps recorded after success, so the success boundary is covered


def load_expert(expert_dir, task):
    spec = importlib.util.spec_from_file_location(f"expert_{os.getpid()}", os.path.join(expert_dir, "expert.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make(task)


def expert_act(expert, obs):
    return np.clip(np.asarray(expert.act(obs), dtype=np.float32), -1, 1)


_W = {}


def _env(task, expert_dir):
    if "env" not in _W:
        _W["env"], _W["expert"] = bench.TaskEnv(task), load_expert(expert_dir, task)
    return _W["env"], _W["expert"]


def demo_episode(args):
    """Expert from the start; executed action gets noise, the recorded label is the expert's own action."""
    task, expert_dir, v, sigma = args
    env, expert = _env(task, expert_dir)
    rng = np.random.default_rng(1000 + v)
    obs = env.reset(v)
    if hasattr(expert, "reset"):
        expert.reset()
    O, A, done = [], [], None
    for t in range(bench.MAX_STEPS):
        a = expert_act(expert, obs)
        O.append(obs.copy()); A.append(a)
        ex = a.copy()
        ex[:3] += sigma * rng.standard_normal(3)
        obs, _, ok, _ = env.step(np.clip(ex, -1, 1))
        if ok and done is None:
            done = t + 1
        if done is not None and t + 1 >= done + POST:
            break
    if done is None:
        return {"v": v, "success": False}
    return {"v": v, "success": True, "obs": np.array(O), "act": np.array(A), "steps": done}


def stuck(hist, t, win=25):
    """No hand or object progress over the last `win` steps."""
    if t < win:
        return False
    a, b = hist[t - win], hist[t]
    return np.linalg.norm(a[0:3] - b[0:3]) < 0.01 and np.linalg.norm(a[4:7] - b[4:7]) < 0.005 \
        and np.linalg.norm(a[11:14] - b[11:14]) < 0.005


def dagger_episode(args):
    """Learned policy runs until stuck, a time cap, or a forced step; then the reset expert takes over and finishes."""
    task, expert_dir, policy_path, v, (cap, win), forced = args
    env, expert = _env(task, expert_dir)
    pol = Policy(policy_path)
    obs = env.reset(v)
    hist, t = [obs.copy()], 0
    while t < bench.MAX_STEPS:
        if (forced is not None and t >= forced) or (forced is None and (t >= cap or stuck(hist, t, win))):
            break
        obs, _, ok, _ = env.step(pol.act(obs))
        t += 1
        hist.append(obs.copy())
        if ok:
            return {"v": v, "policy_success": True, "handover": None, "success": True}
    handover = t
    if hasattr(expert, "reset"):
        expert.reset()
    O, A, done = [], [], None
    while t < bench.MAX_STEPS:
        a = expert_act(expert, obs)
        O.append(obs.copy()); A.append(a)
        obs, _, ok, _ = env.step(a)
        t += 1
        if ok and done is None:
            done = t
        if done is not None and t >= done + POST:
            break
    if done is None:
        return {"v": v, "policy_success": False, "handover": handover, "success": False}
    return {"v": v, "policy_success": False, "handover": handover, "success": True, "obs": np.array(O), "act": np.array(A)}


def train(X, Y, W, seed, steps=20000, hidden=512, layers=3, n_nets=ENSEMBLE, batch=256, threads=8):
    """Fit an ensemble of MLPs in one batched model (own init and minibatches per member), weighted MSE."""
    import torch
    torch.set_num_threads(threads)
    dev = "cuda" if torch.cuda.is_available() and os.environ.get("LEARN_DEVICE", "cuda") == "cuda" else "cpu"
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-3, np.where(sd < 1e-8, 1.0, 1e-3), sd)
    Xn = torch.tensor(np.clip((F - mu) / sd, -10, 10), dtype=torch.float32, device=dev)
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)
    Wt = torch.tensor(W / W.mean(), dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    dims = [Xn.shape[1]] + [hidden] * layers + [Y.shape[1]]
    params = []
    for i in range(len(dims) - 1):
        bound = 1 / np.sqrt(dims[i])
        w = torch.empty(n_nets, dims[i], dims[i + 1], device=dev).uniform_(-bound, bound).requires_grad_()
        b = torch.empty(n_nets, 1, dims[i + 1], device=dev).uniform_(-bound, bound).requires_grad_()
        params += [w, b]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Xn), (n_nets, batch), generator=g, device=dev)
        h = Xn[idx]
        for i in range(0, len(params), 2):
            h = torch.baddbmm(params[i + 1], h, params[i])
            if i < len(params) - 2:
                h = torch.relu(h)
        loss = (Wt[idx][..., None] * (h - Yt[idx]) ** 2).mean() * n_nets
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    out = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "n_nets": n_nets, "n_layers": layers + 1}
    for k in range(n_nets):
        for i in range(layers + 1):
            out[f"w{k}_{i}"] = params[2 * i][k].detach().cpu().numpy()
            out[f"b{k}_{i}"] = params[2 * i + 1][k, 0].detach().cpu().numpy()
    return out


def evaluate(task, out_dir, workers):
    os.environ["LEARN_OUT"] = out_dir
    r = bench.evaluate("policy:make", task, EVAL, workers=workers)
    return r["success_rate"], r["failed_variations"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--expert-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demos", type=int, default=N_DEMOS, help="demo budget (lower only for testing DAgger)")
    p.add_argument("--target", type=float, default=TARGET)
    a = p.parse_args()
    expert_dir, out = os.path.abspath(a.expert_dir), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    os.chdir(HERE)
    t_start = time.time()
    log = open(os.path.join(out, "log.txt"), "a")

    def say(*msg):
        s = " ".join(str(m) for m in msg)
        print(f"[{a.task} {time.time() - t_start:6.0f}s] {s}", flush=True)
        log.write(s + "\n"); log.flush()

    pool = get_context("fork").Pool(a.workers)
    # Demonstrations: variations 0..99, noise level cycled; a failed noisy episode is retried clean.
    jobs = [(a.task, expert_dir, v, DEMO_NOISE[v % len(DEMO_NOISE)]) for v in range(min(a.demos, N_DEMOS))]
    demos = pool.map(demo_episode, jobs)
    retry = [(a.task, expert_dir, d["v"], 0.0) for d in demos if not d["success"]]
    demos = [d for d in demos if d["success"]] + [d for d in pool.map(demo_episode, retry) if d["success"]]
    if not demos:
        raise SystemExit("expert never succeeded")
    lens = np.array([d["steps"] for d in demos])
    p95 = np.percentile(lens, 95)
    cap = int(min(1.5 * p95 + 10, max(p95 + 10, bench.MAX_STEPS - p95)))
    # Stuck window: long enough that no expert demo ever looks stuck before its success.
    win = next((w for w in range(25, 200, 25)
                if not any(stuck(d["obs"], t, w) for d in demos for t in range(d["steps"]))), 200)
    handover = (cap, win)
    say(f"demos {len(demos)} steps mean {lens.mean():.0f} p95 {p95:.0f} handover cap {cap} stuck window {win}")
    X = [np.concatenate([d["obs"] for d in demos])]
    Y = [np.concatenate([d["act"] for d in demos])]
    W = [np.ones(len(X[0]))]

    path = os.path.join(out, "policy.npz")
    best, history, n_corr, corr_steps, rounds = -1.0, [], 0, 0, 0
    order, nxt = np.random.default_rng(a.seed).permutation(100), 0
    for r in range(ROUNDS + 1):
        t0 = time.time()
        w = train(np.concatenate(X), np.concatenate(Y), np.concatenate(W), seed=a.seed + 100 * r, threads=a.workers)
        np.savez(os.path.join(out, f"policy_r{r}.npz"), **w)
        np.savez(path, **w)
        sr, failed = evaluate(a.task, out, a.workers)
        say(f"round {r} train {time.time() - t0:.0f}s transitions {sum(len(x) for x in X)} eval {sr:.2f} failed {failed[:20]}")
        history.append(sr)
        if sr > best:
            best, best_r = sr, r
        if sr >= a.target or r == ROUNDS:
            break
        # DAgger round of 50 rollouts on training variations: 40 fresh, then failed take-overs retried with the
        # hand-over at half the step, then fresh variations for whatever budget is left.
        rounds += 1

        def fresh(n):
            nonlocal nxt
            vs = [int(order[(nxt + i) % 100]) for i in range(n)]
            nxt += n
            return pool.map(dagger_episode, [(a.task, expert_dir, path, v, handover, None) for v in vs]) if n else []
        res = fresh(ROLLOUTS - RETRIES)
        redo = [x for x in res if not x["success"]][:RETRIES]
        res += pool.map(dagger_episode, [(a.task, expert_dir, path, x["v"], handover, x["handover"] // 2) for x in redo])
        res += fresh(ROLLOUTS - len(res))
        got = [x for x in res if "obs" in x]
        for x in got:
            X.append(x["obs"]); Y.append(x["act"]); W.append(np.ones(len(x["obs"])))
        n_corr += len(got)
        corr_steps += sum(len(x["obs"]) for x in got)
        ps = sum(x["policy_success"] for x in res)
        say(f"dagger {r + 1}: policy ok {ps}/{len(res)} retries {len(redo)} corrections {len(got)} handovers {[x['handover'] for x in res if x['handover'] is not None][:20]}")
    pool.close()
    np.savez_compressed(os.path.join(out, "data.npz"), X=np.concatenate(X), Y=np.concatenate(Y))
    final = history[-1]
    if best_r != len(history) - 1:
        os.replace(os.path.join(out, f"policy_r{best_r}.npz"), path)
        final = best
    result = {"task": a.task, "demos": len(demos), "dagger_rounds": rounds, "corrections": n_corr,
              "correction_transitions": corr_steps, "transitions": int(sum(len(x) for x in X)),
              "bc_only_success": history[0], "final_success": final, "eval_variations": [EVAL.start, EVAL.stop - 1],
              "train_seconds": round(time.time() - t_start, 1), "success_history": history, "selected_round": best_r}
    json.dump(result, open(os.path.join(out, "result.json"), "w"), indent=1)
    say(json.dumps(result))


if __name__ == "__main__":
    main()

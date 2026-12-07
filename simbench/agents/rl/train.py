"""Multi-task-batched SAC trainer: one independent SAC agent per task, env workers in subprocesses."""
import argparse
import json
import os
import signal
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_VARS = list(range(4, 200, 8))  # 25 dev variations for periodic deterministic eval


def make_env(task):
    """bench.TaskEnv whose reset reuses cached task objects (bench's lru_cache is small)."""
    import bench

    class Env(bench.TaskEnv):
        _tasks = {}

        def reset(self, variation):
            b, i = divmod(int(variation), 50)
            key = (self.task, b)
            if key not in Env._tasks:
                Env._tasks[key] = bench._benchmark(self.task, b).train_tasks
            self.env.set_task(Env._tasks[key][i])
            obs, _ = self.env.reset()
            self.t = 0
            return obs

    return Env(task)


def shaped(task, r, info, cfg, obs=None, z0=None, y0=None, o0=None):
    """Training reward: harness reward plus optional success bonus and pick shaping from the observation."""
    if cfg.get("pick"):  # reach the object, then lift it while the gripper is at it
        d = float(np.linalg.norm(obs[0:3] - obs[4:7]))
        lift = float(np.clip((obs[6] - z0) / 0.05, 0, 1)) if d < 0.04 else 0.0
        r = r + cfg["pick"] * ((1 - np.tanh(10 * d)) + 2 * lift)
    if cfg.get("prog"):  # object progress toward the goal, relative to the initial distance
        d0 = float(np.linalg.norm(o0[4:7] - o0[36:39]))
        r = r + cfg["prog"] * float(np.clip(1 - np.linalg.norm(obs[4:7] - obs[36:39]) / max(d0, 1e-3), 0, 1))
    if cfg.get("pull"):  # drawer handle progress toward the open position (-y by 0.2)
        r = r + cfg["pull"] * float(np.clip((y0 - obs[5]) / 0.2, 0, 1))
    if cfg.get("succ_bonus"):
        r = r + cfg["succ_bonus"] * float(info["success"])
    return r * cfg.get("rscale", 1.0)


def worker(conn, slots, horizon, seed, cfgs):
    """slots: list of task names (one train env each). Eval envs are created per task on demand."""
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    envs = [make_env(t) for t in slots]
    eval_envs, ev_done = [], []
    pool = {}
    for t in set(slots):
        pool[t] = []
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs = [e.reset(rng.integers(200)) for e in envs]
            for e, o in zip(envs, obs):
                e.z0, e.y0, e.o0 = o[6], o[5], o.copy()
            conn.send(np.array(obs, dtype=np.float32))
        elif cmd == "step":
            n = len(envs)
            nxt = np.zeros((n, 39), np.float32); cur = np.zeros((n, 39), np.float32)
            rew = np.zeros(n, np.float32); suc = np.zeros(n, bool); end = np.zeros(n, bool)
            for j, e in enumerate(envs):
                if np.isnan(data[j][0]):  # task stopped: do not interact
                    continue
                o, r, s, info = e.step(data[j])
                nxt[j] = o; rew[j] = shaped(e.task, r, info, cfgs[e.task], o, e.z0, e.y0, e.o0); suc[j] = s
                if e.t >= horizon:
                    end[j] = True
                    o = e.reset(rng.integers(200))
                    e.z0, e.y0, e.o0 = o[6], o[5], o.copy()
                cur[j] = o
            conn.send((nxt, rew, suc, end, cur))
        elif cmd == "eval_reset":  # data: list of (task, variation)
            for t, e in zip([e.task for e in eval_envs], eval_envs):
                pool.setdefault(t, []).append(e)
            eval_envs = []
            obs = []
            for t, v in data:
                e = pool[t].pop() if pool.get(t) else make_env(t)
                eval_envs.append(e)
                obs.append(e.reset(v))
            ev_done = [False] * len(eval_envs)
            conn.send(np.array(obs, dtype=np.float32).reshape(-1, 39))
        elif cmd == "eval_step":
            obs = np.zeros((len(eval_envs), 39), np.float32)
            for j, e in enumerate(eval_envs):
                if ev_done[j]:
                    continue
                o, r, s, info = e.step(data[j])
                obs[j] = o
                ev_done[j] = s
            conn.send((obs, np.array(ev_done)))
        elif cmd == "close":
            break


class Pool:
    def __init__(self, tasks, n_env, n_workers, horizon, cfgs, seed):
        self.slot_task = np.repeat(np.arange(len(tasks)), n_env)  # slot -> task index
        order = np.arange(len(self.slot_task))
        self.assign = [order[w::n_workers] for w in range(n_workers)]
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, [tasks[self.slot_task[s]] for s in self.assign[w]], horizon,
                                                 seed * 1000 + w, cfgs), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
        self.tasks = tasks
        self.n = len(self.slot_task)

    def _gather(self, parts, n, assign=None):
        out = None
        for w, part in enumerate(parts):
            idx = (assign or self.assign)[w]
            if out is None:
                out = np.zeros((n,) + part.shape[1:], part.dtype)
            out[idx] = part
        return out

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return self._gather([c.recv() for c in self.conns], self.n)

    def step_send(self, actions):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[self.assign[w]]))

    def step_recv(self):
        parts = [c.recv() for c in self.conns]
        return [self._gather([p[i] for p in parts], self.n) for i in range(5)]

    def evaluate(self, sac, task_ids, variations, max_steps=500):
        """Deterministic success per (task, variation); returns sr per task id and env steps used."""
        import torch
        pairs = [(k, v) for k in task_ids for v in variations]
        nw = len(self.conns)
        self.eval_assign = [np.arange(len(pairs))[w::nw] for w in range(nw)]
        for w, c in enumerate(self.conns):
            c.send(("eval_reset", [(self.tasks[pairs[i][0]], pairs[i][1]) for i in self.eval_assign[w]]))
        obs = self._gather([c.recv() for c in self.conns], len(pairs), self.eval_assign)
        K, V = sac.k, len(variations)
        done = np.zeros(len(pairs), bool)
        steps = np.zeros(len(pairs), int)
        for t in range(max_steps):
            full = np.zeros((K, V, 39), np.float32)
            for j, k in enumerate(task_ids):
                full[k] = obs[j * V:(j + 1) * V]
            act = sac.act(full, deterministic=True)
            a = np.concatenate([act[k] for k in task_ids])
            for w, c in enumerate(self.conns):
                c.send(("eval_step", a[self.eval_assign[w]]))
            parts = [c.recv() for c in self.conns]
            obs = self._gather([p[0] for p in parts], len(pairs), self.eval_assign)
            steps += ~done
            done = self._gather([p[1] for p in parts], len(pairs), self.eval_assign)
            if done.all():
                break
        sr = {k: float(done[j * V:(j + 1) * V].mean()) for j, k in enumerate(task_ids)}
        used = {k: int(steps[j * V:(j + 1) * V].sum()) for j, k in enumerate(task_ids)}
        return sr, used

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n_env", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=250)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--updates", type=int, default=1, help="gradient updates per vector step")
    ap.add_argument("--max_steps", type=int, default=3_000_000, help="per task, train + eval")
    ap.add_argument("--warmup", type=int, default=10_000, help="random steps per task")
    ap.add_argument("--eval_every", type=int, default=50_000)
    ap.add_argument("--cap", type=int, default=1_000_000)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--cfg", default="{}", help="json: task -> {succ_bonus, rscale}")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="", help="checkpoint dir suffix")
    ap.add_argument("--fresh", default="", help="tasks not to resume")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sync_every", type=int, default=20)
    ap.add_argument("--solved_evals", type=int, default=4, help="stop a task after this many consecutive perfect evals")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    sys.path.insert(0, HERE)
    from sacb import SAC, Actor

    tasks = args.tasks.split(",")
    K, N, B = len(tasks), args.n_env, args.batch
    cfgs = {t: {} for t in tasks}
    cfgs.update(json.loads(args.cfg))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda"
    sac = SAC(K, dev, lr=args.lr, gamma=args.gamma, hid=args.hid)
    os.makedirs(f"{HERE}/ckpt", exist_ok=True); os.makedirs(f"{HERE}/logs", exist_ok=True)
    logf = open(f"{HERE}/logs/{args.name}.jsonl", "a")

    cap = args.cap
    W = 2 * 39 + 5
    buf = torch.zeros((K, cap, W), device=dev)
    ptr, size = 0, 0
    steps = np.zeros(K, np.int64); eval_steps = np.zeros(K, np.int64)
    best = np.full(K, -1.0); streak = np.zeros(K, int)
    active = np.ones(K, bool)
    sync_every = args.sync_every
    stage = torch.zeros((sync_every + 4, K, N, W)).pin_memory()
    meta_stage = torch.zeros((sync_every + 4, 2, K)).pin_memory()
    meta_t = torch.zeros((2, K), device=dev)
    cnt = np.zeros(K, np.int64); start0 = np.zeros(K, np.int64)
    ptr_t = torch.zeros((), dtype=torch.long, device=dev)
    rows = torch.zeros((K, N, W), device=dev)
    graph = None

    class CpuPolicy:
        """CPU copy of the batched actor, refreshed every sync_every iterations (no GPU sync per step)."""
        def __init__(self):
            self.k = K
            self.net = Actor(K, args.hid)

        def sync(self):
            with torch.no_grad():
                for d, s_ in zip(self.net.parameters(), sac.actor.parameters()):
                    d.copy_(s_.detach().cpu())

        @torch.no_grad()
        def act(self, o, deterministic=False):
            x = torch.from_numpy(np.ascontiguousarray(o, dtype=np.float32))
            return (self.net.mode(x) if deterministic else self.net.sample(x)[0]).numpy()

    pol = CpuPolicy()

    if args.resume:
        for k, t in enumerate(tasks):
            f = f"{HERE}/ckpt/{t}{args.tag}/full.pt"
            if not os.path.exists(f) or t in args.fresh.split(","):
                continue
            st = torch.load(f, weights_only=False)
            with torch.no_grad():
                for dst, src in zip(sac.actor.net.parameters(), st["actor"]):
                    dst[k].copy_(src)
                for dst, src in zip(sac.critic.net.parameters(), st["critic"]):
                    dst.view(K, 2, *dst.shape[1:])[k].copy_(src)
                for dst, src in zip(sac.target.net.parameters(), st["target"]):
                    dst.view(K, 2, *dst.shape[1:])[k].copy_(src)
                sac.log_alpha[k] = st["log_alpha"]
            steps[k], eval_steps[k], best[k] = st["steps"], st["eval_steps"], st["best"]
            bf = f"{HERE}/ckpt/{t}{args.tag}/buf.npy"
            if os.path.exists(bf):
                z = np.load(bf)
                n = min(len(z), cap)
                buf[k, :n] = torch.from_numpy(z[-n:]).to(dev)
                size = max(size, n); ptr = size % cap; cnt[k] = n
            print(f"resumed {t} at {steps[k]} steps, buffer {size}", flush=True)
    start0[cnt == 0] = ptr
    pol.sync()

    def save_task(k, full=False):
        t = tasks[k]
        os.makedirs(f"{HERE}/ckpt/{t}{args.tag}", exist_ok=True)
        if full:
            st = {"actor": [p[k].detach().cpu() for p in sac.actor.net.parameters()],
                  "critic": [p.view(K, 2, *p.shape[1:])[k].detach().cpu() for p in sac.critic.net.parameters()],
                  "target": [p.view(K, 2, *p.shape[1:])[k].detach().cpu() for p in sac.target.net.parameters()],
                  "log_alpha": sac.log_alpha[k].detach().cpu(), "steps": int(steps[k]),
                  "eval_steps": int(eval_steps[k]), "best": float(best[k])}
            torch.save(st, f"{HERE}/ckpt/{t}{args.tag}/full.pt")
            n = int(min(cnt[k], cap))
            idx = ((start0[k] if cnt[k] < cap else ptr) + np.arange(n)) % cap
            np.save(f"{HERE}/ckpt/{t}{args.tag}/buf.npy", buf[k].cpu().numpy()[idx])

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *a: stop.update(flag=True))

    pool = Pool(tasks, N, args.workers, args.horizon, cfgs, args.seed)
    obs = pool.reset()
    slot_task = pool.slot_task
    t0 = time.time()
    ep_ret = np.zeros(pool.n); ep_suc = np.zeros(pool.n, bool)
    recent = [[] for _ in range(K)]
    next_eval = (steps // args.eval_every + 1) * args.eval_every
    stats = None
    it = 0
    tm = np.zeros(5); ta = time.time()
    while not stop["flag"] and active.any():
        o3 = obs.reshape(K, N, 39)
        act = pol.act(o3)
        warm = steps < args.warmup
        if warm.any():
            act[warm] = np.random.uniform(-1, 1, (int(warm.sum()), N, 4)).astype(np.float32)
        act_flat = act.reshape(-1, 4).copy()
        act_flat[~active[slot_task]] = np.nan
        tm[0] += time.time() - ta; ta = time.time()
        pool.step_send(act_flat)
        tm[1] += time.time() - ta; ta = time.time()
        nxt, rew, suc, end, cur = pool.step_recv()
        tm[2] += time.time() - ta; ta = time.time()
        r = it % stage.shape[0]
        stage[r].copy_(torch.from_numpy(np.concatenate([o3, act, rew.reshape(K, N, 1), nxt.reshape(K, N, 39)], -1)))
        rows.copy_(stage[r], non_blocking=True)
        ptr_t.fill_(ptr)
        cnt += N
        st = np.where(cnt < cap, start0, (ptr + N) % cap)
        meta_stage[r, 0] = torch.from_numpy(st.astype(np.float32)); meta_stage[r, 1] = torch.from_numpy(np.minimum(cnt, cap).astype(np.float32))
        meta_t.copy_(meta_stage[r], non_blocking=True)
        if cnt.min() >= B and (steps + N).max() >= args.warmup:
            if graph is None:
                graph = sac.graph_update(buf, meta_t, B, args.updates, rows, ptr_t)
            stats = graph()  # writes rows into buf, then updates
        else:
            buf.index_copy_(1, (torch.arange(N, device=dev) + ptr) % cap, rows)
        ptr = (ptr + N) % cap; size = min(size + N, cap)
        steps += N * active
        ep_ret += rew; ep_suc |= suc
        for s in np.nonzero(end)[0]:
            recent[slot_task[s]].append((ep_ret[s], ep_suc[s]))
            recent[slot_task[s]] = recent[slot_task[s]][-20:]
            ep_ret[s] = 0; ep_suc[s] = False
        obs = cur
        tm[3] += time.time() - ta; ta = time.time()
        if it % sync_every == 0:
            pol.sync()
        tm[4] += time.time() - ta; ta = time.time()
        it += 1

        if it % 500 == 0 and stats is not None:
            el = time.time() - t0
            lc, ent, q = [x.cpu().numpy() for x in stats]
            al = sac.log_alpha.detach().cpu().exp().numpy()
            for k, t in enumerate(tasks):
                rr = recent[k]
                rec = {"task": t, "step": int(steps[k]), "time": round(el), "train_sr": float(np.mean([x[1] for x in rr])) if rr else None,
                       "train_ret": float(np.mean([x[0] for x in rr])) if rr else None, "q": float(q[k]), "lc": float(lc / K),
                       "ent": float(ent[k]), "alpha": float(al[k])}
                logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"[{args.name}] it {it} t {el:.0f}s steps {steps.tolist()} sps/task {steps.max() / max(el, 1):.0f} tm act/upd/env/store/sync {np.round(tm / it * 1e3, 2).tolist()}", flush=True)

        if steps.max() >= next_eval.min() or not active.any():
            due = [k for k in range(K) if active[k] and steps[k] >= next_eval[k]]
            if due:
                pol.sync()
                sr, used = pool.evaluate(pol, due, EVAL_VARS)
                for k in due:
                    eval_steps[k] += used[k]
                    next_eval[k] += args.eval_every
                    t = tasks[k]
                    if sr[k] >= best[k]:
                        best[k] = sr[k]
                        os.makedirs(f"{HERE}/ckpt/{t}{args.tag}", exist_ok=True)
                        torch.save({**sac.actor_state(k), "hid": args.hid, "steps": int(steps[k]), "sr": sr[k]}, f"{HERE}/ckpt/{t}{args.tag}/best.pt")
                    os.makedirs(f"{HERE}/ckpt/{t}{args.tag}", exist_ok=True)
                    torch.save({**sac.actor_state(k), "hid": args.hid, "steps": int(steps[k]), "sr": sr[k]}, f"{HERE}/ckpt/{t}{args.tag}/last.pt")
                    streak[k] = streak[k] + 1 if sr[k] >= 1.0 else 0
                    rec = {"task": t, "step": int(steps[k]), "eval_sr": sr[k], "eval_steps": int(eval_steps[k]), "best": float(best[k]),
                           "time": round(time.time() - t0)}
                    logf.write(json.dumps(rec) + "\n"); logf.flush()
                    print(f"[{args.name}] EVAL {t} step {steps[k]} sr {sr[k]:.2f} best {best[k]:.2f}", flush=True)
                    if streak[k] >= args.solved_evals or steps[k] + eval_steps[k] >= args.max_steps:
                        active[k] = False
                        save_task(k, full=True)
                        print(f"[{args.name}] DONE {t} at {steps[k]} (streak {streak[k]})", flush=True)
        # tasks out of budget between evals
        for k in range(K):
            if active[k] and steps[k] + eval_steps[k] >= args.max_steps:
                active[k] = False
                save_task(k, full=True)
                print(f"[{args.name}] BUDGET {tasks[k]} at {steps[k]}", flush=True)
    print(f"[{args.name}] saving full state", flush=True)
    for k in range(K):
        if active[k]:
            save_task(k, full=True)
    pool.close()
    print(f"[{args.name}] exit", flush=True)


if __name__ == "__main__":
    main()

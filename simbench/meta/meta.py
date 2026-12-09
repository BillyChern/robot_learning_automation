"""First tier of the meta-agent: an open-source model writes the scripted expert, the fixed harness judges it.

    python meta.py --model qwen2.5-coder:14b [--tasks t1 t2 ...] [--attempts 6]

A task is accepted when the expert reaches 95% on development variations 0-199; otherwise it is escalated.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
import numpy as np
sys.path.insert(0, "/data/sonic/simbench/bench")
import bench

HOST = "http://127.0.0.1:11500"
PY = "/data/sonic/simbench/venv_agent/bin/python"
SYSTEM = """You write scripted controllers for a simulated Sawyer robot arm (Meta-World).
Observation: 39 numbers. obs[0:3] gripper xyz, obs[3] gripper opening (1 open), obs[4:7] object 1 xyz, obs[7:11] object 1 quaternion,
obs[11:18] object 2 xyz and quaternion (zeros if unused), obs[18:36] the same 18 numbers one step earlier, obs[36:39] goal xyz.
Action: 4 numbers in [-1, 1]: gripper dx, dy, dz and finger effort (positive closes, negative opens). Actions are unitless commands, not metres:
a command of 1.0 moves the gripper about 1 cm in one step, so to move the hand toward a point p use np.clip(10.0 * (p - hand), -1, 1). Positions in the observation are in metres.
x is left/right, y points away from the robot, z is up. The table surface is near z = 0. An episode has at most 500 steps.
Reply with one complete Python file in a single ```python block and nothing else. The file must define `def make(task)` that returns an object
with `reset()` and `act(obs)` returning a numpy array of 4 floats. Use only numpy. The controller must be closed loop and use only the observation."""


def chat(model, messages, temperature):
    body = {"model": model, "messages": messages, "stream": False, "options": {"temperature": temperature, "num_ctx": 16384, "num_predict": 6000}}
    r = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=900).read())
    return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)


def code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def evaluate(ws, task, lo, hi):
    """Harness evaluation in a subprocess (the generated code may crash or hang)."""
    cmd = [PY, "/data/sonic/simbench/bench/bench.py", "expert:make", task, f"{lo}:{hi}"]
    try:
        p = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=600, env={**os.environ, "PYTHONPATH": "/data/sonic/simbench/bench"})
    except subprocess.TimeoutExpired:
        return None, "the evaluation timed out (the controller is too slow or hangs)"
    try:
        return json.loads(p.stdout.strip().splitlines()[-1]), ""
    except Exception:
        return None, "the file raised an error:\n" + p.stderr.strip()[-1200:]


def trace(ws, task, variation):
    """Short text trace of one episode for feedback."""
    src = ("import sys, json, numpy as np; sys.path.insert(0, '.'); import bench\n"
           f"r = bench.rollout(bench.load('expert:make', '{task}'), '{task}', {variation}, record=True)\n"
           "o, a = r['obs'], r['act']; idx = sorted(set(list(range(0, len(o), max(1, len(o) // 10))) + [len(o) - 1]))\n"
           "print('\\n'.join(f'step {i:3d} hand {np.round(o[i][0:3], 3).tolist()} open {o[i][3]:.2f} obj {np.round(o[i][4:7], 3).tolist()} action {np.round(a[i], 2).tolist()}' for i in idx))\n"
           "print('goal', np.round(o[0][36:39], 3).tolist(), 'success', r['success'])")
    try:
        p = subprocess.run([PY, "-c", src], cwd=ws, capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONPATH": "/data/sonic/simbench/bench"})
        return p.stdout.strip()[-2500:] or p.stderr.strip()[-600:]
    except subprocess.TimeoutExpired:
        return "(trace timed out)"


def samples(task):
    env = bench.TaskEnv(task); out = []
    for v in (0, 1, 2):
        o = env.reset(v)
        out.append(f"placement {v}: hand {np.round(o[0:3], 3).tolist()} opening {o[3]:.2f} object1 {np.round(o[4:7], 3).tolist()} "
                   f"object2 {np.round(o[11:14], 3).tolist()} goal {np.round(o[36:39], 3).tolist()}")
    return "\n".join(out)


def run_task(model, task, attempts, root, hints=None):
    ws = os.path.join(root, task); os.makedirs(ws, exist_ok=True)
    if os.path.exists(f"{ws}/result.json"):
        return json.load(open(f"{ws}/result.json"))
    try:
        os.close(os.open(f"{ws}/.lock", os.O_CREAT | os.O_EXCL))   # another worker of this run has the task
    except FileExistsError:
        return None
    first = (f"Task: {bench.TASKS[task]}\nSuccess is judged by the simulator. Observations at the start of three placements:\n{samples(task)}\n"
             + (f"Hint from a senior engineer: {hints[task]['hint']}\n" if hints else "") + "Write the controller.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first}]
    best, log, tin, tout, t0 = (-1.0, None), [], 0, 0, time.time()
    res = {"task": task, "model": model, "accepted": False}
    for k in range(attempts):
        try:
            text, a, b = chat(model, msgs[:2] + msgs[2:][-4:], 0.2 if k == 0 else 0.6)
        except Exception as e:
            log.append({"attempt": k, "error": str(e)[:200]}); break
        tin += a; tout += b
        code = code_of(text)
        open(f"{ws}/expert.py", "w").write(code); open(f"{ws}/attempt_{k}.py", "w").write(code)
        subprocess.run(["rm", "-rf", f"{ws}/__pycache__"])
        r, err = evaluate(ws, task, 0, 20)
        rate = r["success_rate"] if r else 0.0
        entry = {"attempt": k, "rate20": rate, "error": err[:300]}
        if r and rate >= 0.95:
            full, _ = evaluate(ws, task, 0, 200)
            entry["rate200"] = full["success_rate"] if full else 0.0
            if full and full["success_rate"] >= 0.95:
                log.append(entry); best = (full["success_rate"], k); res.update(accepted=True, dev_success=full["success_rate"]); break
            r, rate = full, entry["rate200"]
        log.append(entry)
        if rate > best[0]:
            best = (rate, k)
        if err:
            fb = f"Attempt {k + 1}: {err}\nFix the file and send the complete file again."
        else:
            v = r["failed_variations"][0]
            fb = (f"Attempt {k + 1}: success on {r['successes']} of {r['n']} placements. Trace of a failed episode (placement {v}):\n{trace(ws, task, v)}\n"
                  "Work out from the trace why it fails, change the controller accordingly (do not resend the same file), and send the complete corrected file.")
        msgs += [{"role": "assistant", "content": "```python\n" + code + "```"}, {"role": "user", "content": fb}]
    if best[1] is not None:
        subprocess.run(["cp", f"{ws}/attempt_{best[1]}.py", f"{ws}/expert.py"]); subprocess.run(["rm", "-rf", f"{ws}/__pycache__"])
    res.update(attempts=len(log), best_rate=best[0], tokens_in=tin, tokens_out=tout, seconds=round(time.time() - t0, 1), log=log)
    json.dump(res, open(f"{ws}/result.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tasks", nargs="*"); ap.add_argument("--attempts", type=int, default=6); ap.add_argument("--hints")
    a = ap.parse_args()
    root = "/data/sonic/simbench/agents_open/" + a.model.replace(":", "_") + ("_hint" if a.hints else "")
    hints = json.load(open(a.hints)) if a.hints else None
    for t in (a.tasks or list(bench.TASKS)):
        r = run_task(a.model, t, a.attempts, root, hints)
        if r is None:
            continue
        print(t, "ACCEPTED" if r["accepted"] else "escalate", r["best_rate"], r["attempts"], r["seconds"], flush=True)

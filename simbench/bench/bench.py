"""Fixed evaluation harness for the Meta-World tasks. Agents may read this file but not change it.

A policy is any object with act(obs) -> action (and optionally reset()). A policy spec is "module:factory";
factory(task) must return a policy. Success is the benchmark's own flag, at any step of the episode.
"""
import warnings
warnings.filterwarnings("ignore")
import functools
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TASKS = {
    "reach-v3": "Move the gripper to the goal position.",
    "push-v3": "Push the puck along the table to the goal position.",
    "pick-place-v3": "Pick up the puck and hold it at the goal position.",
    "door-open-v3": "Open the door by its handle.",
    "drawer-open-v3": "Pull the drawer open by its handle.",
    "drawer-close-v3": "Push the drawer closed.",
    "button-press-topdown-v3": "Press the button down from above.",
    "peg-insert-side-v3": "Pick up the peg and insert it sideways into the hole in the wall.",
    "window-open-v3": "Slide the window open by its handle.",
    "window-close-v3": "Slide the window closed by its handle.",
    "assembly-v3": "Pick up the nut (a ring with a handle) and place it over the peg.",
    "basketball-v3": "Pick up the basketball and dunk it through the hoop.",
    "bin-picking-v3": "Pick up the puck from one bin and place it into the other bin.",
    "box-close-v3": "Pick up the lid and place it on the box.",
    "button-press-topdown-wall-v3": "Get past the wall and press the button down from above.",
    "button-press-v3": "Press the button, which faces the robot.",
    "button-press-wall-v3": "Get past the wall and press the button, which faces the robot.",
    "coffee-button-v3": "Push the button on the coffee machine.",
    "coffee-pull-v3": "Pull the mug away from the coffee machine to the goal position.",
    "coffee-push-v3": "Push the mug to the goal position under the coffee machine.",
    "dial-turn-v3": "Rotate the dial.",
    "disassemble-v3": "Lift the nut off the peg.",
    "door-close-v3": "Close the door.",
    "door-lock-v3": "Lock the door by rotating the lock.",
    "door-unlock-v3": "Unlock the door by rotating the lock.",
    "hand-insert-v3": "Push the block into the hole in the table with the gripper.",
    "faucet-open-v3": "Turn the faucet handle to open it.",
    "faucet-close-v3": "Turn the faucet handle to close it.",
    "hammer-v3": "Pick up the hammer and drive the nail into the wall.",
    "handle-press-side-v3": "Press the handle down, approaching from the side.",
    "handle-press-v3": "Press the handle down.",
    "handle-pull-side-v3": "Pull the handle up, approaching from the side.",
    "handle-pull-v3": "Pull the handle up.",
    "lever-pull-v3": "Pull the lever up.",
    "pick-place-wall-v3": "Pick up the puck, get past the wall and hold the puck at the goal position.",
    "pick-out-of-hole-v3": "Pick the puck out of the hole and hold it at the goal position.",
    "plate-slide-v3": "Slide the plate into the cabinet.",
    "plate-slide-side-v3": "Slide the plate sideways into the cabinet.",
    "plate-slide-back-v3": "Slide the plate out of the cabinet to the goal position.",
    "plate-slide-back-side-v3": "Slide the plate sideways out of the cabinet to the goal position.",
    "peg-unplug-side-v3": "Unplug the peg from the hole, pulling it sideways to the goal position.",
    "soccer-v3": "Push the ball into the goal.",
    "stick-push-v3": "Pick up the stick and use it to push the thermos to the goal position.",
    "stick-pull-v3": "Pick up the stick and use it to pull the thermos to the goal position.",
    "push-wall-v3": "Get past the wall and push the puck to the goal position.",
    "push-back-v3": "Push the puck back to the goal position.",
    "reach-wall-v3": "Get past the wall and move the gripper to the goal position.",
    "shelf-place-v3": "Pick up the puck and place it on the shelf.",
    "sweep-into-v3": "Sweep the puck into the hole.",
    "sweep-v3": "Sweep the puck off the table to the goal position.",
}
MAX_STEPS = 500
DEV = range(0, 200)          # variations agents may use
_LIMIT = 1000                # variations from here on are held out
_ALLOW_HELD_OUT = False


@functools.lru_cache(maxsize=8)
def _benchmark(task, b):
    import metaworld
    return metaworld.MT1(task, seed=b)


class TaskEnv:
    """One task; reset(variation) picks the object and goal placement. Variation v = 50 * block + index."""

    def __init__(self, task, render=False):
        assert task in TASKS, task
        self.task = task
        self.env = _benchmark(task, 0).train_classes[task](render_mode="rgb_array" if render else None)

    def reset(self, variation):
        if variation >= _LIMIT and not _ALLOW_HELD_OUT:
            raise ValueError("held-out variation")
        b, i = divmod(int(variation), 50)
        self.env.set_task(_benchmark(self.task, b).train_tasks[i])
        obs, _ = self.env.reset()
        self.t = 0
        return obs

    def step(self, action):
        """Returns (obs, reward, success, info). The episode ends after MAX_STEPS steps."""
        obs, reward, _, _, info = self.env.step(np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0))
        self.t += 1
        return obs, float(reward), bool(info["success"]), info

    def render(self):
        return self.env.render()


def load(spec, task):
    sys.path.insert(0, os.getcwd())
    mod, attr = spec.split(":")
    return getattr(importlib.import_module(mod), attr)(task)


def rollout(policy, task, variation, env=None, record=False, frames_every=0):
    """One episode. Stops at the first success. With record, returns the observations and actions too."""
    env = env or TaskEnv(task, render=frames_every > 0)
    obs = env.reset(variation)
    if hasattr(policy, "reset"):
        policy.reset()
    out = {"variation": int(variation), "success": False, "steps": MAX_STEPS, "return": 0.0}
    O, A, F = [], [], []
    for t in range(MAX_STEPS):
        a = np.asarray(policy.act(obs), dtype=np.float32)
        if record:
            O.append(obs.copy()); A.append(a.copy())
        if frames_every and t % frames_every == 0:
            F.append(env.render())
        obs, r, success, _ = env.step(a)
        out["return"] += r
        if success:
            out.update(success=True, steps=t + 1)
            break
    if record:
        out.update(obs=np.array(O), act=np.array(A), last_obs=obs)
    if frames_every:
        out["frames"] = F
    return out


def _work(args):
    spec, task, vs = args
    policy, env = load(spec, task), TaskEnv(task)
    return [rollout(policy, task, v, env=env) for v in vs]


def evaluate(spec, task, variations=range(0, 50), workers=8, log=True):
    """Success rate of a policy spec on the given variations. Every call is logged to bench_log.jsonl."""
    vs = list(variations)
    chunks = [vs[i::workers] for i in range(workers) if vs[i::workers]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        res = sorted((r for part in ex.map(_work, [(spec, task, c) for c in chunks]) for r in part), key=lambda r: r["variation"])
    ok = [r for r in res if r["success"]]
    out = {"task": task, "spec": spec, "n": len(res), "successes": len(ok), "success_rate": len(ok) / len(res),
           "mean_steps_success": float(np.mean([r["steps"] for r in ok])) if ok else None,
           "failed_variations": [r["variation"] for r in res if not r["success"]]}
    if log:
        with open("bench_log.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), **out}) + "\n")
    return out


if __name__ == "__main__":
    spec, task = sys.argv[1], sys.argv[2]
    lo, hi = (int(x) for x in sys.argv[3].split(":")) if len(sys.argv) > 3 else (0, 50)
    print(json.dumps(evaluate(spec, task, range(lo, hi))))

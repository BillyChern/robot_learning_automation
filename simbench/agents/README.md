# Simulation benchmark workspace rules

Run Python as:  cd <your workspace> && PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python your_script.py

Harness (read-only): /data/sonic/simbench/bench/bench.py
  bench.TASKS            task name -> one-sentence task description
  bench.TaskEnv(task)    .reset(variation) -> obs ; .step(action) -> (obs, reward, success, info) ; 500 steps per episode
                         TaskEnv(task, render=True).render() -> RGB image (set MUJOCO_GL=egl) for debugging
  bench.rollout(policy, task, variation, record=False, frames_every=0) -> dict
  bench.evaluate("module:factory", task, variations) -> success rate, failed variations (logged to bench_log.jsonl)

Observation (39 numbers): [0:3] gripper xyz, [3] gripper opening, [4:7] object 1 xyz, [7:11] object 1 quaternion,
[11:18] object 2 xyz + quaternion (zeros if unused), [18:36] the same 18 numbers one step earlier, [36:39] goal xyz.
Action (4 numbers in [-1, 1]): gripper dx, dy, dz, and finger effort (positive closes).
Variations 0 to 199 are yours. Each one is a different object and goal placement.

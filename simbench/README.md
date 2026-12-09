# Simulation benchmark: coding agents on Meta-World

Coding agents (Claude Code sessions on Claude Opus 5.5) run the learning pipeline on the 50 Meta-World tasks.
Each agent gets one sentence per task; Meta-World's own scripted policies are removed from the agents' environment.
All reported numbers are on 100 held-out placements per task (variations 1000 to 1099) that the agents' harness refuses to load.

| | MT10 | All 50 tasks |
|---|---|---|
| Meta-World hand-written policies | 998/1000 | 4933/5000 |
| Agent-written experts | 1000/1000 | 5000/5000 |
| Imitation learning, 100 demonstrations | 999/1000 | 4990/5000 |
| Imitation learning, 10 demonstrations + DAgger | 996/1000 | 4953/5000 |
| RL from reward only (SAC) | 996/1000 | not run |

Imitation learning against demonstrations per task (held-out, 5000 episodes): 5 demos 98.4%, 10 demos 99.1%, 25 demos 99.3%, 50 demos 99.7%, 100 demos 99.8%.

Meta-agent with open-source workers: an Opus meta-agent wrote a short prose hint per task (`meta/hints.json`), and Qwen2.5-Coder workers
(local, via Ollama) wrote the experts in a plain feedback loop, with the fixed harness deciding acceptance.

| Worker | Tasks accepted alone | Tasks accepted with hint | Held-out, with hint |
|---|---|---|---|
| Qwen2.5-Coder 7B | 2/50 | 6/50 | 600/600 |
| Qwen2.5-Coder 14B | 6/50 | 13/50 | 1297/1300 |

With the hinted 14B worker in front, the Opus execute agent writes 37 experts instead of 50, and held-out success over all tasks is 4997/5000.

## Layout

- `bench/bench.py`: the fixed harness the agents use (success is the benchmark's flag; variations 0 to 199 only).
- `agents/README.md`: the rules every agent was given.
- `agents/<task>/`: `expert.py` written by an execute agent, its `report.json`, and `bench_log.jsonl` (every harness call it made).
- `agents/learn/`: the learn agent's script (`learn.py`, `policy.py`, `RECIPE.txt`) and per-task results in `results/agent` (100 demonstrations) and `results/d10` (10 demonstrations, DAgger).
- `agents/rl/`: the RL agent's SAC trainer, `report.json` and learning curves.
- `meta/hints.json`: routing decision and prose hint per task, written by an Opus meta-agent .
- `meta/meta.py`: the open-model loop (`--hints` adds the meta-agent's hint); `agents_open/<model>/<task>/` holds its experts and per-task logs.
- `ref/`: held-out scoring (`bench.py` with held-out placements enabled, `score.py`, `score_all.py`), the reference policies wrapper (`refpol.py`), all score files, and `sim_fig.py` for the paper figure.
- `paper_figures/`: the method figure (`paper_fig.py` generates the draw.io file; `method_overview.drawio` is editable).

Trained weights and collected demonstrations are not in the repository. Scripts use the absolute path `/data/sonic/simbench`;
set up two environments with `uv pip install metaworld torch packaging imageio`, and delete `metaworld/policies` from the agents' one.

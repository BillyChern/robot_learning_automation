"""Demo of the drawer run: reset, then one episode with the learned policy (no exploration), N times.

    .venv/bin/python scripts/demo_drawer.py [--n 3] [--dry] [--run 20261123_1616_drawer]

Every program goes through run_attempt (model-checked, recorded); the operator stays at the e-stop. Records go to
runs/<run>/demo/, not into the run's curves. --dry plans and checks everything without moving the arm."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlpj import config  # noqa: E402
from rlpj.orchestrator.attempts import run_attempt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261123_1616_drawer")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    run = ROOT / "runs" / a.run
    lay = config.load("drawer_lying")["task"]["layout"]["drawer"]
    target = {"drawer": [round(sum(lay["x"]) / 2, 3), round(sum(lay["y"]) / 2, 3)]}
    env = {"RLPJ_TASK": "drawer_lying"}
    rl = {**env, "RLPJ_RL_DIR": str(run / "agents/execute/rl"), "RLPJ_RL_MODE": "eval", "RLPJ_EPISODE": "-1"}
    out = run / "demo" / time.strftime("%Y%m%d_%H%M%S")
    for k in range(a.n):
        r = run_attempt(str(run / "agents/reset"), f"python programs/reset.py --targets '{json.dumps(target)}'",
                        str(out / f"reset_{k}"), not a.dry, extra_env=env, timeout_s=600)
        print(f"reset {k}: {r.outcome}")
        if r.outcome != "success" and not a.dry:
            print("reset failed: stopping (see", out / f"reset_{k}", ")")
            break
        e = run_attempt(str(run / "agents/execute"), "python programs/execute.py", str(out / f"episode_{k}"), not a.dry,
                        extra_env=rl, timeout_s=400)
        print(f"episode {k}: {e.outcome}")


if __name__ == "__main__":
    main()

"""Collect runs/<run>/<task>/result.json into report.json."""
import glob
import json
import os
import sys

RECIPE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "RECIPE.txt")).read().strip()
run = sys.argv[1] if len(sys.argv) > 1 else "agent"
per = {}
for f in sorted(glob.glob(f"runs/{run}/*/result.json")):
    r = json.load(open(f))
    per[r["task"]] = r
json.dump({"recipe": RECIPE, "per_task": per}, open("report.json", "w"), indent=1)
for t, r in per.items():
    print(f"{t:28s} bc {r['bc_only_success']:.2f} final {r['final_success']:.2f} rounds {r['dagger_rounds']} corr {r['corrections']}")

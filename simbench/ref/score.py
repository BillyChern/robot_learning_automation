"""Held-out scoring (variations 1000-1099) of a policy spec in an agent workspace. Run from that workspace."""
import json, sys
import bench
spec, task = sys.argv[1], sys.argv[2]
r = bench.evaluate(spec, task, range(1000, 1100), workers=10, log=False)
print(json.dumps(r))

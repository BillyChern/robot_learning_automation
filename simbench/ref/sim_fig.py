"""Simulation benchmark figure and table numbers for the paper."""
import glob, json, statistics as s
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
F = Path("/data/sonic/slides_build/inter/extras/ttf")
for f in ("Regular", "Medium", "SemiBold"):
    font_manager.fontManager.addfont(str(F / f"Inter-{f}.ttf"))
plt.rcParams.update({"font.family": "Inter", "font.size": 8, "axes.linewidth": 0.7, "pdf.fonttype": 42})
INK, SUB, GRAY, BLUE, GREEN = "#1F2328", "#5B6270", "#A3A9B3", "#2B63D9", "#2E9E5B"
ref = json.load(open("ref/ref_scores.json")); ex = json.load(open("ref/expert_scores.json"))
il = {json.loads(l)["task"]: json.loads(l) for l in open("ref/il_agent_scores.jsonl")}
d10 = {json.loads(l)["task"]: json.loads(l) for l in open("ref/il_d10_scores.jsonl")}
rl = {json.loads(l)["task"]: json.loads(l) for l in open("ref/rl_scores.jsonl")}
mt10 = list(rl)
for name, S in (("ref", ref), ("expert", ex), ("il100", il), ("il10", d10), ("rl", rl)):
    T = list(S)
    print(name, "MT10 %d" % sum(S[t]["successes"] for t in mt10), "all %d/%d" % (sum(S[t]["successes"] for t in T), 100 * len(T)),
          "n100 %d" % sum(S[t]["successes"] == 100 for t in T), "worst %d" % min(S[t]["successes"] for t in T),
          "steps10 %.1f" % s.mean(S[t]["mean_steps_success"] for t in mt10), "steps %.1f" % s.mean(S[t]["mean_steps_success"] for t in T))
R = [json.load(open(f)) for f in sorted(glob.glob("agents/learn/runs/d10/*/result.json"))]
D = sorted((r for r in R if r["dagger_rounds"] > 0), key=lambda r: r["bc_only_success"])
fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.25), dpi=300, gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.72))
# left: steps to success, agent expert vs reference, one dot per task
x = [ref[t]["mean_steps_success"] for t in ex]; y = [ex[t]["mean_steps_success"] for t in ex]
a.plot([15, 130], [15, 130], color=GRAY, lw=0.7, ls=(0, (4, 3)), zorder=1)
a.scatter(x, y, s=11, color=BLUE, edgecolor="white", lw=0.4, zorder=2)
a.set_xlim(15, 130); a.set_ylim(15, 130); a.set_xticks([25, 50, 75, 100, 125]); a.set_yticks([25, 50, 75, 100, 125])
a.set_xlabel("hand-written reference (steps)", color=SUB); a.set_ylabel("agent-written expert (steps)", color=SUB)
a.text(19, 126, "below the line:\nagent faster\n(40 of 50 tasks)", ha="left", va="top", color=SUB, fontsize=7)
a.set_title("(a) Steps to success, 50 tasks", fontsize=8.5, color=INK, loc="left", pad=5)
# right: BC with 10 demos, then DAgger
for i, r in enumerate(D):
    b.plot([100 * r["bc_only_success"], 100 * r["final_success"]], [i, i], color=GRAY, lw=1.2, zorder=1)
    b.scatter(100 * r["bc_only_success"], i, s=16, color="white", edgecolor=SUB, lw=0.9, zorder=2)
    b.scatter(100 * r["final_success"], i, s=16, color=GREEN, zorder=3)
b.set_yticks(range(len(D)), [r["task"][:-3] for r in D], fontsize=7); b.set_xlim(50, 102); b.set_ylim(-0.7, len(D) - 0.3)
b.axvline(95, color=GRAY, lw=0.7, ls=(0, (4, 3)), zorder=0); b.set_xlabel("success on evaluation placements (%)", color=SUB)
b.scatter([], [], s=16, color="white", edgecolor=SUB, lw=0.9, label="10 demonstrations"); b.scatter([], [], s=16, color=GREEN, label="after DAgger")
b.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.2)
b.set_title("(b) DAgger with 10 demonstrations", fontsize=8.5, color=INK, loc="left", pad=5)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(colors=SUB, width=0.6, length=2.5)
fig.savefig("ref/sim_benchmark.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("ref/sim_benchmark.png", bbox_inches="tight", pad_inches=0.02)

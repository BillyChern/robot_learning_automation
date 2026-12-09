"""Figures for the paper: teaser strip, simulation results, real-robot results, meta-agent results.

    /data/sonic/slides_build/venv/bin/python figs.py [teaser sim real meta]
"""
import glob
import json
import statistics as st
import sys
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
SB = Path("/data/sonic/simbench")
RUN = Path("/home/r2r/robot_learning_final_pj/runs/20261123_1616_drawer")
for f in ("Regular", "Medium", "SemiBold", "Italic"):
    font_manager.fontManager.addfont(f"/data/sonic/slides_build/inter/extras/ttf/Inter-{f}.ttf")
plt.rcParams.update({"font.family": "Inter", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "mathtext.fontset": "stix",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
INK, SUB, GRID, GRAY = "#1F2328", "#5B6270", "#E6E6E3", "#A3A9B3"
BLUE, ORANGE, PURPLE, GREEN, RED, YELLOW = "#2B63D9", "#E08A1E", "#7C4DBC", "#2E9E5B", "#D9534F", "#E3B22B"


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=SUB)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def save(fig, name):
    kw = {} if name == "real_results" else dict(bbox_inches="tight", pad_inches=0.015)
    fig.savefig(OUT / f"{name}.pdf", **kw)
    fig.savefig(OUT / f"{name}.png", dpi=220, **kw)
    plt.close(fig); print(name, "saved")


# ----------------------------------------------------------------------------------------------------------- teaser
def teaser():
    R = HERE / "frames/raw"
    rows = [("(a) Imitation learning: “pick up the toy bee and put it into the bowl” (rollout of the fine-tuned policy)",
             [("bee_s2", (170, 20, 530, 260), "scene after robot reset"), ("bee_s52", (170, 20, 530, 260), "grasp"),
              ("bee_s105", (170, 20, 530, 260), "carry to the bowl"), ("bee_w132", (80, 20, 560, 340), "wrist camera: release"),
              ("bee_s140", (170, 20, 530, 260), "judge: success")]),
            ("(b) Reinforcement learning: insert the drawer with 1 to 2 mm clearance (learned policy, final evaluation)",
             [("drw_s2", (40, 30, 520, 350), "scene after robot reset"), ("drw_s47", (40, 30, 520, 350), "grasp the pull"),
              ("drw_s62", (40, 30, 520, 350), "find the opening"), ("drw_s78", (40, 30, 520, 350), "insert"),
              ("drw_s93", (40, 30, 520, 350), "judge: success")])]
    fig = plt.figure(figsize=(5.5, 2.1), dpi=300)
    tw, th, gap, left = 0.1915, 0.318, 0.0105, 0.0
    for r, (title, tiles) in enumerate(rows):
        y0 = 0.555 - r * 0.515
        fig.text(left, y0 + th + 0.018, title, fontsize=7.2, color=INK, fontweight="medium", va="bottom")
        for c, (name, box, label) in enumerate(tiles):
            im = Image.open(R / f"{name}.png").convert("RGB").crop(box)
            ax = fig.add_axes([left + c * (tw + gap), y0, tw, th]); ax.imshow(im, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5); s.set_color("#2F3337")
            ok = label.startswith("judge")
            fig.text(left + c * (tw + gap) + tw / 2, y0 - 0.016, label, fontsize=6.6, color=GREEN if ok else SUB, ha="center", va="top",
                     fontweight="semibold" if ok else "regular")
    save(fig, "teaser")


# ------------------------------------------------------------------------------------------------- simulation results
def sim():
    ref = json.load(open(SB / "ref/ref_scores.json")); ex = json.load(open(SB / "ref/expert_scores.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.75), dpi=300, gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.34))
    x = [ref[t]["mean_steps_success"] for t in ex]; y = [ex[t]["mean_steps_success"] for t in ex]
    a.plot([15, 130], [15, 130], color=GRAY, lw=0.7, ls=(0, (4, 3)), zorder=1)
    a.scatter(x, y, s=9, color=BLUE, edgecolor="white", lw=0.35, zorder=2)
    a.set_xlim(15, 130); a.set_ylim(15, 130); a.set_xticks([25, 50, 75, 100, 125]); a.set_yticks([25, 50, 75, 100, 125])
    a.set_xlabel("hand-written expert (steps)", color=SUB); a.set_ylabel("agent-written expert (steps)", color=SUB)
    a.text(19, 127, "below the line:\nagent faster\n(40 of 50 tasks)", ha="left", va="top", color=SUB, fontsize=6.6)
    a.set_title("(a) Steps to success, one dot per task", fontsize=7.6, color=INK, loc="left", pad=4); clean(a, None)
    n = [5, 10, 25, 50, 100]; bc, dg, ho = [], [], []
    for k in n:
        run = "agent" if k == 100 else f"d{k}"
        R = [json.load(open(f)) for f in glob.glob(str(SB / f"agents/learn/runs/{run}/*/result.json"))]
        H = [json.loads(l) for l in open(SB / f"ref/il_{run}_scores.jsonl")]
        bc.append(100 * st.mean(r["bc_only_success"] for r in R)); dg.append(100 * st.mean(r["final_success"] for r in R))
        ho.append(sum(h["successes"] for h in H) / 50)
    xs = range(len(n))
    b.plot(xs, bc, color=GRAY, lw=1.2, marker="o", ms=3.5, mfc="white", mec=SUB, mew=0.9, label="imitation only", zorder=2)
    b.plot(xs, dg, color=GREEN, lw=1.2, marker="o", ms=3.5, label="with DAgger", zorder=3)
    b.plot(xs, ho, color=BLUE, lw=1.0, ls=(0, (3, 2)), marker="s", ms=3, label="with DAgger, held-out", zorder=3)
    b.axhline(95, color=GRAY, lw=0.6, ls=(0, (4, 3)), zorder=1); b.text(4.05, 94.6, "95% bar", fontsize=6.3, color=SUB, va="top", ha="right")
    b.set_xticks(list(xs), [str(k) for k in n]); b.set_ylim(83, 100.8); b.set_yticks([85, 90, 95, 100])
    b.set_xlabel("demonstrations per task", color=SUB); b.set_ylabel("mean success, 50 tasks (%)", color=SUB)
    b.legend(loc="lower right", frameon=False, fontsize=6.6, handlelength=1.8, borderaxespad=0.2)
    b.set_title("(b) Imitation learning against demonstrations", fontsize=7.6, color=INK, loc="left", pad=4); clean(b)
    save(fig, "sim_results")


# ------------------------------------------------------------------------------------------------- real-robot results
def fixed_return(final, ins):
    return (10.0 * (final == "success") - 1.0 * (ins.get("contacts") or 0)
            - 0.1 * max(0.0, (ins.get("peak") or 0) - 15.0) - 0.05 * (ins.get("steps") or 0))


def real():
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.9), dpi=300, gridspec_kw=dict(width_ratios=[0.62, 1.0], wspace=0.24, left=0.215, right=0.995, top=0.895, bottom=0.235))
    rows = [("LoRA", 0, 54), ("Full fine-tuning", 0, 41), ("Cleaned data", 25, 40), ("+ corrections of\nan older policy", 3, 20),
            ("+ own corrections,\nlower learning rate", 16, 20), ("+ 64 more\ndemonstrations", 11, 20)]
    for i, (lab, k, n) in enumerate(rows):
        y = len(rows) - 1 - i; p = k / n; lo, hi = wilson(k, n); best = i == 4
        a.barh(y, p * 100, height=0.6, color=BLUE if best else "#C7CDD6", zorder=2)
        a.errorbar(p * 100, y, xerr=[[max(p - lo, 0) * 100], [(hi - p) * 100]], fmt="none", ecolor="#4B5058", elinewidth=0.8, capsize=1.8, zorder=3)
        a.text(hi * 100 + 2.5, y, f"{k}/{n}", ha="left", va="center", fontsize=6.4, color=BLUE if best else INK, fontweight="semibold" if best else "regular")
    a.axvline(70, color=GREEN, lw=0.8, ls=(0, (4, 3)), zorder=1); a.text(71.5, 5.42, "target", fontsize=6.2, color=GREEN, va="top")
    a.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=6.3); a.get_yticklabels()[4].set_color(BLUE); a.tick_params(axis="y", length=0)
    a.set_xlim(0, 118); a.set_xticks([0, 25, 50, 75, 100]); a.set_ylim(-0.55, len(rows) - 0.45)
    a.set_xlabel("success in real rollouts (%)", color=SUB)
    a.set_title("(a) Imitation learning, by training run", fontsize=7.6, color=INK, loc="left", pad=4); clean(a, "x"); a.tick_params(axis="y", colors=SUB)
    eps = []
    for line in open(RUN / "rl_curve.jsonl"):
        r = json.loads(line)
        if r.get("kind") != "train":
            continue
        s = json.loads((RUN / f"episodes/ep_{r['episode']:06d}/summary.json").read_text())
        eps.append(dict(ep=r["episode"], final=r["final"], arm=s.get("arm") or "pre", ret=fixed_return(r["final"], s.get("insert") or {})))
    col = {"pre": GRAY, "learned": BLUE, "scripted": ORANGE, "sim": PURPLE}
    r = np.array([e["ret"] for e in eps]); roll = np.array([r[max(0, i - 4):i + 1].mean() for i in range(len(r))])
    b.plot([e["ep"] for e in eps], roll, color=INK, lw=1.0, zorder=2, label="rolling mean (5)")
    for arm, name in (("pre", "before redesign"), ("scripted", "scripted baseline"), ("learned", "learned residual"), ("sim", "sim policy, zero-shot")):
        pts = [e for e in eps if e["arm"].startswith(arm)]
        b.scatter([e["ep"] for e in pts], [e["ret"] for e in pts], s=9, color=col[arm], zorder=3, label=name, edgecolor="white", lw=0.3)
    b.axvline(4.5, color=SUB, lw=0.6, ls=(0, (4, 3))); b.text(11.3, -5.2, "agent redesigns\nits program", fontsize=6.2, color=SUB, va="top")
    b.set_xlabel("training episode", color=SUB); b.set_ylabel("fixed return", color=SUB); b.set_xlim(-1, 50.5); b.set_ylim(-17.5, 11); b.set_yticks([-10, -5, 0, 5, 10])
    b.legend(loc="lower right", fontsize=6.0, frameon=False, handletextpad=0.3, borderaxespad=0.0, labelspacing=0.2, ncol=2, columnspacing=0.7)
    b.set_title("(b) Real-world RL, drawer insertion", fontsize=7.6, color=INK, loc="left", pad=4); clean(b)
    save(fig, "real_results")


# ---------------------------------------------------------------------------------------------------- meta-agent
def meta():
    models = [("qwen2.5-coder_7b", "Qwen 7B\nworker"), ("qwen2.5-coder_14b", "Qwen 14B\nworker")]
    def acc(root):
        R = [json.load(open(f)) for f in glob.glob(str(SB / f"agents_open/{root}/*/result.json"))]
        return sum(r["accepted"] for r in R)
    fig = plt.figure(figsize=(5.5, 1.62), dpi=300)
    d = fig.add_axes([0.0, 0.0, 0.56, 0.86]); d.set_xlim(0, 100); d.set_ylim(0, 60); d.axis("off")
    def box(x, y, w, h, fc, ec, title, sub):
        d.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=0.8))
        d.text(x + w / 2, y + h / 2 + 2.4, title, ha="center", va="center", fontsize=6.8, color=INK, fontweight="semibold")
        d.text(x + w / 2, y + h / 2 - 3.4, sub, ha="center", va="center", fontsize=5.9, color=SUB)
    def arrow(p, q):
        d.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#2F3337", shrinkA=0, shrinkB=0))
    box(0, 40, 30, 16, "#FFF6DD", "#C9A23C", "Meta-agent", "large model")
    box(40, 40, 30, 16, "#EFE6F8", "#8459AD", "Worker", "open-source model")
    box(40, 10, 30, 16, "#E4EEFB", "#4472B8", "Judge", "fixed, 95% bar")
    box(0, 10, 30, 16, "#FFF6DD", "#C9A23C", "Execute agent", "large model")
    box(80, 10, 20, 16, "#E6F3E2", "#5E9C52", "Expert", "accepted")
    arrow((30, 48), (40, 48)); d.text(35, 50.3, "task,\nhint", ha="center", va="bottom", fontsize=5.8, color=SUB, linespacing=0.95)
    arrow((55, 40), (55, 26)); d.text(56.5, 33, "program", ha="left", va="center", fontsize=5.8, color=SUB)
    arrow((70, 18), (80, 18)); d.text(75, 20.3, "pass", ha="center", fontsize=5.8, color=GREEN)
    arrow((40, 18), (30, 18)); d.text(35, 20.3, "fail", ha="center", fontsize=5.8, color=RED)
    d.plot([15, 15, 90], [10, 3, 3], color="#2F3337", lw=0.8); arrow((90, 3), (90, 10))
    d.text(52, 4.6, "writes the expert itself", ha="center", fontsize=5.8, color=SUB)
    fig.text(0.0, 0.925, "(a) Routing with a meta-agent", fontsize=7.6, color=INK, ha="left", va="bottom")
    b = fig.add_axes([0.655, 0.21, 0.345, 0.65])
    for i, (root, _) in enumerate(models):
        ka, kh = acc(root), acc(root + "_hint")
        b.bar(i - 0.2, ka, width=0.36, color="#C7CDD6", zorder=2); b.text(i - 0.2, ka + 1.2, f"{ka}", ha="center", va="bottom", fontsize=6.6, color=INK)
        b.bar(i + 0.2, kh, width=0.36, color=PURPLE, zorder=2); b.text(i + 0.2, kh + 1.2, f"{kh}", ha="center", va="bottom", fontsize=6.6, color=PURPLE, fontweight="semibold")
        print(root, "alone", ka, "hint", kh)
    b.bar(2, 50, width=0.42, color="#E3C36A", zorder=2); b.text(2, 51.2, "50", ha="center", va="bottom", fontsize=6.6, color=INK)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color="#C7CDD6", label="worker alone"), Patch(color=PURPLE, label="with meta-agent hint")], loc="upper left", frameon=False,
             fontsize=6.2, borderaxespad=0.0, handlelength=1.2)
    b.set_xticks([0, 1, 2], [m[1] for m in models] + ["Opus 5.5\nexecute agent"], fontsize=5.9); b.set_ylim(0, 62); b.set_yticks([0, 10, 20, 30, 40, 50])
    b.set_xlim(-0.6, 2.5); b.set_ylabel("tasks accepted (of 50)", color=SUB)
    fig.text(0.595, 0.925, "(b) Tasks on which the expert passes", fontsize=7.6, color=INK, ha="left", va="bottom"); clean(b)
    save(fig, "meta_agent")


if __name__ == "__main__":
    want = sys.argv[1:] or ["teaser", "sim", "real", "meta"]
    for w in want:
        globals()[w]()

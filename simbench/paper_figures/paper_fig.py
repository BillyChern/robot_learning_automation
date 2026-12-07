"""Paper method figure: (a) imitation learning, (b) reinforcement learning, as one draw.io file.

    ../venv/bin/python paper_fig.py   -> method_overview.drawio, method_overview_view.html
"""
import base64
import io

from PIL import Image

from diagrams import D, FONT, HERE, INK, KIND, SUB

T, S, L = 21, 19, 18            # title, sub-line and label sizes (px); 20.4 px = 7 pt at 5.5 in width
PW, CW = 548, 172               # panel width, column width
C = [0, 188, 376]
PURPLE = "#7C4DBC"
KIND["person"] = ("#FFFFFF", "#2F3337")


def crop_uri(path, w, h, shift=0.5):
    im = Image.open(path).convert("RGB")
    a = w / h
    if im.width / im.height > a:
        nw = round(im.height * a); x = round((im.width - nw) * shift); im = im.crop((x, 0, x + nw, im.height))
    else:
        nh = round(im.width / a); y = round((im.height - nh) * shift); im = im.crop((0, y, im.width, y + nh))
    im = im.resize((w * 3, h * 3), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=88)
    return "data:image/jpeg," + base64.b64encode(b.getvalue()).decode()


class F(D):
    def node(self, x, y, w, h, kind, title, *subs, badge=None, tsize=T):
        f, s = KIND[kind]
        val = f"<b>{title}</b>" + "".join(f'<br><span style="font-size:{S}px;color:{SUB}">{t}</span>' for t in subs)
        st = (f"rounded=1;arcSize=9;whiteSpace=wrap;html=1;strokeWidth=1.6;fillColor={f};strokeColor={s};{FONT}"
              f"fontSize={tsize};fontColor={INK};spacing=4;")
        b = self._add(val, st, x, y, w, h)
        if badge:
            bw = 30 if len(badge) == 1 else 44
            self._add(badge, f"rounded=1;arcSize=50;html=1;fillColor=#1F2937;strokeColor=none;{FONT}fontSize=16;fontStyle=1;fontColor=#FFFFFF;",
                      x - 13, y - 15, bw, 25)
        return b

    def img(self, x, y, w, h, path, shift=0.5):
        st = f"shape=image;html=1;imageAspect=0;image={crop_uri(path, w, h, shift)};imageBorder=#2F3337;strokeWidth=1.2;"
        return self._add("", st, x, y, w, h)

    def line(self, pts, color="#2F3337", dashed=False, both=False):
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        mid = "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts[1:-1])
        st = (f"html=1;rounded=0;endArrow=block;endSize=7;endFill=1;strokeWidth=1.7;strokeColor={color};"
              + ("startArrow=block;startSize=7;startFill=1;" if both else "") + ("dashed=1;dashPattern=5 4;" if dashed else ""))
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
                          + (f'<Array as="points">{mid}</Array>' if mid else "") + "</mxGeometry></mxCell>")


def top(d, ox, title, agents):
    """Shared upper part of a panel: operator, agents, orchestrator, guardrails."""
    d.text(ox, 0, PW, 28, title, size=22, color=INK, align="left", bold=True)
    d.node(ox, 38, PW, 34, "person", "", tsize=S)
    d.text(ox, 38, PW, 34, "<b>Operator</b>&nbsp; one task sentence, then short notes", size=S, color=INK)
    for c, (badge, name, s1, s2) in zip(C, agents):
        d.line([(ox + c + 86, 72), (ox + c + 86, 98)])
        d.node(ox + c, 98, CW, 90, "agent", name, s1, s2, badge=badge, tsize=20)
        d.line([(ox + c + 86, 188), (ox + c + 86, 244)], both=True)
    d.text(ox + 100, 194, 160, 44, "↓ programs,<br>next action", size=L)
    d.text(ox + 288, 194, 160, 44, "↑ logs, images,<br>verdict", size=L)
    d.node(ox, 244, PW, 64, "fixed", "Orchestrator", "runs every program as a recorded attempt")
    d.lane(ox - 8, 348, PW + 16, 336, "#FBFBFA", "#B9BBBF")
    d.text(ox, 358, 72, 64, "Real<br>robot", size=S, color=SUB, bold=True)
    sa = d.node(ox + 80, 358, 226, 64, "fixed", "Safety library", "checks every motion")
    ju = d.node(ox + 322, 358, 226, 64, "verify", "Judge", r"point cloud \(\wedge\) VLM")
    d.line([(sa["cx"] - 40, 308), (sa["cx"] - 40, 358)])
    d.text(sa["cx"] - 28, 318, 130, 22, "runs programs", size=L, align="left")
    d.line([(ju["cx"] - 40, 358), (ju["cx"] - 40, 308)])
    d.text(ju["cx"] - 28, 318, 80, 22, "verdict", size=L, align="left")


def build():
    d = F(1156, 880)
    # ---------------- (a) imitation learning
    ox = 12
    top(d, ox, "(a) Imitation learning", [("E", "Execute agent", "writes the", r"expert \(\pi_E\)"),
                                         ("R", "Reset agent", "writes the", r"reset \(\pi_R\)"),
                                         ("L", "Learn agent", "data, recipe,", r"trains \(\pi_\theta\)")])
    ex = d.node(ox + C[0], 446, CW, 88, "agent", r"Expert \(\pi_E\)", "demonstrations", "and DAgger", badge="E")
    rs = d.node(ox + C[1], 446, CW, 88, "agent", r"Reset \(\pi_R\)", "before every", "episode", badge="R")
    ev = d.node(ox + C[2], 446, CW, 88, "learn", r"Evaluate \(\pi_\theta\)", "rollouts on", "the robot", badge="L")
    d.line([(rs["x"], 490), (ex["r"], 490)]); d.line([(rs["r"], 490), (ev["x"], 490)])
    d.line([(ev["x"] + 56, 534), (ev["x"] + 56, 550), (ex["x"] + 116, 550), (ex["x"] + 116, 534)])
    d.text(ox + 150, 554, 248, 22, r"failed rollout, state \(s_T\)", size=L)
    d.img(ox + 234, 590, 132, 76, HERE / "bee_scene.jpg")
    d.lane(ox - 8, 696, PW + 16, 140, "#FBFBFA", "#B9BBBF")
    d.text(ox + 236, 700, 200, 22, "Training (GPU)", size=S, color=SUB, align="left", bold=True)
    dd = d.cyl(ox + 6, 738, 100, 88, r"\(\mathcal{D}\)", size=22)
    rc = d.node(ox + 130, 738, 222, 88, "learn", "Data and recipe", "episodes, cleaning,", "learning rate", badge="L")
    ft = d.node(ox + C[2], 738, CW, 88, "learn", r"Fine-tune \(\pi_{0.5}\)", "all weights", badge="L")
    d.line([(dd["cx"], 534), (dd["cx"], 738)])
    d.text(dd["cx"] + 8, 618, 140, 26, r"\(\mathcal{D}\leftarrow\mathcal{D}\cup\mathcal{D}_{\mathrm{corr}}\)", size=L, color=INK, align="left")
    d.line([(dd["r"], 782), (rc["x"], 782)]); d.line([(rc["r"], 782), (ft["x"], 782)])
    d.line([(ft["x"] + 116, 738), (ft["x"] + 116, 534)])
    d.text(ft["x"] + 72, 618, 38, 26, r"\(\pi_\theta\)", size=L, color=INK, align="right")
    # ---------------- (b) reinforcement learning
    ox = 596
    top(d, ox, "(b) Reinforcement learning", [("R", "Reset agent", "writes the", r"reset \(\pi_R\)"),
                                             ("RL", "RL agent", "episode, reward,", "learner"),
                                             ("S", "Sim agent", "builds the sim,", r"trains \(\pi_\phi\)")])
    rs = d.node(ox + C[0], 446, CW, 88, "agent", r"Reset \(\pi_R\)", "drawer out,", "stood upright", badge="R")
    ep = d.node(ox + C[1], 446, CW, 88, "agent", "Episode", "grasp, carry,", r"then \(\pi_\theta(a_t\mid o_t)\)", badge="RL")
    bu = d.cyl(ox + C[2] + 36, 446, 100, 88, r"\(\mathcal{B}\)", size=22)
    d.line([(rs["r"], 490), (ep["x"], 490)]); d.line([(ep["r"], 490), (bu["x"], 490)])
    ph = d.img(ox + 16, 590, 132, 76, HERE / "drawer_scene.jpg")
    ln = d.node(ox + C[2], 586, CW, 88, "learn", "Learner", "SAC critic,", "AWAC actor", badge="RL")
    d.line([(bu["cx"], 534), (bu["cx"], 586)])
    d.line([(ln["x"], 630), (ep["x"] + 128, 630), (ep["x"] + 128, 534)])
    d.text(ep["x"] + 134, 600, 40, 24, r"\(\pi_\theta\)", size=L, color=INK)
    d.lane(ox - 8, 696, PW + 16, 140, "#FAF6FD", "#A98BCB", dashed=True)
    d.text(ox + 236, 700, 200, 22, "Simulation (GPU)", size=S, color=SUB, align="left", bold=True)
    r2 = d.node(ox, 738, 134, 88, "agent", "Real2Sim", "measured", "geometry", badge="S")
    pp = d.node(ox + 150, 738, 120, 88, "learn", r"Train \(\pi_\phi\)", "PPO, 4096", "worlds", badge="S")
    cu = d.node(ox + 286, 738, 262, 88, "agent", "SGS curriculum", r'<span style="font-size:17px">\(w_i\propto(p_i+\varepsilon)^2(1-p_i+\varepsilon)^2\)</span>', "over start states", badge="S")
    d.line([(r2["r"], 782), (pp["x"], 782)]); d.line([(cu["x"], 782), (pp["r"], 782)])
    d.line([(pp["cx"], 738), (pp["cx"], 534)], color=PURPLE)
    d.text(pp["cx"] - 44, 618, 38, 26, r"\(\pi_\phi\)", size=L, color=PURPLE, align="right")
    d.line([(ph["cx"] - 10, 666), (ph["cx"] - 10, 738)], dashed=True)
    # ---------------- legend
    x, y = 12, 852
    for kind, name in (("agent", "written by an agent"), ("learn", "learning"), ("data", "data"), ("fixed", "fixed code"),
                       ("verify", "fixed judge")):
        f, s = KIND[kind]
        d._add("", f"rounded=1;arcSize=20;html=1;fillColor={f};strokeColor={s};strokeWidth=1.3;", x, y + 2, 26, 18)
        d.text(x + 32, y - 1, 9.3 * len(name) + 8, 24, name, size=L, align="left"); x += 32 + 9.3 * len(name) + 30
    d._add("E", f"rounded=1;arcSize=50;html=1;fillColor=#1F2937;strokeColor=none;{FONT}fontSize=15;fontStyle=1;fontColor=#FFFFFF;", x, y, 28, 23)
    d.text(x + 34, y - 1, 140, 24, "authoring agent", size=L, align="left"); x += 34 + 140 + 30
    d.line([(x, y + 11), (x + 32, y + 11)], color=PURPLE)
    d.text(x + 39, y - 1, 100, 24, "zero-shot", size=L, color=PURPLE, align="left")
    d.save("method_overview", "Method overview")


if __name__ == "__main__":
    build()

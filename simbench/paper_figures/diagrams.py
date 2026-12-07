"""Method diagrams as draw.io files (editable in draw.io / diagrams.net), rendered with the official draw.io viewer.

    python3 diagrams.py        -> il_pipeline.drawio, rl_pipeline.drawio and *_view.html (render pages with a layout check)
"""
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
FONT = "fontFamily=Inter;fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DInter;"
INK, SUB = "#1F2328", "#4B5058"
KIND = {  # fill, stroke
    "agent": ("#FFF6DD", "#C9A23C"), "data": ("#E6F3E2", "#5E9C52"), "learn": ("#EFE6F8", "#8459AD"),
    "verify": ("#E4EEFB", "#4472B8"), "fixed": ("#F4F4F2", "#75757A"),
}
SUBSTYLE = f'font-size:17px;color:{SUB}'


def esc(s):
    return html.escape(s, quote=True)


def photo_uri(path, w=360):
    im = Image.open(path).convert("RGB")
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=86)
    return "data:image/jpeg," + base64.b64encode(b.getvalue()).decode()


class D:
    def __init__(self, w, h):
        self.w, self.h, self.cells, self.n = w, h, [], 0

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def _add(self, value, style, x, y, w, h, vertex=True, extra=""):
        i = self._id()
        kind = 'vertex="1"' if vertex else 'edge="1"'
        self.cells.append(f'<mxCell id="{i}" value="{esc(value)}" style="{style}" {kind} parent="1" {extra}>'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return dict(id=i, x=x, y=y, w=w, h=h, cx=x + w / 2, cy=y + h / 2, r=x + w, b=y + h)

    def box(self, x, y, w, h, kind, title, *subs, size=21):
        f, s = KIND[kind]
        val = f"<b>{title}</b>" + "".join(f'<br><span style="{SUBSTYLE}">{t}</span>' for t in subs)
        st = (f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;strokeWidth=1.6;fillColor={f};strokeColor={s};{FONT}"
              f"fontSize={size};fontColor={INK};spacing=8;")
        return self._add(val, st, x, y, w, h)

    def cyl(self, x, y, w, h, label, size=22):
        f, s = KIND["data"]
        st = (f"shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=11;strokeWidth=1.5;fillColor={f};strokeColor={s};"
              f"{FONT}fontSize={size};fontColor={INK};")
        return self._add(label, st, x, y, w, h)

    def lane(self, x, y, w, h, fill, stroke, dashed=False):
        st = f"rounded=1;arcSize=3;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.3;" + ("dashed=1;dashPattern=6 5;" if dashed else "")
        return self._add("", st, x, y, w, h)

    def text(self, x, y, w, h, value, size=16, color=SUB, align="center", bold=False):
        st = (f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;{FONT}fontSize={size};fontColor={color};"
              + ("fontStyle=1;" if bold else ""))
        return self._add(value, st, x, y, w, h)

    def badge(self, box, n):
        st = f"ellipse;html=1;fillColor=#1F2937;strokeColor=none;{FONT}fontSize=17;fontStyle=1;fontColor=#FFFFFF;"
        return self._add(str(n), st, box["x"] - 15, box["y"] - 15, 30, 30)

    def photo(self, x, y, w, h, path):
        st = f"shape=image;html=1;imageAspect=0;aspect=fixed;image={photo_uri(path)};strokeColor=#2F3337;strokeWidth=1.2;imageBorder=#2F3337;"
        return self._add("", st, x, y, w, h)

    def arrow(self, pts, color="#2F3337", dashed=False):
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        mid = "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts[1:-1])
        st = (f"html=1;rounded=0;endArrow=block;endSize=8;endFill=1;strokeWidth=1.8;strokeColor={color};"
              + ("dashed=1;dashPattern=5 4;" if dashed else ""))
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
                          + (f'<Array as="points">{mid}</Array>' if mid else "") + "</mxGeometry></mxCell>")

    def legend(self, x, y, items):
        for kind, name in items:
            if kind == "zeroshot":
                self.arrow([(x, y + 9), (x + 34, y + 9)], color="#7C4DBC")
                self.text(x + 42, y - 1, 190, 20, name, size=15, color="#7C4DBC", align="left", bold=True)
                x += 42 + 8.4 * len(name) + 40
                continue
            f, s = KIND[kind]
            self._add("", f"rounded=1;arcSize=20;html=1;fillColor={f};strokeColor={s};strokeWidth=1.3;", x, y, 26, 18)
            self.text(x + 34, y - 1, 8.2 * len(name) + 12, 20, name, size=15, align="left")
            x += 34 + 8.2 * len(name) + 40

    def xml(self):
        return (f'<mxGraphModel dx="{self.w}" dy="{self.h}" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
                f'fold="1" page="0" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="1" shadow="0">'
                f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel>')

    def save(self, name, title):
        (HERE / f"{name}.drawio").write_text(f'<mxfile host="drawio"><diagram name="{esc(title)}" id="{name}">{self.xml()}</diagram></mxfile>')
        cfg = {"highlight": "none", "nav": False, "resize": False, "toolbar": "", "lightbox": False, "math": True,
               "border": 0, "xml": self.xml()}
        (HERE / f"{name}_view.html").write_text(
            '<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" '
            'href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap"></head>'
            '<body style="margin:0;background:#fff">'
            f'<div class="mxgraph" data-mxgraph="{esc(json.dumps(cfg))}"></div>'
            '<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>'
            '<script src="check.js"></script>'
            '<script>if(location.search.includes("print"))window.addEventListener("load",()=>setTimeout(()=>{'
            'const s=document.querySelector(".mxgraph svg");if(!s)return;const r=s.getBoundingClientRect();'
            'const W=Math.ceil(r.width)+32,H=Math.ceil(r.height)+32;const c=s.cloneNode(true);'
            'c.setAttribute("width",Math.ceil(r.width));c.setAttribute("height",Math.ceil(r.height));c.style.display="block";'
            'const st=document.createElement("style");st.textContent="@page{size:"+W+"px "+H+"px;margin:0}html,body{margin:0;padding:0;'
            'width:"+W+"px;height:"+H+"px;overflow:hidden}#pp{padding:16px}";'
            'document.body.innerHTML="";const d=document.createElement("div");d.id="pp";d.appendChild(c);document.body.appendChild(d);'
            'document.head.appendChild(st)},9500))</script></body></html>')


def il():
    d = D(1230, 528)
    p = d.photo(14, 52, 172, 97, HERE / "bee_scene.jpg")
    d.text(4, 158, 192, 46, "Task: put the toy bee<br>into the bowl")
    b1 = d.box(230, 44, 250, 112, "agent", "Data collection", r"scripted expert \(\pi_E\),", "written by an agent")
    dd = d.cyl(525, 44, 120, 112, r'\(\mathcal{D}\)<br><span style="font-size:15px;color:#4B5058">289 demos</span>')
    b3 = d.box(690, 44, 320, 112, "learn", "Training and tuning", r"\(\pi_\theta=\pi_{0.5}\), full fine-tuning,", "recipe chosen by an agent")
    for a, c in ((p, b1), (b1, dd), (dd, b3)):
        d.arrow([(a["r"], 100), (c["x"], 100)])
    b4 = d.box(690, 240, 320, 112, "verify", "Policy evaluation", r"rollouts of \(\pi_\theta\) on the robot,", "judged by depth check + VLM")
    d.arrow([(850, b3["b"]), (850, b4["y"])])
    out = d.box(1050, 240, 166, 112, "fixed", "Success rate", "best: 16 / 20")
    d.arrow([(b4["r"], 296), (out["x"], 296)])
    b5 = d.box(300, 240, 310, 112, "agent", "DAgger", r"on failure, \(\pi_E\) finishes", r"from the stopped state \(s_T\)")
    d.arrow([(b4["x"], 296), (b5["r"], 296)])
    d.text(612, 264, 76, 22, "failure")
    d.arrow([(585, b5["y"]), (585, dd["b"])])
    d.text(598, 172, 230, 52, r'\(\mathcal{D}\leftarrow\mathcal{D}\cup\mathcal{D}_{\mathrm{corr}}\)<br>117 corrections in total', size=16, color=INK, align="left")
    b2 = d.box(230, 412, 780, 56, "agent", "Environment reset")
    d.cells[-1] = d.cells[-1].replace(esc("<b>Environment reset</b>"), esc(
        r'<b>Environment reset</b>&nbsp;&nbsp;&nbsp;<span style="font-size:17px;color:#4B5058">\(\pi_R\), written by an agent, '
        r'runs before every episode</span>'))
    d.arrow([(258, 412), (258, b1["b"])], dashed=True)
    d.arrow([(850, 412), (850, b4["b"])], dashed=True)
    for bx, n in ((b1, 1), (b2, 2), (b3, 3), (b4, 4), (b5, 5)):
        d.badge(bx, n)
    d.legend(14, 496, [("agent", "written by an agent"), ("data", "data"), ("learn", "learned policy"),
                       ("verify", "independent check"), ("fixed", "fixed computation")])
    d.save("il_pipeline", "Imitation learning pipeline")


def rl():
    d = D(1230, 640)
    d.lane(6, 6, 1218, 322, "#FAFAF9", "#D6D6D3")
    d.text(22, 12, 220, 26, "Real robot", size=17, color="#555B63", align="left", bold=True)
    d.lane(6, 410, 1218, 196, "#F8F4FC", "#A98AD0", dashed=True)
    d.text(22, 416, 220, 26, "Simulation", size=17, color="#6B4A98", align="left", bold=True)
    p = d.photo(20, 60, 150, 84, HERE / "drawer_scene.jpg")
    d.text(6, 150, 184, 44, "Task: drawer insertion,<br>1 to 2 mm clearance", size=15)
    r1 = d.box(206, 50, 228, 112, "agent", "Reset agent", r"writes the reset \(\pi_R\):", "drawer back to start")
    r2 = d.box(470, 50, 236, 112, "agent", "RL agent", "writes the episode:", r"grasp, carry, then \(\pi_\theta\)")
    pi = d.box(742, 50, 236, 112, "learn", r"\(\pi_\theta(a_t\mid o_t)\)", "residual policy", r"\(a_t=(\Delta a,\Delta b,\Delta\psi,\kappa)\)")
    ve = d.box(1014, 50, 196, 112, "verify", "Verifier", "seated and flush?", r"reward \(r_t\)")
    for a, c in ((p, r1), (r1, r2), (r2, pi), (pi, ve)):
        d.arrow([(a["r"], 106), (c["x"], 106)])
    s5 = d.box(206, 222, 228, 94, "agent", "Sim2Real", r"\(\pi_\phi\) on the robot,", "zero-shot: 5 / 5")
    ev = d.box(470, 222, 236, 94, "verify", "Policy evaluation", "10 test episodes: 7 / 10")
    up = d.box(742, 222, 236, 94, "learn", "Off-policy update", "SAC critic, AWAC actor")
    bu = d.cyl(1047, 218, 130, 100, r"\(\mathcal{B}\)", size=22)
    d.arrow([(1112, ve["b"]), (1112, bu["y"])])
    d.arrow([(bu["x"], 269), (up["r"], 269)])
    d.arrow([(860, up["y"]), (860, pi["b"])])
    d.arrow([(up["x"], 269), (ev["r"], 269)])
    s3 = d.box(24, 464, 300, 112, "agent", "Real2Sim", "MuJoCo + NVIDIA Newton scene", "from depth-camera measurements")
    d.arrow([(150, 196), (150, s3["y"])], dashed=True)
    d.text(160, 372, 170, 24, "measured geometry", align="left")
    sg = d.box(360, 464, 366, 112, "fixed", "SGS reset curriculum", r"\(w_i\propto(p_i+\varepsilon)^2\,(1-p_i+\varepsilon)^2\)",
               "4096 worlds, 16,384 start states")
    pp = d.box(762, 464, 250, 112, "learn", r"\(\pi_\phi\): PPO", "trained in simulation", "22 M samples")
    for a, c in ((s3, sg), (sg, pp)):
        d.arrow([(a["r"], 520), (c["x"], 520)])
    d.text(1032, 478, 186, 84, "74.8% success<br>in simulation<br>(straight descent: 21.0%)", size=15, align="left")
    d.arrow([(887, pp["y"]), (887, 362), (320, 362), (320, s5["b"])], color="#7C4DBC")
    d.text(560, 336, 110, 22, "zero-shot", size=16, color="#7C4DBC", bold=True)
    for bx, n in ((r1, 1), (r2, 2), (s3, 3), (ev, 4), (s5, 5)):
        d.badge(bx, n)
    d.legend(14, 614, [("agent", "written by an agent"), ("data", "data"), ("learn", "learned policy"),
                       ("verify", "independent check"), ("fixed", "fixed computation"), ("zeroshot", "zero-shot transfer")])
    d.save("rl_pipeline", "Reinforcement learning pipeline")


if __name__ == "__main__":
    il(); rl()

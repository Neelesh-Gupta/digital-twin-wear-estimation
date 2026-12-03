import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class SolverRace(Scene):
    """Space goes across, time goes up. Work = number of small boxes."""

    def construct(self):
        x0, y0, W, H = -6.2, -2.9, 6.2, 5.0
        k = np.arange(1, 30)
        xs = (np.arange(400) + 0.5) / 400
        a = 2 * np.array([(np.exp(-((xs - .5) / .15) ** 2) * np.sin(q * np.pi * xs)).mean() for q in k])
        heat = lambda x, t: (a * np.exp(-0.1 * (k * np.pi) ** 2 * t * 0.6)) @ np.sin(np.outer(k, np.pi * x))
        self.add(T("Each cell is one temperature update", 30).move_to([x0 + W / 2, 2.75, 0]))
        self.add(T("position on the rod →", 22, GRY).move_to([x0 + W / 2, y0 - 0.35, 0]))
        self.add(T("time →", 22, GRY).rotate(PI / 2).move_to([x0 - 0.35, y0 + H / 2, 0]))
        self.add(MathTex(r"\Delta t \le \frac{\Delta x^2}{2\alpha}", font_size=48, color=YEL).move_to([3.6, 2.75, 0]))
        grids = ((16, 4), (32, 16), (64, 64))
        done, op, stage = ValueTracker(0), ValueTracker(1), [0]

        def field():
            n, m = grids[stage[0]]
            rows = int(round(done.get_value() * m))
            px, py = 512 // n, 512 // m
            img = np.zeros((m, n, 3), np.uint8) + np.array([30, 34, 46], np.uint8)
            x = (np.arange(n) + .5) / n
            for r in range(rows):
                img[m - 1 - r] = heat_rgb(heat(x, (r + 1) / m), 0, 0.9)
            big = img.repeat(py, 0).repeat(px, 1)
            big[::py], big[:, ::px] = (15, 17, 23), (15, 17, 23)
            im = ImageMobject(big).stretch_to_fit_width(W).stretch_to_fit_height(H)
            return im.move_to([x0 + W / 2, y0 + H / 2, 0])
        self.add(always_redraw(field))
        base, gap, left, scale = -2.3, 1.75, 1.9, 3.4 / 64
        for i, (n, _) in enumerate(grids):
            self.add(T(f"{n} points", 22, GRY).move_to([left + gap * i, base - 0.3, 0]))
        self.add(T("time steps needed (relative)", 24).move_to([left + gap, base - 0.85, 0]))
        vals = [ValueTracker(0) for _ in grids]
        for i, v in enumerate(vals):
            c = (GRN, YEL, RD)[i]
            self.add(always_redraw(lambda v=v, i=i, c=c: Rectangle(width=0.95, height=max(0.02, v.get_value() * scale), stroke_width=0, fill_color=c, fill_opacity=op.get_value()).move_to([left + gap * i, base + v.get_value() * scale / 2, 0])))
            self.add(always_redraw(lambda v=v, i=i, c=c: T(str(int(round(v.get_value()))), 30, c).move_to([left + gap * i, base + v.get_value() * scale + 0.3, 0]).set_opacity(float(v.get_value() >= 0.5) * op.get_value())))
        tag1 = T("half the spacing: 4x the steps", 24, YEL).move_to([3.2, 1.0, 0])
        tag2 = T("half again: 4x again", 24, YEL).move_to([2.5, 0.2, 0])
        for i, rt in enumerate((1.2, 2.0, 3.4)):
            stage[0] = i
            done.set_value(0)
            self.play(done.animate.set_value(1), vals[i].animate.set_value(grids[i][1]), run_time=rt, rate_func=linear)
            if i == 1:
                self.play(FadeIn(tag1), run_time=0.3)
                self.wait(0.8)
                self.play(FadeOut(tag1), run_time=0.2)
            elif i == 2:
                self.play(FadeIn(tag2), run_time=0.3)
                self.wait(1.2)
            else:
                self.wait(0.3)
        stage[0] = 0
        done.set_value(0)
        self.play(op.animate.set_value(0), FadeOut(tag2), run_time=0.4)
        self.wait(0.1)

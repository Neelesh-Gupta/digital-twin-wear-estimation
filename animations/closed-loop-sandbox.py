import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *

STEPS = (195, 205, 215)
SHOWN = np.linspace(0, 49, 20).round().astype(int)
SENS = [12, 32, 50]
xs = np.arange(1, 65) / 65


class ClosedLoopSandbox(Scene):
    """Same planner, same sensors, opposite results. Data: cell 8, exact model, seed 0."""

    def construct(self):
        ph = ValueTracker(0)  # 6 cycles: 3 temperature only, then 3 temperature + wear

        def st():
            p = min(ph.get_value(), 5.999)
            c = int(p)
            return ("temp" if c < 3 else "both"), STEPS[c % 3], p - c
        hot = lambda: real().max() > 1
        real = lambda: D[st()[0] + "_real"][st()[1]]
        tint = lambda: ORG if st()[0] == "temp" else BLU
        self.add(Line([-0.35, 2.85, 0], [-0.35, -3.9, 0], color=GRY, stroke_width=2))
        self.add(T("real rod", 28).move_to([-3.7, 2.6, 0]), T("inside the twin", 28).move_to([3.4, 2.6, 0]))
        self.add(always_redraw(lambda: T("Twin corrects temperature only" if st()[0] == "temp" else "Twin corrects temperature + wear", 36, tint()).move_to([0, 3.5, 0])))
        # left: the real rod
        L = Frame(-6.6, -1.1, 5.7, 3.2, (0, 1), (0, 1.3))
        self.add(L.lines(left=False), DashedLine(L.at(0, 1), L.at(1, 1), color=RD, stroke_width=3), T("limit 1.00", 22, RD).move_to(L.at(0.1, 1) + UP * 0.24))
        self.add(always_redraw(lambda: curve(L.pts(xs, real()), RD if hot() else GRN, 6)))
        bar = [L.x0 + L.w / 2, -1.65, 0]
        self.add(always_redraw(lambda: picture(np.repeat(heat_rgb(real(), 0, 1.2)[None], 4, 0), L.w, 0.5, bar)))
        self.add(always_redraw(lambda: Rectangle(width=L.w + 0.15, height=0.66, stroke_color=RD, stroke_width=7, stroke_opacity=(0.4 + 0.6 * abs(np.sin(ph.get_value() * TAU))) * float(hot()), fill_opacity=0).move_to(bar)))
        self.add(*[Dot([float(L.px(xs[i])), -1.65, 0], 0.1, color=ORG, stroke_width=2, stroke_color=BG) for i in SENS], T("orange: sensors", 22, ORG).move_to([-5.6, -2.3, 0]))
        self.add(always_redraw(lambda: T(f"real peak {real().max():.2f}:  " + ("above the limit" if hot() else "within the limit"), 32, RD if hot() else GRN).move_to([-3.75, -3.35, 0])))
        # right top: the twin snaps toward the sensors
        R = Frame(0.5, 0.45, 6.0, 1.75, (0, 1), (0, 1.3))

        def twin():
            tag, t, f = st()
            m = smooth(np.clip((f - 0.08) / 0.22, 0, 1))
            return D[tag + "_before"][t] * (1 - m) + D[tag + "_after"][t] * m
        self.add(R.lines(left=False))
        self.add(always_redraw(lambda: curve(R.pts(xs, real()), INK, 2.5, 0.5)))
        self.add(always_redraw(lambda: curve(R.pts(xs, twin()), BLU, 5)))
        self.add(always_redraw(lambda: VGroup(*[Dot(R.at(xs[i], r), 0.09, color=ORG) for i, r in zip(SENS, D[st()[0] + "_read"][st()[1]])])))
        self.add(T("twin", 22, BLU).move_to([0.95, 2.1, 0]), T("real", 22, GRY).move_to([0.95, 1.75, 0]))
        self.add(always_redraw(lambda: T(f"twin's alpha {float(D[st()[0] + '_alpha'][st()[1]]):.3f}     true alpha 0.040", 24, tint()).move_to([3.5, 0.12, 0])))
        # right bottom: the fan of plans
        F = Frame(0.5, -3.4, 5.4, 2.7, (0, 8), (0.6, 1.6))
        self.add(F.lines(left=False), DashedLine(F.at(0, 1), F.at(8, 1), color=RD, stroke_width=3), T("limit", 20, RD).move_to(F.at(8, 1) + RIGHT * 0.4))
        self.add(T("next 8 steps →", 20, GRY).move_to([3.2, -3.65, 0]), T("20 of the 50 plans", 22, GRY).move_to([1.65, -0.6, 0]))

        def fan():
            tag, t, f = st()
            grow = float(np.clip((f - 0.32) / 0.28, 0, 1))
            V = D[tag + "_fan"][t + 1]
            g = VGroup()
            tt = np.linspace(0, 8 * grow, 25)
            line = lambda v, col, w, o: curve(F.pts(tt, np.clip(np.interp(tt, np.arange(9), v), 0.6, 1.6)), col, w, o)
            if grow > 0:
                for i in SHOWN:
                    g.add(line(V[i], RD if V[i, 1:].max() > 1 else GRN, 2.5, 0.75))
                if f > 0.64:
                    j = int(np.abs(np.linspace(0, 3, 50) - D[tag + "_q"][t + 1]).argmin())
                    g.add(line(V[j], YEL, 8, 1))
            return g
        self.add(always_redraw(fan))

        def back():
            o = float(np.clip((st()[2] - 0.66) / 0.08, 0, 1))
            a = Arrow([0.35, -2.75, 0], [-1.1, -2.1, 0], buff=0, color=YEL, stroke_width=6)
            return VGroup(a, T("chosen plan", 22, YEL).move_to([-1.75, -2.65, 0])).set_opacity(o)
        self.add(always_redraw(back))
        self.play(ph.animate.set_value(3), run_time=4.8, rate_func=linear)
        self.play(ph.animate.set_value(6), run_time=4.8, rate_func=linear)
        self.wait(1.0)

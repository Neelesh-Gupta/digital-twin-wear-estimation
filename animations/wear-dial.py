import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class WearDial(Scene):
    """The hidden wear and the twin's estimate of it. Data: cell 7."""

    def construct(self):
        t = ValueTracker(0)
        k = lambda: int(np.clip(round(t.get_value()), 0, 249))
        lo, hi, g, tr = D["wear_low"], D["wear_high"], D["wear_guess"], D["wear_truth"]
        C, R = np.array([-4.1, -0.5, 0]), 2.2
        ang = lambda a: PI * (1 - (np.clip(a, 0.03, 0.115) - 0.03) / 0.085)
        tip = lambda a, r=R: C + r * np.array([np.cos(ang(a)), np.sin(ang(a)), 0])
        outside = lambda: not (lo[k()] <= tr[k()] <= hi[k()])
        self.add(T("heat-spread rate alpha", 28).move_to([-4.1, 3.1, 0]))
        self.add(Arc(radius=R, start_angle=0, angle=PI, arc_center=C, color=GRY, stroke_width=4))
        for a in (0.04, 0.06, 0.08, 0.10):
            self.add(Line(tip(a, R - 0.15), tip(a, R + 0.08), color=GRY, stroke_width=3), T(f"{a:.2f}", 22, GRY).move_to(tip(a, R + 0.42)))

        def wedge():
            a0, a1 = ang(hi[k()]), ang(lo[k()])
            rim = [tip(lo[k()] + (hi[k()] - lo[k()]) * q, R - 0.2) for q in np.linspace(0, 1, 14)]
            return Polygon(C, *rim, stroke_width=0, fill_color=ORG if outside() else BLU, fill_opacity=0.42)
        self.add(always_redraw(wedge))
        self.add(always_redraw(lambda: Line(C, tip(g[k()], R - 0.25), color=BLU, stroke_width=6)))
        self.add(always_redraw(lambda: Line(C, tip(tr[k()], R - 0.25), color=INK, stroke_width=6)))
        self.add(Dot(C, 0.11, color=INK))
        self.add(always_redraw(lambda: T(f"truth {tr[k()]:.3f}", 28, INK).move_to([-5.3, -1.2, 0])))
        self.add(always_redraw(lambda: T(f"twin {g[k()]:.3f}", 28, BLU).move_to([-2.9, -1.2, 0])))
        self.add(always_redraw(lambda: T("truth is outside the twin's range", 24, ORG).move_to([-4.1, -1.95, 0]).set_opacity(float(outside()))))
        self.add(always_redraw(lambda: T(f"step {k()}", 26, YEL).move_to([-4.1, -2.7, 0])))
        F = Frame(0.6, -2.7, 6.1, 5.1, (0, 250), (0.03, 0.115))
        self.add(F.lines(), T("Three noisy sensors follow the wear", 28).move_to([3.6, 3.1, 0]), T("step →", 22, GRY).move_to([3.6, -3.05, 0]))
        for a in (0.04, 0.06, 0.08, 0.10):
            self.add(T(f"{a:.2f}", 20, GRY).next_to(F.at(0, a), LEFT, buff=0.1))
        i = np.arange(250)
        PL, PH, PG, PT = F.pts(i, lo), F.pts(i, hi), F.pts(i, g), F.pts(i, tr)
        self.add(always_redraw(lambda: Polygon(*PL[:max(2, k() + 1)], *PH[:max(2, k() + 1)][::-1], stroke_width=0, fill_color=BLU, fill_opacity=0.25)))
        self.add(DashedVMobject(curve(PT, INK, 3, 0.8), num_dashes=70))
        self.add(always_redraw(lambda: curve(PG[:k() + 1], BLU, 4)))
        self.add(always_redraw(lambda: Dot(PT[k()], 0.09, color=INK)), always_redraw(lambda: Dot(PG[k()], 0.09, color=BLU)))
        self.add(T("dashed: the hidden truth", 22, INK).move_to([3.2, 2.2, 0], aligned_edge=LEFT), T("blue: twin's estimate", 22, BLU).move_to([3.2, 1.8, 0], aligned_edge=LEFT))
        self.wait(0.4)
        self.play(t.animate.set_value(249), run_time=7, rate_func=linear)
        self.wait(1.0)
        self.play(t.animate.set_value(0), run_time=0.9, rate_func=smooth)

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class GrowingErrors(Scene):
    """Left: one worn rod. Right: typical error over 300 worn rods. Data: cell 5."""

    def construct(self):
        s = ValueTracker(0)
        step = lambda: int(round(300 * s.get_value() ** 1.8))
        xs = np.arange(1, 65) / 65
        tru, fno = D["grow_true"], D["grow_fno"]
        A = Frame(-6.5, -2.7, 5.7, 4.7, (0, 1), (0, 3.6))
        self.add(A.lines(), T("A worn rod's temperature", 28).move_to([-3.65, 3.1, 0]), T("position on the rod →", 22, GRY).move_to([-3.65, -3.05, 0]))
        self.add(always_redraw(lambda: Polygon(*A.pts(xs, tru[step()]), *A.pts(xs, fno[step()])[::-1], stroke_width=0, fill_color=RD, fill_opacity=0.35)))
        self.add(always_redraw(lambda: curve(A.pts(xs, tru[step()]), INK, 5)))
        self.add(always_redraw(lambda: curve(A.pts(xs, fno[step()]), ORG, 5)))
        self.add(T("white: exact", 22, INK).move_to([-6.3, 2.1, 0], aligned_edge=LEFT), T("orange: FNO trained on healthy rods only", 22, ORG).move_to([-6.3, 2.5, 0], aligned_edge=LEFT))
        self.add(always_redraw(lambda: T(f"step {step()}", 28, YEL).move_to([-1.5, 1.95, 0])))
        B = Frame(1.5, -2.7, 4.3, 4.7, (0, 300), (-3, 0))
        self.add(B.lines(), T("Typical error, 300 worn rods", 28).move_to([3.75, 3.1, 0]), T("prediction steps →", 22, GRY).move_to([3.65, -3.05, 0]))
        for e, name in ((-3, "0.1%"), (-2, "1%"), (-1, "10%"), (0, "100%")):
            self.add(T(name, 20, GRY).next_to([1.5, float(B.py(e)), 0], LEFT, buff=0.12), Line(B.at(0, e), B.at(300, e), color=GRY, stroke_width=1, stroke_opacity=0.3))
        for key, col, name in (("err_healthy", ORG, "17.5%"), ("err_careful", BLU, "0.4%")):
            pts = B.pts(np.arange(1, 301), np.log10(D[key]))
            self.add(always_redraw(lambda p=pts, c=col: curve(p[:max(1, step())], c, 5, float(step() > 0))))
            self.add(always_redraw(lambda p=pts, c=col, n=name: T(n, 26, c).next_to(p[-1], RIGHT, buff=0.1).set_opacity(float(step() >= 298))))
        self.add(T("careful FNO", 22, BLU).move_to([3.7, float(B.py(-2.62)), 0]), T("healthy rods only", 22, ORG).move_to([3.7, float(B.py(-0.45)), 0]))
        self.wait(0.4)
        self.play(s.animate.set_value(1), run_time=5.6, rate_func=linear)
        self.wait(1.5)
        self.play(s.animate.set_value(0), run_time=0.9, rate_func=smooth)

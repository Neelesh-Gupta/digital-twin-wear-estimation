import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class OpenVsClosed(Scene):
    """Same heater, same wearing rod. One model never listens, the other does."""

    def construct(self):
        t, op = ValueTracker(0), ValueTracker(1)
        n = 250
        idx = lambda: int(np.clip(t.get_value(), 0, n - 1)) + 1
        for y0, title, key, col, name in ((0.45, "simulation only: no sensor feedback", "open_sim", ORG, "simulation"),
                                          (-3.35, "with feedback from 3 sensors", "open_twin", BLU, "corrected")):
            fr = Frame(-5.6, y0, 10.2, 2.65, (0, n), (0, 2.3))
            self.add(fr.lines(), T(title, 28, col).move_to([-5.4, y0 + 2.85, 0], aligned_edge=LEFT))
            self.add(T("peak temp.", 22, GRY).rotate(PI / 2).move_to([-6.0, y0 + 1.3, 0]))
            real, mod = fr.pts(np.arange(n), D["open_real"]), fr.pts(np.arange(n), D[key])
            self.add(always_redraw(lambda r=real: curve(r[:idx()], INK, 9, op.get_value())))
            self.add(always_redraw(lambda m=mod, c=col: curve(m[:idx()], c, 4, op.get_value())))
            show = lambda: op.get_value() * float(t.get_value() > 60)
            du, dd = (0.0, 0.0) if key == "open_sim" else (0.2, 0.28)
            self.add(always_redraw(lambda r=real, d=du: T("real rod", 24).next_to(r[idx() - 1], RIGHT, buff=0.15).shift(UP * d).set_opacity(show())))
            self.add(always_redraw(lambda m=mod, c=col, s=name, d=dd: T(s, 24, c).next_to(m[idx() - 1], RIGHT, buff=0.15).shift(DOWN * d).set_opacity(show())))
            if key == "open_twin":
                def dots(m=mod):
                    k = t.get_value() % 12 / 12
                    o = op.get_value() * (1 - k) * float(1 < t.get_value() < n - 2)
                    return VGroup(*[Dot(m[idx() - 1] + DOWN * 0.4 * (1 - k) + RIGHT * (s - 0.3), 0.07, color=ORG).set_opacity(o) for s in (-0.18, 0, 0.18)])
                self.add(always_redraw(dots))
        self.add(T("time, as the rod wears out →", 22, GRY).move_to([-0.5, -3.65, 0]))
        self.wait(0.4)
        self.play(t.animate.set_value(n - 1), run_time=6, rate_func=linear)
        self.wait(1.4)
        self.play(op.animate.set_value(0), run_time=0.5)
        self.wait(0.2)

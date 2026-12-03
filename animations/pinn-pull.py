import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class PinnPull(Scene):
    """A wobbly sheet over position and time is pulled until the heat equation holds."""

    def construct(self):
        s = ValueTracker(1)
        nx, nt = 26, 16
        X, TT = np.linspace(0, 1, nx + 1), np.linspace(0, 1, nt + 1)

        def P(x, t, u):
            return np.array([-6.2 + 5.2 * x + 3.0 * t, -2.9 + 2.2 * t + 2.3 * u, 0])
        base = lambda x, t: np.exp(-0.1 * np.pi ** 2 * t) * np.sin(np.pi * x)
        wob = lambda x, t: 0.35 * np.sin(5 * np.pi * x) * np.sin(3 * np.pi * t)
        u = lambda x, t: base(x, t) + s.get_value() * wob(x, t)
        res = lambda x, t: abs(0.35 * s.get_value() * np.sin(5 * np.pi * x) * (3 * np.pi * np.cos(3 * np.pi * t) + 2.5 * np.pi ** 2 * np.sin(3 * np.pi * t)))
        for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((0, 1), (1, 1)), ((0, 0), (0, 1))):
            self.add(Line(P(*a, 0), P(*b, 0), color=GRY, stroke_width=2))

        def sheet():
            g = VGroup()
            for j in range(nt - 1, -1, -1):
                for i in range(nx):
                    c = [(X[i], TT[j]), (X[i + 1], TT[j]), (X[i + 1], TT[j + 1]), (X[i], TT[j + 1])]
                    e = min(1, res((X[i] + X[i + 1]) / 2, (TT[j] + TT[j + 1]) / 2) / 6)
                    col = interpolate_color(ManimColor(BLU), ManimColor(RD), e)
                    g.add(Polygon(*[P(x, t, u(x, t)) for x, t in c], stroke_width=0.8, stroke_color=BG, fill_color=col, fill_opacity=0.93))
            return g
        self.add(always_redraw(sheet))
        self.add(*[Line(P(x, 0, 0), P(x, 1, 0), color=ORG, stroke_width=7) for x in (0, 1)])
        self.add(curve(np.array([P(x, 0, base(x, 0)) for x in np.linspace(0, 1, 60)]), ORG, 7))
        self.add(T("position x", 22, GRY).move_to(P(0.5, 0, 0) + DOWN * 0.3))
        self.add(T("time t", 22, GRY).move_to(P(1, 0.5, 0) + RIGHT * 0.75 + DOWN * 0.15))
        self.add(T("The heat equation shapes the solution", 32).move_to([-2.4, 3.4, 0]))
        eq = MathTex(r"\left(\frac{\partial \hat u}{\partial t}-\alpha\frac{\partial^2 \hat u}{\partial x^2}\right)^2", font_size=46).move_to([4.7, 2.5, 0])
        self.add(eq, T("error in the heat equation", 22, GRY).next_to(eq, DOWN, buff=0.15))
        frame = Rectangle(width=3.6, height=0.4, stroke_color=GRY, stroke_width=2).move_to([4.7, 0.9, 0])
        self.add(frame)
        self.add(always_redraw(lambda: Rectangle(width=max(0.02, 3.56 * s.get_value() ** 2), height=0.36, stroke_width=0, fill_opacity=1, fill_color=interpolate_color(ManimColor(BLU), ManimColor(RD), s.get_value())).align_to(frame, LEFT).set_y(0.9).shift(RIGHT * 0.02)))
        self.add(T("red: large error", 22, RD).move_to([4.7, 0.2, 0]), T("blue: small error", 22, BLU).move_to([4.7, -0.2, 0]))
        self.add(T("orange: known values", 22, ORG).move_to([4.7, -0.6, 0]))
        self.add(T("illustration", 18, GRY).to_corner(DR, buff=0.25))
        self.wait(0.6)
        self.play(s.animate.set_value(0), run_time=3.8, rate_func=smooth)
        self.wait(1.2)
        self.play(s.animate.set_value(1), run_time=1.4, rate_func=smooth)

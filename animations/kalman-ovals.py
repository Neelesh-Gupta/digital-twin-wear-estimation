import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class KalmanOvals(Scene):
    """A temperature reading also moves the wear estimate, because the oval is tilted."""

    def construct(self):
        A = Frame(-6.3, -3.3, 6.4, 6.4, (-3, 3), (-3, 3))
        self.add(Line(A.at(-3, 0), A.at(3, 0), color=GRY, stroke_width=2), Line(A.at(0, -3), A.at(0, 3), color=GRY, stroke_width=2))
        self.add(T("middle temperature →", 22, GRY).move_to([1.55, -0.1, 0]), T("log alpha →", 22, GRY).rotate(PI / 2).move_to([-3.45, 3.0, 0]))
        eq = MathTex("m'", "=", "m", "+", "K", r"(y-m)", font_size=52).move_to([4.2, -2.6, 0])
        eq[4].set_color(YEL)
        eq[5].set_color(ORG)
        self.add(eq)
        rng = np.random.default_rng(3)
        w = rng.standard_normal((60, 2))
        w -= w.mean(0)
        w = w @ np.linalg.inv(np.linalg.cholesky(w.T @ w / 59)).T
        eps = rng.standard_normal(60)
        eps = (eps - eps.mean()) * 0.6 / eps.std()
        rd, K = 1.2, 1 / 1.36
        s, band, op, rho = ValueTracker(0), ValueTracker(0), ValueTracker(1), [-0.31]

        def cov_mean(f):
            r = rho[0]
            c = np.array([[1 - K * f, r * (1 - K * f)], [r * (1 - K * f), 1 - r * r * K * f]])
            return c, np.array([K * rd, r * K * rd]) * f

        def ring(f, col, width, o):
            c, m = cov_mean(f)
            th = np.linspace(0, TAU, 90)
            p = m + 2 * np.column_stack([np.cos(th), np.sin(th)]) @ np.linalg.cholesky(c).T
            return curve(A.pts(p[:, 0], p[:, 1]), col, width, o)
        mix = lambda: interpolate_color(ManimColor(BLU), ManimColor(GRN), s.get_value())

        def dots():
            z = w @ np.linalg.cholesky(np.array([[1, rho[0]], [rho[0], 1]])).T
            p = z + np.outer(rd + eps - z[:, 0], [K, rho[0] * K]) * s.get_value()
            return VGroup(*[Dot(q, 0.05, color=mix()).set_opacity(0.55 * op.get_value()) for q in A.pts(p[:, 0], p[:, 1])])
        unit = A.w / 6
        self.add(always_redraw(lambda: Rectangle(width=1.2 * unit, height=A.h, stroke_width=0, fill_color=ORG, fill_opacity=0.28 * band.get_value()).move_to(A.at(rd, 0))))
        self.add(always_redraw(lambda: T("sensor reading", 24, ORG).move_to(A.at(rd, 3) + UP * 0.25).set_opacity(band.get_value())))
        self.add(always_redraw(lambda: DashedVMobject(ring(0, BLU, 3, 0.5 * op.get_value()), num_dashes=40).set_opacity(0.5 * op.get_value() * float(s.get_value() > 0.05))))
        self.add(always_redraw(dots), always_redraw(lambda: ring(s.get_value(), mix(), 5, op.get_value())))

        def arrow():
            m = cov_mean(max(s.get_value(), 0.1))[1]
            a = Arrow(A.at(0, 0), A.at(*m), buff=0, color=YEL, stroke_width=7, max_tip_length_to_length_ratio=0.3)
            return a.set_opacity(float(s.get_value() > 0.15) * op.get_value())
        self.add(always_redraw(arrow))

        def words(*rows):
            return VGroup(*[T(t, z, c) for t, z, c in rows]).arrange(DOWN, buff=0.16).move_to([4.2, 1.7, 0])
        h0 = words(("60 example estimates", 28, INK), ("hotter estimates tend to", 24, GRY), ("have lower alpha,", 24, GRY), ("so the oval tilts", 24, BLU))
        h1 = words(("A high reading arrives", 28, ORG), ("the estimates move", 24, GRY), ("toward the band", 24, GRY))
        h2 = words(("Temperature moves up,", 28, YEL), ("so alpha moves down", 28, YEL), ("lower alpha = more wear", 24, GRY))
        h3 = words(("Now with no tilt", 28, RD), ("the center only moves sideways:", 24, GRY), ("nothing learned about wear", 24, RD))
        self.add(h0)
        self.wait(1.3)
        self.play(FadeOut(h0), FadeIn(h1), band.animate.set_value(1), run_time=0.6)
        self.wait(0.8)
        self.play(FadeOut(h1), FadeIn(h2), s.animate.set_value(1), run_time=1.4)
        self.wait(1.5)
        self.play(FadeOut(h2), op.animate.set_value(0), band.animate.set_value(0), run_time=0.4)
        s.set_value(0)
        rho[0] = 0.0
        self.play(FadeIn(h3), op.animate.set_value(1), band.animate.set_value(1), run_time=0.4)
        self.wait(0.3)
        self.play(s.animate.set_value(1), run_time=1.0)
        self.wait(1.4)
        self.play(FadeOut(h3), op.animate.set_value(0), band.animate.set_value(0), run_time=0.4)
        s.set_value(0)
        rho[0] = -0.31
        self.play(FadeIn(h0), op.animate.set_value(1), run_time=0.4)

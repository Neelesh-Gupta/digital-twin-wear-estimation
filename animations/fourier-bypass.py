import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *


class FourierBypass(Scene):
    """Left: one FNO layer on a plate. Right: a basic solver sweeping cell by cell."""

    def construct(self):
        P0, P1 = D["plate0"], D["plate1"]
        hi = float(P0.max())
        small = lambda a: a.reshape(32, 2, 32, 2).mean((1, 3))
        self.add(T("FNO layer", 32).move_to([-2.2, 3.55, 0]), T("basic solver", 32).move_to([5.35, 3.55, 0]))
        self.add(Line([3.55, 3.8, 0], [3.55, -3.8, 0], color=GRY, stroke_width=2))
        home = np.array([-5.75, 0.35, 0])
        src = picture(heat_rgb(small(P0), 0, hi), 2.1, 2.1, home)
        modes = [(1, 1), (2, 1), (1, 2), (2, 2), (9, 7), (12, 11)]
        g = np.arange(1, 49) / 49
        tiles, spots = [], []
        for i, (a, b) in enumerate(modes):
            tiles.append(np.outer(np.sin(a * np.pi * g), np.sin(b * np.pi * g)))
            spots.append(np.array([-2.75 + 1.35 * (i % 2), 1.7 - 1.35 * (i // 2), 0]))
        mob = [picture(heat_rgb(w, -1, 1), 1.15, 1.15, home) for w in tiles]
        self.add(T("illustration: the four numbers are made up", 18, GRY).move_to([-2.0, -3.75, 0]))
        eq = MathTex(r"v'", "=", r"\sigma\big(", r"\mathcal{F}^{-1}", r"(", "R", r"\cdot", r"\mathcal{F}(v)", r")", "+", "W v", r"\big)", font_size=46).move_to([-2.0, -3.05, 0])
        self.add(eq)
        lab = {k: T(s, 24, YEL).move_to([-2.08, 2.75, 0]) for k, s in (("split", "split into waves"), ("mul", "multiply slow waves by learned numbers"), ("join", "add them back together"))}
        prog = ValueTracker(0)
        c0 = P0.reshape(16, 4, 16, 4).mean((1, 3))
        c1 = P1.reshape(16, 4, 16, 4).mean((1, 3))

        def right():
            p = prog.get_value()
            s, k = int(p), int((p - int(p)) * 256)
            lev = lambda q: c0 + (c1 - c0) * min(1, q * 0.05)
            a = lev(s).copy().ravel()
            a[:k] = lev(s + 1).ravel()[:k]
            rgb = heat_rgb(a.reshape(16, 16), 0, hi)
            rgb[min(k, 255) // 16, min(k, 255) % 16] = (255, 255, 255)
            return picture(rgb, 2.6, 2.6, [5.35, 0.8, 0])
        self.add(always_redraw(right))
        self.add(always_redraw(lambda: T(f"time step {int(prog.get_value()) + 1} of 634", 24, GRY).move_to([5.35, -0.95, 0])))
        self.add(T("cell by cell", 24).move_to([5.35, -1.6, 0]), T("illustration, not timed", 18, GRY).move_to([5.35, -3.5, 0]))
        self.add(*mob, src, T("temperature now", 20, GRY).move_to([-5.75, -1.05, 0]))
        run = lambda m, dt: m.increment_value(dt * 0.45)
        prog.add_updater(run)
        self.add(prog)
        self.wait(0.6)
        self.play(*[m.animate.move_to(p) for m, p in zip(mob, spots)], FadeIn(lab["split"]), eq[7].animate.set_color(YEL), run_time=1.3)
        self.wait(0.6)
        self.play(FadeOut(lab["split"]), FadeIn(lab["mul"]), eq[7].animate.set_color(WHITE), eq[5].animate.set_color(YEL), run_time=0.4)
        for i, r in enumerate((0.75, 0.45, 0.55, 0.3)):
            new = picture(heat_rgb(tiles[i] * r, -1, 1), 1.15, 1.15, spots[i])
            box = SurroundingRectangle(mob[i], color=YEL, buff=0.03, stroke_width=5)
            num = T(f"\u00d7 {r:.2f}", 22, BG, weight=BOLD).move_to(spots[i])
            self.play(FadeIn(new), FadeIn(box), FadeIn(num), run_time=0.25)
            self.wait(0.25)
            self.remove(mob[i])
            mob[i] = new
            self.play(FadeOut(box), FadeOut(num), run_time=0.15)
        zero = T("fast waves: set to zero", 24, RD).move_to([-2.08, -1.95, 0])
        self.play(*[m.animate.set_opacity(0.1) for m in mob[4:]], FadeIn(zero), run_time=0.7)
        self.wait(0.6)
        out = picture(heat_rgb(small(P1), 0, hi), 2.1, 2.1, [1.85, 0.35, 0])
        nxt = T("temperature next", 20, GRY).move_to([1.85, -1.05, 0])
        self.play(FadeOut(lab["mul"]), FadeIn(lab["join"]), FadeOut(zero), *[m.animate.set_opacity(0) for m in mob[4:]], eq[5].animate.set_color(WHITE), eq[3].animate.set_color(YEL), run_time=0.3)
        self.play(*[m.animate.move_to(out.get_center()) for m in mob[:4]], run_time=0.9)
        self.play(*[m.animate.set_opacity(0) for m in mob[:4]], FadeIn(out), FadeIn(nxt), run_time=0.4)
        self.play(eq[3].animate.set_color(WHITE), run_time=0.2)
        self.wait(1.0)
        prog.remove_updater(run)
        self.play(FadeOut(out), FadeOut(nxt), FadeOut(lab["join"]), prog.animate.set_value(0), run_time=0.5)

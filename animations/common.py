"""Shared look and small helpers for the Digital Twins animations."""
from pathlib import Path
import numpy as np
from manim import *

BG, BLU, ORG, GRN, GRY, INK = "#0f1117", "#4ea1f0", "#f07a45", "#2fc98f", "#8d93a1", "#eef0f4"
RD, YEL = "#f0525a", "#ffd34d"
config.background_color = BG
D = {k: v for k, v in np.load(Path(__file__).with_name("data.npz")).items()}
STOPS = np.array([[26, 52, 110], [58, 140, 214], [236, 226, 190], [240, 122, 69], [206, 42, 48]], float)


def T(s, size=24, color=INK, **k):
    return Text(s, font="Segoe UI", font_size=size, color=color, **k)


def heat_rgb(a, lo=0.0, hi=1.0):
    """Array of temperatures -> uint8 RGB, blue (cold) to red (hot)."""
    x = np.clip((np.asarray(a, float) - lo) / (hi - lo), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(x.astype(int), len(STOPS) - 2)
    f = (x - i)[..., None]
    return (STOPS[i] * (1 - f) + STOPS[i + 1] * f).astype(np.uint8)


def picture(rgb, width, height, where=ORIGIN, opacity=1.0):
    """Sharp-celled image from an (rows, cols, 3) array."""
    k = max(1, int(np.ceil(256 / max(rgb.shape[:2]))))
    im = ImageMobject(np.kron(rgb, np.ones((k, k, 1), np.uint8)))
    im.stretch_to_fit_width(width).stretch_to_fit_height(height).move_to(where)
    return im.set_opacity(opacity)


def curve(pts, color, width=4, opacity=1.0):
    """Polyline through an (n, 3) array of scene points."""
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    if len(pts) < 2:
        pts = np.vstack([pts, pts])
    return m.set_points_as_corners(pts)


class Frame:
    """A light plot frame: left-bottom corner, size, and data ranges."""

    def __init__(self, x0, y0, w, h, xr, yr):
        self.x0, self.y0, self.w, self.h, self.xr, self.yr = x0, y0, w, h, xr, yr

    def px(self, v):
        return self.x0 + self.w * (np.asarray(v, float) - self.xr[0]) / (self.xr[1] - self.xr[0])

    def py(self, v):
        return self.y0 + self.h * (np.asarray(v, float) - self.yr[0]) / (self.yr[1] - self.yr[0])

    def pts(self, xs, ys):
        xs = np.atleast_1d(xs)
        return np.column_stack([self.px(xs), self.py(ys), np.zeros(len(xs))])

    def at(self, x, y):
        return self.pts([x], [y])[0]

    def lines(self, left=True):
        a, b = [self.x0, self.y0, 0], [self.x0 + self.w, self.y0, 0]
        g = VGroup(Line(a, b, color=GRY, stroke_width=2))
        if left:
            g.add(Line(a, [self.x0, self.y0 + self.h, 0], color=GRY, stroke_width=2))
        return g

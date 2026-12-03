"""Extra checks: solver tuning, step timing, safety targets, and a simple controller without a model."""
import re, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np, torch
cells = re.split(r"(?m)^# %%.*\n", (Path(__file__).parent.parent / "digital_twin_wear_estimation.py").read_text(encoding="utf-8"))[1:]
g = {}
exec(re.sub(r"(?m)^%pip.*", "", cells[0]), g); exec(cells[1].split("\nrng = np.random")[0], g)
exec(cells[6].split("\nrng = np.random")[0], g); exec(cells[7].split("fig, axes")[0], g)
exec(cells[3].split("\ntorch.manual_seed(SEED)\nplain")[0], g)
P = lambda *a: print(*a, flush=True)
c6 = cells[5].split("\nclass PlateLayer")[0]
exec(c6, g)
u, q = g["make_plates"](20, seed=2); truth = g["basic_plate"](u, q, finer=3)
gap = lambda v: np.linalg.norm(v - truth) / np.linalg.norm(truth)
u3, q3 = g["make_plates"](20, seed=3); truth3 = g["basic_plate"](u3, q3, finer=3)
gap3 = lambda v: np.linalg.norm(v - truth3) / np.linalg.norm(truth3)
assert "0.15 * (lap" in c6
for d in (0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.25):
    g2 = dict(g); exec(c6.replace("0.15 * (lap", f"{d} * (lap"), g2)
    P(f"damping {d}: other plates", [f"{gap3(g2['fast_plate'](u3, q3, k)):.2%}" for k in (2, 4, 8, 16, 32)], "| test plates", [f"{gap(g2['fast_plate'](u, q, k)):.2%}" for k in (2, 4, 8, 16, 32)])
P("largest conductivity on test plates over the run:", g["conduct"](u).max(), g["conduct"](truth).max())
P("largest heater+start:", max(np.abs(g["fast_plate"](u, q, 60)).max(), u.max()))
# rod FNO against the exact step, 1 thread, 50 rods
torch.set_num_threads(1); net = g["RodFNO"](heat_rule=True); g["careful"] = net
U, A, Q = np.random.rand(50, 64), np.full(50, 0.1), np.linspace(0, 3, 50)
for name, f in (("exact", g["wave_step"]), ("rod FNO", g["fno_step"])):
    t = []
    for _ in range(60):
        s = time.perf_counter(); f(U, A, Q); t.append(1000 * (time.perf_counter() - s))
    P("one step of 50 rods, median ms:", name, np.median(t).round(2))
torch.set_num_threads(4)
for target in (0.75, 0.8, 0.85):
    g["TARGET"] = target
    pk = np.array([g["run"](g["wave_step"], "temperature only", s)[0] for s in range(20)])
    P(f"temperature only, target {target}, 20 seeds: worst {pk.max():.3f}, over {(pk > 1).mean():.1%}, runs that cross {(pk.max(1) > 1).sum()}, late mean peak {pk[:, 180:].mean():.3f}")
g["TARGET"] = 0.9
# simple PI controller on the middle sensor, no model
res = []
for seed in range(20):
    rng = np.random.default_rng(seed); real = np.zeros((1, 64)); I = 0.0; pk = []; y = 0.0
    for t in range(250):
        e = 0.9 - y; I = np.clip(I + 0.1 * e, 0, 3); qq = np.clip(3 * e + I, 0, 3)
        real = g["wave_step"](real, [g["true_alpha"](t)], [qq]); pk.append(real.max()); y = real[0, 32] + 0.02 * rng.standard_normal()
    res.append(pk)
res = np.array(res); P(f"PI controller, 20 seeds: worst {res.max():.3f}, over {(res > 1).mean():.1%}, runs that cross {(res.max(1) > 1).sum()}, late mean peak {res[:, 180:].mean():.3f}")
pk = np.array([g["run"](g["wave_step"], "temperature + wear", s)[0] for s in range(20)])
P(f"twin temp+wear, 20 seeds: worst {pk.max():.3f}, late mean peak {pk[:, 180:].mean():.3f}")

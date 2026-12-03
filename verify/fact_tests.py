"""Check claims in the post that no cell prints."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

src = (Path(__file__).parent.parent / "digital_twin_wear_estimation.py").read_text(encoding="utf-8")
cells = re.split(r"(?m)^# %%.*\n", src)[1:]
g: dict = {}
exec(re.sub(r"(?m)^%pip.*", "", cells[0]), g)
exec(cells[1].split("def best_ms")[0], g)
exec(cells[6].split("\nrng = np.random")[0], g)
exec(cells[7].split("def fno_step")[0] + "\ndef fno_step" + cells[7].split("def fno_step")[1].split("fig, axes")[0], g)
wave, correct, alpha_at, M, S, NOISE, WOB = (g[k] for k in ("wave_step", "correct", "true_alpha", "MEMBERS", "SENSORS", "NOISE", "WOBBLE"))

print("1. wave fades over one step: wave 1 loses", 1 - np.exp(-0.1 * np.pi**2 * 0.05), " wave 8 loses", 1 - np.exp(-0.1 * 64 * np.pi**2 * 0.05))
print("2. ripple (25) left after one exact step at alpha 0.02 / 0.15:", np.exp(-0.02 * 625 * np.pi**2 * 0.05), np.exp(-0.15 * 625 * np.pi**2 * 0.05))


def steady(a):
    u = np.zeros((1, 64))
    for _ in range(4000):
        u = wave(u, [a], [1.0])
    return u.max()


print("3. steady peak ratio, alpha 0.04 vs 0.10:", steady(0.04) / steady(0.10), "peaks", steady(0.1), steady(0.04))
n = 200
x = np.arange(1, n + 1) / (n + 1)
A = (np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) * (n + 1) ** 2
print("   uniform heating: solver peak", np.linalg.solve(-0.1 * A, np.ones(n)).max(), "formula q L^2/(8 alpha)", 1 / 0.8)


def wear(heater, wobble=0.01, seed=0):
    rng = np.random.default_rng(seed)
    real, temps, la = np.zeros((1, 64)), np.zeros((M, 64)), np.log(0.1) + 0.05 * rng.standard_normal(M)
    truth, est, sd = [], [], []
    for t in range(250):
        q = heater(t)
        real = wave(real, [alpha_at(t)], [q])
        la = la + wobble * rng.standard_normal(M)
        temps = wave(temps, np.exp(la), np.full(M, q)) + 0.005 * rng.standard_normal((M, 8)) @ WOB
        temps, la = correct(temps, la, real[0, S] + NOISE * rng.standard_normal(3), True, rng)
        truth.append(alpha_at(t)); est.append(np.exp(la.mean())); sd.append(la.std())
    truth, est, sd = map(np.array, (truth, est, sd))
    out = np.abs(np.log(truth) - np.log(est)) > 2 * sd
    return np.abs(est - truth).mean(), (est - truth)[:180].mean(), out.mean(), est[-1]


sq = lambda t: 1.0 if t % 40 < 20 else 0.5
for name, h in (("square (post)", sq), ("constant 1", lambda t: 1.0), ("constant 0.75", lambda t: 0.75), ("off", lambda t: 0.0)):
    r = np.mean([wear(h, seed=s) for s in range(5)], axis=0)
    print(f"4. heater {name:14s}: mean |error| {r[0]:.4f}, mean bias while wearing {r[1]:+.4f}, outside range {r[2]:.0%}, final {r[3]:.3f}")
for w in (0.01, 0.02, 0.04):
    r = np.mean([wear(sq, w, s) for s in range(5)], axis=0)
    print(f"5. allowed wear change per step {w}: mean |error| {r[0]:.4f}, bias {r[1]:+.4f}, outside range {r[2]:.0%}")

for target in (0.9, 0.95, 0.97, 0.99):
    g["TARGET"] = target
    pk = np.array([g["run"](wave, "temperature + wear", s)[0] for s in range(3)])
    print(f"6. target {target}: highest peak {pk.max():.3f}, time over limit {(pk > 1).mean():.1%}")
g["TARGET"] = 0.9

exec(cells[3].split("\nfor n in (64")[0], g)          # trains the plain FNO
path, alpha, q = g["make_rods"](500, 1, seed=50)
rip = np.sin(25 * np.pi * g["points"](64))
with torch.no_grad():
    d = g["plain"](path[:, 0] + g["tensor"](0.2 * rip), alpha, q) - g["plain"](path[:, 0], alpha, q)
amp = (d.numpy() @ rip) / (rip @ rip) / 0.2
print("7. share of the ripple the FNO passes on: mean", amp.mean(), "min", amp.min(), "max", amp.max())
with torch.no_grad():
    out = g["plain"](path[:, 0], alpha, q).numpy()
print("   end values next to the cold ends (|u| at first point) FNO", np.abs(out[:, 0]).mean(), "truth", np.abs(path[:, 1, 0].numpy()).mean())

torch.manual_seed(0)
g["careful"] = careful = g["RodFNO"](heat_rule=True)
g["train"](careful, 1, 1200, 64, 0.0, 5e-3, seed=1)
g["train"](careful, 8, 300, 32, 0.02, 2e-3, seed=2)
for name, model in (("exact", wave), ("FNO", g["fno_step"])):
    for mode in ("no correction", "temperature only", "temperature + wear"):
        pk = np.array([g["run"](model, mode, s)[0] for s in range(3)])
        print(f"8. {name} {mode}: highest per run {pk.max(1).round(3)}, steps over limit {(pk > 1).sum(1)}, still rising at the end {pk[:, -1] > pk[:, -5]}")
# healthy-only FNO in the loop
torch.manual_seed(0)
h = g["RodFNO"](); g["train"](h, 1, 1200, 64, 0.0, 5e-3, seed=1, alphas=(0.07, 0.15))
g["careful"] = h
pk = np.array([g["run"](g["fno_step"], "temperature + wear", s)[0] for s in range(3)])
print("9. healthy-only FNO, temperature + wear: highest", pk.max(1).round(3), "over", (pk > 1).mean())

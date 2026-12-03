"""Independent checks of the post. Part A rebuilds the physics without the post's solvers."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from scipy.linalg import expm

src = (Path(__file__).parent.parent / "digital_twin_wear_estimation.py").read_text(encoding="utf-8")
cells = re.split(r"(?m)^# %%.*\n", src)[1:]
g: dict = {}
exec(re.sub(r"(?m)^%pip.*", "", cells[0]), g)
exec(cells[1].split("\nrng = np.random")[0], g)
exec(cells[6].split("\nrng = np.random")[0], g)
c8 = cells[7].split("fig, axes")[0]
exec(c8, g)
wave, correct, alpha_at, M, S, NOISE, WOB = (g[k] for k in ("wave_step", "correct", "true_alpha", "MEMBERS", "SENSORS", "NOISE", "WOBBLE"))
P = lambda *a: print(*a, flush=True)

# ---- A. physics without the post's solvers: fine finite-difference matrix exponential
nf = 64 * 8 + 7                                            # fine grid that contains the 64 points
xf = np.arange(1, nf + 1) / (nf + 1)
L = (np.diag(-2 * np.ones(nf)) + np.diag(np.ones(nf - 1), 1) + np.diag(np.ones(nf - 1), -1)) * (nf + 1) ** 2
pick = np.array([np.argmin(abs(xf - x)) for x in g["points"](64)])
P("A0 grid match", np.abs(xf[pick] - g["points"](64)).max())
for a, q in ((0.1, 1.0), (0.04, 2.0)):
    u0f = 0.7 * np.sin(np.pi * xf) - 0.3 * np.sin(3 * np.pi * xf)
    b = q * np.exp(-((xf - 0.5) / 0.15) ** 2)
    E = expm(a * L * 0.05)
    ind = E @ u0f + np.linalg.solve(a * L, (E - np.eye(nf)) @ b)
    mine = wave(u0f[pick][None], [a], [q])[0]
    P(f"A1 alpha {a}: post's exact step against independent solution, relative gap {np.linalg.norm(mine - ind[pick]) / np.linalg.norm(mine):.2e}")
rng = np.random.default_rng(0)
a = np.sin(np.arange(1, 65) * np.pi / 65)
for r in (0.49, 0.5, 0.51):                                # stability limit
    u = rng.normal(size=64) * 1e-3
    for _ in range(3000):
        p = np.pad(u, 1)
        u = u + r * (p[2:] - 2 * u + p[:-2])
    P(f"A2 explicit solver with alpha dt/dx^2 = {r}: size after 3000 steps {np.abs(u).max():.2e}")
P_, S_ = 0.04, 0.01                                        # Kalman weight by brute force
K = np.linspace(0, 1, 100001)
v = (1 - K) ** 2 * P_ + K ** 2 * S_
P("A3 best K", K[v.argmin()], "formula", P_ / (P_ + S_), "variance", v.min(), "formula", P_ * S_ / (P_ + S_))
e, gg, eps = 0.0, 0.9, 0.01
for _ in range(500):
    e = gg * e + eps
P("A4 error model settles at", e, "formula", eps / (1 - gg))
# one ensemble update against the exact Kalman formula (large ensemble)
d = 5
A = rng.normal(size=(d, d)); C = A @ A.T
H = np.eye(d)[:2]; R = 0.1 * np.eye(2); y = np.array([0.5, -0.2])
Kx = C @ H.T @ np.linalg.inv(H @ C @ H.T + R)
P("A5 kalman posterior variance smaller in every direction:", (np.linalg.eigvalsh(C - (np.eye(d) - Kx @ H) @ C) > -1e-9).all())
P("A6 log change total", np.log(0.1 / 0.04), "random walk 180 steps", 0.01 * np.sqrt(180))
st = [np.log(alpha_at(t)) - np.log(alpha_at(t + 1)) for t in range(180)]
P("   true log change per step from", min(st), "to", max(st))

# ---- B. wear estimate over 20 seeds
def wear(seed, wobble=0.01):
    r = np.random.default_rng(seed)
    real, temps, la = np.zeros((1, 64)), np.zeros((M, 64)), np.log(0.1) + 0.05 * r.standard_normal(M)
    o, est = [], []
    corr = None
    for t in range(250):
        q = 1.0 if t % 40 < 20 else 0.5
        real = wave(real, [alpha_at(t)], [q])
        la = la + wobble * r.standard_normal(M)
        temps = wave(temps, np.exp(la), np.full(M, q)) + 0.005 * r.standard_normal((M, 8)) @ WOB
        reading = real[0, S] + NOISE * r.standard_normal(3)
        if t == 100:
            corr = np.corrcoef(temps[:, 32], la)[0, 1]
        temps, la = correct(temps, la, reading, True, r)
        o.append(abs(np.log(alpha_at(t)) - la.mean()) > 2 * la.std()); est.append(np.exp(la.mean()))
    return np.mean(o), est[100], est[249], corr
W = np.array([wear(s) for s in range(20)])
P("B1 20 seeds: outside range", W[:, 0].mean().round(3), "from", W[:, 0].min(), "to", W[:, 0].max(), "| estimate at 100", W[:, 1].mean().round(4), "| final", W[:, 2].mean().round(4), W[:, 2].min().round(3), W[:, 2].max().round(3), "| correlation", W[:, 3].mean().round(2), W[:, 3].min().round(2), W[:, 3].max().round(2))
W2 = np.array([wear(s, 0.02) for s in range(20)])
P("B2 20 seeds, wobble 0.02: outside range", W2[:, 0].mean().round(3))

# ---- C. control over many seeds, exact model
for mode in ("no correction", "temperature only", "temperature + wear"):
    n = 3 if mode == "no correction" else 20
    pk = np.array([g["run"](wave, mode, s)[0] for s in range(n)])
    P(f"C1 exact, {mode}, {n} seeds: mean highest {pk.max(1).mean():.3f}, worst {pk.max():.3f}, over the limit {(pk > 1).mean():.1%}, runs that ever cross {(pk.max(1) > 1).sum()}")
for target in (0.95, 0.97):
    g["TARGET"] = target
    pk = np.array([g["run"](wave, "temperature + wear", s)[0] for s in range(20)])
    P(f"C2 target {target}, 20 seeds: worst {pk.max():.3f}, over {(pk > 1).mean():.1%}, runs that cross {(pk.max(1) > 1).sum()}")
    P(f"   first 3 seeds: worst {pk[:3].max():.3f}, over {(pk[:3] > 1).mean():.1%}")
g["TARGET"] = 0.9

# ---- D. FNO: other training seeds, ripple, loop
exec(cells[3].split("\ntorch.manual_seed(SEED)\nplain")[0], g)
x64 = g["points"](64)
rip = np.sin(25 * np.pi * x64)
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    pl = g["RodFNO"](); g["train"](pl, 1, 1200, 64, 0.0, 5e-3, seed=1 + 10 * seed)
    path, alpha, q = g["make_rods"](500, 1, seed=50)
    with torch.no_grad():
        base = pl(path[:, 0], alpha, q)
        dd = pl(path[:, 0] + g["tensor"](0.2 * rip), alpha, q) - base
    rough = path[:, 0].double().numpy() + 0.2 * rip
    tr = wave(rough, alpha.numpy(), q.numpy())
    err = np.linalg.norm((base + dd).numpy() - tr) / np.linalg.norm(tr)
    P(f"D1 plain FNO seed {seed}: smooth error {((base - path[:, 1]).norm() / path[:, 1].norm()).item():.2%}, ripple error {err:.1%}, share of ripple passed {((dd.numpy() @ rip) / (rip @ rip) / 0.2).mean():.2f}")
def rollout(net, alphas):
    path, alpha, q = g["make_rods"](300, 300, seed=99, alphas=alphas)
    u, errs = path[:, 0], []
    with torch.no_grad():
        for k in range(1, 301):
            u = net(u, alpha, q)
            errs.append(((u - path[:, k]).norm(dim=1) / path[:, k].norm(dim=1).clamp_min(0.05)).nan_to_num(1e6))
    errs = torch.stack(errs)
    return errs[-1].median().item(), (errs[-1] > 0.5).float().mean().item()
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    h = g["RodFNO"](); g["train"](h, 1, 1200, 64, 0.0, 5e-3, seed=1 + 10 * seed, alphas=(0.07, 0.15))
    P(f"D2 healthy-only FNO seed {seed}: healthy {rollout(h, (0.07, 0.15))[0]:.1%}, worn {rollout(h, (0.02, 0.05))}")
    g["careful"] = h
    for mode in ("no correction", "temperature only", "temperature + wear"):
        pk = [g["run"](g["fno_step"], mode, s) for s in range(3)]
        mx = np.array([p[0].max() for p in pk])
        P(f"   in the loop, {mode}: highest {mx.round(3)}, over {np.mean([(p[0] > 1).mean() for p in pk]):.1%}, final alpha {np.mean([p[1] for p in pk]):.3f}")
for seed in (1, 2):
    torch.manual_seed(seed)
    c = g["RodFNO"](heat_rule=True)
    g["train"](c, 1, 1200, 64, 0.0, 5e-3, seed=1 + 10 * seed); g["train"](c, 8, 300, 32, 0.02, 2e-3, seed=2 + 10 * seed)
    P(f"D3 careful FNO seed {seed}: healthy {rollout(c, (0.07, 0.15))[0]:.1%}, worn {rollout(c, (0.02, 0.05))}")
    g["careful"] = c
    mx = np.array([g["run"](g["fno_step"], "temperature + wear", s)[0].max() for s in range(3)])
    P("   in the loop, temperature + wear: highest", mx.round(3))

"""Rerun parts of digital_twin_wear_estimation.py and save the numbers the animations need to data.npz."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

HERE = Path(__file__).parent
src = (HERE.parent / "digital_twin_wear_estimation.py").read_text(encoding="utf-8")
cells = re.split(r"(?m)^# %%.*\n", src)[1:]
g: dict = {}
exec(re.sub(r"(?m)^%pip.*", "", cells[0]), g)
exec(cells[1].split("def best_ms")[0], g)
out = {}

# ---- cell 7: learning the wear
import matplotlib.pyplot as plt
plt.show = lambda: None
exec(cells[6], g)
for k in ("truth", "guess", "low", "high"):
    out["wear_" + k] = np.array(g[k])

# ---- cell 8 helpers (exact model only)
c8 = cells[7]
exec(c8.split("def fno_step")[0] + "\ndef choose" + c8.split("def choose")[1].split("def run")[0], g)
M, S, WOB, NOISE = g["MEMBERS"], g["SENSORS"], g["WOBBLE"], g["NOISE"]
wave, correct, alpha_at, PLANS = g["wave_step"], g["correct"], g["true_alpha"], g["PLANS"]


def trace(mode, seed=0, steps=250, heater=None):
    """Same arithmetic as run() in cell 8, but it keeps everything."""
    rng = np.random.default_rng(seed)
    learn = mode == "temperature + wear"
    real, temps = np.zeros((1, 64)), np.zeros((M, 64))
    la = np.log(0.1) + (0.05 * rng.standard_normal(M) if learn else np.zeros(M))
    rec = {k: [] for k in ("real", "before", "after", "alpha", "read", "fan", "q")}
    for t in range(steps):
        now, a = temps.mean(0), np.exp(la.mean())
        u, fan = np.repeat(now[None], 50, axis=0), [np.full(50, now.max())]
        for _ in range(8):
            u = wave(u, np.full(50, a), PLANS)
            fan.append(u.max(1))
        q = g["choose"](wave, now, a) if heater is None else heater[t]
        real = wave(real, [alpha_at(t)], [q])
        if learn:
            la = la + 0.01 * rng.standard_normal(M)
        temps = wave(temps, np.exp(la), np.full(M, q))
        before = temps.mean(0)
        reading = real[0, S]
        if mode != "no correction":
            temps = temps + 0.005 * rng.standard_normal((M, 8)) @ WOB
            reading = real[0, S] + NOISE * rng.standard_normal(3)
            temps, la = correct(temps, la, reading, learn, rng)
        for k, v in (("real", real[0]), ("before", before), ("after", temps.mean(0)), ("alpha", np.exp(la.mean())),
                     ("read", reading), ("fan", np.array(fan).T), ("q", q)):
            rec[k].append(np.array(v))
    return {k: np.array(v) for k, v in rec.items()}


for tag, mode in (("none", "no correction"), ("temp", "temperature only"), ("both", "temperature + wear")):
    r = trace(mode)
    pk = r["real"].max(1)
    print(mode, "peak", pk.max().round(3), "over", (pk > 1).mean().round(3), "alpha", r["alpha"][-1].round(3))
    for k, v in r.items():
        out[f"{tag}_{k}"] = v
twin = trace("temperature + wear", heater=out["none_q"])
out["open_real"], out["open_sim"], out["open_twin"] = out["none_real"].max(1), out["none_after"].max(1), twin["after"].max(1)
print("open loop end: real", out["open_real"][-1].round(2), "simulation", out["open_sim"][-1].round(2), "twin", out["open_twin"][-1].round(2))

# ---- cells 4 and 5: the FNO fed its own answers
exec(cells[3].split("torch.manual_seed(SEED)\nplain")[0], g)
torch.manual_seed(0); healthy = g["RodFNO"](); g["train"](healthy, 1, 1200, 64, 0.0, 5e-3, seed=1, alphas=(0.07, 0.15))
torch.manual_seed(0); careful = g["RodFNO"](heat_rule=True)
g["train"](careful, 1, 1200, 64, 0.0, 5e-3, seed=1); g["train"](careful, 8, 300, 32, 0.02, 2e-3, seed=2)
path, alpha, q = g["make_rods"](300, 300, seed=99, alphas=(0.02, 0.05))
for tag, net in (("healthy", healthy), ("careful", careful)):
    u, errs, states = path[:, 0], [], [path[:, 0]]
    with torch.no_grad():
        for k in range(1, 301):
            u = net(u, alpha, q); states.append(u)
            errs.append((u - path[:, k]).norm(dim=1) / path[:, k].norm(dim=1).clamp_min(0.05))
    errs, states = torch.stack(errs), torch.stack(states, 1)
    out[f"err_{tag}"] = errs.median(1).values.numpy()
    print(tag, "typical error step 1, 300:", errs[0].median().item(), errs[-1].median().item())
    if tag == "healthy":
        target = errs[-1].median()
        pick = int((errs[-1] - target).abs().argmin())
        out["grow_true"], out["grow_fno"] = path[pick].numpy(), states[pick].numpy()
        out["grow_err"] = errs[:, pick].numpy()
        print("rod", pick, "alpha", alpha[pick].item(), "q", q[pick].item(), "final error", errs[-1, pick].item())

# ---- cell 6: one plate
exec(cells[5].split("class PlateLayer")[0], g)
u, qq = g["make_plates"](20, seed=2)
out["plate0"], out["plate1"] = u[0], g["fast_plate"](u, qq, 60)[0]
np.savez_compressed(HERE / "data.npz", **out)
print("saved", len(out))

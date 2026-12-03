# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import time
import numpy as np
import scipy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.fft import dst, idst, dstn, idstn
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter

SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.2), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"torch {torch.__version__} | numpy {np.__version__} | scipy {scipy.__version__} | seed {SEED}")

# %% The rod and its solvers
def points(n: int) -> np.ndarray:
    """n evenly spaced points inside a rod of length 1 (both ends are held at 0)."""
    return np.arange(1, n + 1) / (n + 1)


def heater(n: int) -> np.ndarray:
    """One heater with a fixed bump shape in the middle of the rod."""
    return np.exp(-((points(n) - 0.5) / 0.15) ** 2)


def wave_step(u: np.ndarray, alpha: np.ndarray, q: np.ndarray, dt: float = 0.05) -> np.ndarray:
    """Exact step: split into sine waves, let each one fade on its own, add them back up."""
    n = u.shape[-1]
    rate = -np.multiply.outer(np.atleast_1d(alpha), (np.arange(1, n + 1) * np.pi) ** 2)
    heat = np.multiply.outer(np.atleast_1d(q), heater(n))
    waves = np.exp(rate * dt) * dst(u, type=1) + np.expm1(rate * dt) / rate * dst(heat, type=1)
    return idst(waves, type=1)


def basic_step(u: np.ndarray, alpha: float, q: float, dt: float = 0.05) -> tuple[np.ndarray, int]:
    """Basic (explicit) solver: cheap steps, but they must be tiny or the answer explodes."""
    n = u.shape[-1]
    dx = 1 / (n + 1)
    steps = int(np.ceil(dt / (0.4 * dx**2 / alpha)))
    u = np.pad(u, ((0, 0), (1, 1)))
    for _ in range(steps):
        bend = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx**2
        u[:, 1:-1] += dt / steps * (alpha * bend + q * heater(n))
    return u[:, 1:-1], steps


def fast_step(u: np.ndarray, alpha: float, q: float, dt: float = 0.05, steps: int = 10) -> np.ndarray:
    """Fast (implicit) solver: solves for the next step directly, so big steps are safe."""
    n = u.shape[-1]
    c = alpha * dt / steps * (n + 1) ** 2
    bands = np.array([np.full(n, -c), np.full(n, 1 + 2 * c), np.full(n, -c)])
    u = u.T
    for _ in range(steps):
        u = solve_banded((1, 1), bands, u + dt / steps * q * heater(n)[:, None])
    return u.T


def best_ms(run, repeats: int = 5) -> float:
    """Fastest of a few runs, in milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


rng = np.random.default_rng(SEED)
print("50 rods, one step of 0.05, alpha = 0.1, heater strength 1")
for n in (64, 128, 256, 512):
    u = sum(rng.normal(size=(50, 1)) / k * np.sin(k * np.pi * points(n)) for k in range(1, 9))
    exact = wave_step(u, np.full(50, 0.1), np.full(50, 1.0))
    basic, steps = basic_step(u, 0.1, 1.0)
    err = lambda v: np.linalg.norm(v - exact) / np.linalg.norm(exact)
    print(f"{n:3d} points | basic: {steps:4d} steps, {best_ms(lambda: basic_step(u, 0.1, 1.0), 2):6.1f} ms, error {err(basic):.2%}"
          f" | fast: 10 steps, {best_ms(lambda: fast_step(u, 0.1, 1.0)):4.1f} ms, error {err(fast_step(u, 0.1, 1.0)):.2%}")

# %% A PINN learns one rod
pinn = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
optimizer = torch.optim.Adam(pinn.parameters(), lr=3e-3)
predict = lambda x, t: pinn(torch.cat([x, t], dim=1))
start_shape = lambda x: torch.sin(np.pi * x)                       # the one starting temperature it ever sees
ALPHA = 0.1

for it in range(2001):
    x = torch.rand(300, 1, requires_grad=True)
    t = torch.rand(300, 1, requires_grad=True)
    u_x, u_t = torch.autograd.grad(predict(x, t).sum(), (x, t), create_graph=True)
    u_xx, = torch.autograd.grad(u_x.sum(), x, create_graph=True)
    physics = ((u_t - ALPHA * u_xx) ** 2).mean()                   # how badly the heat equation is broken
    x0, t0 = torch.rand(100, 1), torch.rand(100, 1)
    start = ((predict(x0, 0 * x0) - start_shape(x0)) ** 2).mean()  # match the starting temperature
    ends = (predict(0 * t0, t0) ** 2 + predict(0 * t0 + 1, t0) ** 2).mean()
    loss = physics + 10 * (start + ends)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if it % 500 == 0:
        print(f"step {it:4d} | physics loss {physics.item():.5f} | start loss {start.item():.5f}")

x = torch.linspace(0, 1, 101)[:, None]
t = torch.full_like(x, 0.5)
with torch.no_grad():
    guess = predict(x, t)
fade = lambda k: np.exp(-ALPHA * (k * np.pi) ** 2 * 0.5)
same_start = torch.sin(np.pi * x) * fade(1)
new_start = 0.5 * torch.sin(np.pi * x) * fade(1) + 0.5 * torch.sin(2 * np.pi * x) * fade(2)
for name, truth in (("same starting temperature", same_start), ("new starting temperature", new_start)):
    print(f"error on the {name}: {((guess - truth).norm() / truth.norm()).item():.1%}")

# %% An FNO learns all rods
class FourierLayer(nn.Module):
    """FFT, multiply the slow waves by learned numbers R, inverse FFT, plus a pointwise path."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        self.R = nn.Parameter(torch.randn(modes, width, width, dtype=torch.cfloat) / width)
        self.W = nn.Conv1d(width, width, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        waves = torch.fft.rfft(v)
        kept = torch.zeros_like(waves)                             # the fast waves stay at zero
        kept[..., :self.modes] = torch.bmm(waves[..., :self.modes].permute(2, 0, 1), self.R).permute(1, 2, 0)
        return nn.functional.gelu(torch.fft.irfft(kept, n=v.shape[-1]) + self.W(v))


class RodFNO(nn.Module):
    """Maps (temperature, heater, wear) to the temperature one step later."""

    def __init__(self, heat_rule: bool = False, width: int = 20, modes: int = 12) -> None:
        super().__init__()
        self.heat_rule = heat_rule
        self.lift = nn.Conv1d(3, width, 1)
        self.layers = nn.Sequential(FourierLayer(width, modes), FourierLayer(width, modes))
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, u: torch.Tensor, alpha: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        n = u.shape[-1]
        size = u.abs().amax(-1) + 0.1 * q + 1e-6 if self.heat_rule else torch.ones(len(u))
        u = u / size[:, None]                                      # heat rule: double the heat, double the answer
        bump = torch.tensor(heater(n), dtype=torch.float32) * (q / size)[:, None]
        flip = torch.stack([u, bump, (10 * alpha[:, None]).expand(-1, n)], dim=1)
        zero = torch.zeros(len(u), 3, 1)
        zero[:, 2] = 10 * alpha[:, None]
        sign = torch.tensor([-1.0, -1.0, 1.0])[None, :, None]      # mirror the rod so its cold ends join up
        loop = torch.cat([zero, flip, zero, sign * flip.flip(-1)], dim=-1)
        return size[:, None] * (u + 0.3 * self.out(self.layers(self.lift(loop)))[:, 0, 1:n + 1])


def tensor(a: np.ndarray) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32)


def make_rods(count: int, steps: int, seed: int, alphas=(0.02, 0.15), n: int = 64):
    """Random rods, each stepped forward with the exact wave solution."""
    rng = np.random.default_rng(seed)
    x = points(n)
    u = sum(rng.normal(0, 0.5, (count, 1)) / k * np.sin(k * np.pi * x) for k in range(1, 9))
    u = (u + rng.uniform(0, 1.2, (count, 1)) * np.sin(np.pi * x)) * rng.uniform(0, 1, (count, 1))
    alpha, q = rng.uniform(*alphas, count), rng.uniform(0, 3, count)
    path = [u]
    for _ in range(steps):
        path.append(wave_step(path[-1], alpha, q))
    return tensor(np.stack(path, axis=1)), tensor(alpha), tensor(q)


def train(net: RodFNO, steps: int, updates: int, batch: int, noise: float, lr: float, seed: int, alphas=(0.02, 0.15)) -> float:
    """Train on `steps` steps in a row and return the seconds it took."""
    path, alpha, q = make_rods(3000, steps, seed, alphas)
    opt = torch.optim.Adam(net.parameters(), lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=updates)
    gen = torch.Generator().manual_seed(seed)
    began = time.time()
    for _ in range(updates):
        pick = torch.randint(0, 3000, (batch,), generator=gen)
        u = path[pick, 0] + noise * torch.randn(batch, path.shape[-1], generator=gen)
        loss = 0
        for k in range(steps):
            u = net(u, alpha[pick], q[pick])
            loss = loss + ((u - path[pick, k + 1]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
    return time.time() - began


torch.manual_seed(SEED)
plain = RodFNO()
train(plain, steps=1, updates=1200, batch=64, noise=0.0, lr=5e-3, seed=1)
for n in (64, 128, 256):
    path, alpha, q = make_rods(500, 1, seed=50, n=n)
    ripple = 0.2 * tensor(np.sin(25 * np.pi * points(n)))          # a fine ripple, finer than any training rod had
    rough = path[:, 0] + ripple
    rough_truth = tensor(wave_step(rough.double().numpy(), alpha.numpy(), q.numpy()))
    with torch.no_grad():
        smooth = (plain(path[:, 0], alpha, q) - path[:, 1]).norm() / path[:, 1].norm()
        rippled = (plain(rough, alpha, q) - rough_truth).norm() / rough_truth.norm()
    where = "trained on this grid" if n == 64 else "never saw this grid"
    print(f"{n:3d} points ({where}) | smooth rods: {smooth.item():.2%} error | rippled rods: {rippled.item():.1%} error")

# %% The FNO fed its own answers
torch.manual_seed(SEED)
healthy_only = RodFNO()                                            # sees only healthy rods in training
train(healthy_only, 1, 1200, 64, 0.0, 5e-3, seed=1, alphas=(0.07, 0.15))
torch.manual_seed(SEED)
careful = RodFNO(heat_rule=True)                                   # heat rule, then 8 steps in a row with noise
train(careful, 1, 1200, 64, 0.0, 5e-3, seed=1)
train(careful, 8, 300, 32, 0.02, 2e-3, seed=2)

tests = {"healthy rods": (0.07, 0.15), "worn rods": (0.02, 0.05)}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, (test, alphas) in zip(axes, tests.items()):
    path, alpha, q = make_rods(300, 300, seed=99, alphas=alphas)
    for name, net, color in (("healthy rods only", healthy_only, ORANGE), ("plain", plain, GRAY), ("careful", careful, BLUE)):
        u, errors = path[:, 0], []
        with torch.no_grad():
            for k in range(1, 301):
                u = net(u, alpha, q)
                errors.append(((u - path[:, k]).norm(dim=1) / path[:, k].norm(dim=1).clamp_min(0.05)).nan_to_num(1e6))
        errors = torch.stack(errors)
        typical = errors.median(dim=1).values
        bad = (errors[-1] > 0.5).float().mean().item()
        print(f"{test:12s} | {name:17s} | typical error: step 1 {typical[0]:.1%}, step 300 {typical[-1]:.1%} | off by over half: {bad:.0%}")
        ax.semilogy(range(1, 301), typical, color=color, label=name)
    ax.set(title=test, xlabel="steps fed its own answers")
axes[0].set_ylabel("typical (median) error")
axes[0].legend(frameon=False)
plt.show()

# %% Fair 2D speed test
N2, T2 = 64, 0.1
h = 1 / (N2 + 1)
conduct = lambda u: 0.1 * (1 + 2 * np.clip(u, 0, None))            # in this toy plate, hotter spots carry heat better


def change(u: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rate of temperature change on a batch of plates with cold edges."""
    p = np.pad(u, ((0, 0), (1, 1), (1, 1)))
    k = conduct(p)
    flow_x = 0.5 * (k[:, 1:, 1:-1] + k[:, :-1, 1:-1]) * (p[:, 1:, 1:-1] - p[:, :-1, 1:-1]) / h
    flow_y = 0.5 * (k[:, 1:-1, 1:] + k[:, 1:-1, :-1]) * (p[:, 1:-1, 1:] - p[:, 1:-1, :-1]) / h
    return (flow_x[:, 1:] - flow_x[:, :-1]) / h + (flow_y[:, :, 1:] - flow_y[:, :, :-1]) / h + q


def basic_plate(u: np.ndarray, q: np.ndarray, finer: int = 1) -> np.ndarray:
    steps = finer * int(np.ceil(T2 / (0.2 * h**2 / 0.3)))
    for _ in range(steps):
        u = u + T2 / steps * change(u, q)
    return u


def fast_plate(u: np.ndarray, q: np.ndarray, steps: int) -> np.ndarray:
    """Big safe steps: the smooth part is solved with sine waves."""
    lap = (2 - 2 * np.cos(np.pi * np.arange(1, N2 + 1) / (N2 + 1))) / h**2
    damp = 1 + T2 / steps * 0.15 * (lap[:, None] + lap[None])      # 0.15 is half the largest conductivity, 0.3
    for _ in range(steps):
        u = u + idstn(dstn(T2 / steps * change(u, q), type=1, axes=(1, 2)) / damp, type=1, axes=(1, 2))
    return u


def make_plates(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    blob = lambda: np.stack([gaussian_filter(rng.random((N2, N2)), 6) for _ in range(count)])
    u, q = blob(), blob()
    squash = lambda f: (f - f.min((1, 2), keepdims=True)) / np.ptp(f, axis=(1, 2), keepdims=True)
    edge = np.sin(np.pi * points(N2))
    return squash(u) * edge[:, None] * edge[None], 2 * squash(q)


class PlateLayer(nn.Module):
    """The same Fourier layer in two directions."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.m = modes
        self.R = nn.Parameter(torch.randn(2, modes * modes, width, width, dtype=torch.cfloat) / width)
        self.W = nn.Conv2d(width, width, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        m, waves = self.m, torch.fft.rfft2(v)
        kept = torch.zeros_like(waves)
        for R, rows in zip(self.R, (slice(0, m), slice(-m, None))):
            block = waves[:, :, rows, :m].flatten(2).permute(2, 0, 1)
            kept[:, :, rows, :m] = torch.bmm(block, R).permute(1, 2, 0).unflatten(2, (m, m))
        return nn.functional.gelu(torch.fft.irfft2(kept, s=v.shape[-2:]) + self.W(v))


plate_fno = nn.Sequential(nn.Conv2d(4, 16, 1), PlateLayer(16, 8), PlateLayer(16, 8), nn.Conv2d(16, 1, 1))
grid = torch.meshgrid(tensor(points(N2)), tensor(points(N2)), indexing="ij")
stack = lambda u, q: torch.stack([tensor(u), tensor(q), *(g.expand(len(u), -1, -1) for g in grid)], dim=1)

u, q = make_plates(400, seed=1)
answers = tensor(fast_plate(u, q, 60))[:, None]
inputs = stack(u, q)
opt = torch.optim.Adam(plate_fno.parameters(), 5e-3)
schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=600)
began = time.time()
for _ in range(600):
    pick = torch.randint(0, 400, (16,))
    loss = ((plate_fno(inputs[pick]) - answers[pick]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
train_seconds = time.time() - began

u, q = make_plates(20, seed=2)
truth = basic_plate(u, q, finer=3)
gap = lambda v: np.linalg.norm(v - truth) / np.linalg.norm(truth)
x2 = stack(u, q)
def run_fno(threads: int) -> np.ndarray:
    torch.set_num_threads(threads)
    with torch.no_grad():
        return plate_fno(x2)[:, 0].numpy()

methods = {"basic": lambda: basic_plate(u, q)}
methods |= {f"fast, {k} steps": lambda k=k: fast_plate(u, q, k) for k in (2, 4, 8, 16, 32)}
methods |= {"FNO, 4 threads": lambda: run_fno(4), "FNO, 1 thread": lambda: run_fno(1)}   # the solvers use one thread
times = {name: [] for name in methods}
for turn in range(25):                                             # take turns, because the laptop's speed wanders
    for name, method in methods.items():
        if name != "basic" or turn < 5:
            start = time.perf_counter()
            method()
            times[name].append(1000 * (time.perf_counter() - start))
rows = [(name, gap(method()), np.median(times[name])) for name, method in methods.items()]
torch.set_num_threads(4)
print(f"20 plates of {N2}x{N2} | FNO training took {train_seconds:.0f} s")
fig, ax = plt.subplots()
for name, error, ms in rows:
    print(f"{name:14s} | error {error:6.2%} | {ms:7.1f} ms")
fast = [r for r in rows if r[0].startswith("fast")]
match = np.exp(np.interp(-np.log(rows[-1][1]), [-np.log(r[1]) for r in fast], [np.log(r[2]) for r in fast]))
print(f"fast solver at the FNO's error, read between its points: {match:.1f} ms")
ax.loglog([r[2] for r in fast], [r[1] for r in fast], "o-", color=BLUE, label="fast solver (2 to 32 steps)")
ax.loglog(rows[0][2], rows[0][1], "s", color=GRAY, ms=9, label="basic solver")
ax.loglog(rows[-2][2], rows[-2][1], "D", color=ORANGE, ms=9, mfc="none", mew=2, label="FNO, 4 threads")
ax.loglog(rows[-1][2], rows[-1][1], "D", color=ORANGE, ms=9, label="FNO, 1 thread")
ax.set(xlabel="time for 20 plates (ms)", ylabel="error", title="Lower left is better")
ax.legend(frameon=False)
plt.show()

# %% Learning the wear
SENSORS = [12, 32, 50]                                             # positions of the 3 sensors
NOISE = 0.02                                                       # sensor noise
MEMBERS = 60                                                       # copies of the twin, each a slightly different guess
WOBBLE = np.array([np.sin(k * np.pi * points(64)) for k in range(1, 9)])


def true_alpha(t: int, wear_steps: int = 180) -> float:
    """The rod loses 60% of its heat-spread rate, then stays there."""
    return 0.1 * (1 - 0.6 * min(t / wear_steps, 1))


def correct(temps: np.ndarray, log_alpha: np.ndarray, reading: np.ndarray, learn_wear: bool, rng) -> tuple:
    """Kalman-style update: nudge every copy toward the sensors, by how much each number moves with them."""
    z = np.column_stack([temps, log_alpha])
    away = z - z.mean(axis=0)
    seen = away[:, SENSORS]
    spread = seen.T @ seen / (MEMBERS - 1) + NOISE**2 * np.eye(3)
    gain = away.T @ seen / (MEMBERS - 1) @ np.linalg.inv(spread)
    noisy = reading + NOISE * rng.standard_normal((MEMBERS, 3))
    z = z + (noisy - z[:, SENSORS]) @ gain.T
    return z[:, :64], z[:, 64] if learn_wear else log_alpha


rng = np.random.default_rng(SEED)
real = np.zeros((1, 64))
temps, log_alpha = np.zeros((MEMBERS, 64)), np.log(0.1) + 0.05 * rng.standard_normal(MEMBERS)
truth, guess, low, high = [], [], [], []
for t in range(250):
    q = 1.0 if t % 40 < 20 else 0.5                                # the heater must be on, or the wear cannot be seen
    real = wave_step(real, [true_alpha(t)], [q])
    log_alpha = log_alpha + 0.01 * rng.standard_normal(MEMBERS)    # admit that wear can change
    temps = wave_step(temps, np.exp(log_alpha), np.full(MEMBERS, q))
    temps = temps + 0.005 * rng.standard_normal((MEMBERS, 8)) @ WOBBLE
    reading = real[0, SENSORS] + NOISE * rng.standard_normal(3)
    if t == 100:
        link = np.corrcoef(temps[:, 32], log_alpha)[0, 1]
    temps, log_alpha = correct(temps, log_alpha, reading, True, rng)
    truth.append(true_alpha(t)); guess.append(np.exp(log_alpha.mean()))
    low.append(np.exp(log_alpha.mean() - 2 * log_alpha.std())); high.append(np.exp(log_alpha.mean() + 2 * log_alpha.std()))

print(f"at step 100, middle temperature and log alpha move together with correlation {link:.2f}")
for t in (0, 50, 100, 150, 200, 249):
    print(f"step {t:3d} | true alpha {truth[t]:.3f} | twin's estimate {guess[t]:.3f} (range {low[t]:.3f} to {high[t]:.3f})")
fig, ax = plt.subplots()
ax.fill_between(range(250), low, high, color=BLUE, alpha=0.2, label="twin's range (2 spreads)")
ax.plot(guess, color=BLUE, label="twin's estimate")
ax.plot(truth, color=INK, ls="--", label="true value (hidden)")
ax.set(xlabel="step", ylabel="heat-spread rate alpha", title="Three noisy sensors reveal the wear")
ax.legend(frameon=False)
plt.show()

# %% Three twins, one hot rod
TARGET, LIMIT, LOOKAHEAD = 0.9, 1.0, 8
PLANS = np.linspace(0, 3, 50)                                      # 50 heater strengths to try


def fno_step(u: np.ndarray, alpha: np.ndarray, q: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return careful(tensor(u), tensor(alpha), tensor(q)).double().numpy()


def choose(model, now: np.ndarray, alpha: float) -> float:
    """Try all 50 plans inside the twin and return the best safe one."""
    u, cost, unsafe = np.repeat(now[None], 50, axis=0), np.zeros(50), np.zeros(50, dtype=bool)
    for _ in range(LOOKAHEAD):
        u = model(u, np.full(50, alpha), PLANS)
        peak = u.max(axis=1)
        cost += (peak - TARGET) ** 2
        unsafe |= peak > LIMIT
    return PLANS[np.argmin(cost + 1000 * unsafe)]


def run(model, mode: str, seed: int, steps: int = 250) -> tuple[np.ndarray, float]:
    """Control the real rod for 250 steps using only the twin and 3 sensors."""
    rng = np.random.default_rng(seed)
    learn = mode == "temperature + wear"
    real, temps = np.zeros((1, 64)), np.zeros((MEMBERS, 64))
    log_alpha = np.log(0.1) + (0.05 * rng.standard_normal(MEMBERS) if learn else np.zeros(MEMBERS))
    peaks = []
    for t in range(steps):
        q = choose(model, temps.mean(axis=0), np.exp(log_alpha.mean()))
        real = wave_step(real, [true_alpha(t)], [q])
        peaks.append(real.max())
        if learn:
            log_alpha = log_alpha + 0.01 * rng.standard_normal(MEMBERS)
        temps = model(temps, np.exp(log_alpha), np.full(MEMBERS, q))
        if mode != "no correction":
            temps = temps + 0.005 * rng.standard_normal((MEMBERS, 8)) @ WOBBLE
            reading = real[0, SENSORS] + NOISE * rng.standard_normal(3)
            temps, log_alpha = correct(temps, log_alpha, reading, learn, rng)
    return np.array(peaks), float(np.exp(log_alpha.mean()))


fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, (name, model) in zip(axes, (("exact model", wave_step), ("FNO", fno_step))):
    for mode, color in (("no correction", GRAY), ("temperature only", ORANGE), ("temperature + wear", BLUE)):
        results = [run(model, mode, seed) for seed in range(3)]
        peaks = np.array([r[0] for r in results])
        print(f"{name:11s} | {mode:18s} | highest peak {peaks.max(axis=1).mean():.2f}"
              f" | time over the limit {(peaks > LIMIT).mean():4.0%} | final alpha {np.mean([r[1] for r in results]):.3f} (true 0.040)")
        ax.plot(peaks.mean(axis=0), color=color, label=mode)
    ax.axhline(LIMIT, color=INK, ls="--", lw=1.2)
    ax.set(title=f"twin runs on the {name}", xlabel="step")
axes[0].set_ylabel("real rod's peak temperature")
axes[0].legend(frameon=False)
plt.show()

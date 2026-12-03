# Digital twin: estimating wear that no sensor measures

Code and results for the blog post [The Sensor That Doesn't Exist: How a Digital Twin Estimates Wear Its Sensors Can't Measure](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/digital-twin-wear-estimation/).

A simulated metal rod is heated in the middle. As it wears out, it spreads heat more slowly: its heat-spread rate `alpha` falls from 0.10 to 0.04. Three noisy sensors measure temperature, but none measures wear. The digital twin estimates the wear from those readings and picks heater settings that keep the rod below a temperature limit of 1.00.

![Two twins control the same rod. The one that corrects only temperature lets it pass the limit. The one that also estimates wear keeps it safe.](results/closed-loop-sandbox.gif)

## Main results

**1. Estimating wear keeps the rod safe.** Three runs each; peaks are the averages printed by cell 8.

| What the twin corrects | Highest peak (exact model) | Time over the limit (exact model) | Highest peak (FNO) | Time over the limit (FNO) |
|---|---|---|---|---|
| Nothing | 2.14 | 81% | 2.16 | 82% |
| Temperature only | 1.18 | 69% | 1.18 | 70% |
| Temperature and wear | 0.94 | 0% | 0.94 | 0% |

Over 20 runs with the exact model, the twin that estimates wear never crossed the limit (worst peak 0.956). The one that corrects only temperature crossed it every time.

**2. A neural network can fail on worn rods.** The network is a Fourier Neural Operator (FNO). These are typical errors on worn rods after 300 steps of feeding the network its own answers.

| Network | Error |
|---|---|
| Trained on healthy rods only | 17.5% |
| Plain | 4.9% |
| Careful training | 0.4% |

These numbers change with the training seed. Over three seeds, healthy-only gave 17%, 41% and 29%, and careful gave 0.4%, 3.4% and 0.8%.

**3. The network was not faster than a good solver on this small problem.** The test used 20 plates of 64x64 points on a laptop processor.

| Method | Error | Time |
|---|---|---|
| Basic solver | 0.01% | 2858.7 ms |
| Fast solver, read at the FNO's error | 3.23% | 25.4 ms |
| FNO, 4 threads | 3.23% | 57.4 ms |
| FNO, 1 thread | 3.23% | 87.0 ms |

Times depend on the machine. The fast solver's time is read between its measured points.

## Limits

- The rod is simulated, in made-up units.
- This rod does not need a twin to stay safe. A simple controller with no model also worked (worst peak 0.977 over 20 runs). So did the temperature-only twin with a lower target of 0.75, but only just (worst peak 0.999). The twin adds the wear estimate and lets plans be tested first.
- The twin's stated range for wear is too narrow. Over 20 runs, the true value was outside it about 63% of the time. Allowing wear to change faster cut this to about 4%.

## Files

| Path | What it holds |
|---|---|
| `notebook.ipynb` | All 8 experiments, already run, with outputs |
| `digital_twin_wear_estimation.py` | The same code as plain text |
| `verify/` | Extra checks: independent physics, more seeds, solver tuning |
| `animations/` | Manim scenes, the script that makes their data, and the twin diagram |
| `results/` | Plots, GIFs and printed outputs |

The 8 cells are: setup, the rod and its solvers, a physics-informed network (PINN), the FNO, the FNO fed its own answers, the 2D speed test, learning the wear, and the three twins.

## Run it

Tested with Python 3.11 on a CPU. The notebook takes about 9 minutes.

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb

# extra checks, several minutes each
python verify/fact_tests.py
python verify/verify_more.py
python verify/verify_all.py

# one animation (needs LaTeX and the Segoe UI font)
manim render -qm animations/wear-dial.py WearDial
```

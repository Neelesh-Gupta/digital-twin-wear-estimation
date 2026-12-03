# Digital twin: estimating wear that no sensor measures

This code builds a small digital twin: a computer model that follows one object, learns from its sensors and decides what the object should do next.

The object is a simulated metal rod with a heater in the middle and both ends kept cold. As the rod wears out, heat spreads through it more slowly. The same heater setting then makes the rod hotter. Three noisy sensors measure temperature, but none measures wear.

The code does four things:

1. **Predicts** the rod's temperature, using physics solvers and neural networks.
2. **Compares** their speed and accuracy fairly.
3. **Estimates** the hidden wear from the three temperature readings.
4. **Controls** the heater so the rod stays below a safe temperature.

Blog post: [The Sensor That Doesn't Exist: How a Digital Twin Estimates Wear Its Sensors Can't Measure](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/digital-twin-wear-estimation/)

## Words used here

| Word | Meaning |
|---|---|
| `alpha` | How quickly heat spreads along the rod. It falls from 0.10 (new) to 0.04 (worn). This is the hidden wear. |
| Limit | The safe temperature, 1.00. Units are made up. |
| Exact model | The rod's heat equation solved with sine waves, with almost no error. It also plays the part of the real rod. |
| Basic solver | A simple step-by-step method that needs very small time steps. |
| Fast solver | A smarter method that can take large time steps. |
| PINN | Physics-informed neural network: a network trained to obey the heat equation. |
| FNO | Fourier Neural Operator: a network that predicts the next temperature from the current one. |

## How the twin works

![Diagram of the loop between the real rod and the digital twin](results/twin-loop.png)

*The real rod is in green and the twin is in blue. The sensors read the rod, the twin corrects its estimates, tests 50 heater settings in its model, and sends the best safe one back.*

![A simulation without sensor data next to a model corrected by sensors](results/open-vs-closed.gif)

*Why sensors matter. White is the real rod. The top model (orange) gets no sensor data and drifts away from it. The bottom model (blue) is corrected by three sensors and stays close. Both use the same heater settings.*

## What each part of the code does

All of the code is in `digital_twin_wear_estimation.py`, in 8 parts. `notebook.ipynb` holds the same code with its results. Part 1 installs the packages and sets the random seed.

### Part 2: the rod and its solvers

Builds the rod and compares the basic and fast solvers with the exact answer.

![Animation of a solver filling finer and finer grids](results/solver-race.gif)

*Each small cell is one temperature update. Doubling the number of points means four times as many time steps. The bars are scaled down to fit.*

**Result:** at 512 points, the basic solver takes 3,290 steps and 1,338.6 ms. The fast solver takes 10 steps and 10.1 ms, with 0.75% error.

### Part 3: a PINN learns one rod

Trains a network to obey the heat equation for one starting temperature, then compares its answer with the true one for a different start.

![Animation of a wavy sheet settling into the correct solution](results/pinn-pull.gif)

*An illustration. The sheet is the predicted temperature over position and time. Red breaks the heat equation strongly and blue hardly at all. Training pulls the sheet into shape.*

**Result:** 0.2% error on the starting temperature it learned, and 99.7% on a new one. This network learned only one case.

### Part 4: an FNO learns many rods

Trains a network on many random rods, with different starting temperatures, heater strengths and wear.

![Animation of heat split into waves and added back together, beside a step-by-step solver](results/fourier-bypass.gif)

*An illustration on a plate. The FNO splits the heat into waves, changes the slow ones with learned numbers, drops the fast ones and adds the rest back. The second path inside the layer is not shown. On the right, a basic solver visits every cell again and again.*

**Result:** 0.33% error on smooth rods, the same on two finer grids it never saw. Adding a fine ripple, unlike anything in training, raises the error to 34.3%.

### Part 5: the FNO fed its own answers

Uses each prediction as the next input, 300 times in a row. It compares three FNOs: one trained on healthy rods only, a plain one trained on healthy and worn rods, and a careful one trained on both with extra steps against error build-up.

![Animation of a wrong but smooth prediction on a worn rod](results/growing-errors.gif)

*Left: the healthy-only network (orange) draws a smooth, believable curve that is far from the truth (white). Right: typical error over 300 worn rods.*

![Plot of error over 300 steps on healthy and worn rods](results/cell-05-out-1.png)

*Lower is better. On healthy rods (left), all three stay below 2%. On worn rods (right), only the careful network (blue) stays below 1%.*

**Result on worn rods after 300 steps:**

| Network | Typical error |
|---|---|
| Healthy rods only | 17.5% |
| Plain | 4.9% |
| Careful | 0.4% |

These come from one training run. Over three, healthy-only gave 17%, 41% and 29%, and careful gave 0.4%, 3.4% and 0.8%.

### Part 6: a fair speed test

Times the solvers and an FNO on 20 plates of 64x64 points, on a laptop processor.

![Plot of time against error for the solvers and the FNO](results/cell-06-out-1.png)

*Lower left is best. Blue is the fast solver with 2 to 32 steps, and the gray square is the basic solver. The diamonds are the FNO on one thread (filled) and four (hollow).*

**Result:**

| Method | Error | Time |
|---|---|---|
| Basic solver | 0.01% | 2858.7 ms |
| Fast solver at the FNO's error | 3.23% | 25.4 ms |
| FNO, 4 threads | 3.23% | 57.4 ms |
| FNO, 1 thread | 3.23% | 87.0 ms |

On this small problem, the FNO is slower than the fast solver: 3.4 times slower on one thread, like the solver. Times depend on the machine. The fast solver's time is estimated between its measured points.

### Part 7: learning the wear

Estimates `alpha` from three temperature sensors. The twin keeps 60 slightly different copies of itself. When a reading arrives, it nudges the copies toward it (an ensemble Kalman filter).

![Animation of a tilted oval of estimates moving when a reading arrives](results/kalman-ovals.gif)

*Why temperature reveals wear. Each dot is one copy. Hotter copies tend to have a lower alpha, so the oval tilts. A hot reading therefore also pushes the estimate of alpha down. With no tilt, it does not. The dots are examples made for the picture.*

![Plot of the estimated and true alpha over time](results/cell-07-out-1.png)

*The twin's estimate (blue) follows the hidden truth (dashed) but lags behind. The band is the range the twin thinks is likely.*

![The same result shown as a dial](results/wear-dial.gif)

*The same result as a dial. White is the truth and blue is the estimate. The wedge turns orange when the truth is outside the twin's range.*

**Result:** the estimate ends at 0.038, and the true value is 0.040.

### Part 8: three twins, one hot rod

Controls the rod's heater in three ways: with no sensor correction, correcting temperature only, and correcting temperature and wear. At each step, the code tests 50 heater settings over the next 8 steps and picks the best safe one.

![Animation of the full control loop for two twins](results/closed-loop-sandbox.gif)

*Left: the real rod. Right: the twin testing heater settings. Red ones would pass the limit, green ones would not, and yellow is the one chosen. The twin that corrects only temperature lets the real rod get too hot. The one that also estimates wear keeps it safe.*

![Plot of the rod's peak temperature for the three methods](results/cell-08-out-1.png)

*The real rod's hottest point, averaged over three runs. Left uses the exact model and right uses the FNO. The dashed line is the limit. Only the blue line, which corrects wear too, stays below it.*

**Result, averaged over three runs:**

| What the twin corrects | Peak (exact model) | Time over limit | Peak (FNO) | Time over limit |
|---|---|---|---|---|
| Nothing | 2.14 | 81% | 2.16 | 82% |
| Temperature only | 1.18 | 69% | 1.18 | 70% |
| Temperature and wear | 0.94 | 0% | 0.94 | 0% |

Over 20 runs with the exact model, the twin that estimates wear never passed the limit (worst peak 0.956). The one that corrects only temperature passed it in every run.

## Limits

- The rod is simulated, and the twin uses the same equation as the rod. A real object would be harder.
- This rod does not need a twin to stay safe. A simple controller with no model also worked (worst peak 0.977 over 20 runs). So did the temperature-only twin with a lower target of 0.75, but only just (worst peak 0.999). The twin adds the wear estimate and lets settings be tested first.
- The twin is too sure of its wear estimate. Over 20 runs, the truth was outside its range about 63% of the time. Letting wear change faster cut this to about 4%.

## Files

| Path | What it holds |
|---|---|
| `digital_twin_wear_estimation.py` | All 8 parts as plain code |
| `notebook.ipynb` | The same code, already run |
| `verify/` | Extra checks: independent physics, more seeds, solver tuning |
| `animations/` | Code for the GIFs and the diagram |
| `results/` | Plots, GIFs and printed results |

## Run it

Tested with Python 3.11, without a graphics card. The notebook takes about 9 minutes.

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

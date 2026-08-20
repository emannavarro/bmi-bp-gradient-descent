# BMI vs. Systolic Blood Pressure — Linear Regression with Gradient Descent

A from-scratch implementation of gradient descent for simple linear regression,
applied to real health survey data: does Body Mass Index (BMI) predict systolic
blood pressure? The model's fit is validated against `scipy.stats.linregress`'s
closed-form solution.

![example output](BMI_vs_SystolicBP_scatter.png)
*(generated when you run the script — see below)*

---

## Overview

This project answers one question with two independent methods and checks that
they agree:

> **Does BMI predict systolic blood pressure, and by how much?**

1. **Closed-form solution** — `scipy.stats.linregress` computes the
   exact best-fit line directly (ordinary least squares).
2. **Gradient descent** — a hand-written implementation *learns* the same
   line iteratively, the way a machine learning model would, starting from
   nothing (`w = 0, b = 0`) and updating its parameters step by step.

If both methods land on essentially the same line, that's a good sanity check
that the gradient descent implementation is correct.

---

## Dataset

Data comes from the CDC's **NHANES 2015–2016** (National Health and Nutrition
Examination Survey) public release:

| File | Variable used | Meaning |
|---|---|---|
| `BMX_I.xpt` | `BMXBMI` | Body Mass Index |
| `BPX_I.xpt` | `BPXSY1` | First systolic blood pressure reading (mmHg) |

Both files are joined on `SEQN` (the participant ID), so each row is one
real person's paired (BMI, systolic BP) measurement. Rows missing either
value are dropped, and the cleaned two-column dataset is saved to
`BMI_vs_SystolicBP_NHANES_2015-2016.csv`.

Download links are in the script's docstring — the raw `.xpt` files aren't
committed to this repo (see [Setup](#setup) below).

---

## What Is Gradient Descent Actually Doing Here?

The model being fit is the simplest possible one — a straight line:

```
predicted_BP = w · BMI + b
```

- **`w`** (weight/slope) — how many mmHg systolic BP tends to change per
  1-unit increase in BMI.
- **`b`** (bias/intercept) — the predicted BP when BMI is 0 (not physically
  meaningful on its own, but necessary to position the line).

Gradient descent finds good values for `w` and `b` **without solving any
equations directly** — instead, it treats "how wrong is my current guess?"
as a landscape and walks downhill:

1. **Cost function** (`compute_cost`) — measures how bad the current `w, b`
   guess is, using **mean squared error**: for every person in the dataset,
   compare the predicted BP to their actual BP, square the error (to
   penalize big misses and ignore sign), and average it. Lower cost = better
   fit.

2. **Gradient** (`compute_gradient`) — the slope of the cost function with
   respect to `w` and `b`. This tells you *which direction* to nudge `w`
   and `b` to make the cost go down, and by roughly how much.

3. **Update step** (inside `gradient_descent`) — nudge each parameter a
   small step in the downhill direction:
   ```
   w = w - alpha * dJ/dw
   b = b - alpha * dJ/db
   ```
   `alpha` (the **learning rate**) controls how big each step is.

4. **Repeat** for a fixed number of iterations, tracking cost at each step
   (`J_history`) so you can confirm it's actually decreasing (converging)
   rather than diverging or stalling.

This is the same batch gradient descent pattern used to train far more
complex models (logistic regression, neural networks, etc.) — linear
regression is just the simplest possible case to see the mechanics clearly.

---

## Why Feature Normalization Was Needed

BMI in this dataset ranges roughly from 15 to 70, while systolic BP ranges
roughly from 90 to 200. That scale mismatch matters more than it looks:

- With **raw, unscaled BMI**, the cost function forms a long, narrow valley
  rather than a round bowl — `w` is far more sensitive to each update than
  `b` is. A learning rate large enough to make reasonable progress on `b`
  causes `w` to overshoot wildly, and the parameters diverge to `inf`/`NaN`
  within a few hundred iterations.
- The safe workaround (a *tiny* learning rate, e.g. `alpha = 1e-5`) avoids
  divergence but converges extremely slowly, needing 100,000+ iterations.

The fix used here is **z-score normalization**: rescale BMI to have mean 0
and standard deviation 1 before training —

```python
x_norm = (x - x_mean) / x_std
```

This reshapes the cost surface into something much closer to a symmetric
bowl, so a much larger, stable learning rate (`alpha = 0.01`) converges in
only ~1,000–10,000 iterations instead of 100,000+.

Because gradient descent then learns `w` and `b` **in normalized-BMI
units**, the script converts them back to raw BMI units afterward so the
line can be plotted and compared directly against the `scipy` result:

```python
w_raw = w_final / x_std
b_raw = b_final - w_final * x_mean / x_std
```

---

## Code Walkthrough

| Function | Role |
|---|---|
| `compute_cost(x, y, w, b)` | Mean squared error for a given `w, b` — how good is this guess? |
| `compute_gradient(x, y, w, b)` | Partial derivatives of the cost w.r.t. `w` and `b` — which way is downhill? |
| `gradient_descent(...)` | Runs the iterative update loop, logging cost/parameters over time |
| `stats.linregress(x, y)` | scipy's closed-form OLS solution — the "ground truth" to compare against |

The script prints progress every ~10% of the run so you can watch the cost
decrease and the parameters settle, then plots both fitted lines over the
scatter of raw data points for a visual comparison.

---

## Results

Running the script prints both fits, e.g.:

```
(w,b) found by gradient descent (normalized units): (  6.xxxx, 125.xxxx)
(w,b) converted to raw BMI units:                    (  1.xxxx,  112.xxxx)
```

and produces `BMI_vs_SystolicBP_scatter.png`, showing:
- the raw scatter of BMI vs. systolic BP for every participant,
- the scipy closed-form line (red),
- the gradient descent line (green, dashed).

If gradient descent converged properly, the two lines should overlap almost
exactly — that overlap is the main "correctness check" of this project.

**Note:** this is a simple observational correlation from cross-sectional
survey data, not a clinical or causal claim. It doesn't control for age,
medication, sex, or other confounders. Treat it as a machine learning
exercise, not medical guidance.

---

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
pandas
matplotlib
scipy
numpy
```

Download the two NHANES data files and place them in the same folder as
the script:

- [BMX_I.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BMX_I.xpt)
- [BPX_I.xpt](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/BPX_I.xpt)

Then run:

```bash
python3 linear_regression_gradient_descent_BMI_SystolicBP.py
```

---

## Acknowledgments

The gradient descent implementation (`compute_cost`, `compute_gradient`,
`gradient_descent`, and the parameter-update pattern) is adapted from
**Andrew Ng's Machine Learning Specialization** (DeepLearning.AI / Stanford
University, offered on Coursera), which teaches this exact from-scratch
approach to linear regression via gradient descent.

This project's contribution is applying that pattern end-to-end to a real,
messy dataset — CDC NHANES 2015–2016 health survey data — rather than the
course's toy example, including merging real files on participant ID,
handling missing data, diagnosing and fixing a real divergence issue
(overflow → `NaN`), and validating the learned model against scipy's
closed-form solution.

---

## License

Code in this repository is provided as-is for educational purposes. NHANES
data is public domain, provided by the CDC — see the [NHANES data use
agreement](https://www.cdc.gov/nchs/nhanes/index.htm) for terms.

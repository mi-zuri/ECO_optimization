# ECO_optimization

Hybrid global-optimization algorithm for non-convex, multi-modal benchmark functions under a fixed evaluation budget.

---

![example benchmark function](docs/images/preview.png)

---

## Approach

Two-phase optimizer:

1. **Explore** — Latin Hypercube Sampling stratifies the domain to pick promising starting points.
2. **Exploit** — BFGS local search from each starting point, with Armijo line search and inverse-Hessian updates via `autograd`.

The budget is split between the two phases. A run counts as a success if the found minimum is within `1e-5` of the known global optimum.

## Benchmarks

20 standard non-convex test functions: Adjiman, Alpine02, Brent, Bird, Goldstein-Price, Hosaki, Keane, Levy03 (multiple dims), Qing, Ripple25, Schwefel22, Styblinski-Tang, and others. Each is a subclass of `BenchmarkFunction` that tracks its own evaluation budget and provides analytic gradients / Hessians via `autograd`.

## Results

Success rates over 100 repetitions:

| Budget | Mean success |
| ------ | ------------ |
| 100    | 62%          |
| 500    | 74%          |
| 1000   | 78%          |
| 2000   | 86%          |

Perfect (100%) on 14 of 20 functions at budget 1000. Weakest: Adjiman (4%), Schwefel22_4D (26%) — both highly deceptive with many local minima.

## Files

- `eco_project.ipynb` — experiments, plots, tables
- `eco_project_helpers.py` — `BenchmarkFunction` base class, 20 benchmark subclasses, `success()` check

## Dependencies

`numpy`, `autograd`, `matplotlib`, `seaborn`

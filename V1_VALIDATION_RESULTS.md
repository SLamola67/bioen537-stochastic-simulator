# V1 — Steady-state spread validation results

**BIOEN 537 | Steve Lamola | December 5, 2026**

## Biological model and theoretical expectation

For this provisional V1 model, the input file is `examples/v1_birth_death.txt`:

```text
J1: -> A; k1
J2: A -> ; k2
A = 0
k1 = 2
k2 = 0.1
```

The count of molecule A follows a birth–death process with constant birth propensity 2 and death propensity 0.1 × A. The stationary distribution is Poisson with parameter `λ = 2/0.1 = 20`, giving **theoretical mean = variance = 20** and **theoretical SD = sqrt(20) = 4.4721**. From initial A=0, the mean time course is `E[A(t)] = 20 × (1 - exp(-0.1 × t))`.

## Method

Run **1,000 independent Gillespie simulations** through T=200 using a master random seed of **2026**, with separately spawned pseudorandom streams. Collect the **final count at T** from each run; the final count is retained directly, not approximated by the last regular grid point. Compute the sample mean, **sample variance with ddof=1**, and sample SD. Plot a final-count histogram against the exact Poisson(20) probability mass function, and compare the gridded ensemble mean time course with the analytical mean.

## Observed output

| Quantity | Theory | Simulation |
|---|---:|---:|
| Mean final A count | 20.000 | **20.039** |
| Variance of final A count | 20.000 | **20.0615** |
| SD of final A count | 4.4721 | **4.4790** |
| Sample variance / sample mean | 1.000 | **1.0011** |

The variance-to-mean ratio is approximately 1.0011, agreeing closely with the expected Poisson equality. This is a strong numerical check that the simulator reproduces both the mean and spread for this model. Sampling error means exact equality is not required for other random seeds.

## Figures and data

- `output/v1_histogram.png` — observed final-count distribution (bars), exact Poisson(20) probabilities (curve).
- `output/v1_mean_timecourse.png` — ensemble mean and ±1 SD, with exact transient mean `20(1-exp(-0.1t))` overlaid.
- `output/v1_final_counts.csv` — all 1,000 final counts, one row per run.
- `output/v1_summary.csv` — summary statistics and settings.
- `output/v1_ensemble_summary.csv` — gridded means and sample SDs.

## Interpretation and limitations

The V1 benchmark supports the **distributional correctness of this specific birth–death model**, including the propensity calculations, Gillespie sampling and ensemble aggregation. It does not establish accuracy for arbitrary networks. The independent Tellurium comparison (V2), full V3 reporting, and graduate event validation (V4–V5) are separate tasks. Sauro's handout refers to a model called V1 but does not provide its exact equations; this birth–death model is an expressly provisional, analytically tractable choice.

Results were generated locally here using **Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8**; Steve's Spyder environment has **Python 3.11.13, NumPy 2.4.6, Matplotlib 3.11.2**. Identical seed values generally reproduce results within a fixed environment, but exact streams and plots may vary across software versions. Agreement with the mathematical expectations, rather than identical numerical output between computers, is the key V1 criterion.

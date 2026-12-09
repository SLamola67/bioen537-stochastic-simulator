# V2 — Independent agreement with Tellurium

**Developer:** Steve Lamola  
**Current status:** **PENDING REAL TELLURIUM EXECUTION**

The real Tellurium package is not installed in the assistant's execution environment. The V2 simulation code has been implemented and unit-tested, but its results have **not yet been measured using Tellurium**. The `validate_v2.py` script will replace this placeholder after the two independent 500-run ensembles finish successfully in Spyder.

## Prepared V2 experiment

- Three-reaction synthesis–conversion–degradation model: `examples/v2_three_reactions.txt`.
- 500 independently seeded trajectories using our own hand-coded Gillespie method.
- 500 independently seeded trajectories using Tellurium `r.gillespie()` after loading `output/v2_model_explicit.ant`.
- End time 60; common grid spacing 1.0; identical zero-order-hold binning of both programs' irregular firing times.
- Compare ensemble mean and sample SD of A and B with pointwise Monte Carlo uncertainty; include analytical expectations as an independent check.

## Independent check already completed

Our engine's own 500-run ensemble was compared with the exact analytical mean trajectories for A and B. RMSE over the common grid was:

| Species | RMSE (molecules) |
|---|---:|
| A | 0.1459 |
| B | 0.2311 |

These are **our simulator vs exact mathematical means**, not our simulator vs Tellurium. The graph is `output/v2_analytical_crosscheck.png`. The complete Tellurium comparison must still be run and interpreted.

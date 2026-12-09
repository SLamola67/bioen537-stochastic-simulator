# BIOEN 537 — Stochastic Simulation Platform for Biologists

**Developer:** Steve Lamola  
**Draft date:** December 5, 2026  
**Status:** DRAFT; complete V2 and deployment evidence before submission.

## 1. Platform and design

I implemented a browser-based stochastic reaction simulation platform for biologists using Python and Streamlit. Users enter an intentionally restricted Antimony-like reaction language with integer molecule counts, mass-action rate constants, boundary species, and optional one-shot fixed-time or state-triggered events. The parser produces species names, initial counts, reaction change vectors, and propensity functions, with line-numbered feedback for incorrect input. The simulation engine implements the Gillespie direct method directly rather than using Tellurium. The interface allows single stochastic trajectories, independent ensembles, step plots, mean ± sample SD plots, and CSV/Antimony/SBML downloads.

The direct Gillespie method calculates propensities for the current state, uses one uniform random number to sample the next exponentially distributed waiting time, and a second to choose the firing reaction by its fraction of total propensity. Its stoichiometric change vector updates molecule counts. Individual paths are right-continuous step functions. Ensemble results are sampled onto a regular grid by taking the last state at or before each grid time (zero-order hold), then computing the pointwise mean and sample SD. Independent seeded random streams make both single runs and ensembles reproducible.

## 2. Required core validation

**V1: Stationary spread.** The chosen birth–death benchmark has synthesis propensity 2 and degradation propensity 0.1 A, giving a stationary Poisson distribution with theoretical mean and variance 20. In 1,000 independent runs through T=200, the simulated final mean was **20.039**, variance **20.0615**, and SD **4.4790**; the variance/mean ratio was **1.0011**. This supports distributional correctness for the benchmark rather than merely a plausible average. See `output/v1_histogram.png` and `V1_VALIDATION_RESULTS.md`.

**V2: Independent Tellurium comparison.** The code for the required 500-vs-500 comparison is implemented for a three-reaction synthesis–conversion–degradation model, with both solvers aligned on the same zero-order-hold grid. **[TO COMPLETE: provide the actual Tellurium run result, comparative mean/SD figure, numerical uncertainty interpretation, and any corrected code.]** The pre-existing analytic cross-check of our own 500-run means gave RMSE **0.1459 molecules (A)** and **0.2311 (B)** versus theoretical means; this is NOT a substitute for genuine Tellurium V2.

**V3: Reproducibility.** Automated tests verify identical seeded trajectories produce exactly the same times/counts and different seeds ordinarily yield different trajectories. The interface exposes seed control to users. See `tests/test_milestone1.py` and `tests/test_milestone5.py`.

## 3. Graduate extensions and validation

**SBML Level 3 export.** I construct SBML directly using libSBML from the parser's internal model. Species carry `hasOnlySubstanceUnits=true` and `initialAmount`; mass-action formulas and one-shot events are written explicitly. This does not route through Tellurium's SBML exporter. **[TO COMPLETE: attach/record full output of `check_libsbml.py` with libSBML validator and Tellurium import; student reports it checked but full log not preserved in this conversation.]**

**Timed and state-triggered events.** Fixed-time events can preempt a pending reaction. I advance to the event, change the state or parameter, recompute propensities, and resample. This is exact because exponential waiting times are memoryless. State-triggered events are evaluated after state changes, including chained events. One-shot flags prevent repeat firings, and each ensemble run has isolated mutable parameters.

**V4: Null events.** With 500 runs per group, a model with events that do not change the parameter had final mean **19.842** and SD **4.5895**, compared with **19.874** and **4.5444** without events. The curves agreed within Monte Carlo variation. See `output/v4_null_event_validation.png`.

**V5: Reset event.** For 1,000 runs with `at time > 20: A = 0`, all trajectories had **A(20)=0**. The post-reset mean matched the restarted analytical curve with RMSE **0.1246 molecules** and final simulated mean **19.628**, versus theoretical mean **19.6337**. See `output/v5_reset_validation.png`.

## 4. Usability, verification and limitations

The webpage provides a model editor/upload, examples, line-numbered errors, simulation configuration, plot displays and downloads, model exports, and V1–V5 validation. It launched on the developer's Windows computer, and the Milestone 5 build passed **92 automated tests**. **[TO COMPLETE: insert current expanded regression test count and successful public URL after release smoke test.]**

Known limitations: mass action only; zero to two reactant molecules per reaction; no generic Antimony expressions or compartments; one-shot events; finite simulation size and memory caps. Ensemble SD describes the spread among trajectories, not the uncertainty of the sample mean. External Tellurium availability can differ between local and hosted environments. The exact V1 model was not specified in the handout, so the analytically tractable birth–death model was chosen provisionally. I was the sole developer, using AI assistance to prepare code and documentation and then reviewing and testing their correctness.

**Figures (attach as separate figure pages per assignment):** `output/v1_histogram.png`, `output/v4_null_event_validation.png`, `output/v5_reset_validation.png`, and **[pending]** the genuine Tellurium V2 comparison.

**Graduate critical review:** submitted separately after the assigned undergraduate team's platform is made available; do not present as complete in this report.

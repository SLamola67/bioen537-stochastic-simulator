# Five-minute live demonstration script (BIOEN 537)

**Steve Lamola** · Browser-based stochastic simulation platform

### 0:00–0:40 — What the platform does

“This is a general-purpose stochastic biochemical reaction simulator. A biologist can enter a simple reaction model without writing Python; the program parses the reactions and uses my own implementation of the Gillespie direct method to simulate individual reaction firings.”

Show the **Model** tab, load “Sauro's six reactions,” and point to species/reaction totals and boundary X. Explain that rates in the model text are constants, and the parser derives mass-action propensities.

### 0:40–1:55 — Single trajectory

Open **Simulate**; choose single run, time 40, seed 42; run and point to discrete jumps. “The first random number gives an exponential waiting time, and the second chooses which reaction fires in proportion to its propensity. Counts change by stoichiometric reaction vectors.” Download CSV.

### 1:55–3:05 — Ensembles and variability

Change to ensemble N=100, grid spacing 0.5. Display mean and shaded ±1 SD. “Firing times differ across runs. At each common grid time, we take the most recent state at or before that time—never interpolate between jumps—then calculate mean and sample SD.” Rerun with seed 42 to demonstrate reproducibility.

### 3:05–3:55 — Graduate extensions

Use Model tab to show a fixed-time reset and threshold event. Explain event handling: a scheduled intervention can preempt a previously sampled reaction, and the exponential waiting-time memoryless property justifies drawing anew after applying the event. Show SBML file preparation; it is created directly through libSBML.

### 3:55–4:50 — Validation

Show **Validate**. “V1 verifies mean ≈ variance for a Poisson birth–death distribution. V3 verifies reproducibility. V4 checks null events don't change statistics. V5 checks mean recovery after a reset. V2 compares two independent 500-run ensembles with Tellurium, when the independent reference is installed.” Only show V2 as completed if its result has been verified.

### 4:50–5:00 — Close

“The same validated engine powers the webpage and my Spyder tests; the interface is designed to be usable without programming. The repository includes code, test results, and known limitations.”

**Demonstration backup:** open a local `http://localhost:8501` copy if the public host is unavailable, keeping the previously tested environment intact.

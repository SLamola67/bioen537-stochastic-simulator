# V5: Event correctness

**Developer:** Steve Lamola  
**Status:** Completed in our custom simulator; N=1000, seed=31415.

Model: synthesis 2, degradation .1*A, initial A=10, fixed-time reset A=0 at t=20.

For t≥20, expected A(t)=20×[1−exp(−0.1×(t−20))], the deterministic equation restarted from zero. The stochastic sample mean should approach that trajectory, subject to Monte Carlo error.

- All 1000 trajectories have A(20)=0 on the right-continuous time grid.
- Post-event mean curve RMSE: 0.1246 molecules.
- Observed final mean: 19.6280; exact final mean: 19.6337.
- Final mean standardized deviation: z=-0.040.

See `output/v5_reset_validation.png` and CSV. This validates our event-enabled engine against the known birth–death mean; comparison of exported SBML in Tellurium requires a separate local check.

# V4: Null-event validation

**Developer:** Steve Lamola  
**Status:** Completed in our custom simulator; N=500 per condition.

No-op events inserted at t=1,2,...,60; the parameter retains its value. By the exponential memoryless property, these events must not change the stochastic distribution. They can change individual seeded trajectories.

- Final mean without events: 19.8740; with events: 19.8420
- Final SD without events: 4.5444; with events: 4.5895
- Mean curve RMSE: 0.1934 molecules
- SD curve RMSE: 0.1959 molecules
- Fraction of time-grid means within pointwise ±1.96 combined SE: 100.0%

These are independent ensembles; agreement is statistical, not identical paths. Inspect `output/v4_null_event_validation.png` and CSV for the comparison.

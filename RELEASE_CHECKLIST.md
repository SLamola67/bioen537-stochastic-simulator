# Milestone 6 — Acceptance Checklist

**Developer:** Steve Lamola  
**Status as of package creation:** local browser display confirmed by Steve; public URL NOT YET DEPLOYED.

## Scientific checks

- [x] Hand-coded direct Gillespie algorithm and general parser exist in source.
- [x] Previous Milestone 5 test suite passed: 92/92 in the package build environment; Steve also confirmed earlier Milestone 4 tests locally.
- [x] V1 sample mean 20.039, sample variance 20.0615 (1,000 birth–death runs, T=200) — independent analytical Poisson benchmark.
- [x] V4 null events: independent 500 vs 500 run comparison completed locally in build environment.
- [x] V5 fixed reset: 1,000 runs, all A(20)=0; RMSE versus exact restarted mean ~0.125.
- [ ] V2 completed with genuine Tellurium 500 vs 500 simulations and figure/report retained; earlier execution was not confirmed by a console result.
- [ ] `check_libsbml.py` complete output retained for submission; Steve reported it checked successfully, but exact report was not supplied.

## Public website and usability

- [x] Streamlit interface opened successfully on Steve's local computer (user-confirmed).
- [x] User reviewed interface and reported it looked good.
- [ ] Public GitHub repository created and source uploaded.
- [ ] Streamlit Community Cloud deployment successful; real URL recorded.
- [ ] Full cloud model/simulation/ensemble/event/export test completed.
- [ ] V1–V5 test availability accurately described for the deployed dependency profile.
- [ ] Broken-input test and small-device usability checked in public app.

## Final assignment submission

- [ ] Final report finalized with figures, results, verified V2 and SBML information, and limitations.
- [ ] Five-minute live demo rehearsed with real URL and locally working fallback.
- [ ] Git repository history available for Sauro's review.
- [ ] Source code and instructions submitted with documentation.
- [ ] Graduate critical review of assigned undergraduate team's project completed when that project is supplied.

**Do not check unfinished boxes just because the software exists.** Preserve numerical evidence and document any limitations honestly.

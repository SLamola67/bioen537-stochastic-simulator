# Stochastic Simulation Platform for Biologists — BIOEN 537

**Developer:** Steve Lamola  
**Stage:** Milestone 6, public-deployment preparation (December 5, 2026)

This browser-based Python application simulates discrete biochemical reaction networks using a **hand-coded Gillespie direct method**. It accepts a restricted Antimony-like language, including optional one-shot fixed-time and threshold events. Users can generate individual step-function trajectories, independent ensembles, means and sample SDs on a regular time grid, plots, CSV exports, explicit-kinetics Antimony, and SBML Level 3. Its scientific validation interface exposes V1–V5; **V2 uses real Tellurium** when that dependency is installed.

## Launch on Windows

1. Extract the ZIP to its own folder. Do not merge with an earlier milestone.
2. Double-click `launch_web_app.bat` (Steve's Windows Tellurium environment) or from Command Prompt run `"C:\Users\slamo\tellurium-env\Scripts\python.exe" -m streamlit run app.py` while in this directory.
3. Open **http://localhost:8501**; keep the Command Prompt running.
4. To check scientific code in Spyder, run `run_tests.py` with F5.
5. `preflight_deploy.py` checks package imports and a tiny end-to-end simulation without starting the browser.

## Publish to a public URL

Read **`DEPLOYMENT_GUIDE.md`** for the complete step-by-step GitHub / Streamlit Community Cloud setup. **No public URL has been created by this ZIP.** Cloud build and end-to-end browser function are not yet verified. You will need to create or connect a GitHub repository and deploy it in your account. Choose **Python 3.11**, which matches your existing Spyder interpreter.

## Final course submission

- `DEMO_SCRIPT.md` — five-minute live demo.
- `FINAL_REPORT_DRAFT.md` — report grounded in measured results, with V2/SBML-public deployment still explicitly marked as pending where documentation is missing.
- `RELEASE_CHECKLIST.md` — scientific and practical acceptance checks before calling the project complete.
- `V1_VALIDATION_RESULTS.md`, `V2_VALIDATION_RESULTS.md`, `V4_VALIDATION_RESULTS.md`, `V5_VALIDATION_RESULTS.md` — previous verification logs and figures in `output/`.
- `tests/` — regression tests for each milestone (including package readiness checks). The previously working mathematical engine is unchanged.

### Files you should understand for Sauro's code walk-through

| File | Purpose |
|---|---|
| `model_parser.py` | Input grammar and mass-action propensities |
| `gillespie.py`, `events.py` | Gillespie reaction timing, reaction choice, state changes, and event handling |
| `ensemble.py` | Independent random streams, zero-order-hold grids, mean and sample SD |
| `antimony_export.py`, `sbml_export.py` | Explicit kinetic laws and direct libSBML export |
| `tellurium_comparison.py` | Independent solver V2, **not** the app's simulation engine |
| `app.py`, `web_services.py`, `web_validation.py` | Web controls, downloads, and V1–V5 workflows |

**Important limitation:** The model language deliberately excludes general expressions and compartments. Reactions have at most two reactant molecules; discrete counts, mass-action propensities, and one-shot events are supported. The app is intended for course demonstrations and education, not unrestricted high-throughput computation or sensitive biomedical data.

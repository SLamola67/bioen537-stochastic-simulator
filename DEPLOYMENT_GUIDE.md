# Deploying the BIOEN 537 Simulator to a Public Webpage

**Prepared for:** Steve Lamola  
**Objective:** A normal shareable URL for Sauro to open, without requiring Spyder or Python.

## 1. Before publishing: keep a backup

Leave your tested local Milestone 5 folder unchanged. Extract this Milestone 6 ZIP to a separate folder. The working root folder must contain `app.py`, `requirements.txt`, `model_parser.py`, `gillespie.py`, `ensemble.py`, `examples/`, and `.streamlit/config.toml`.

Run `run_tests.py` in Spyder and `preflight_deploy.py`. If you still need to finish the independent V2 validation, run `validate_v2.py` with actual Tellurium and retain its generated CSV/figure/report.

## 2. Create a GitHub repository

1. Open https://github.com/ and sign in (create an account if needed).
2. Click **New repository**. Suggested repository name: `bioen537-stochastic-simulator` (name is only a suggestion; check availability).
3. Choose **Public** if the application and source can be shared with Sauro. **Do not include private data, passwords, student records, or secrets.**
4. Create an empty repository **without automatically adding** another README or `.gitignore` (our project includes them).
5. Click **uploading an existing file** / **Add file → Upload files**. **First extract the ZIP**, then upload the CONTENTS of the `BIOEN537_Simulator_Milestone6` folder, not the containing folder or the ZIP itself. Keep the `examples/`, `tests/`, and `.streamlit/` directories intact. (Alternatively use GitHub Desktop or Git command-line.)
6. Commit the files to your main branch. Verify GitHub displays `app.py` and `requirements.txt` at the repository root, and `.streamlit/config.toml` in its subfolder. Keep committing later fixes rather than replacing the entire history.

For easiest upload of folder contents, GitHub Desktop or the Git command line reliably preserve subdirectories and hidden configuration files. Do not push `.streamlit/secrets.toml` or `.env` files.

## 3. Deploy with Streamlit Community Cloud

1. Visit https://share.streamlit.io/ and sign in using GitHub.
2. Choose **Create app** → **Yup, I have an app**.
3. Enter your GitHub repository, select the `main` branch and set the main file path to **`app.py`**.
4. In **Advanced settings**, select **Python 3.11**. This matters because cloud defaults may differ from your tested local environment. Select an available application subdomain, if desired.
5. Click **Deploy**. If installation fails, open **Manage app / logs** and inspect the dependency error.
6. When deployment succeeds, Streamlit gives your app a real `https://...streamlit.app` address. Copy and open the EXACT address shown by Streamlit. Do not guess it.

No deployment login or account credentials should be put into the Python code or project files.

## 4. If the cloud fails to install Tellurium

`requirements.txt` initially requests the full app, including Tellurium 2.2.13.1 for the independent V2 experiment. Scientific packages may fail to install on hosted Linux even when they work on Steve's Windows environment; this deployment has not yet been tested remotely.

A documented fallback is included: **`requirements-core.txt`**. If a cloud error indicates Tellurium or its dependencies are unavailable, copy the contents of `requirements-core.txt` into `requirements.txt`, commit the change, and wait for automatic redeployment. Do not just rename the fallback file: Streamlit still reads `requirements.txt`.

**Important scientific limitation:** In this fallback V2 cannot run in the hosted webpage. The Gillespie simulator, ensembles, Antimony/SBML export, and V1/V3/V4/V5 remain available. The required independent 500-versus-500 V2 should still be performed with installed Tellurium on the local Windows computer and documented in the final report. Do not claim the cloud interface runs V2 if it cannot.

If libSBML itself cannot install, investigate the cloud build logs before modifying the app: SBML export is a graduate requirement and must remain available at least in the local application.

## 5. Public-site smoke test (the release gate)

In a private/incognito browser window on another computer (or mobile), open the real public URL and do the following:

- **Model:** load Sauro's six-reaction example; confirm five species, six reactions, and X boundary; edit one value and validate.
- **Single run:** end time 40, seed 42; verify a step plot and download both CSV and PNG.
- **Ensemble:** N=100, grid spacing=0.5, seed=42; verify mean ± SD plot and CSV; rerun with the same seed and verify identical results.
- **Events:** select the timed-reset model and verify a discrete intervention at time 20; test a state-triggered example.
- **Exports:** download explicit-kinetics Antimony and directly constructed SBML (download should not report a library error).
- **Validate:** run V1, V3, V4 and V5. Run V2 in the cloud only if real Tellurium is available; otherwise demonstrate V2 locally and supply figure and statistics with the report.
- **Usability:** enter malformed model syntax and confirm a useful error message rather than a crashed webpage.

Save evidence (dated screenshots and CSVs) of the release gate. If any task fails, mark deployment incomplete until fixed.

## 6. Publishing updates

Changes committed to the GitHub repository are normally picked up by Streamlit Cloud. If the new code doesn't appear, check the Cloud app logs and verify that the correct branch and `app.py` are selected. Before Sauro's demo, re-run the smoke test after changes.

## Relevant documentation

- Streamlit deployment: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Dependency files: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- GitHub: https://github.com/

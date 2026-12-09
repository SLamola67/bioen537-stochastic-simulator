"""BIOEN 537 — browser interface for the generic Gillespie simulator.

Run from the project folder:
    python -m streamlit run app.py

IMPORTANT: The numerical engine lives in model_parser.py, gillespie.py,
ensemble.py, and events.py. This file only manages interactive presentation.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import streamlit as st

from antimony_export import export_antimony
from ensemble import run_ensemble
from gillespie import simulate
from model_parser import ModelSyntaxError
from sbml_export import export_sbml
from web_services import (
    EXAMPLE_FILES, check_ensemble_size, ensemble_csv, ensemble_plot_png,
    get_example, model_summary, single_plot_png, trajectory_csv, validate_text,
)
from web_validation import VALIDATION_OPTIONS

st.set_page_config(
    page_title="BioSim | Stochastic Simulation Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; max-width: 1230px;}
    [data-testid="stMetricValue"] {font-size: 1.7rem;}
    div[data-testid="stAlert"] {border-radius: 0.6rem;}
</style>
""", unsafe_allow_html=True)


def _signature(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _init_state() -> None:
    if "model_text" not in st.session_state:
        st.session_state["model_text"] = get_example("Birth–death (single species)")
    for key in ("run_result", "sbml_result", "validation_result"):
        if key not in st.session_state:
            st.session_state[key] = None


def _reset_outputs() -> None:
    st.session_state["run_result"] = None
    st.session_state["sbml_result"] = None


def _metric_grid(metrics: dict[str, str]) -> None:
    items = list(metrics.items())
    for i in range(0, len(items), 3):
        columns = st.columns(min(3, len(items) - i))
        for column, (name, value) in zip(columns, items[i:i+3]):
            column.metric(name, value)


_init_state()

with st.sidebar:
    st.subheader("BIOEN 537 · Simulation")
    st.caption("Stochastic reaction networks, written for biologists")
    st.markdown("**Developed by Steve Lamola**")
    st.divider()
    st.markdown("**Start here**")
    st.markdown("1. Load or edit a model.  \n2. Run a single trajectory or an ensemble.  \n3. Explore and export results.")
    st.divider()
    st.caption("Graduate extensions: SBML Level 3, timed events, and threshold events.")
    st.caption("The Gillespie engine is implemented from scratch; Tellurium is used only for independent validation.")

st.title("Stochastic Simulation Platform")
st.caption("Model biochemical reactions · Simulate molecular randomness · Explore ensemble variability")

tab_model, tab_simulate, tab_validate, tab_help = st.tabs(
    ["1 · Model", "2 · Simulate", "3 · Validate", "About & help"]
)

with tab_model:
    st.subheader("Build a reaction model")
    st.write("Write a small mass-action reaction network, open a supplied example, or upload a text model.")
    left, right = st.columns([1.1, 1])
    with left:
        choice = st.selectbox("Example", list(EXAMPLE_FILES), key="example_choice")
        if st.button("Load selected example", type="secondary"):
            st.session_state["model_text"] = get_example(choice)
            _reset_outputs()
        uploaded = st.file_uploader("Upload a model (.txt or .ant)", type=["txt", "ant"])
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            upload_key = _signature(uploaded.name + str(len(file_bytes)) + hashlib.sha256(file_bytes).hexdigest())
            if st.session_state.get("last_upload_key") != upload_key:
                try:
                    new_text = file_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    st.error("This file isn't UTF-8 text. Please save it as a UTF-8 .txt file and retry.")
                else:
                    st.session_state["model_text"] = new_text
                    st.session_state["last_upload_key"] = upload_key
                    _reset_outputs()
    with right:
        st.info("**Supported input:** one reaction or assignment per line; up to two reactant molecules; "
                "integer initial counts; nonnegative mass-action rates. Events are optional.")
        with st.expander("Language examples"):
            st.code("J1: A + B -> C; k1\nJ2: 2 A -> D; k2\nJ3: -> A; k3\nJ4: D -> ; k4\n$X -> A; k5", language=None)
            st.code("at time > 20: A = 0\nat A > 150: k1 = 0", language=None)
            st.caption("Boundary species like $X contribute to reaction propensities but their molecule counts stay fixed.")

    model_source = st.text_area("Reaction model", key="model_text", height=315,
                                help="Editing is allowed. The model language is a restricted subset of Antimony.")
    source_sig = _signature(model_source)
    model = None
    parse_error = None
    try:
        model = validate_text(model_source)
    except (ModelSyntaxError, ValueError) as exc:
        parse_error = str(exc)
        st.error(f"**Model needs attention:** {parse_error}")
    else:
        st.success("Model parsed successfully. It is ready to simulate.")
        summary = model_summary(model)
        stats = st.columns(4)
        for column, (key, label) in zip(stats, [
            ("species", "Species"), ("reactions", "Reactions"),
            ("events", "Events"), ("boundary", "Boundary species")
        ]):
            column.metric(label, summary[key])
        st.caption("Species: " + ", ".join(model.species))
        with st.expander("Inspect reaction state changes and initial propensities"):
            for j, reaction in enumerate(model.reactions):
                propensity = model.propensities()[j]
                delta = ", ".join(f"{sp}: {int(val):+d}" for sp, val in zip(model.species, model.changes[j]) if val)
                st.write(f"**{reaction.name}** · initial propensity {propensity:.5g} · Δcounts [{delta or 'no net change'}]")

        st.markdown("##### Export this model")
        col_a, col_b, col_c = st.columns([1, 1, 2])
        with col_a:
            st.download_button("Download model text", data=model_source,
                               file_name="model.txt", mime="text/plain", use_container_width=True)
        with col_b:
            try:
                antimony = export_antimony(model)
            except Exception as exc:
                st.error(f"Antimony export: {exc}")
            else:
                st.download_button("Download Antimony", data=antimony,
                                   file_name="model_explicit.ant", mime="text/plain", use_container_width=True)
        with col_c:
            if st.button("Prepare SBML Level 3 file", use_container_width=True):
                try:
                    sbml_text = export_sbml(model, check_consistency=True)
                except Exception as exc:
                    st.session_state["sbml_result"] = None
                    st.error(f"SBML generation failed: {exc}")
                else:
                    st.session_state["sbml_result"] = (source_sig, sbml_text)
            if st.session_state["sbml_result"] is not None:
                saved_sig, sbml_xml = st.session_state["sbml_result"]
                if saved_sig == source_sig:
                    st.download_button("Download validated SBML (.xml)", data=sbml_xml,
                                       file_name="model_sbml_level3.xml", mime="application/xml",
                                       use_container_width=True)
                else:
                    st.caption("Model changed. Prepare the SBML file again.")

with tab_simulate:
    st.subheader("Simulate the model")
    if model is None:
        st.warning("Correct the model on the first tab before running a simulation.")
    st.caption("Each reaction firing is sampled using the Gillespie direct method. Ensemble runs use independent seeded streams.")
    mode = st.radio("What would you like to run?", ["One stochastic trajectory", "An ensemble of trajectories"],
                    horizontal=True, key="sim_mode")
    with st.form("simulation_form", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            end_time = st.number_input("Simulation end time", min_value=0.01, max_value=100000.0,
                                       value=40.0, step=10.0, format="%.2f")
        with c2:
            if mode == "An ensemble of trajectories":
                n_runs = st.number_input("Independent runs (N)", min_value=1, max_value=10000,
                                          value=100, step=50)
            else:
                st.caption("One trajectory: every reaction firing will be recorded.")
                n_runs = 1
        with c3:
            if mode == "An ensemble of trajectories":
                grid_spacing = st.number_input("Time-grid spacing", min_value=0.001, max_value=100000.0,
                                                value=0.5, step=0.1, format="%.3f")
            else:
                grid_spacing = 1.0
        use_seed = st.checkbox("Make this simulation reproducible", value=True)
        seed = st.number_input("Random seed", min_value=0, max_value=2147483646,
                               value=42, step=1, disabled=not use_seed)
        submitted = st.form_submit_button("Run simulation", type="primary", use_container_width=True,
                                           disabled=model is None)

    if submitted and model is not None:
        try:
            used_seed = int(seed) if use_seed else None
            if mode == "One stochastic trajectory":
                with st.spinner("Generating a stochastic reaction trajectory..."):
                    result = simulate(model, float(end_time), seed=used_seed, max_firings=300_000)
                kind = "single"
            else:
                check_ensemble_size(model, float(end_time), float(grid_spacing), int(n_runs))
                with st.spinner(f"Running {int(n_runs):,} independent trajectories..."):
                    progress_bar = st.progress(0)
                    update_every = max(1, int(n_runs) // 40)
                    def progress(done: int, total: int) -> None:
                        if done % update_every == 0 or done == total:
                            progress_bar.progress(min(100, int(100 * done / total)))
                    result = run_ensemble(model, float(end_time), int(n_runs), float(grid_spacing),
                                          seed=used_seed, max_overlay_runs=min(15, int(n_runs)),
                                          max_firings=300_000, progress=progress)
                    progress_bar.empty()
                kind = "ensemble"
        except Exception as exc:
            st.error(f"Simulation could not finish: {type(exc).__name__}: {exc}")
        else:
            st.session_state["run_result"] = {
                "signature": source_sig, "kind": kind, "result": result,
                "seed": used_seed, "mode": mode,
            }
            st.success("Simulation completed. Results are shown below.")

    saved = st.session_state.get("run_result")
    if saved:
        if saved["signature"] != source_sig:
            st.warning("You've edited the model since the last simulation. Rerun the simulation to see results for the new model.")
        else:
            result = saved["result"]
            st.divider()
            st.subheader("Results")
            options = list(result.species)
            selected_species = st.multiselect(
                "Species to plot", options=options, default=options[:min(4, len(options))],
                key="plot_species_" + saved["signature"],
            )
            if not selected_species:
                st.info("Choose at least one species to display the figure.")
            elif saved["kind"] == "single":
                st.caption(f"Single trajectory · end time {result.end_time:g} · seed {saved['seed']}")
                try:
                    png = single_plot_png(result, tuple(selected_species))
                    st.image(png, use_container_width=True)
                    st.download_button("Download plot (PNG)", data=png, file_name="single_trajectory.png",
                                       mime="image/png")
                except Exception as exc:
                    st.error(f"Plotting error: {exc}")
                st.write(f"**Reaction firings:** {len(result.fired_reactions):,}")
                st.write("**Final molecule counts:** " + ", ".join(
                    f"{name}={int(v)}" for name, v in zip(result.species, result.counts[-1])))
                if result.event_firings:
                    with st.expander(f"Event firings ({len(result.event_firings)})"):
                        for event in result.event_firings:
                            st.write(f"{event.name}, t={event.time:.4g}: {event.target} {event.previous_value} → {event.new_value}")
                st.download_button("Download firing-time data (CSV)", trajectory_csv(result),
                                   file_name="single_trajectory.csv", mime="text/csv")
            else:
                max_overlay = len(result.trajectories)
                overlay = st.slider("Overlay individual trajectories", min_value=0, max_value=max_overlay,
                                    value=min(5, max_overlay), help="Uses exact firing-time step traces.")
                st.caption(f"{result.n_runs:,} independent runs · T={result.end_time:g} · "
                           f"grid spacing {result.grid_spacing:g} · seed {saved['seed']}")
                st.caption("Mean ±1 sample SD. Individual trajectories are shown as step functions.")
                try:
                    png = ensemble_plot_png(result, tuple(selected_species), int(overlay))
                    st.image(png, use_container_width=True)
                    st.download_button("Download plot (PNG)", data=png,
                                       file_name="ensemble_mean_sd.png", mime="image/png")
                except Exception as exc:
                    st.error(f"Plotting error: {exc}")
                st.write("**End-time statistics** (at the requested T, even if T is not on the regular grid)")
                final_mean = result.final_counts.mean(axis=0)
                final_sd = (result.final_counts.std(axis=0, ddof=1) if result.n_runs > 1
                            else np.full(len(result.species), np.nan))
                st.table({"Species": list(result.species),
                          "Mean": [round(float(x), 3) for x in final_mean],
                          "Sample SD": [round(float(x), 3) if math.isfinite(x) else None for x in final_sd]})
                st.caption("Gridded CSV times use zero-order hold (last event at or before grid time); "
                           "a non-grid end time is reported only in the end-time statistics.")
                st.download_button("Download gridded ensemble statistics (CSV)", ensemble_csv(result),
                                   file_name="ensemble_mean_sd.csv", mime="text/csv")

with tab_validate:
    st.subheader("Scientific validation")
    st.write("Run the required tests directly from the platform. Stochastic agreement is judged by "
             "sampling variability, not identical individual trajectories.")
    validation_label = st.selectbox("Choose validation test", list(VALIDATION_OPTIONS),
                                    key="validation_test_name")
    quick = st.checkbox("Quick preview (smaller ensemble; not a final assignment validation)", value=False)
    if validation_label.startswith("V2"):
        st.info("V2 uses the **actual Tellurium installation** running alongside the application. "
                "For the required comparison, use 500 trajectories per program and uncheck Quick preview.")
    elif validation_label.startswith("V1"):
        st.caption("Standard test: 1,000 final counts at T=200; expect mean ≈ variance ≈ 20.")
    elif validation_label.startswith("V4"):
        st.caption("Standard test: 500 runs per condition; noop events every 1 time unit.")
    elif validation_label.startswith("V5"):
        st.caption("Standard test: 1,000 runs; reset A at t=20, compare with restarted ODE.")
    if st.button("Run selected validation", type="primary"):
        validation_fn = VALIDATION_OPTIONS[validation_label]
        short_n = (50 if validation_label.startswith("V2") else 120)
        kwargs = {"n_runs": short_n} if quick and not validation_label.startswith("V3") else {}
        try:
            with st.spinner("Running the selected validation test..."):
                completed = validation_fn(**kwargs)
        except Exception as exc:
            st.error(f"Validation could not complete: {type(exc).__name__}: {exc}")
        else:
            st.session_state["validation_result"] = (validation_label, quick, completed)
            st.success("Validation experiment completed. Inspect its numerical evidence below.")
    stored = st.session_state.get("validation_result")
    if stored is not None:
        label, was_preview, validation = stored
        if label != validation_label:
            st.caption(f"Most recently completed: {label}. Choose that test above to see its result.")
        else:
            st.divider()
            st.markdown(f"#### {validation.title}")
            if was_preview:
                st.warning("These are quick-preview results, not the full prescribed run count.")
            st.write(validation.description)
            _metric_grid(validation.metrics)
            if validation.plot is not None:
                st.image(validation.plot, use_container_width=True)
                st.download_button("Download validation figure (PNG)", validation.plot,
                                   file_name=label[:2].lower() + "_validation.png", mime="image/png")
            if validation.csv_data is not None:
                st.download_button("Download validation data (CSV)", validation.csv_data,
                                   file_name=label[:2].lower() + "_validation.csv", mime="text/csv")
            st.info(validation.notes)

with tab_help:
    st.subheader("How this platform works")
    st.markdown("""
**1. Specify reactions.** Enter or upload a model using the restricted Antimony-like syntax.
Each species must have an integer starting count, and each rate constant must be defined.

**2. Simulate reaction firings.** The Gillespie direct method draws one random number to determine
how long until the next event and another to select which reaction fires. The engine is original
Python code, not a call to Tellurium's simulator.

**3. Run ensembles.** Independent trajectories fire at different times. Zero-order-hold sampling
finds the most recent event at or before every common grid time. Across runs, the application
computes the mean and sample SD for every species.

**4. Test scientific correctness.** V1–V5 are provided under **Validate**. V2 uses Tellurium as
an independent reference and requires it to be available in the application's Python environment.

**5. Export.** Download plots and data as PNG/CSV, and the current model as explicit-rate Antimony
or independently generated SBML Level 3 XML using libSBML.
""")
    st.markdown("**Limitations**")
    st.caption("This is a teaching platform: mass-action reactions with at most two reactant molecules, "
               "one assignment per one-shot event, no compartments or arbitrary expressions. "
               "For public use, simulation memory and event counts are limited to protect responsiveness.")
    st.caption("Source code, complete unit tests, and a README are included with the project.")

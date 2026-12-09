"""Run Sauro's V2 independently in Tellurium and our own Gillespie engine.

Run in Spyder with F5. Unlike the unit tests, this script DOES require
`import tellurium` to work. It does not modify your Python environment.

Expected output (only after real Tellurium runs successfully):
  output/v2_model_explicit.ant
  output/v2_comparison.png
  output/v2_grid_comparison.csv
  V2_VALIDATION_RESULTS.md

Do not report V2 completed until this script finishes a REAL Tellurium run.
"""
from pathlib import Path
import csv
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from model_parser import parse_model
from antimony_export import save_antimony
from ensemble import run_ensemble
from tellurium_comparison import (
    analytic_v2_mean, compare_ensembles, run_tellurium_ensemble,
)

# Independent stochastic ensembles: one from OUR engine, one from Tellurium.
MODEL_FILENAME = "v2_three_reactions.txt"
N_OUR = 500
N_TELLURIUM = 500
END_TIME = 60.0
GRID_SPACING = 1.0
OWN_SEED = 2026
TELLURIUM_SEED = 2027
SD_BOOTSTRAP_REPLICATES = 200


def progress(label):
    def callback(done, total):
        if done % 100 == 0 or done == total:
            print(f"  {label}: {done}/{total} runs")
    return callback


def export_grid_comparison(comparison, path, theoretical=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time", "species", "mean_ours", "sd_ours", "mean_tellurium",
            "sd_tellurium", "combined_mean_se", "mean_difference_z",
            "sd_difference_bootstrap_ci_low", "sd_difference_bootstrap_ci_high",
            "analytic_mean_if_available",
        ])
        for t_idx, t in enumerate(comparison.grid_times):
            for s_idx, species in enumerate(comparison.species):
                writer.writerow([
                    format(float(t), ".15g"), species,
                    *[format(float(arr[t_idx, s_idx]), ".12g") for arr in (
                        comparison.own_mean, comparison.own_sd,
                        comparison.reference_mean, comparison.reference_sd,
                        comparison.combined_mean_se, comparison.mean_z,
                        comparison.sd_diff_ci_low, comparison.sd_diff_ci_high,
                    )],
                    (format(float(theoretical[t_idx, s_idx]), ".12g")
                     if theoretical is not None else ""),
                ])
    return path


def plot_v2_comparison(comparison, path, theoretical=None):
    n_species = len(comparison.species)
    fig, axes = plt.subplots(2, n_species, figsize=(max(7, 5*n_species), 7),
                             sharex="col", squeeze=False)
    t = comparison.grid_times
    for i, species in enumerate(comparison.species):
        ax = axes[0, i]
        for mean, sd, n, label, color in [
            (comparison.own_mean, comparison.own_sd, comparison.n_own,
             "Our Gillespie engine", "tab:blue"),
            (comparison.reference_mean, comparison.reference_sd,
             comparison.n_reference, "Tellurium Gillespie", "tab:orange"),
        ]:
            mu = mean[:, i]
            se = sd[:, i] / np.sqrt(n)
            ax.plot(t, mu, color=color, label=label, linewidth=1.8)
            ax.fill_between(t, mu - 1.96*se, mu + 1.96*se,
                            color=color, alpha=.13)
        if theoretical is not None:
            ax.plot(t, theoretical[:, i], "k--", linewidth=1.2,
                    label="Analytical mean")
        ax.set_title(f"{species}: mean ± 1.96 Monte Carlo SE")
        ax.set_ylabel("Molecule count")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

        ax2 = axes[1, i]
        ax2.plot(t, comparison.own_sd[:, i], label="Our sample SD", color="tab:blue")
        ax2.plot(t, comparison.reference_sd[:, i], label="Tellurium sample SD", color="tab:orange")
        ax2.set_title(f"{species}: stochastic standard deviation")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Molecules")
        ax2.grid(alpha=.2)
        ax2.legend(fontsize=8)
    fig.suptitle("BIOEN 537 V2 — Independent ensembles (500 runs each)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=180)
    return fig


def write_report(comparison, theoretical, elapsed, antimony_path):
    summary = comparison.coverage_summary()
    lines = [
        "# V2 — Independent agreement with Tellurium",
        "", "**Developer:** Steve Lamola", "",
        "**Status:** RUN COMPLETED WITH REAL TELLURIUM (inspect plots and diagnostics)",
        "", "## Conditions", "",
        f"- Model: `{MODEL_FILENAME}` (three reactions: synthesis, conversion, degradation)",
        f"- Our runs: {N_OUR}; Tellurium runs: {N_TELLURIUM}",
        f"- T = {END_TIME}; common Δt = {GRID_SPACING}",
        f"- Independent random seeds: ours {OWN_SEED}, Tellurium {TELLURIUM_SEED}",
        f"- Explicit kinetic-law export: `{antimony_path.name}`",
        "- Both solvers generated stochastic reaction-time trajectories; both were sampled",
        "  using our zero-order-hold grid routine (never linear interpolation).",
        "- Mean ± 1.96×SE bands are **pointwise Monte Carlo uncertainty**, not the",
        "  trajectory's ±1 SD biological variability. Differences in the sample SD",
        f"  were assessed by {SD_BOOTSTRAP_REPLICATES} independent-run bootstrap replicates.",
        f"- Wall time: {elapsed:.1f} seconds on the executing computer.",
        "", "## Summary", "",
        "| Species | RMSE of means | RMSE of SD | Mean pointwise 95% coverage | SD pointwise 95% bootstrap coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for species, row in summary.items():
        lines.append(
            f"| {species} | {row['mean_rmse']:.3f} | {row['sd_rmse']:.3f} | "
            f"{100*row['mean_95pct_pointwise_coverage']:.1f}% | "
            f"{100*row['sd_95pct_bootstrap_coverage']:.1f}% |"
        )
    lines.extend([
        "", "## Independent analytical cross-check", "",
        "For this particular model, E[A] and E[B] can be derived exactly:",
        "", "- dE[A]/dt = 2 − 0.15 E[A]", "- dE[B]/dt = 0.15 E[A] − 0.08 E[B]",
        "- E[A](t) = (2/0.15)(1 − exp(−0.15t))",
        "- E[B](t) = 2[(1−exp(−0.08t))/0.08 − (exp(−0.15t)−exp(−0.08t))/(0.08−0.15)]",
        "", "## Interpretation", "",
        "Small differences are expected because the two programs use independent random streams.",
        "A nominal 95% pointwise interval will not cover the other estimate at EVERY",
        "grid time; neighboring times are correlated, so these coverage percentages",
        "are descriptive rather than a formal multiple-comparison hypothesis test.",
        "Review the plotted mean and SD time courses and their uncertainties before",
        "claiming quantitative agreement. An independent check of exact Antimony/SBML",
        "semantics, particularly second-order propensities and boundary species, remains",
        "important for broader models; this V2 model contains only zero/first-order reactions.",
        "", "## Deliverables", "",
        "- `output/v2_comparison.png`", "- `output/v2_grid_comparison.csv`",
        "- `output/v2_model_explicit.ant`", "",
    ])
    path = ROOT / "V2_VALIDATION_RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    print("\nBIOEN 537 — Milestone 3 CONSOLIDATED: V2 INDEPENDENT TELLURIUM COMPARISON")
    print("Developer: Steve Lamola")
    source = ROOT / "examples" / MODEL_FILENAME
    model = parse_model(source.read_text(encoding="utf-8"))
    out = ROOT / "output"
    out.mkdir(parents=True, exist_ok=True)
    antimony_path = save_antimony(model, out / "v2_model_explicit.ant")
    print("Antimony export:", antimony_path)
    try:
        import tellurium as te
    except ImportError as exc:
        print("\nNOT YET VALIDATED: Tellurium could not be imported in this Spyder interpreter.")
        print("Error:", exc)
        print("Run check_tellurium.py, then we can resolve the environment.")
        return
    print("Tellurium version:", getattr(te, "__version__", "unknown"))
    print(f"N = {N_OUR} our + {N_TELLURIUM} Tellurium, T = {END_TIME}, Δt = {GRID_SPACING}")
    started = time.perf_counter()
    print("\n1. Running our hand-coded Gillespie algorithm:")
    own = run_ensemble(model, END_TIME, N_OUR, GRID_SPACING,
                       seed=OWN_SEED, max_overlay_runs=0, progress=progress("ours"))
    print("\n2. Running INDEPENDENT Tellurium Gillespie simulations:")
    reference = run_tellurium_ensemble(
        model, END_TIME, N_TELLURIUM, GRID_SPACING,
        seed=TELLURIUM_SEED, progress=progress("Tellurium")
    )
    print("\n3. Comparing means and SDs, including SD bootstrap uncertainty:")
    comp = compare_ensembles(own, reference,
                             n_boot=SD_BOOTSTRAP_REPLICATES, bootstrap_seed=2028)
    exact = analytic_v2_mean(comp.grid_times)
    for species, diagnostics in comp.coverage_summary().items():
        print(f"  {species}: mean RMSE={diagnostics['mean_rmse']:.3f}; "
              f"SD RMSE={diagnostics['sd_rmse']:.3f}; "
              f"mean 95% pointwise coverage={100*diagnostics['mean_95pct_pointwise_coverage']:.1f}%; "
              f"SD 95% bootstrap coverage={100*diagnostics['sd_95pct_bootstrap_coverage']:.1f}%")
    mean_analytic_error = np.sqrt(np.mean((own.mean-exact)**2, axis=0))
    print("Our mean RMSE versus exact ODE expectation:",
          dict(zip(comp.species, np.round(mean_analytic_error, 3))))
    fig = plot_v2_comparison(comp, out / "v2_comparison.png", exact)
    csv_path = export_grid_comparison(comp, out / "v2_grid_comparison.csv", exact)
    elapsed = time.perf_counter() - started
    report_path = write_report(comp, exact, elapsed, antimony_path)
    print("\nV2 actual Tellurium runs completed; PLEASE INSPECT the figures and statistics.")
    print("Figure:", out / "v2_comparison.png")
    print("CSV:", csv_path)
    print("Report:", report_path)
    print(f"Wall time: {elapsed:.1f} s")
    plt.show()
    return comp


if __name__ == "__main__":
    main()

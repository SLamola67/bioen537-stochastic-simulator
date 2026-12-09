"""Validation V1–V5 behind the Streamlit interface.

All tests use the original mathematical modules. The deterministic checks are
reported as such; stochastic comparisons expose metrics, not arbitrary "PASS"
claims. Tellurium V2 is available only when the external library is installed.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ensemble import run_ensemble
from gillespie import simulate
from model_parser import parse_model
from web_services import EXAMPLES_DIR, figure_png


@dataclass(frozen=True)
class ValidationResult:
    title: str
    description: str
    metrics: dict[str, str]
    plot: bytes | None
    csv_data: bytes | None
    notes: str


def _model(filename: str):
    return parse_model((EXAMPLES_DIR / filename).read_text(encoding="utf-8"))


def _csv_bytes(header: list[str], rows: list[tuple] | list[list]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def run_v1(*, n_runs: int = 1000, seed: int = 2026) -> ValidationResult:
    """Stationary birth/death distribution: Poisson variance equals mean."""
    if n_runs < 2:
        raise ValueError("V1 requires at least two simulations")
    model = _model("v1_birth_death.txt")
    result = run_ensemble(model, 200.0, n_runs, 1.0, seed=seed, max_overlay_runs=0)
    final = result.final_counts[:, 0]
    mean = float(np.mean(final))
    variance = float(np.var(final, ddof=1))
    ratio = variance / mean if mean else float("nan")
    lam = model.rate_constants["k1"] / model.rate_constants["k2"]
    upper = max(int(final.max()), math.ceil(lam + 5 * math.sqrt(lam)))
    x = np.arange(upper + 1)
    expected = np.array([math.exp(-lam + int(k)*math.log(lam) - math.lgamma(int(k)+1)) for k in x])
    actual = np.bincount(final, minlength=len(x))[:len(x)] / n_runs
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x, actual, alpha=0.65, label="Simulated final counts")
    ax.plot(x, expected, "o-", markersize=3, label="Poisson theoretical probability")
    ax.set(xlabel="A molecules at T = 200", ylabel="Probability", title="V1 — Steady-state spread")
    ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    return ValidationResult(
        "V1 · Steady-state spread",
        "Independent final counts for a birth–death process should follow Poisson(20).",
        {"Runs": str(n_runs), "Theoretical mean and variance": f"{lam:.3f}",
         "Observed mean": f"{mean:.3f}", "Observed variance": f"{variance:.3f}",
         "Variance / mean": f"{ratio:.4f}"},
        figure_png(fig),
        _csv_bytes(["run", "A_final"], [(i+1, int(v)) for i, v in enumerate(final)]),
        "A finite ensemble does not produce an exact variance/mean ratio of 1; examine the size of sampling variation. "
        "This birth–death model is our documented provisional V1 benchmark because Sauro's handout does not specify its parameters."
    )


def run_v2(*, n_runs: int = 500, seed: int = 2026) -> ValidationResult:
    """Our solver versus actual Tellurium r.gillespie, not an emulated comparator."""
    try:
        import tellurium  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "V2 requires Tellurium in the Python environment running this webpage. "
            "Use the same Tellurium-enabled interpreter as Spyder, or install the optional validation dependencies."
        ) from exc
    from tellurium_comparison import run_tellurium_ensemble, compare_ensembles
    if n_runs < 2:
        raise ValueError("V2 requires at least two independent runs per engine")
    model = _model("v2_three_reactions.txt")
    ours = run_ensemble(model, 60.0, n_runs, 1.0, seed=seed, max_overlay_runs=0)
    theirs = run_tellurium_ensemble(model, 60.0, n_runs, 1.0, seed=seed+1)
    comparison = compare_ensembles(ours, theirs, n_boot=100)
    scores = comparison.coverage_summary()
    fig, axes = plt.subplots(2, len(model.species), figsize=(10, 6.3), sharex="col", squeeze=False)
    for i, name in enumerate(model.species):
        axes[0, i].plot(comparison.grid_times, ours.mean[:, i], label="Our solver", linewidth=1.8)
        axes[0, i].plot(comparison.grid_times, theirs.mean[:, i], label="Tellurium", linewidth=1.8)
        axes[0, i].set_title(f"{name}: ensemble mean")
        axes[1, i].plot(comparison.grid_times, ours.sd[:, i], label="Our solver")
        axes[1, i].plot(comparison.grid_times, theirs.sd[:, i], label="Tellurium")
        axes[1, i].set_title(f"{name}: sample SD"); axes[1, i].set_xlabel("Time")
        for ax in [axes[0, i], axes[1, i]]:
            ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("V2 — Independent Gillespie implementations"); fig.tight_layout()
    metrics = {"Runs per implementation": str(n_runs)}
    for name in model.species:
        metrics[f"{name}: mean RMSE"] = f"{scores[name]['mean_rmse']:.3f} molecules"
        metrics[f"{name}: SD RMSE"] = f"{scores[name]['sd_rmse']:.3f} molecules"
        metrics[f"{name}: mean interval coverage"] = f"{scores[name]['mean_95pct_pointwise_coverage']:.1%}"
    rows = []
    for j, t in enumerate(comparison.grid_times):
        for i, name in enumerate(model.species):
            rows.append((t, name, ours.mean[j, i], ours.sd[j, i], theirs.mean[j, i], theirs.sd[j, i],
                         comparison.combined_mean_se[j, i], comparison.mean_z[j, i]))
    return ValidationResult(
        "V2 · Agreement with Tellurium",
        "The same three-reaction model is simulated independently with our Gillespie engine and Tellurium.",
        metrics, figure_png(fig),
        _csv_bytes(["time", "species", "our_mean", "our_sd", "tellurium_mean", "tellurium_sd", "combined_mean_se", "mean_z"], rows),
        "Differences are assessed against Monte Carlo sampling noise. Individual trajectories need not match. "
        "Nearby grid time points are correlated; coverage summaries are descriptive, not a formal global hypothesis test."
    )


def run_v3(*, seed: int = 2026) -> ValidationResult:
    model = _model("v2_three_reactions.txt")
    first = simulate(model, 35.0, seed=seed)
    repeat = simulate(model, 35.0, seed=seed)
    distinct = simulate(model, 35.0, seed=seed+1)
    same = (np.array_equal(first.times, repeat.times) and np.array_equal(first.counts, repeat.counts))
    different = not (np.array_equal(first.times, distinct.times) and np.array_equal(first.counts, distinct.counts))
    if not same:
        raise AssertionError("V3 failed: identical seed produced different trajectories")
    if not different:
        raise AssertionError("V3 failed: different seeds produced identical trajectories")
    fig, ax = plt.subplots(figsize=(8, 4))
    for path, label, alpha in [(first,"seed",0.85),(distinct,"seed + 1",0.65)]:
        ax.step(np.append(path.times, path.end_time),
                np.append(path.counts[:, 0], path.counts[-1, 0]),
                where="post", label=label, alpha=alpha)
    ax.set(xlabel="Time", ylabel="Molecules of A", title="V3 — Reproducible and distinct seeds")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    return ValidationResult("V3 · Seed reproducibility",
                            "Repeat a stochastic trajectory with the same seed and a different seed.",
                            {"Same-seed equality": "EXACT", "Different-seed trajectories": "DIFFERENT", "Seed": str(seed)},
                            figure_png(fig), None,
                            "With the same model, generator, and software version, a fixed seed reproduces the exact event trajectory.")


def run_v4(*, n_runs: int = 500, seed: int = 4343) -> ValidationResult:
    """No-op fixed-time events should not alter the stochastic law."""
    if n_runs < 2:
        raise ValueError("V4 requires at least two runs per condition")
    source = (EXAMPLES_DIR / "birth_death.txt").read_text(encoding="utf-8")
    base_model = parse_model(source)
    k_name = base_model.reactions[0].rate_name
    event_text = source + "\n" + "\n".join(f"at time > {i}: {k_name} = {k_name}" for i in range(1, 61))
    altered_model = parse_model(event_text)
    normal = run_ensemble(base_model, 60.0, n_runs, 1.0, seed=seed, max_overlay_runs=0)
    noops = run_ensemble(altered_model, 60.0, n_runs, 1.0, seed=seed+1, max_overlay_runs=0)
    diff = noops.mean[:, 0] - normal.mean[:, 0]
    se = np.sqrt((normal.sd[:, 0]**2 + noops.sd[:, 0]**2) / n_runs)
    coverage = float(np.mean(np.abs(diff[se > 0] / se[se > 0]) <= 1.96)) if np.any(se > 0) else 1.0
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, a, b, label in [(axes[0], normal.mean[:,0], noops.mean[:,0], "Mean of A"),
                            (axes[1], normal.sd[:,0], noops.sd[:,0], "SD of A")]:
        ax.plot(normal.grid_times, a, label="No events")
        ax.plot(normal.grid_times, b, label="Null events every time unit")
        ax.set_ylabel(label); ax.legend(); ax.grid(alpha=.2)
    axes[1].set_xlabel("Time"); axes[0].set_title("V4 — No-op events do not alter stochastic statistics")
    fig.tight_layout()
    rows = list(zip(normal.grid_times, normal.mean[:,0], noops.mean[:,0], normal.sd[:,0], noops.sd[:,0]))
    return ValidationResult("V4 · Null events",
                            "Independent ensembles with and without one no-op event per time unit.",
                            {"Runs per condition": str(n_runs), "Final mean (no events)": f"{normal.mean[-1,0]:.3f}",
                             "Final mean (null events)": f"{noops.mean[-1,0]:.3f}",
                             "Pointwise mean interval coverage": f"{coverage:.1%}"},
                            figure_png(fig),
                            _csv_bytes(["time", "baseline_mean", "no_op_mean", "baseline_sd", "no_op_sd"], rows),
                            "This is a distributional comparison: the seeded trajectories do not have to match exactly."
                            )


def run_v5(*, n_runs: int = 1000, seed: int = 31415) -> ValidationResult:
    if n_runs < 2:
        raise ValueError("V5 requires at least two simulations")
    model = _model("v5_reset_birth_death.txt")
    result = run_ensemble(model, 60.0, n_runs, 1.0, seed=seed, max_overlay_runs=0)
    t = result.grid_times
    analytical = np.where(t < 20, 20 - 10 * np.exp(-0.1*t), 20 * (1 - np.exp(-0.1*np.maximum(t-20,0))))
    reset_index = int(np.argmin(np.abs(t-20)))
    zero_at_reset = bool(np.all(result.samples[:, reset_index, 0] == 0))
    if not zero_at_reset:
        raise AssertionError("V5 failed: one or more simulations did not reset A at t=20")
    diff = result.mean[:, 0] - analytical
    rmse = float(np.sqrt(np.mean(diff[reset_index:]**2)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, analytical, "--", label="Restarted ODE expectation")
    ax.plot(t, result.mean[:,0], label="Stochastic ensemble mean")
    ax.axvline(20, linestyle=":", color="darkred", label="Reset at t=20")
    ax.set(xlabel="Time", ylabel="A molecules", title="V5 — Reset event correctness")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    return ValidationResult(
        "V5 · Reset event correctness",
        "The mean of a birth–death system after resetting A to zero at t=20 should follow the restarted ODE.",
        {"Runs": str(n_runs), "All trajectories A(20)=0": "YES", "Post-reset mean RMSE": f"{rmse:.3f} molecules",
         "Final simulated mean": f"{result.mean[-1,0]:.3f}", "Final expected mean": f"{analytical[-1]:.3f}"},
        figure_png(fig),
        _csv_bytes(["time", "theoretical_mean", "simulated_mean", "sample_sd"],
                   list(zip(t, analytical, result.mean[:,0], result.sd[:,0]))),
        "Exact reset timing is a deterministic check; the post-event mean comparison has Monte Carlo sampling variation."
    )


VALIDATION_OPTIONS = {
    "V1 — Steady-state Poisson spread": run_v1,
    "V2 — Independent Tellurium comparison": run_v2,
    "V3 — Random seed reproducibility": run_v3,
    "V4 — Null-event intervention": run_v4,
    "V5 — Timed reset and ODE recovery": run_v5,
}

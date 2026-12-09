"""Run the assignment's V1 steady-state-spread benchmark (F5 in Spyder).

IMPORTANT: the handout does not specify the V1 reaction model; our simple
birth-death model is therefore a documented, provisional choice.
"""
from pathlib import Path
import csv
import math
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from model_parser import parse_model
from ensemble import run_ensemble, save_ensemble_csv


N_RUNS = 1000
END_TIME = 200
GRID_SPACING = 1.0
SEED = 2026


def main():
    source = ROOT / "examples" / "v1_birth_death.txt"
    model = parse_model(source.read_text(encoding="utf-8"))
    print("\nBIOEN 537 — V1 steady-state Poisson validation")
    print(f"Model: {source.name}; runs={N_RUNS}; end_time={END_TIME}; seed={SEED}")
    print("Running 1,000 independent simulations; the console reports progress...")

    def show_progress(finished, total):
        if finished % 100 == 0 or finished == total:
            print(f"  {finished}/{total} runs complete")

    result = run_ensemble(model, end_time=END_TIME, n_runs=N_RUNS,
                          grid_spacing=GRID_SPACING, seed=SEED,
                          max_overlay_runs=0, progress=show_progress)
    final = result.final_counts[:, model.species.index("A")]
    measured_mean = float(np.mean(final))
    measured_variance = float(np.var(final, ddof=1))
    measured_sd = math.sqrt(measured_variance)
    predicted_mean = model.rate_constants["k1"] / model.rate_constants["k2"]
    ratio = measured_variance / measured_mean if measured_mean else float("nan")

    print(f"  Predicted steady-state mean = variance = {predicted_mean:.3f}")
    print(f"  Sample mean     = {measured_mean:.3f}")
    print(f"  Sample variance = {measured_variance:.3f}")
    print(f"  Sample SD       = {measured_sd:.3f}")
    print(f"  Variance / mean = {ratio:.4f} (target approximately 1)")
    print("  Sampling variation is expected; an exact variance/mean ratio of 1 is NOT required.")

    out = ROOT / "output"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "v1_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for name, value in [
            ("n_runs", N_RUNS), ("end_time", END_TIME), ("seed", SEED),
            ("theoretical_steady_mean", predicted_mean),
            ("theoretical_steady_variance", predicted_mean),
            ("observed_mean", measured_mean), ("observed_variance", measured_variance),
            ("observed_sd", measured_sd), ("variance_to_mean_ratio", ratio),
        ]:
            writer.writerow([name, value])
    with (out / "v1_final_counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "A_final"])
        writer.writerows((i, int(a)) for i, a in enumerate(final, start=1))
    save_ensemble_csv(result, out / "v1_ensemble_summary.csv")

    # A Poisson model has known probabilities. Use math.lgamma to avoid SciPy dependency.
    upper = max(int(np.max(final)), math.ceil(predicted_mean + 5 * math.sqrt(predicted_mean)))
    x = np.arange(0, upper + 1, dtype=int)
    theoretical_p = np.array([math.exp(-predicted_mean + z * math.log(predicted_mean)
                                       - math.lgamma(z + 1)) for z in x])
    observed_p = np.bincount(final, minlength=len(x)) / N_RUNS
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x, observed_p[:len(x)], color="steelblue", alpha=0.70,
           label="1,000 simulated final counts")
    ax.plot(x, theoretical_p, "o-", markersize=3, linewidth=1.6,
            color="darkorange", label="Theoretical Poisson(20)")
    ax.set(xlabel="Molecules of A at T = 200", ylabel="Probability",
           title=f"V1 steady-state spread: mean={measured_mean:.2f}, "
                 f"variance={measured_variance:.2f}, variance/mean={ratio:.3f}")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "v1_histogram.png", dpi=160)

    fig2, ax2 = plt.subplots(figsize=(9, 4.4))
    times = result.grid_times
    analytical = predicted_mean * (1 - np.exp(-model.rate_constants["k2"] * times))
    ax2.step(times, result.mean[:, 0], where="post", linewidth=1.5,
             label="Simulated ensemble mean (N=1,000)")
    ax2.plot(times, analytical, "--", linewidth=2, label="Analytical E[A(t)]")
    ax2.fill_between(times, result.mean[:, 0] - result.sd[:, 0],
                     result.mean[:, 0] + result.sd[:, 0], step="post", alpha=0.16,
                     label="±1 SD across trajectories")
    ax2.set(xlabel="Time", ylabel="Molecule count",
            title="V1 mean time course vs. birth-death analytical expectation")
    ax2.legend()
    ax2.grid(alpha=0.2)
    fig2.tight_layout()
    fig2.savefig(out / "v1_mean_timecourse.png", dpi=160)

    print("Saved V1 figures and CSVs to:", out)
    plt.show()


if __name__ == "__main__":
    main()

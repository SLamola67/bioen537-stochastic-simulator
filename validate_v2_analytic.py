"""Independent analytical mean check (NOT Tellurium V2 itself).

Run in Spyder with F5. Works without Tellurium, checking that the mean
trajectory of our 3-reaction model agrees with an exact ODE solution.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from model_parser import parse_model
from ensemble import run_ensemble, save_ensemble_csv
from tellurium_comparison import analytic_v2_mean

MODEL = "v2_three_reactions.txt"
N_RUNS = 500
T = 60
DT = 1.0
SEED = 2026


def main():
    print("\nAnalytical check of 3-reaction model (not V2 Tellurium comparison)")
    model = parse_model((ROOT / "examples" / MODEL).read_text(encoding="utf-8"))
    ensemble = run_ensemble(model, T, N_RUNS, DT, seed=SEED, max_overlay_runs=0,
                            progress=lambda i, total: print(f"  {i}/{total}") if i % 100 == 0 else None)
    expected = analytic_v2_mean(ensemble.grid_times)
    rmse = np.sqrt(np.mean((ensemble.mean-expected)**2, axis=0))
    print("RMSE (simulated ensemble mean vs exact expected mean):", dict(zip(model.species, rmse)))
    fig, axes = plt.subplots(1, len(model.species), figsize=(10, 4), squeeze=False)
    for j, name in enumerate(model.species):
        ax = axes[0, j]
        ax.plot(ensemble.grid_times, ensemble.mean[:, j], label=f"Simulated mean of {name}")
        ax.fill_between(ensemble.grid_times, ensemble.mean[:, j]-1.96*ensemble.sd[:, j]/np.sqrt(N_RUNS),
                        ensemble.mean[:, j]+1.96*ensemble.sd[:, j]/np.sqrt(N_RUNS), alpha=.18)
        ax.plot(ensemble.grid_times, expected[:, j], "k--", label="Analytical mean")
        ax.set(xlabel="Time", ylabel="Molecule count", title=f"{name} — exact vs simulated mean")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("BIOEN 537 — Analytical cross-check (NOT Tellurium V2)")
    fig.tight_layout()
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    img = out / "v2_analytical_crosscheck.png"
    fig.savefig(img, dpi=160)
    save_ensemble_csv(ensemble, out / "v2_ours_ensemble.csv")
    print("Saved:", img)
    plt.show()


if __name__ == "__main__":
    main()

"""Milestone 2: generic ensemble demo, runs with F5 in Spyder.

Change MODEL_FILENAME to a different example without modifying any engine code.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from model_parser import parse_model
from ensemble import run_ensemble, save_ensemble_csv
from plotting import plot_ensemble

# Demonstration settings (change freely):
MODEL_FILENAME = "birth_death.txt"  # or "sauro_six_reactions.txt"
END_TIME = 40
N_RUNS = 100
GRID_SPACING = 0.5
SEED = 42
OVERLAY_COUNT = 5
# None = every species. Example: ("A", "C") for Sauro's model.
SELECTED_SPECIES = None


def main():
    print("\nBIOEN 537 — Milestone 2: ENSEMBLE simulation")
    print("Developer: Steve Lamola")
    source = ROOT / "examples" / MODEL_FILENAME
    model = parse_model(source.read_text(encoding="utf-8"))
    selected_species = model.species if SELECTED_SPECIES is None else SELECTED_SPECIES
    print("Model:", source.name)
    print("Species:", model.species)
    print(f"Runs: {N_RUNS}; T: {END_TIME}; grid spacing: {GRID_SPACING}; seed: {SEED}")
    result = run_ensemble(model, end_time=END_TIME, n_runs=N_RUNS,
                          grid_spacing=GRID_SPACING, seed=SEED,
                          max_overlay_runs=OVERLAY_COUNT)
    print("Final common grid time:", result.grid_times[-1])
    print("Final-time mean molecule counts:",
          dict(zip(result.species, result.final_counts.mean(axis=0).round(3))))
    print("Final-time sample SDs:",
          dict(zip(result.species, result.final_counts.std(axis=0, ddof=1).round(3)))
          if N_RUNS > 1 else "Undefined for N=1")
    out = ROOT / "output"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = save_ensemble_csv(result, out / "ensemble_summary.csv")
    fig, _ = plot_ensemble(result, selected_species, overlay_count=OVERLAY_COUNT)
    png_path = out / "ensemble_mean_sd.png"
    fig.savefig(png_path, dpi=160)
    print("Ensemble CSV saved:", csv_path)
    print("Ensemble plot saved:", png_path)
    plt.show()


if __name__ == "__main__":
    main()

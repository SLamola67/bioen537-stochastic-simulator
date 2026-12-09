"""Milestone 2: model-independent SINGLE-RUN demonstration. Run with F5 in Spyder.

To use another valid model, change MODEL_FILENAME below. The parser and engine
are generic, and neither contains any hard-coded birth-death assumptions.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from model_parser import parse_model
from gillespie import simulate, save_trajectory_csv
from plotting import plot_trajectory

# User-adjustable demonstration settings (not simulator restrictions):
MODEL_FILENAME = "birth_death.txt"  # Try "sauro_six_reactions.txt"
END_TIME = 40
SEED = 42


def main():
    print("\nBIOEN 537 — Single trajectory demonstration")
    print("Developer: Steve Lamola")
    model_path = ROOT / "examples" / MODEL_FILENAME
    model_text = model_path.read_text(encoding="utf-8")
    model = parse_model(model_text)
    print("Model:", model_path.name)
    print("Species:", model.species)
    print("Initial counts:", model.initial_counts.tolist())
    print("Reaction names:", [r.name for r in model.reactions])
    print("Initial propensities:", model.propensities().tolist())
    print("Reaction change vectors:\n", model.changes)

    trajectory = simulate(model, end_time=END_TIME, seed=SEED)
    print(f"Completed {len(trajectory.fired_reactions)} firings using seed={SEED}")
    print("Final counts:", dict(zip(model.species, map(int, trajectory.counts[-1]))))

    out = ROOT / "output"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = save_trajectory_csv(trajectory, out / "single_run.csv")
    fig, _ = plot_trajectory(trajectory)
    png_path = out / "single_run.png"
    fig.savefig(png_path, dpi=160)
    print("CSV saved:", csv_path)
    print("Figure saved:", png_path)
    plt.show()


if __name__ == "__main__":
    main()

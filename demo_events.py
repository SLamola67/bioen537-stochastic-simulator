"""Spyder F5: illustrate both graduate event types, with a trajectory plot and event log."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from model_parser import parse_model
from gillespie import simulate, save_trajectory_csv
from plotting import plot_trajectory


def main():
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    for filename, t_end in [('v5_reset_birth_death.txt', 40), ('state_threshold.txt', 35)]:
        model = parse_model((ROOT / 'examples' / filename).read_text())
        result = simulate(model, t_end, seed=42)
        print('\nModel:', filename, '\nReactions:', len(result.fired_reactions))
        print('Event firings:', len(result.event_firings))
        for e in result.event_firings:
            print(f'  t={e.time:.5g}: {e.name} (line {e.line}) '
                  f'{e.target}: {e.previous_value} -> {e.new_value}')
        print('Original model rate constants still unchanged:', model.rate_constants)
        stem = filename.removesuffix('.txt')
        path = save_trajectory_csv(result, out / f'{stem}_single_run.csv')
        fig, ax = plot_trajectory(result)
        for e in result.event_firings:
            ax.axvline(e.time, color='tab:red', linestyle='--', alpha=.7)
        ax.set_title(f'Event-enabled Gillespie: {filename}')
        fig.savefig(out / f'{stem}_single_run.png', dpi=160)
        print('CSV:', path)
    plt.show()


if __name__ == '__main__':
    main()

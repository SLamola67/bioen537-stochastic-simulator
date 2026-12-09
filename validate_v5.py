"""BIOEN 537 V5: reset A at t=20, compare post-event mean with restarted ODE."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from ensemble import run_ensemble
from model_parser import parse_model

T = 60.0
DELTA = 1.0
N = 1000
SEED = 31415


def theoretical_mean(t):
    """Birth rate 2, death rate .1, initial A=10, exact reset A(20)=0."""
    t = np.asarray(t, dtype=float)
    return np.where(t < 20, 20 - 10*np.exp(-0.1*t),
                    20*(1-np.exp(-0.1*np.maximum(t-20,0))))


def main():
    out = ROOT / 'output'
    out.mkdir(parents=True, exist_ok=True)
    model = parse_model((ROOT / 'examples' / 'v5_reset_birth_death.txt').read_text())
    result = run_ensemble(model, T, N, DELTA, seed=SEED, max_overlay_runs=0)
    grid = result.grid_times
    exact = theoretical_mean(grid)
    reset_idx = int(np.flatnonzero(np.isclose(grid, 20.0))[0])
    assert np.all(result.samples[:, reset_idx, 0] == 0), 'Reset at t=20 failed'
    discrepancy = result.mean[:, 0] - exact
    rmse = float(np.sqrt(np.mean(discrepancy[reset_idx:]**2)))
    z = np.divide(discrepancy, result.sd[:, 0]/np.sqrt(N),
                  out=np.zeros(len(grid)), where=result.sd[:,0] > 0)
    print('BIOEN 537 V5 — Exact reset and post-event ODE expectation')
    print('Runs:', N, 'Model:', 'birth rate 2, degradation .1, A0=10')
    print('Reset A at t=20: all', N, 'trajectories A(20) = 0')
    print('Post-event mean RMSE vs restarted ODE:', round(rmse, 4))
    print('Final theoretical mean:', round(exact[-1], 4))
    print('Final observed mean:  ', round(result.mean[-1, 0], 4))
    print('Final mean z statistic:', round(float(z[-1]), 3))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(grid, exact, linestyle='--', color='black', label='Exact ODE mean')
    ax.plot(grid, result.mean[:, 0], color='tab:blue', label='Gillespie ensemble mean')
    se = result.sd[:,0] / np.sqrt(N)
    ax.fill_between(grid, result.mean[:,0]-1.96*se, result.mean[:,0]+1.96*se,
                    color='tab:blue', alpha=.17, label='Pointwise ±1.96 Monte Carlo SE')
    ax.axvline(20, color='tab:red', linestyle=':', label='Reset at t=20')
    ax.set(xlabel='Time', ylabel='A molecules',
           title='V5: Fixed-time reset followed by birth–death relaxation')
    ax.legend(fontsize=9)
    ax.grid(alpha=.22)
    fig.tight_layout()
    figure = out / 'v5_reset_validation.png'
    fig.savefig(figure, dpi=160)
    with (out / 'v5_reset_validation.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'theoretical_mean', 'observed_mean', 'sample_sd', 'mean_se'])
        writer.writerows(zip(grid, exact, result.mean[:,0], result.sd[:,0], se))
    report = ROOT / 'V5_VALIDATION_RESULTS.md'
    report.write_text(
        '# V5: Event correctness\n\n'
        '**Developer:** Steve Lamola  \n'
        f'**Status:** Completed in our custom simulator; N={N}, seed={SEED}.\n\n'
        'Model: synthesis 2, degradation .1*A, initial A=10, fixed-time reset A=0 at t=20.\n\n'
        'For t≥20, expected A(t)=20×[1−exp(−0.1×(t−20))], the deterministic '
        'equation restarted from zero. The stochastic sample mean should approach '
        'that trajectory, subject to Monte Carlo error.\n\n'
        f'- All {N} trajectories have A(20)=0 on the right-continuous time grid.\n'
        f'- Post-event mean curve RMSE: {rmse:.4f} molecules.\n'
        f'- Observed final mean: {result.mean[-1,0]:.4f}; exact final mean: {exact[-1]:.4f}.\n'
        f'- Final mean standardized deviation: z={z[-1]:.3f}.\n\n'
        'See `output/v5_reset_validation.png` and CSV. This validates our '
        'event-enabled engine against the known birth–death mean; comparison '
        'of exported SBML in Tellurium requires a separate local check.\n',
        encoding='utf-8',
    )
    print('Figure:', figure)
    print('Report:', report)
    plt.show()
    return result


if __name__ == '__main__':
    main()

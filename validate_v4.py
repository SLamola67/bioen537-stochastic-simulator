"""BIOEN 537 V4: no-op events every 1 time unit should not distort stochastic laws."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from ensemble import run_ensemble
from model_parser import parse_model

T = 60.0
DELTA = 1.0
N = 500  # Each of two independent ensembles


def main():
    out = ROOT / 'output'
    out.mkdir(parents=True, exist_ok=True)
    base_source = (ROOT / 'examples' / 'birth_death.txt').read_text(encoding='utf-8')
    # The Milestone 1 birth_death.txt rates are k1/k2; use a generic symbol
    # from its parsed model, rather than assuming the rate names.
    base_model = parse_model(base_source)
    rate_name = base_model.reactions[0].rate_name
    augmented_text = base_source + '\n' + '\n'.join(
        f'at time > {i}: {rate_name} = {rate_name}' for i in range(1, int(T)+1)
    ) + '\n'
    event_model = parse_model(augmented_text)
    (out / 'v4_null_events_model.txt').write_text(augmented_text, encoding='utf-8')
    print('BIOEN 537 V4 — Null events do not change the stochastic distribution')
    print('N:', N, 'per ensemble; T:', T, 'Δt:', DELTA)
    print('Null events:', len(event_model.events))
    print('Running baseline...')
    base = run_ensemble(base_model, T, N, DELTA, seed=4343, max_overlay_runs=0)
    print('Running one no-op fixed-time event per time unit...')
    altered = run_ensemble(event_model, T, N, DELTA, seed=5454, max_overlay_runs=0)
    difference = altered.mean[:, 0] - base.mean[:, 0]
    combined_se = np.sqrt((base.sd[:, 0]**2 + altered.sd[:, 0]**2) / N)
    z = np.divide(difference, combined_se, out=np.zeros_like(difference),
                  where=combined_se > 0)
    valid = combined_se > 0
    coverage = float(np.mean(np.abs(z[valid]) < 1.96)) if np.any(valid) else 1.0
    diff_sd = altered.sd[:, 0] - base.sd[:, 0]
    mean_rmse = float(np.sqrt(np.mean(difference**2)))
    sd_rmse = float(np.sqrt(np.mean(diff_sd**2)))
    print('Final means:', base.mean[-1, 0], altered.mean[-1, 0])
    print('Final SDs: ', base.sd[-1, 0], altered.sd[-1, 0])
    print('Mean RMSE:', mean_rmse, 'SD RMSE:', sd_rmse)
    print('Fraction of time points with |mean difference| < 1.96 combined SE:', coverage)
    print('These metrics are descriptive; examine curves and MC uncertainty.')

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    time = base.grid_times
    axes[0].plot(time, base.mean[:, 0], label='No events', color='tab:blue')
    axes[0].plot(time, altered.mean[:, 0], label='Null events every 1.0', color='tab:orange')
    axes[0].set_ylabel('Ensemble mean A')
    axes[0].set_title('V4: 500 runs per condition — no-op events vs baseline')
    axes[0].legend()
    axes[0].grid(alpha=.25)
    axes[1].plot(time, base.sd[:, 0], label='No events', color='tab:blue')
    axes[1].plot(time, altered.sd[:, 0], label='Null events', color='tab:orange')
    axes[1].set(xlabel='Time', ylabel='Sample SD of A')
    axes[1].legend()
    axes[1].grid(alpha=.25)
    fig.tight_layout()
    png = out / 'v4_null_event_validation.png'
    fig.savefig(png, dpi=160)
    with (out / 'v4_null_event_validation.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'mean_no_events', 'mean_null_events',
                         'sd_no_events', 'sd_null_events', 'difference_in_means', 'combined_se'])
        for j, t in enumerate(time):
            writer.writerow([t, base.mean[j,0], altered.mean[j,0], base.sd[j,0], altered.sd[j,0],
                             difference[j], combined_se[j]])
    report = ROOT / 'V4_VALIDATION_RESULTS.md'
    report.write_text(
        '# V4: Null-event validation\n\n'
        '**Developer:** Steve Lamola  \n'
        f'**Status:** Completed in our custom simulator; N={N} per condition.\n\n'
        f'No-op events inserted at t=1,2,...,{int(T)}; the parameter retains its value. '
        'By the exponential memoryless property, these events must not change the '
        'stochastic distribution. They can change individual seeded trajectories.\n\n'
        f'- Final mean without events: {base.mean[-1,0]:.4f}; with events: {altered.mean[-1,0]:.4f}\n'
        f'- Final SD without events: {base.sd[-1,0]:.4f}; with events: {altered.sd[-1,0]:.4f}\n'
        f'- Mean curve RMSE: {mean_rmse:.4f} molecules\n'
        f'- SD curve RMSE: {sd_rmse:.4f} molecules\n'
        f'- Fraction of time-grid means within pointwise ±1.96 combined SE: {coverage:.1%}\n\n'
        'These are independent ensembles; agreement is statistical, not identical paths. '
        'Inspect `output/v4_null_event_validation.png` and CSV for the comparison.\n',
        encoding='utf-8',
    )
    print('Figure:', png)
    print('Report:', report)
    plt.show()
    return base, altered


if __name__ == '__main__':
    main()

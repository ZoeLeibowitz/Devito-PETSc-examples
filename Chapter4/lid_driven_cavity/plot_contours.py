# Stream function and vorticity contours of the lid driven cavity, at the contour values
# of Ghia et al. (1982), Table III

# python plot_contours.py

from pathlib import Path

import numpy as np
from matplotlib import pyplot

HERE = Path(__file__).parent
CASES = [(100, 65), (400, 65), (1000, 97)]

# Vorticity contour levels, from Ghia Table III (contour numbers 0, ±1, ..., ±4, 5, 6)
vort_levels = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
vort_fmt = {-3.0: '-4', -2.0: '-3', -1.0: '-2', -0.5: '-1', 0.0: '0',
            0.5: '+1', 1.0: '2', 2.0: '3', 3.0: '+4', 4.0: '5', 5.0: '6'}

# Stream function contour levels, from Ghia Table III (must be increasing)
psi_levels = sorted([-0.1175, -0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03,
                     -0.01, -1e-4, -1e-5, -1e-7, -1e-10,
                     1e-8, 1e-7, 1e-6, 1e-5, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 1.5e-3, 3e-3])

for re_val, n in CASES:
    d = np.load(HERE / 'results' / f're{re_val}_{n}.npz')
    x, y = d['x'], d['y']
    psi_data = d['psi'].T
    vort_data = -d['omega'].T  # negated to match Ghia sign convention

    fig, (ax_psi, ax_vort) = pyplot.subplots(1, 2, figsize=(7, 3.5))

    ax_psi.contour(x, y, psi_data, levels=psi_levels, colors='k', linewidths=0.6)
    ax_psi.set_title('Stream function')

    cs_vort = ax_vort.contour(x, y, vort_data, levels=vort_levels, colors='k', linewidths=0.6)
    ax_vort.clabel(cs_vort, inline=True, fontsize=11, fmt=vort_fmt)
    ax_vort.set_title('Vorticity')

    for ax in (ax_psi, ax_vort):
        ax.set_aspect('equal')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([]); ax.set_yticks([])

    pyplot.tight_layout()
    out = HERE / f'contours_re{re_val}.png'
    pyplot.savefig(out, dpi=200, bbox_inches='tight')
    pyplot.close(fig)
    print(f'Saved {out}')

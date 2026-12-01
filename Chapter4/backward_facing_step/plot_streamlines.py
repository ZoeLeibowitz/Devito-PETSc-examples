# Streamlines of the backward facing step, as in Figure 10 of Kim & Moin (1985)
# python plot_streamlines.py


import glob
import json

import matplotlib.pyplot as plt
import numpy as np

# The grid and time step of the runs to plot
GRID = '101x101'
DT = '0.0075'

for name in sorted(glob.glob(f'results/re*_{GRID}_dt{DT}.json')):
    with open(name) as f:
        info = json.load(f)
    if info['residual'] > info['tol']:
        print(f"{name} not plotted, residual {info['residual']:.1e}")
        continue

    d = np.load(name.replace('.json', '.npz'))
    psi = d['psi']
    h = d['y'][-1]/2

    # psi = 0 on the bottom wall and the step face, and psi = q, the flow rate, on the
    # top wall. It is negative in the main bubble and above q in the upper bubble. Each
    # region has its own levels, since psi varies much less in the bubbles
    q = psi[0, -1]
    levels = np.concatenate([np.linspace(psi.min(), 0., 8)[1:-1],
                             np.linspace(0., q, 10)])
    if psi.max() > q*(1 + 1e-6):
        levels = np.concatenate([levels, np.linspace(q, psi.max(), 6)[1:-1]])

    # The channel is stretched in y, so that the bubbles can be seen
    plt.figure(figsize=(7, 1.8))
    plt.contour(d['x']/h, d['y']/h, psi.T, levels=levels, colors='k',
                linewidths=0.6, linestyles='solid')
    plt.xlabel(r'$x/h$')
    plt.ylabel(r'$y/h$')
    plt.tight_layout()
    plt.savefig(f"streamlines_re{info['re']}.png", dpi=200)
    plt.close()
    print(f"Re = {info['re']}: psi from {psi.min():.5f} to {psi.max():.5f}, q = {q:.5f}")

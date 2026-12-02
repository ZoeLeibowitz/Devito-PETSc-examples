# Centreline velocities against Ghia et al. (1982) and Marchi et al. (2009)
# python plot_centrelines.py RE N [RE N ...]
# e.g python plot_centrelines.py 100 65

# ... python plot_centrelines.py 100 65 400 65 1000 97

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple

from benchmarks import k_marchi, u_ghia, u_marchi, v_ghia, v_marchi, x_ghia, y_ghia

args = sys.argv[1:]
cases = list(zip(map(int, args[::2]), map(int, args[1::2])))

# One colour per Re for the line and both sets of reference markers, so the marker
# shape gives the source
styles = {100: dict(linestyle=(0, (1, 1)), linewidth=2, color='C0'),
          400: dict(linestyle='--', color='C1'),
          1000: dict(linestyle='-', color='C2')}

for name in ('u', 'v'):
    plt.figure(figsize=(6, 5))
    for re_val, n in cases:
        d = np.load(f'results/re{re_val}_{n}.npz')
        mid = (n - 1)//2
        # Staggered values on the centrelines, u at (0.5, y_j + h/2) and v at
        # (x_i + h/2, 0.5) for the n - 1 points inside the cavity, with the wall values
        # (u = 0 at the bottom and 1 at the lid, v = 0 at both walls) at the ends
        s = np.concatenate([[0.], (np.arange(n - 1) + 0.5)/(n - 1), [1.]])
        u_line = np.concatenate([[0.], d['u_stag'][mid, :n-1], [1.]])
        v_line = np.concatenate([[0.], d['v_stag'][:n-1, mid], [0.]])
        c = styles[re_val]['color']
        if name == 'u':
            plt.plot(u_line, s, **styles[re_val],
                     label=rf'$\mathrm{{Re}} = {re_val}$, ${n} \times {n}$')
            plt.plot(u_ghia[re_val], y_ghia, 'o', fillstyle='none', color=c)
            if re_val in u_marchi:
                plt.plot(u_marchi[re_val], k_marchi, 'x', color=c)
        else:
            plt.plot(s, v_line, **styles[re_val],
                     label=rf'$\mathrm{{Re}} = {re_val}$, ${n} \times {n}$')
            plt.plot(x_ghia, v_ghia[re_val], 'o', fillstyle='none', color=c)
            if re_val in v_marchi:
                plt.plot(k_marchi, v_marchi[re_val], 'x', color=c)
    # Each reference entry shows its marker in every Re colour
    ghia = tuple(plt.plot([], [], 'o', fillstyle='none', color=styles[r]['color'])[0]
                 for r, _ in cases)
    marchi = tuple(plt.plot([], [], 'x', color=styles[r]['color'])[0]
                   for r, _ in cases)
    handles, labels = plt.gca().get_legend_handles_labels()
    handles += [ghia, marchi]
    labels += [r'Ghia et al. (1982), $129 \times 129$',
               r'Marchi et al. (2009), $1024 \times 1024$']
    if name == 'u':
        plt.xlabel(r'$u(0.5, y)$')
        plt.ylabel(r'$y$')
    else:
        plt.xlabel(r'$x$')
        plt.ylabel(r'$v(x, 0.5)$')
    plt.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)})
    plt.tight_layout()
    plt.savefig(f'centreline_{name}.png', dpi=200)
    plt.close()

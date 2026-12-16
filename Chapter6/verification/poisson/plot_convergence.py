"""
Convergence of the 3D Poisson problem on every number of processes, overlaid,
from the results/poisson_3d_P<P>.json files of run_verification.sh

Usage: python3 plot_convergence.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
runs = {}
for path in glob.glob(os.path.join(HERE, 'results', 'poisson_3d_P*.json')):
    r = json.load(open(path))
    runs[r['nprocs']] = r
serial = runs[1]
h = np.array(serial['h'])

# Errors against the exact solution, serial as a line, parallel as markers
plt.figure(figsize=(6, 5))
order = serial['slope']
plt.loglog(h, serial['infinity_norms'], 'o-', color='orange',
           label=rf'Serial, observed order $\hat{{q}} = {order:.3f}$')
# Hollow markers of increasing size, so that all of them show where they
# coincide
for P, marker, colour, size in zip(sorted(p for p in runs if p > 1),
                                   ['s', '^', 'D'], ['C0', 'C2', 'C3'],
                                   [9, 12, 15]):
    plt.loglog(runs[P]['h'], runs[P]['infinity_norms'], marker, color=colour,
               markersize=size, markerfacecolor='none', linestyle='none',
               label=f'{P} processes')
_, intercept = np.polyfit(np.log(h), np.log(serial['infinity_norms']), 1)
plt.loglog(h, np.exp(intercept) * h**2, 'k--',
           label='Reference line of slope 2')
plt.xlabel(r'Grid spacing $h$')
plt.ylabel(r'$\|e\|_\infty$')
# One marker size in the legend, so that its entries do not overlap
legend = plt.legend(loc='upper left')
for handle in legend.legend_handles:
    handle.set_markersize(8)
plt.tight_layout()
plt.savefig(os.path.join(HERE, 'poisson_3d_mpi.png'), dpi=200)

# The same iterations on every number of processes
for P in runs:
    assert runs[P]['iterations'] == serial['iterations'], P

# LaTeX rows: n, then the iterations on each number of processes
procs = sorted(runs)
print('% n & ' + ' & '.join(
    f"P = {P} ({'x'.join(map(str, runs[P]['topology']))})" for P in procs))
for i, n in enumerate(serial['n']):
    iters = [str(runs[P]['iterations'][i]) for P in procs]
    print(f'{n} & ' + ' & '.join(iters) + r' \\')
orders = [f"{runs[P]['slope']:.3f}" for P in procs]
print(r'\hline' + '\nObserved order & ' + ' & '.join(orders) + r' \\')

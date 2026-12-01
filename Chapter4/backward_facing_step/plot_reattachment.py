# Reattachment length against Kim & Moin (1985) and Armaly et al. (1983), as in
# Figure 9 of Kim & Moin
# python plot_reattachment.py

import glob
import json

import matplotlib.pyplot as plt
import numpy as np

# The grid and time step of the runs to plot
GRID = '101x101'
DT = '0.0075'

runs = []
for name in glob.glob(f'results/re*_{GRID}_dt{DT}.json'):
    with open(name) as f:
        info = json.load(f)
    if info['residual'] > info['tol'] or info['x_r'] is None:
        print(f"{name} not plotted, residual {info['residual']:.1e}, x_r {info['x_r']}")
    else:
        runs.append((info['re'], info['x_r']))
runs.sort()

kim_moin = np.loadtxt('benchmarks/kim_moin_results.csv', delimiter=',')
experiment = np.loadtxt('benchmarks/armaly_experimental.csv', delimiter=',')
computation = np.loadtxt('benchmarks/armaly_computation.csv', delimiter=',')
computation = computation[computation[:, 0].argsort()]

plt.figure(figsize=(6, 5))
plt.plot(*experiment.T, 'ko', fillstyle='none', label='Armaly et al. (1983), experimental')
plt.plot(*computation.T, 'k--', label='Armaly et al. (1983), computational')
plt.plot(*kim_moin.T, 'k-', label='Kim and Moin (1985)')
if runs:
    plt.plot(*np.array(runs).T, 'o', label='Devito')
plt.xlim(0, 850)
plt.ylim(0, 15)
plt.xlabel(r'$\mathrm{Re}$')
plt.ylabel(r'$x_r/h$')
plt.legend()
plt.tight_layout()
plt.savefig('reattachment.png', dpi=200)
plt.close()

for re_val, x_r in runs:
    print(f'Re = {re_val}: x_r/h = {x_r:.3f}')

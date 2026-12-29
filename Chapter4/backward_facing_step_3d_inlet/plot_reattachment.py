# Reattachment length on the symmetry plane against the experiment of Armaly et al
# python plot_reattachment.py

# Plots every run in results/ that has reached steady state, so it can be rerun as each
# one finishes. The runs are one series, whatever their grid and time step, which are
# printed. The references are plotted up to Re 750, the range of the runs

import glob
import json

import matplotlib.pyplot as plt
import numpy as np


def read(pattern):

    # (Re, x_r/h) of every steady run, for each inlet length
    runs = {}
    for name in sorted(glob.glob(pattern)):
        with open(name) as f:
            info = json.load(f)
        if info['residual'] > info['tol'] or info['x_r'] is None:
            print(f"{name} not plotted, residual {info['residual']:.1e}, "
                  f"x_r {info['x_r']}")
            continue
        grid = 'x'.join(str(info[n]) for n in ('nx', 'ny', 'nz'))
        # The inlet channel in step heights, with the step 30h before the outflow
        i_step = info.get('i_step', 0)
        inlet = (f"{30*i_step/(info['nx'] - 1 - i_step):.1f}$h$ inlet" if i_step
                 else 'no inlet')
        print(f"{inlet.replace('$', '')}, {grid}, "
              f"dt = {info['dt']:g}: Re = {info['re']}, x_r/h = {info['x_r']:.3f}")
        runs.setdefault(inlet, []).append((info['re'], info['x_r']))
    return {label: np.array(sorted(r)) for label, r in runs.items()}


experiment = np.loadtxt('benchmarks/armaly_experimental.csv', delimiter=',')
williams_baker = np.loadtxt('benchmarks/williams_baker.csv', delimiter=',')
# Chiang and Sheu's Re uses the mean inflow velocity. This converts it to two thirds
# of the maximum, as in Armaly et al.
chiang_sheu = np.loadtxt('benchmarks/chiang_sheu.csv', delimiter=',')
chiang_sheu[:, 0] *= 1.0183
# Jiang et al. use the Re of Armaly et al. Their inlet channel is 3.5 step heights long
jiang = np.loadtxt('benchmarks/jiang.csv', delimiter=',')

# Only up to Re 750, the range of the runs
RE_MAX = 750
experiment, williams_baker, chiang_sheu, jiang = (
    data[data[:, 0] < RE_MAX] for data in (experiment, williams_baker, chiang_sheu, jiang))

plt.figure(figsize=(6, 5))
plt.plot(*experiment.T, 'k-', label='Armaly et al. (1983), experiment')
plt.plot(*williams_baker.T, 'ko', fillstyle='none', label='Williams and Baker (1997)')
plt.plot(*chiang_sheu.T, 'kD', fillstyle='none', label='Chiang and Sheu (1999)')
plt.plot(*jiang.T, 'k^', fillstyle='none', label='Jiang et al. (1995)')
for inlet, r in read('results/re*.json').items():
    plt.plot(*r.T, 's', color='C0', label=f'Devito, {inlet}')
plt.xlim(0, RE_MAX)
plt.ylim(0, 15)
plt.xlabel(r'$\mathrm{Re}$')
plt.ylabel(r'$x_r/h$')
plt.legend()
plt.tight_layout()
plt.savefig('reattachment.png', dpi=200)
plt.close()

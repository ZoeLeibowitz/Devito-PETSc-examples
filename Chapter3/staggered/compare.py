# Compare the fields saved by staggered_acoustic.py (petscsolve) and
# staggered_acoustic_devito.py (explicit Devito). Run both first.

import numpy as np

petsc = np.load('fields_petsc.npz')
devito = np.load('fields_devito.npz')

# The last row of vx and the last column of vz lie outside the domain
inside = {'p': np.s_[:, :, :], 'vx': np.s_[:, :-1, :], 'vz': np.s_[:, :, :-1]}

for so in (2, 4):
    for name, points in inside.items():
        a = petsc[f'{name}{so}'][points]
        b = devito[f'{name}{so}'][points]
        diff = np.max(np.abs(a - b))
        print(f'order {so}, {name}: max difference {diff:.1e}, max value {np.max(np.abs(b)):.1e}')
        assert diff < 1e-12*np.max(np.abs(b))

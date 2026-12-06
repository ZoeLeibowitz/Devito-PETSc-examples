# Check that the lid driven cavity gives the serial results under MPI
# DEVITO_MPI=1 mpiexec -n 4 python check_mpi.py

import json

import numpy as np

from run_cavity import run, TOL

out = run(100, 65)
if out is not None:
    fields, info = out
    ref = np.load('results/re100_65.npz')
    with open('results/re100_65.json') as f:
        ref_info = json.load(f)

    assert info['residual'] < TOL
    for k in ('u_stag', 'v_stag', 'psi', 'omega'):
        assert np.allclose(fields[k], ref[k], rtol=0, atol=1e-10), k
    # The vortex centre comes from a minimisation, so it is less precise than the fields
    for k in ('psi', 'omega', 'x', 'y'):
        assert np.isclose(info[k], ref_info[k], rtol=0, atol=1e-6), k
    print('MPI results match serial')

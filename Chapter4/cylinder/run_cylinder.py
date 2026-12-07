# Run the flow past a cylinder in 2D, test case 2D-1 of Schafer and Turek (1996)

# python run_cylinder.py RE NX NY [DT]

# limit run to one thread
# nohup keeps the process running when the terminal closes
# 2>&1 sends the errors to the same log
# trailing & runs it in the background so the terminal is free
# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python run_cylinder.py 20 221 42 > results/log_re20_221x42.txt 2>&1 &
# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python run_cylinder.py 20 441 83 > results/log_re20_441x83.txt 2>&1 &

# OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python run_cylinder.py 20 881 165 > results/log_re20_881x165.txt 2>&1 &

import json
import os
import sys

import numpy as np

from solver import make_solver


# steady state tolerance and time to stop at if it is not reached
TOL = 1e-6
T_MAX = 1000.

# length of channel
X_EXTENT = 22.


def run(re_val, nx, ny, dt):

    # Run the solver
    out = make_solver(nx=nx, ny=ny, re=re_val)(dt, tol=TOL, t_max=T_MAX)
    if out is None:
        return None
    x, y, u, v, phi, p, mask_u, mask_v, info = out
    if info['residual'] > TOL:
        print(f"Re={re_val}, {nx}x{ny}, dt={dt} not at steady state, "
              f"residual {info['residual']} > {TOL}")

    # The stream function at the nodes, from u = dpsi/dy and psi = 0 on the bottom wall
    psi = np.zeros((nx, ny))
    psi[:, 1:] = np.cumsum(u, axis=1)*(y[1] - y[0])

    # u, v, phi and p are at their own points on the MAC grid, and psi is at the nodes.
    # The masks are 0 at the velocity points inside or too close to the cylinder
    fields = dict(x=x, y=y, u=u, v=v, phi=phi, p=p, psi=psi, mask_u=mask_u,
                  mask_v=mask_v)
    info = dict(re=re_val, nx=nx, ny=ny, tol=TOL, **info)
    return fields, info


if __name__ == '__main__':
    re_val, nx, ny = [int(a) for a in sys.argv[1:4]]
    dx = X_EXTENT/(nx - 1)
    dt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5*dx/1.5
    out = run(re_val, nx, ny, dt)
    if out is not None:
        fields, info = out
        os.makedirs('results', exist_ok=True)
        name = f'results/re{re_val}_{nx}x{ny}_dt{dt:.4g}'
        np.savez(f'{name}.npz', **fields)
        with open(f'{name}.json', 'w') as f:
            json.dump(info, f, indent=1)
        print({k: val for k, val in info.items() if k != 'history'})

# Run the backward facing step in 3D, with an inlet channel I_STEP cells long before
# the step

# python run_step.py RE NX NY NZ J_STEP I_STEP DT

# e.g python run_step.py 648 115 34 105 16 14 0.02

# nohup is short for no hang up - will still run if terminal closes or connection drops
# OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup python run_step.py 648 115 34 105 16 14 0.02 > results/log_re648_115x34x105_in14_dt0.02.txt 2>&1 &



# DEVITO_MPI=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup mpiexec -n 4 python run_step.py 648 115 34 105 16 14 0.02 > results/log_re648_115x34x105_in14_dt0.02.txt 2>&1 &



# DEVITO_MPI=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup mpiexec -n 4 python run_step.py 389 115 34 53 16 14 0.02 > results/log_re389_115x34x53_in14_dt0.02.txt 2>&1 &

import json
import sys

import numpy as np

from solver import duct, make_solver


# steady state tolerance, and the time to stop at if it is not reached
TOL = 1e-7
T_MAX = 1000.


def run(re_val, nx, ny, nz, j_step, i_step, dt, name):

    # Run the solver
    solver = make_solver(nx=nx, ny=ny, nz=nz, j_step=j_step, i_step=i_step, re=re_val,
                         dt_val=dt)
    out = solver(tol=TOL, t_max=T_MAX, latest=f'{name}_latest.npz')
    if out is None:
        return None
    x, y, z, u, v, w, phi, info = out
    if info['residual'] > TOL:
        print(f"Re={re_val}, {nx}x{ny}x{nz}, dt={dt} not at steady state, "
              f"residual {info['residual']} > {TOL}")

    # u on the symmetry plane, to fourth order from zero normal derivative and the two
    # nearest u points
    u_mid = (9*u[:, :, 0] - u[:, :, 1])/8

    # u, v, w and phi are at their own points on the MAC grid
    fields = dict(x=x, y=y, z=z, u=u, v=v, w=w, phi=phi)
    info = dict(re=re_val, nx=nx, ny=ny, nz=nz, j_step=j_step, i_step=i_step, tol=TOL,
                **bubbles(x, y, u_mid, info['h']),
                **checks(x, y, z, u, v, w), **info)
    return fields, info


# finds where the flow along a wall changes direction
def sign_changes(x, f):

    i = np.where(f[:-1]*f[1:] < 0)[0]
    x0 = x[i] - f[i]*(x[i+1] - x[i])/(f[i+1] - f[i])
    return x0[f[i] < 0], x0[f[i] > 0]


def bubbles(x, y, u, h):

    # Lengths in step heights h
    dy = y[1] - y[0]

    # du/dn on each wall, where n points into the channel, to second order from u = 0
    # on the wall and the two nearest u points. It is negative where the flow is reversed
    bottom = (9*u[:, 0] - u[:, 1])/(3*dy)
    top = (9*u[:, -1] - u[:, -2])/(3*dy)

    # # reattachment
    up, _ = sign_changes(x, bottom)
    x_r = float(up[0]/h) if len(up) else None

    up, down = sign_changes(x, top)
    start = end = length = None
    if len(down):
        start = float(down[0]/h)
        up = up[up > down[0]]
        if len(up):
            end = float(up[0]/h)
            length = end - start
    return dict(x_r=x_r, upper_start=start, upper_end=end, upper_length=length)


def checks(x, y, z, u, v, w):

    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    div = (np.diff(u, axis=0)/dx + np.diff(v, axis=1)/dy + np.diff(w, axis=2)/dz)

    # The flow rate through each plane of u points, which should equal the inflow
    q = u.sum(axis=(1, 2))*dy*dz

    # The fully developed profile with the flow rate of the inflow. The flow may not be
    # fully developed at the outflow at high Re, so this is not a pass or fail check
    developed = duct((y[:-1] + y[1:])/2, (z[:-1] + z[1:])/2, y[-1], z[-1])
    developed *= q[0]/(developed.sum()*dy*dz)
    return dict(max_div=float(np.abs(div).max()),
                flow_rate=float(q[0]),
                flow_rate_diff=float(np.abs(q - q[0]).max()),
                outflow_diff=float(np.abs(u[-1] - developed).max()))


if __name__ == '__main__':
    re_val, nx, ny, nz, j_step, i_step = [int(a) for a in sys.argv[1:7]]
    dt = float(sys.argv[7])
    name = f'results/re{re_val}_{nx}x{ny}x{nz}_in{i_step}_dt{dt:g}'
    out = run(re_val, nx, ny, nz, j_step, i_step, dt, name)
    if out is not None:
        fields, info = out
        np.savez(f'{name}.npz', **fields)
        with open(f'{name}.json', 'w') as f:
            json.dump(info, f, indent=1)
        print({k: val for k, val in info.items() if k != 'history'})

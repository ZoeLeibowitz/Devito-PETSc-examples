# Run the backward facing step in 2D

# python run_step.py RE NX NY DT

# e.g python run_step.py 400 101 101 0.0075

# run_all.sh runs all the cases thesis

import json
import sys

import numpy as np

from solver import make_solver


# steady state tolerance, and the time to stop at if it is not reached
TOL = 1e-7
T_MAX = 1000.


def run(re_val, nx, ny, dt):

    # Run the solver
    out = make_solver(nx=nx, ny=ny, re=re_val)(dt, tol=TOL, t_max=T_MAX)
    if out is None:
        return None
    x, y, u, v, phi, info = out
    if info['residual'] > TOL:
        print(f"Re={re_val}, {nx}x{ny}, dt={dt} not at steady state, "
              f"residual {info['residual']} > {TOL}")

    # The stream function at the nodes, from u = dpsi/dy and psi = 0 on the bottom wall
    psi = np.zeros((nx, ny))
    psi[:, 1:] = np.cumsum(u, axis=1)*(y[1] - y[0])

    # u, v and phi are at their own points on the MAC grid, and psi is at the nodes
    fields = dict(x=x, y=y, u=u, v=v, phi=phi, psi=psi)
    info = dict(re=re_val, nx=nx, ny=ny, tol=TOL, **bubbles(x, y, u),
                **checks(x, y, u, v), **info)
    return fields, info


# finds where the flow along a wall changes direction
def sign_changes(x, f):

    i = np.where(f[:-1]*f[1:] < 0)[0]
    x0 = x[i] - f[i]*(x[i+1] - x[i])/(f[i+1] - f[i])
    return x0[f[i] < 0], x0[f[i] > 0]


def bubbles(x, y, u):

    # Lengths in step heights
    h = y[-1]/2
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


def checks(x, y, u, v):

    dx, dy = x[1] - x[0], y[1] - y[0]
    div = (u[1:, :] - u[:-1, :])/dx + (v[:, 1:] - v[:, :-1])/dy

    # The flow rate through each column of u points, which should equal the inflow
    q = u.sum(axis=1)*dy

    # The fully developed profile with the flow rate of the inflow. The flow may not be
    # fully developed at the outflow at high Re, so this is not a pass or fail check
    y_u = (y[:-1] + y[1:])/2
    developed = 6*q[0]*y_u*(y[-1] - y_u)/y[-1]**3
    return dict(max_div=float(np.abs(div).max()),
                flow_rate=float(q[0]),
                flow_rate_diff=float(np.abs(q - q[0]).max()),
                outflow_diff=float(np.abs(u[-1, :] - developed).max()))


if __name__ == '__main__':
    re_val, nx, ny = [int(a) for a in sys.argv[1:4]]
    dt = float(sys.argv[4])
    out = run(re_val, nx, ny, dt)
    if out is not None:
        fields, info = out
        name = f'results/re{re_val}_{nx}x{ny}_dt{dt:g}'
        np.savez(f'{name}.npz', **fields)
        with open(f'{name}.json', 'w') as f:
            json.dump(info, f, indent=1)
        print({k: val for k, val in info.items() if k != 'history'})

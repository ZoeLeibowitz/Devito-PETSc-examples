# Velocity magnitude and pressure of the flow past a cylinder, test case 2D-1 of
# Schafer and Turek (1996)


# python plot_fields.py results/re20_221x42_dt0.03333.npz
# python plot_fields.py results/re20_441x83_dt0.01667.npz
# python plot_fields.py results/re20_661x124_dt0.01111.npz
# python plot_fields.py results/re20_881x165_dt0.008333.npz


import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


CX, CY, RADIUS = 2., 2., 0.5

# The diameter (m) and kinematic viscosity (m^2/s) of Schafer and Turek, to plot in their
# units. The density is 1 kg/m^3
D = 0.1
NU = 1e-3

# The colour ranges of the FeatFlow figures for this test case, so the two can be compared
# directly
SPEED_RANGE = (0., 0.405)
P_RANGE = (-0.0115, 0.131)


def plot(x, y, field, label, vrange, fname):

    # Each cell is coloured by the value at its centre, so the colours reach the walls,
    # and the cylinder is drawn over the cells inside it. The colour bar has an arrow at
    # each end that a value in the fluid goes beyond. x and y in metres
    dx, dy = x[1] - x[0], y[1] - y[0]
    x_c, y_c = x[:-1] + dx/2, y[:-1] + dy/2
    fluid = np.hypot(x_c[:, None] - CX*D, y_c[None, :] - CY*D) > RADIUS*D

    fig, ax = plt.subplots(figsize=(6, 2.05))
    lo, hi = vrange
    mesh = ax.pcolormesh(x, y, field.T, vmin=lo, vmax=hi)
    below, above = field[fluid].min() < lo, field[fluid].max() > hi
    extend = {(False, False): 'neither', (True, False): 'min',
              (False, True): 'max', (True, True): 'both'}[(below, above)]
    ax.add_patch(Circle((CX*D, CY*D), RADIUS*D, facecolor='0.75', edgecolor='k',
                        linewidth=0.6))
    ax.set_aspect('equal')
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_xlabel(r'$x$ (m)')
    ax.set_ylabel(r'$y$ (m)')
    # The colour bar is above the plot, so the channel can use the whole width
    fig.colorbar(mesh, ax=ax, label=label, location='top', fraction=0.08, pad=0.04,
                 aspect=60, extend=extend)
    fig.tight_layout(pad=0.3)
    fig.savefig(fname, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(glob.glob('results/*.npz'))
    for name in names:
        name = name[:-4] if name.endswith('.npz') else name
        f = np.load(f'{name}.npz')

        # The solver is nondimensional. It measures lengths in units of D, velocities in
        # units of the mean inflow velocity U, and the pressure in units of rho U^2.
        # Since Re = U D / nu, U = Re nu / D, which is 0.2 m/s for Re = 20. U is a
        # positive constant, so the solver values convert to SI units as
        #   x_SI = D x and y_SI = D y, in m
        #   u_SI = U u and v_SI = U v, in m/s
        #   |V|_SI = sqrt(u_SI^2 + v_SI^2) = U sqrt(u^2 + v^2) = U |V|, in m/s
        #   p_SI = rho U^2 p = U^2 p, in Pa, with rho = 1 kg/m^3
        # u_mean below is U
        with open(f'{name}.json') as fj:
            u_mean = json.load(fj)['re']*NU/D
        x, y, u, v, p = f['x'], f['y'], f['u'], f['v'], f['p']

        # The velocity at the cell centres, from the two u and the two v points around
        # each. p is zero at the outflow
        speed = np.hypot((u[:-1] + u[1:])/2, (v[:, :-1] + v[:, 1:])/2)
        grid = f'{len(x)}x{len(y)}'
        plot(D*x, D*y, u_mean*speed, r'$|\mathbf{V}|$ (m/s)', SPEED_RANGE,
             f'velocity_magnitude_{grid}.png')
        plot(D*x, D*y, u_mean**2*p, r'$P$ (Pa)', P_RANGE, f'pressure_{grid}.png')
        print(f'{name}: |u| up to {u_mean*speed.max():.4f} m/s, '
              f'p from {u_mean**2*p.min():.4f} to {u_mean**2*p.max():.4f} Pa')

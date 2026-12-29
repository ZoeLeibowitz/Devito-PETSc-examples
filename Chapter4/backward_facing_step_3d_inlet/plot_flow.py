# Profiles, contours and streamlines of one run with an inlet channel, to check the flow

# e.g python plot_flow.py re100_115x34x53_in14_dt0.02

# Reads results/NAME and saves the plots in plots/NAME

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Where the profiles are plotted after the step, as in Figure 11 of Williams and Baker
# (1997)
POSITIONS = [0, 2.55, 3.06, 3.57, 4.18, 4.80, 5.41, 6.22, 7.14, 7.76, 8.52, 9.18, 9.74,
             11.07, 14.30, 18.88]

name = sys.argv[1]
data = np.load(f'results/{name}.npz')
with open(f'results/{name}.json') as f:
    info = json.load(f)
folder = f'plots/{name}'
os.makedirs(folder, exist_ok=True)

# Lengths in step heights, at the nodes and the cell centres. x is measured from the face
# of the step, so the inlet channel is at negative x
x, y, z = (data[s]/info['h'] for s in ('x', 'y', 'z'))
xc, yc, zc = ((s[:-1] + s[1:])/2 for s in (x, y, z))
u, v = data['u'], data['v']

# u and v on the symmetry plane, as in run_step.py
u_mid, v_mid = ((9*f[:, :, 0] - f[:, :, 1])/8 for f in (u, v))

# Profiles of u on the symmetry plane, where the lines are 1.5 apart, the maximum of
# the inflow. The first three are in the inlet channel, at its start and 2 and 1 step
# heights before the step
positions = [round(x[0], 2), -2, -1] + POSITIONS
gap = 1.5
plt.figure(figsize=(16, 4))
for n, x0 in enumerate(positions):
    i = min(np.searchsorted(x, x0, side='right'), len(x) - 1) - 1
    profile = u_mid[i] + (x0 - x[i])/(x[i+1] - x[i])*(u_mid[i+1] - u_mid[i])
    plt.axvline(n*gap, color='k', linewidth=0.5)
    plt.plot(n*gap + np.concatenate([[0.], profile, [0.]]),
             np.concatenate([[0.], yc, [y[-1]]]), 'k')
plt.xticks(gap*np.arange(len(positions)), [f'{x0:g}' for x0 in positions])
plt.ylim(0, y[-1])
plt.xlabel(r'$x/h$')
plt.ylabel(r'$y/h$')
plt.tight_layout()
plt.savefig(f'{folder}/stacked_profiles.png', dpi=200)
plt.close()

# u and the streamlines on the symmetry plane, at the cell centres. w is zero there,
# so the streamlines stay on it
u_c = (u_mid[:-1] + u_mid[1:])/2
v_c = (v_mid[:, :-1] + v_mid[:, 1:])/2
speed = np.sqrt(u_c**2 + v_c**2)
fig, axes = plt.subplots(2, 1, figsize=(14, 7))
u_max = np.abs(u_mid).max()
# The colours use u at the nodes in y, with u = 0 on the floor, the roof and the top of
# the step, so that they reach the walls. Inside the step is left out
top = np.isclose(y, 1.)
u_nodes = np.zeros((len(x), len(y)))
u_nodes[:, 1:-1] = (u_mid[:, :-1] + u_mid[:, 1:])/2
u_nodes[np.ix_(x <= 0, top)] = 0.
u_nodes[np.ix_(x < 0, y < 1)] = np.nan
contours = axes[0].contourf(x, y, u_nodes.T, levels=40, cmap='RdBu_r', vmin=-u_max,
                            vmax=u_max)
# The line u = 0 uses the u points, without the step or its face, where u = 0 is held,
# so that it is not drawn along the walls
u_flow = u_mid.copy()
u_flow[np.ix_(x <= 0, yc < 1)] = np.nan
axes[0].contour(x, yc, u_flow.T, levels=[0], colors='k')
fig.colorbar(contours, ax=axes[0], label=r'$u$')
lines = axes[1].streamplot(xc, yc, u_c.T, v_c.T, density=1.8, color=speed.T)
fig.colorbar(lines.lines, ax=axes[1], label='Speed')
# The step, before its face and below its top at y = h, drawn over the streamlines,
# which interpolate into it
for ax in axes:
    ax.add_patch(plt.Rectangle((x[0], 0), -x[0], 1, color='0.6', zorder=3))
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, y[-1])
    ax.set_ylabel(r'$y/h$')
axes[1].set_xlabel(r'$x/h$')
plt.tight_layout()
plt.savefig(f'{folder}/contour_streamlines.png', dpi=200)
plt.close()

# du/dn on the floor and the roof, where n points into the channel, as in run_step.py.
# It is negative where the flow is reversed, and zero where it separates or reattaches.
# The floor starts at the face of the step
dy = data['y'][1] - data['y'][0]
fig, axes = plt.subplots(2, 1, figsize=(14, 7))
for ax, near, next_row, wall in ((axes[0], u[:, 0], u[:, 1], 'Floor'),
                                 (axes[1], u[:, -1], u[:, -2], 'Roof')):
    shear = (9*near - next_row)/(3*dy)
    if wall == 'Floor':
        shear[x < 0] = np.nan
        ax.add_patch(plt.Rectangle((x[0], 0), -x[0], z[-1], color='0.6'))
    limit = np.nanmax(np.abs(shear[x > 1]))
    contours = ax.contourf(x, zc, shear.T, levels=np.linspace(-limit, limit, 41),
                           cmap='RdBu_r', extend='both')
    if np.nanmin(shear) < 0 < np.nanmax(shear):
        ax.contour(x, zc, shear.T, levels=[0], colors='k')
    fig.colorbar(contours, ax=ax, label=r'$\partial u/\partial n$')
    ax.set_title(wall)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel(r'$z/h$')
axes[1].set_xlabel(r'$x/h$')
plt.tight_layout()
plt.savefig(f'{folder}/floor_roof.png', dpi=200)
plt.close()

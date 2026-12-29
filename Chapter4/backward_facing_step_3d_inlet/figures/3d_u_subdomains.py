# The SubDomains of u in the 3D backward facing step with an inlet channel, named as in
# solver.py, and how the boundary condition is imposed on each. python 3d_u_subdomains.py

# 3d_u_subdomains.png shows where each one is, and 3d_u_ghosts.png shows two slices with
# the ghost values. u lies on the boundaries normal to x, so its value there is prescribed
# or solved for. It lies half a cell from those normal to y and z, so they use ghosts

# Used claude to generate the figure

from itertools import product
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from devito import Eq, Function, Grid, Inc, Operator, SubDomain

# A small grid. The face of the step is the node i_step, its top is the node j_step, and
# z goes from the symmetry plane to the side wall
nx, ny, nz = 11, 8, 7
i_step, j_step = 4, 3

# The colours of the three parts in z, and of the SubDomains that span all of z
COLOURS = {'first': '#2E7D32', 'middle': '#1F77B4', 'last': '#E67E22', 'all': '#7B3F98'}
GREY = '#8A8A8A'
INK = '#222222'
FS = 7.5


# The SubDomains of u, as in solver.py

class Region(SubDomain):

    def __init__(self, name, extents, grid):
        self.name = name
        self.extents = extents
        super().__init__(grid=grid)

    def define(self, dimensions):
        return dict(zip(dimensions, self.extents))


def span(n, a, b):
    if a == 0:
        return ('left', b + 1)
    if b == n - 1:
        return ('right', n - a)
    return ('middle', a, n - 1 - b)


i, j, m, n = i_step, j_step, ny, nx

# The points of each piece in x and in y, and the boundary conditions its stencils
# impose, with the ghost value that imposes each
WALL = '$u = 0$ on the {}, ghost $-u$'
OUTFLOW = r'$\partial u/\partial x = 0$ on the outflow, ghost $+u$'
pieces = {'inlet_step': ((1, i-1), (j, j), WALL.format('step')),
          'inlet_middle': ((1, i-1), (j+1, m-3), 'no ghosts in $x$ or $y$'),
          'inlet_roof': ((1, i-1), (m-2, m-2), WALL.format('roof')),
          'face_high': ((i, i), (j, m-3), 'no ghosts in $x$ or $y$'),
          'face_roof': ((i, i), (m-2, m-2), WALL.format('roof')),
          'floor': ((i+1, n-2), (0, 0), WALL.format('floor')),
          'middle': ((i+1, n-2), (1, m-3), 'no ghosts in $x$ or $y$'),
          'roof': ((i+1, n-2), (m-2, m-2), WALL.format('roof')),
          'out_floor': ((n-1, n-1), (0, 0), OUTFLOW + '\n' + WALL.format('floor')),
          'out_middle': ((n-1, n-1), (1, m-3), OUTFLOW),
          'out_roof': ((n-1, n-1), (m-2, m-2), OUTFLOW + '\n' + WALL.format('roof'))}
parts_z = {'first': ('left', 1), 'middle': ('middle', 1, 2), 'last': ('middle', nz-2, 1)}

grid = Grid(shape=(nx, ny, nz))
regions = {}
for (xy, (xr, yr, _)), (part, extent) in product(pieces.items(), parts_z.items()):
    name = f'u_{xy}_{part}'
    regions[name] = Region(name, (span(nx, *xr), span(ny, *yr), extent), grid)

# The two where u is prescribed, which span all of z
cz = ('left', nz-1)
regions['u_inflow'] = Region('u_inflow', (('left', 1), ('middle', j_step, 1), cz), grid)
regions['u_step_face'] = Region('u_step_face', (span(nx, i, i), ('left', j_step), cz),
                                grid)

# Ask Devito which points are in each SubDomain, and check that together they cover every
# u point in the channel exactly once
x, y, z = grid.dimensions
label = Function(name='label', grid=grid, staggered=(y, z), dtype=np.int32)
count = Function(name='count', grid=grid, staggered=(y, z), dtype=np.int32)
Operator([eq for k, region in enumerate(regions.values(), 1)
          for eq in (Eq(label, k, subdomain=region), Inc(count, 1, subdomain=region))])()
points = {name: np.argwhere(np.asarray(label.data) == k)
          for k, name in enumerate(regions, 1)}

in_channel = np.ones(grid.shape, dtype=bool)
in_channel[:, -1, :] = in_channel[:, :, -1] = False
in_channel[:i_step, :j_step] = False
assert (np.asarray(count.data) == in_channel).all()


# Drawing. x is to the right, y is up, and z goes into the page, up and to the right

def project(x, y, z):
    return x + 0.62*z, y + 0.5*z


def line(ax, *corners, **style):
    ax.plot(*np.array([project(*c) for c in corners]).T, **style)


def box(ax, low, high, colour, alpha, zorder, lw=0.8):

    # The three faces that can be seen, the front, the top and the right
    (x0, y0, z0), (x1, y1, z1) = low, high
    faces = [[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
             [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
             [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]]
    for face in faces:
        corners = [project(*c) for c in face]
        ax.add_patch(Polygon(corners, fc=colour, ec='none', alpha=alpha, zorder=zorder))
        ax.add_patch(Polygon(corners, fc='none', ec=colour, lw=lw, zorder=zorder,
                             joinstyle='round'))


def channel(ax):

    X, Y, Z, I, J = nx - 1, ny - 1, nz - 1, i_step, j_step
    box(ax, (0, 0, 0), (I, J, Z), '#BDBDBD', 0.35, 0, lw=0.5)
    outline = [(0, J), (I, J), (I, 0), (X, 0), (X, Y), (0, Y), (0, J)]
    hidden = dict(color=GREY, lw=0.4, ls=(0, (3, 2)), zorder=1)
    edge = dict(color=INK, lw=0.8, zorder=6, solid_capstyle='round')
    # The side wall at the back, with the edges behind the channel dashed
    line(ax, *[(a, b, Z) for a, b in outline], **hidden)
    for a, b in outline[:-1]:
        line(ax, (a, b, 0), (a, b, Z), **hidden)
    # The symmetry plane at the front, and the roof and the outflow
    line(ax, *[(a, b, 0) for a, b in outline], **edge)
    line(ax, (0, Y, 0), (0, Y, Z), (X, Y, Z), (X, Y, 0), **edge)
    line(ax, (X, Y, Z), (X, 0, Z), (X, 0, 0), **edge)


def draw_region(ax, name, colour, zorder):

    # A box around the points, and an arrow at each. The points are at the nodes in x
    # and at the middle of the cells in y and z
    p = points[name] + np.array([0., 0.5, 0.5])
    box(ax, p.min(axis=0) - 0.36, p.max(axis=0) + 0.36, colour, 0.16, zorder)
    px, py = project(*p.T)
    ax.quiver(px - 0.22, py, 0.44, 0, color=colour, angles='xy', scale_units='xy',
              scale=1, width=0.006, headwidth=4.5, headlength=4.5, headaxislength=4.5,
              zorder=zorder)


def finish(ax, title, note):
    ax.set_title(title, fontsize=FS, family='monospace', color=INK, pad=2)
    ax.text(0.5, -0.01, note, transform=ax.transAxes, ha='center', va='top',
            fontsize=6.5, color='#555555', linespacing=1.1)
    ax.set_xlim(-0.7, nx - 1 + 0.62*(nz - 1) + 0.5)
    ax.set_ylim(-0.4, ny - 1 + 0.5*(nz - 1) + 0.3)
    ax.set_aspect('equal')
    ax.axis('off')


# At most the text width (12.6 cm), so the labels print at their size here
fig = plt.figure(figsize=(4.96, 6.0))
gs = fig.add_gridspec(5, 3, hspace=0.42, wspace=0.06, left=0.005, right=0.995,
                      top=0.965, bottom=0.05)

# The channel and its boundaries, over the first two panels
ax = fig.add_subplot(gs[0, 0])
channel(ax)
finish(ax, '', '')
ax.text(*project((nx - 1)/2, ny - 0.4, nz - 1), 'side wall (the back)', fontsize=6.5,
        ha='center', va='bottom')
X, Y, Z = nx - 1, ny - 1, nz - 1
for (a, b, c), text in (((i_step/2, j_step/2, 0), 'step'),
                        ((i_step/2 - 0.5, Y - 1.2, 0), 'inlet'),
                        (((i_step + X)/2, 1.1, 0), 'symmetry\nplane'),
                        ((X, Y/2, Z/2), 'outflow'), ((X/2, Y, Z/2), 'roof')):
    ax.text(*project(a, b, c), text, fontsize=6.5, ha='center', va='center', zorder=7,
            rotation=90 if text == 'outflow' else 0, linespacing=0.9)

# The key to the parts in z, and the directions
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
key = (('first', r'$\partial u/\partial z = 0$ (symmetry), $+u$'),
       ('middle', 'no ghosts in $z$'),
       ('last', '$u = 0$ (side wall), $-u$'))
ax.text(0, 0.97, '* is the part in $z$', fontsize=FS, va='center')
for k, (part, meaning) in enumerate(key):
    ax.text(0, 0.8 - 0.21*k, f'_{part}', fontsize=FS, family='monospace', va='center',
            color=COLOURS[part], fontweight='bold')
    ax.text(0.34, 0.8 - 0.21*k, meaning, fontsize=6.5, va='center')
arrow = dict(arrowstyle='-|>,head_length=0.25,head_width=0.12', color=INK, lw=0.8,
             shrinkA=0, shrinkB=0)
for dx, dy, text in ((0.2, 0, '$x$'), (0, 0.27, '$y$'), (0.12, 0.17, '$z$')):
    ax.annotate('', (0.04 + dx, -0.14 + dy), (0.04, -0.14), arrowprops=arrow,
                annotation_clip=False)
    ax.text(0.04 + 1.25*dx, -0.14 + 1.25*dy, text, fontsize=FS, ha='center', va='center')

ax.text(0.42, 0.12, 'staggered=(y, z)', fontsize=6.5, family='monospace', va='center')
ax.text(0.42, -0.03, 'on the nodes in $x$,', fontsize=6.5, va='center')
ax.text(0.42, -0.16, 'halfway in $y$ and $z$', fontsize=6.5, va='center')

# The SubDomains where u is prescribed, then each piece with its three parts in z, drawn
# from the back to the front
panels = [('u_inflow', r'EssentialBC, $u = u_{\mathrm{in}}$'),
          ('u_step_face', 'EssentialBC, $u = 0$')]
panels += [(f'u_{xy}_*', b)
           for xy, (_, _, b) in pieces.items()]
for k, (name, note) in enumerate(panels, 2):
    ax = fig.add_subplot(gs[k//3, k % 3])
    channel(ax)
    if name in points:
        draw_region(ax, name, COLOURS['all'], 5)
    else:
        for zorder, part in zip((3, 4, 5), ('last', 'middle', 'first')):
            draw_region(ax, name.replace('*', part), COLOURS[part], zorder)
    finish(ax, name, note)

out = Path(__file__).parent / '3d_u_subdomains.png'
fig.savefig(out, dpi=400, facecolor='white')
plt.close(fig)
print(f'Saved {out}')


# The second figure, two slices with the ghost values

# -u makes the average across the wall zero, and +u makes the normal derivative zero
GHOST = {'$-u$': '#C62828', '$+u$': '#111111'}


def outline_box(ax, name, low, high, colour, at=None, **kwargs):
    # A box around points low to high, with the name at a given place, or in the middle
    # between two rows of points
    (a0, b0), (a1, b1) = low, high
    ax.add_patch(Polygon([(a0-0.38, b0-0.36), (a1+0.38, b0-0.36), (a1+0.38, b1+0.36),
                          (a0-0.38, b1+0.36)], fc=colour, ec='none', alpha=0.14))
    ax.add_patch(Polygon([(a0-0.38, b0-0.36), (a1+0.38, b0-0.36), (a1+0.38, b1+0.36),
                          (a0-0.38, b1+0.36)], fc='none', ec=colour, lw=0.9, zorder=3))
    if name:
        ax.text(*at, name, fontsize=6.5, family='monospace', color=colour, va='center',
                zorder=5, bbox=dict(fc='white', ec='none', pad=0.6),
                **{'ha': 'center', **kwargs})


def ghost(ax, a, b, value):
    ax.text(a, b, value, fontsize=6, color=GHOST[value], ha='center', va='center',
            zorder=4)


def grid_lines(ax, na, nb):
    # The lines through the nodes, to show where u is between them
    style = dict(color='#C4C4C4', lw=0.5, zorder=1)
    for a in range(na):
        ax.plot([a, a], [0, nb - 1], **style)
    for b in range(nb):
        ax.plot([0, na - 1], [b, b], **style)


fig = plt.figure(figsize=(4.96, 5.9))

# (a) A slice in x and y, in the middle of the channel in z
ax = fig.add_axes([0, 0.47, 1, 0.5])
grid_lines(ax, nx, ny)
blue, purple = COLOURS['middle'], COLOURS['all']
wall = dict(color=INK, lw=1.4, zorder=2)
ax.add_patch(Polygon([(0, 0), (i, 0), (i, j), (0, j)], fc='#E6E6E6', ec='none',
                     zorder=1.5))
ax.plot([0, i, i, X], [j, j, 0, 0], **wall)
ax.plot([0, X], [Y, Y], **wall)
for a, b in ((0, j), (X, 0)):
    ax.plot([a, a], [b, Y], color=INK, lw=1, ls='--', zorder=2)

in_xy = in_channel[:, :, 2]
prescribed = np.zeros_like(in_xy)
prescribed[0, j:] = prescribed[i, :j] = True
for a, b in np.argwhere(in_xy):
    colour = purple if prescribed[a, b] else blue
    ax.annotate('', (a + 0.25, b + 0.5), (a - 0.25, b + 0.5), zorder=4,
                arrowprops=dict(arrowstyle='-|>,head_length=0.2,head_width=0.1', lw=0.8,
                                color=colour, shrinkA=0, shrinkB=0))

places = {'inlet_step': (2, j - 1.1), 'inlet_middle': (2, m - 3),
          'inlet_roof': (1.9, m + 0.15), 'face_high': (i, j + 1),
          'face_roof': (i, m + 0.65), 'floor': (7.5, -1.1), 'middle': (7.5, 3),
          'roof': (7.5, m + 0.15), 'out_floor': (X + 1.4, 0.5), 'out_middle': (X, 4),
          'out_roof': (X + 1.4, m - 1.5)}
for name, ((a0, a1), (b0, b1), _) in pieces.items():
    side = {'ha': 'left'} if name in ('out_floor', 'out_roof') else {}
    outline_box(ax, f'u_{name}', (a0, b0 + 0.5), (a1, b1 + 0.5), blue, places[name],
                **side)
    # The ghosts on the other side of the boundaries its stencils reach beyond
    for a in range(a0, a1 + 1):
        if name in ('inlet_step', 'floor', 'out_floor'):
            ghost(ax, a, b0 - 0.5, '$-u$')
        if name.endswith('roof'):
            ghost(ax, a, b1 + 1.5, '$-u$')
    if name.startswith('out'):
        for b in range(b0, b1 + 1):
            ghost(ax, X + 1, b + 0.5, '$+u$')
outline_box(ax, 'u_inflow', (0, j + 0.5), (0, m - 1.5), purple, (0, j + 1))
outline_box(ax, 'u_step_face', (i, 0.5), (i, j - 0.5), purple, (i, 1))
ax.text(1.5, 0.7, 'step, $u = 0$', fontsize=7, ha='center')
ax.text(0, m + 0.15, 'roof,\n$u = 0$', fontsize=7, ha='center', va='center')
ax.text(i - 0.3, -0.8, 'floor, $u = 0$', fontsize=7, ha='right', va='center')
ax.text(-1.1, (j + Y)/2, r'inflow, $u = u_{\mathrm{in}}$',
        fontsize=7, rotation=90, ha='center', va='center')
ax.text(X + 1.85, Y/2, r'outflow, $\partial u/\partial x = 0$',
        fontsize=7, rotation=90, ha='center', va='center')
ax.set_title('(a) From the side, in $x$ and $y$, away from the side wall', fontsize=FS,
             pad=2)
ax.set_xlim(-1.4, X + 3.5)
ax.set_ylim(-1.5, m + 1)
ax.set_aspect('equal')
ax.axis('off')

# (b) A slice in z and y after the step, looking along x, so u points into the page
ax = fig.add_axes([0.0, 0.0, 0.57, 0.44])
grid_lines(ax, nz, ny)
ax.plot([0, Z, Z, 0], [0, 0, Y, Y], **wall)
ax.plot([0, 0], [0, Y], color=INK, lw=1, ls='-.', zorder=2)
cells_z = {'first': (0, 0), 'middle': (1, Z - 2), 'last': (Z - 1, Z - 1)}
for part, (c0, c1) in cells_z.items():
    for name in ('floor', 'middle', 'roof'):
        b0, b1 = pieces[name][1]
        outline_box(ax, '', (c0 + 0.5, b0 + 0.5), (c1 + 0.5, b1 + 0.5), COLOURS[part])
    for c, b in product(range(c0, c1 + 1), range(Y)):
        ax.plot(c + 0.5, b + 0.5, 'o', color=COLOURS[part], ms=3, zorder=4)
    for c in range(c0, c1 + 1):
        ghost(ax, c + 0.5, -0.5, '$-u$')
        ghost(ax, c + 0.5, Y + 0.5, '$-u$')
    ax.text((c0 + c1 + 1)/2, Y + 1.2, f'_{part}', fontsize=6.5, family='monospace',
            color=COLOURS[part], ha='center')
for b in range(Y):
    ghost(ax, -0.5, b + 0.5, '$+u$')
    ghost(ax, Z + 0.5, b + 0.5, '$-u$')
for name in ('floor', 'middle', 'roof'):
    ax.text(-1, sum(pieces[name][1])/2 + 0.5, f'u_{name}', fontsize=6.5,
            family='monospace', ha='right', va='center')
ax.text(Z + 1.1, Y/2, 'side wall, $u = 0$',
        fontsize=7, rotation=90, ha='center', va='center')
ax.text(-1.2, Y/2 - 1.6, 'symmetry\nplane,\n' r'$\partial u/\partial z = 0$',
        fontsize=7, ha='right', va='center')
ax.text(Z/2, -1.2, 'floor, $u = 0$', fontsize=7, ha='center', va='center')
ax.text(-1, Y + 0.65, 'roof, $u = 0$', fontsize=7, ha='right', va='center')
ax.set_title('(b) Along the channel, in $z$ and $y$', fontsize=FS, pad=2)
ax.set_xlim(-3.7, Z + 1.5)
ax.set_ylim(-1.6, Y + 1.8)
ax.set_aspect('equal')
ax.axis('off')

# What the values mean
ax = fig.add_axes([0.585, 0.03, 0.41, 0.38])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
notes = [('u has staggered=(y, z)', None, INK),
         (None, '$x$: on the grid lines (nodes)', INK),
         (None, '$y$, $z$: halfway between them', INK),
         ('u on the boundary', None, INK),
         (None, 'EssentialBC, $u$ is given', purple),
         (None, 'outflow, $u$ is solved for', blue),
         ('u half a cell from it', None, INK),
         ('$-u$', 'wall, so $u = 0$ on it', GHOST['$-u$']),
         ('$+u$', 'zero normal derivative', GHOST['$+u$']),
         ('Reading the names in (b)', None, INK),
         (None, 'row, then column, e.g. the', INK),
         (None, 'top right box is u_roof_last', INK)]
for k, (head, text, colour) in enumerate(notes):
    height = 0.98 - 0.085*k
    if text is None:
        ax.text(0, height, head, fontsize=7, fontweight='bold', va='center')
        continue
    if head:
        ax.text(0.03, height, head, fontsize=7, color=colour, va='center')
    ax.text(0.17 if head else 0.03, height, text, fontsize=6.5, color=colour, va='center')

out = Path(__file__).parent / '3d_u_ghosts.png'
fig.savefig(out, dpi=400, facecolor='white')
plt.close(fig)
print(f'Saved {out}')

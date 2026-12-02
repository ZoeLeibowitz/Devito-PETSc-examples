# The SubDomains of u, v and phi in the lid driven cavity, one figure each

# Used claude to generate the figure from my drawings on paper. subdomains for u included
# in thesis - other two for personal reference


from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from devito import Grid, Function, Eq, Operator, SubDomain

DARK_GREEN = "#1B5E20"
MID_GREEN = "#2E7D32"
FILL_GREEN = "#E8F5E9"
TEXT_DARK = "#1B3A1F"
DOT_IN = "#1B5E20"
DOT_OUT = "#B0B0B0"
WALL = "#333333"

N = 9
nx, ny = N, N


# The SubDomains of u, as in solver.py
class UInterior(SubDomain):
    name = 'u_interior'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('middle', 1, 2)}

class ULeftWall(SubDomain):
    name = 'u_left_wall'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('left', ny-1)}

class URightWall(SubDomain):
    name = 'u_right_wall'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('right', 1), y: ('left', ny-1)}

class UBottomRow(SubDomain):
    name = 'u_bottom_row'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('left', 1)}

class UTopRow(SubDomain):
    name = 'u_top_row'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('middle', ny-2, 1)}


# The SubDomains of v, as in solver.py
class VRightColumn(SubDomain):
    name = 'v_right_column'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', nx-2, 1), y: ('middle', 1, 1)}

class VInterior(SubDomain):
    name = 'v_interior'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 2), y: ('middle', 1, 1)}

class VTopWall(SubDomain):
    name = 'v_top_wall'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', nx-1), y: ('right', 1)}

class VBottomWall(SubDomain):
    name = 'v_bottom_wall'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', nx-1), y: ('left', 1)}

class VLeftColumn(SubDomain):
    name = 'v_left_column'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('middle', 1, 1)}


# The SubDomains of phi, as in solver.py
class PhiTopLeft(SubDomain):
    name = 'phi_top_left'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('middle', ny-2, 1)}

class PhiTopRow(SubDomain):
    name = 'phi_top_row'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 2), y: ('middle', ny-2, 1)}

class PhiTopRight(SubDomain):
    name = 'phi_top_right'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', nx-2, 1), y: ('middle', ny-2, 1)}

class PhiLeftColumn(SubDomain):
    name = 'phi_left_column'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('middle', 1, 2)}

class PhiInterior(SubDomain):
    name = 'phi_interior'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 2), y: ('middle', 1, 2)}

class PhiRightColumn(SubDomain):
    name = 'phi_right_column'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', nx-2, 1), y: ('middle', 1, 2)}

class PhiBottomLeft(SubDomain):
    name = 'phi_bottom_left'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('left', 1)}

class PhiBottomRow(SubDomain):
    name = 'phi_bottom_row'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 2), y: ('left', 1)}

class PhiBottomRight(SubDomain):
    name = 'phi_bottom_right'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', nx-2, 1), y: ('left', 1)}


grid = Grid(shape=(nx, ny), extent=(1., 1.))
x, y = grid.dimensions

# For each field, its staggering, its SubDomains in the order they are drawn, the
# offset of its points from the nodes, and the points outside the cavity, which
# petscsolve removes
fields = {
    'u': dict(staggered=y, offset=(0, 0.5),
              classes=(UInterior, ULeftWall, URightWall, UBottomRow, UTopRow)),
    'v': dict(staggered=x, offset=(0.5, 0),
              classes=(VInterior, VBottomWall, VTopWall, VLeftColumn, VRightColumn)),
    'phi': dict(staggered=(x, y), offset=(0.5, 0.5),
                classes=(PhiTopLeft, PhiTopRow, PhiTopRight,
                         PhiLeftColumn, PhiInterior, PhiRightColumn,
                         PhiBottomLeft, PhiBottomRow, PhiBottomRight)),
}
outside = {name: np.zeros((N, N), dtype=bool) for name in fields}
outside['u'][:, N - 1] = True
outside['v'][N - 1, :] = True
outside['phi'][:, N - 1] = True
outside['phi'][N - 1, :] = True

masks, shapes = {}, {}
for name, f in fields.items():
    for cls in f['classes']:
        sd = cls(grid=grid)
        mask = Function(name='mask', grid=grid, staggered=f['staggered'])
        Operator(Eq(mask, 1, subdomain=sd)).apply()
        masks[sd.name] = mask.data.astype(bool).copy()
        shapes[sd.name] = sd.shape
    count = sum(masks[cls.name].astype(int) for cls in f['classes'])
    assert (count[~outside[name]] == 1).all() and (count[outside[name]] == 0).all(), \
        f"the SubDomains of {name} should cover every {name} point inside the cavity " \
        "exactly once"


def region_box(ax, mask, offset, color=DARK_GREEN, linestyle='-'):
    i, j = np.nonzero(mask)
    x0, x1 = i.min() + offset[0], i.max() + offset[0]
    y0, y1 = j.min() + offset[1], j.max() + offset[1]
    ax.add_patch(FancyBboxPatch(
        (x0 - 0.38, y0 - 0.38), (x1 - x0) + 0.76, (y1 - y0) + 0.76,
        boxstyle="round,pad=0.02,rounding_size=0.3", linestyle=linestyle,
        linewidth=2.0, edgecolor=color, facecolor="none", zorder=4))


def cavity(ax):
    # Cell lines between the nodes, and the walls of the cavity
    for k in range(N):
        ax.plot([k, k], [0, N - 1], color='#D0D0D0', lw=0.8, zorder=1)
        ax.plot([0, N - 1], [k, k], color='#D0D0D0', lw=0.8, zorder=1)
    ax.add_patch(Rectangle((0, 0), N - 1, N - 1, fill=False, lw=2.2, edgecolor=WALL,
                           zorder=2))


def markers(ax, name, highlight):
    # u points at (x_i, y_j + h/2) and v points at (x_i + h/2, y_j), drawn as arrows
    # across the cell faces, and phi points at the cell centres, drawn as dots. Points
    # outside the cavity are hollow
    for i in range(N):
        for j in range(N):
            color = DOT_IN if highlight[i, j] else DOT_OUT
            head = 'white' if outside[name][i, j] else color
            if name == 'phi':
                ax.add_patch(Circle((i + 0.5, j + 0.5), 0.16, ec=color, fc=head,
                                    lw=1.3, zorder=3))
                continue
            if name == 'u':
                tip, tail = (i + 0.27, j + 0.5), (i - 0.27, j + 0.5)
            else:
                tip, tail = (i + 0.5, j + 0.27), (i + 0.5, j - 0.27)
            ax.annotate('', xy=tip, xytext=tail,
                        arrowprops=dict(arrowstyle='-|>,head_length=0.45,head_width=0.22',
                                        ec=color, fc=head, lw=1.3,
                                        shrinkA=0, shrinkB=0),
                        zorder=3, annotation_clip=False)


def finish(ax, title, label):
    ax.set_title(title, fontsize=14, fontweight="bold", color=TEXT_DARK, pad=6)
    ax.text(0.5, -0.01, label, transform=ax.transAxes, ha="center", va="top",
            fontsize=12, family="monospace", color=MID_GREEN)
    ax.set_xlim(-1.1, N)
    ax.set_ylim(-0.6, N + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")


def code_box(ax):
    # The definition of the top row of u and its shape, as typed at a Python prompt
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.6, edgecolor=MID_GREEN, facecolor=FILL_GREEN,
        transform=ax.transAxes, zorder=1, clip_on=False))
    code_lines = [
        (f">>> nx, ny = {N}, {N}", TEXT_DARK, "bold", 12),
        (">>> class UTopRow(SubDomain):", TEXT_DARK, "bold", 12),
        ("...     name = 'u_top_row'", TEXT_DARK, "bold", 12),
        ("...", TEXT_DARK, "bold", 12),
        ("...     def define(self, dimensions):", TEXT_DARK, "bold", 12),
        ("...         x, y = dimensions", TEXT_DARK, "bold", 12),
        ("...         return {x: ('middle', 1, 1), y: ('middle', ny-2, 1)}", TEXT_DARK, "bold", 12),
        ("...", TEXT_DARK, "bold", 12),
        (">>> grid = Grid(shape=(nx, ny), extent=(1., 1.))", TEXT_DARK, "bold", 12),
        (">>> u_top_row = UTopRow(grid=grid)", TEXT_DARK, "bold", 12),
        (">>> u_top_row.shape", TEXT_DARK, "bold", 12),
        (str(shapes['u_top_row']), "#333333", "normal", 10.5),
    ]
    y0, dy = 0.915, 0.0755
    for i, (line, color, weight, size) in enumerate(code_lines):
        ax.text(0.05, y0 - i * dy, line, ha="left", va="center", fontsize=size,
                family="monospace", color=color, fontweight=weight,
                transform=ax.transAxes, zorder=2)


def removed(ax, name):
    # The points outside the cavity, handled automatically by petscsolve
    cavity(ax)
    markers(ax, name, np.zeros((N, N), dtype=bool))
    offset = fields[name]['offset']
    if name in ('u', 'phi'):
        row = np.zeros((N, N), dtype=bool)
        row[:, N - 1] = True
        region_box(ax, row, offset, color=DOT_OUT, linestyle='--')
    if name in ('v', 'phi'):
        column = np.zeros((N, N), dtype=bool)
        column[N - 1, :] = True
        region_box(ax, column, offset, color=DOT_OUT, linestyle='--')
    finish(ax, "outside the cavity", "removed by petscsolve")


def panel(ax, name, sd_name):
    cavity(ax)
    markers(ax, name, masks[sd_name])
    region_box(ax, masks[sd_name], fields[name]['offset'])
    finish(ax, f"'{sd_name}'", f"shape = {shapes[sd_name]}")


def save(fig, name):
    out = Path(__file__).parent / f"cavity_{name}_subdomains.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# u, the code for its top row, then the five SubDomains and the removed points
fig = plt.figure(figsize=(9.5, 10.6))
gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.0], hspace=0.34, wspace=0.08)
code_box(fig.add_subplot(gs[0, :]))
for k, c in enumerate(fields['u']['classes']):
    panel(fig.add_subplot(gs[1 + k // 3, k % 3]), 'u', c.name)
removed(fig.add_subplot(gs[2, 2]), 'u')
save(fig, 'u')

# v, the five SubDomains and the removed points
fig = plt.figure(figsize=(9.5, 7.1))
gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.08)
for k, c in enumerate(fields['v']['classes']):
    panel(fig.add_subplot(gs[k // 3, k % 3]), 'v', c.name)
removed(fig.add_subplot(gs[1, 2]), 'v')
save(fig, 'v')

# phi, the nine SubDomains placed where they lie in the cavity, then the removed points
fig = plt.figure(figsize=(9.5, 14.1))
gs = fig.add_gridspec(4, 3, hspace=0.34, wspace=0.08)
for k, c in enumerate(fields['phi']['classes']):
    panel(fig.add_subplot(gs[k // 3, k % 3]), 'phi', c.name)
removed(fig.add_subplot(gs[3, 1]), 'phi')
save(fig, 'phi')

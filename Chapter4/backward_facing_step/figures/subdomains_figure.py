# The SubDomains of u in the backward facing step. Those of v and phi are the same as
# in the lid driven cavity.

# Used claude to generate the figure from my drawing on paper for personal reference

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from devito import Grid, Function, Eq, Operator, SubDomain

DARK_GREEN = "#1B5E20"
MID_GREEN = "#2E7D32"
TEXT_DARK = "#1B3A1F"
DOT_IN = "#1B5E20"
DOT_OUT = "#B0B0B0"
WALL = "#333333"

N = 9
nx, ny = N, N
j_step = (ny - 1)//2


# The SubDomains of u, as in solver.py
class UOutflow(SubDomain):
    name = 'u_outflow'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('right', 1), y: ('middle', 1, 2)}

class UOutflowBottom(SubDomain):
    name = 'u_outflow_bottom'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('right', 1), y: ('left', 1)}

class UOutflowTop(SubDomain):
    name = 'u_outflow_top'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('right', 1), y: ('middle', ny-2, 1)}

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

class UStepFace(SubDomain):
    name = 'u_step_face'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('left', j_step)}

class UInflow(SubDomain):
    name = 'u_inflow'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: ('middle', j_step, 1)}

class UInterior(SubDomain):
    name = 'u_interior'
    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('middle', 1, 2)}


# The channel is 30h long and 2h high with h = 0.5, as in solver.py
grid = Grid(shape=(nx, ny), extent=(15., 1.))
x, y = grid.dimensions

# The SubDomains in the order they are drawn, and the row of u above the top wall,
# which petscsolve removes
classes = (UInterior, UBottomRow, UTopRow, UStepFace, UInflow, UOutflow,
           UOutflowBottom, UOutflowTop)
outside = np.zeros((N, N), dtype=bool)
outside[:, N - 1] = True

masks, shapes = {}, {}
for cls in classes:
    sd = cls(grid=grid)
    mask = Function(name='mask', grid=grid, staggered=y)
    Operator(Eq(mask, 1, subdomain=sd)).apply()
    masks[sd.name] = mask.data.astype(bool).copy()
    shapes[sd.name] = sd.shape
count = sum(masks[cls.name].astype(int) for cls in classes)
assert (count[~outside] == 1).all() and (count[outside] == 0).all(), \
    "the SubDomains of u should cover every u point inside the channel exactly once"


def region_box(ax, mask, color=DARK_GREEN, linestyle='-'):
    # u points lie at (x_i, y_j + h/2)
    i, j = np.nonzero(mask)
    x0, x1 = i.min(), i.max()
    y0, y1 = j.min() + 0.5, j.max() + 0.5
    ax.add_patch(FancyBboxPatch(
        (x0 - 0.38, y0 - 0.38), (x1 - x0) + 0.76, (y1 - y0) + 0.76,
        boxstyle="round,pad=0.02,rounding_size=0.3", linestyle=linestyle,
        linewidth=2.0, edgecolor=color, facecolor="none", zorder=4))


def channel(ax):
    # Cell lines between the nodes, the step (hatched), the walls and the step face
    # (solid), and the inflow above the step and the outflow (dashed)
    for k in range(N):
        ax.plot([k, k], [0, N - 1], color='#D0D0D0', lw=0.8, zorder=1)
        ax.plot([0, N - 1], [k, k], color='#D0D0D0', lw=0.8, zorder=1)
    ax.add_patch(Rectangle((-0.9, 0), 0.9, j_step, hatch='////', fill=False,
                           edgecolor='#C8C8C8', lw=0, zorder=0))
    wall = dict(color=WALL, lw=2.2, zorder=2, solid_capstyle='projecting')
    ax.plot([0, N - 1], [0, 0], **wall)
    ax.plot([0, N - 1], [N - 1, N - 1], **wall)
    ax.plot([0, 0], [0, j_step], **wall)
    ax.plot([-0.9, 0], [j_step, j_step], **wall)
    ax.plot([-0.9, 0], [0, 0], **wall)
    ax.plot([0, 0], [j_step, N - 1], color=WALL, lw=1.4, ls='--', zorder=2)
    ax.plot([N - 1, N - 1], [0, N - 1], color=WALL, lw=1.4, ls='--', zorder=2)


def markers(ax, highlight):
    # u points at (x_i, y_j + h/2), drawn as arrows across the cell faces. Points
    # outside the channel are hollow
    for i in range(N):
        for j in range(N):
            color = DOT_IN if highlight[i, j] else DOT_OUT
            head = 'white' if outside[i, j] else color
            tip, tail = (i + 0.27, j + 0.5), (i - 0.27, j + 0.5)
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


def removed(ax):
    # The row of u above the top wall, handled automatically by petscsolve
    channel(ax)
    markers(ax, np.zeros((N, N), dtype=bool))
    region_box(ax, outside, color=DOT_OUT, linestyle='--')
    finish(ax, "outside the channel", "removed by petscsolve")


def panel(ax, sd_name):
    channel(ax)
    markers(ax, masks[sd_name])
    region_box(ax, masks[sd_name])
    finish(ax, f"'{sd_name}'", f"shape = {shapes[sd_name]}")


# The eight SubDomains and the removed points
fig = plt.figure(figsize=(9.5, 10.6))
gs = fig.add_gridspec(3, 3, hspace=0.34, wspace=0.08)
for k, c in enumerate(classes):
    panel(fig.add_subplot(gs[k // 3, k % 3]), c.name)
removed(fig.add_subplot(gs[2, 2]))

out = Path(__file__).parent / "step_u_subdomains.png"
fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
plt.close(fig)
print(f"Saved {out}")

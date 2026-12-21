"""
claude script to produce the figure in thesis showing the global vector and the local vector on process 0
Run with: python3 halo_plot.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Pale versions of the default colours C0 to C3, one for each process
FILL = ["#C9DFF0", "#FFDFC2", "#CBE8CB", "#F5CCCC"]
NAV = "#607D8B"
TEXT = "#222222"

P = 6              # points in each direction of a process's portion
HALO = 2           # space_order, and the stencil width s of the DMDA
d = 0.155          # size of a grid point, in inches
b, h = P * d, HALO * d

W, H = 4.96, 2.48
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(-H, 0)
ax.axis("off")


def box(x, y, w, height, fill="none", **kwargs):
    style = dict(edgecolor="none", lw=0, zorder=2)
    style.update(kwargs)
    ax.add_patch(Rectangle((x, y), w, height, facecolor=fill, **style))


def cells(x, y, nx, ny, colour="white"):
    """Thin lines between the grid points of a region of nx x ny points."""
    for i in range(1, nx):
        ax.plot([x + i * d] * 2, [y, y + ny * d], color=colour, lw=0.6, zorder=3)
    for j in range(1, ny):
        ax.plot([x, x + nx * d], [y + j * d] * 2, color=colour, lw=0.6, zorder=3)


def text(x, y, s, size=7.5, fill=None, **kwargs):
    style = dict(ha="center", va="center", color=TEXT, zorder=5)
    if fill:     # clear the grid lines behind the text
        style["bbox"] = dict(boxstyle="square,pad=0.12", facecolor=fill, edgecolor="none")
    style.update(kwargs)
    ax.text(x, y, s, fontsize=size, **style)


def title(x, name, sub):
    text(x, -0.12, name, size=8.5, fontweight="bold")
    text(x, -0.29, sub)


# The global vector, one portion on each process
xg, yg = 0.15, -H + 0.12
for p in range(4):
    x, y = xg + (p // 2) * b, yg + (p % 2) * b
    box(x, y, b, b, FILL[p])
    cells(x, y, P, P)
    box(x, y, b, b, edgecolor=TEXT, lw=0.9, zorder=4)
    text(x + b / 2, y + b / 2, f"process {p}", fill=FILL[p])
title(xg + b, "Global vector", "on a grid divided between processes")
y_mid = yg + b

# The local vector of process 0, level with the middle of the global vector
size = b + 2 * h
xl, yl = W - 0.10 - size, y_mid - size / 2
x0, y0 = xl + h, yl + h
box(x0, y0, b, b, FILL[0])
box(x0, y0 + b, b, h, FILL[1])
box(x0 + b, y0, h, b, FILL[2])
box(x0 + b, y0 + b, h, h, FILL[3])
cells(xl, yl, P + 2 * HALO, HALO, "#E3E3E3")
cells(xl, yl + h, HALO, P + HALO, "#E3E3E3")
cells(x0, y0, P + HALO, P + HALO)
box(x0, y0, b, b, edgecolor=TEXT, lw=0.9, zorder=4)
box(xl, yl, size, size, edgecolor=TEXT, lw=0.9, ls="--", zorder=4)
text(x0 + b / 2, y0 + b / 2, "process 0", fill=FILL[0])
text(x0 + b / 2, y0 + b + h / 2, "from 1", fill=FILL[1])
text(x0 + b + h / 2, y0 + b / 2, "from\n2", fill=FILL[2])
text(x0 + b + h / 2, y0 + b + h / 2, "from\n3", fill=FILL[3])
text(x0 + b / 2, y0 - h / 2, "outside the domain", fill="white", color=NAV)
title(xl + size / 2, "Local vector of process 0", "with its ghost points")

# From one to the other
xa, xb = xg + 2 * b + 0.07, xl - 0.07
ax.annotate("", xy=(xb, y_mid), xytext=(xa, y_mid), arrowprops=dict(
    arrowstyle="-|>", color=TEXT, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0))
text((xa + xb) / 2, y_mid + 0.11, "DMGlobalToLocal", family="monospace")

# Nothing may leave the figure
fig.canvas.draw()
inv = ax.transData.inverted()
for t in ax.texts:
    if t.get_text():
        (a0, b0), (a1, b1) = inv.transform(t.get_window_extent().get_points())
        assert a0 > 0.02 and a1 < W - 0.02 and b0 > -H + 0.02 and b1 < -0.02, t.get_text()

out_path = Path(__file__).with_suffix(".png")
plt.savefig(out_path, dpi=300, facecolor="white")
print(f"Saved {out_path}")

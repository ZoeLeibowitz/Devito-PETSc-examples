# The row of u below the lid of the cavity, with the ghost value of u above it
# (the lid counterpart of Biringen and Chow, Fig. 4.5.4, in the style of mac_grid.py)

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

U_COLOUR = "#1B5E20"
NODE = "#555555"
GRID = "#B0B0B0"
WALL = "#333333"
OUTSIDE = "#F0F0F0"
FS = 12
L = 0.17
FADE = 0.25
NX = 2   # cells shown across the lid; node column i is at x = 1


def arrow(ax, x, y, colour, alpha, hollow=False):
    ax.annotate('', xy=(x + L, y), xytext=(x - L, y),
                arrowprops=dict(arrowstyle='-|>,head_length=0.45,head_width=0.22',
                                ec=colour, fc='white' if hollow else colour, lw=1.8,
                                shrinkA=0, shrinkB=0, alpha=alpha), zorder=4)


fig, ax = plt.subplots(figsize=(4.4, 4.0))

# One row of cells below the lid, and the row outside the cavity above it
ax.add_patch(Rectangle((0, 1), NX, 1, facecolor=OUTSIDE, edgecolor='none', zorder=0))
for k in range(NX + 1):
    ax.plot([k, k], [0, 1], color=GRID, lw=1.0, zorder=1)
    ax.plot([k, k], [1, 2], color=GRID, lw=1.0, ls='--', zorder=1)
ax.plot([0, NX], [0, 0], color=GRID, lw=1.0, zorder=1)
ax.plot([0, NX], [1, 1], color=WALL, lw=3.0, solid_capstyle='butt', zorder=2)

for a in range(NX + 1):
    for b in (0, 1):
        ax.plot(a, b, '+', color=NODE, ms=10, mew=1.6, zorder=3,
                alpha=1 if a == 1 else FADE)
    arrow(ax, a, 0.5, U_COLOUR, 1 if a == 1 else FADE)
    arrow(ax, a, 1.5, U_COLOUR, 1 if a == 1 else FADE, hollow=True)

# The wall value of u, halfway between the u below the lid and the ghost above it
ax.plot(1, 1, 'o', color=U_COLOUR, ms=6, zorder=5)

lab = dict(fontsize=FS, color=U_COLOUR, zorder=6,
           bbox=dict(boxstyle='round,pad=0.06', fc='white', ec='none', alpha=0.85))
ax.text(1, 1.5 + 0.08, r'$u_{i,\,j+\frac{3}{2}}$', ha='center', va='bottom', **lab)
ax.text(1 + 0.08, 1 + 0.06, r'$u = 1$', ha='left', va='bottom', **lab)
ax.text(1, 0.5 + 0.08, r'$u_{i,\,j+\frac{1}{2}}$', ha='center', va='bottom', **lab)

# Both u points are half a grid spacing from the lid
XD = 0.6
for y0, y1 in ((0.5, 1), (1, 1.5)):
    ax.annotate('', xy=(XD, y1), xytext=(XD, y0),
                arrowprops=dict(arrowstyle='<->,head_length=0.3,head_width=0.12',
                                color=NODE, lw=1.0, shrinkA=0, shrinkB=0), zorder=3)
    ax.text(XD - 0.05, (y0 + y1) / 2, r'$\Delta y/2$', color=NODE, ha='right',
            va='center', fontsize=0.8*FS)
for yt in (0.5, 1.5):
    ax.plot([XD - 0.05, XD + 0.05], [yt, yt], color=NODE, lw=1.0, zorder=3)
    ax.plot([XD + 0.05, 1 - L - 0.03], [yt, yt], color=NODE, lw=0.6, ls=':', zorder=3)

for b, s in ((1, r'$j+1$ (lid)'), (0, r'$j$')):
    ax.text(NX + 0.12, b, s, color=NODE, ha='left', va='center', fontsize=0.7*FS)
ax.text(1, -0.12, r'$i$', color=NODE, ha='center', va='top', fontsize=0.7*FS)
ax.text(NX - 0.06, 2 - 0.06, 'outside the cavity', color=NODE, ha='right', va='top',
        fontsize=0.7*FS, style='italic')

ax.set_xlim(-0.3, NX + 0.3)
ax.set_ylim(-0.3, 2.05)
ax.set_aspect('equal')
ax.axis('off')

out = Path(__file__).parent / "lid_boundary.png"
plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print(f"Saved {out}")

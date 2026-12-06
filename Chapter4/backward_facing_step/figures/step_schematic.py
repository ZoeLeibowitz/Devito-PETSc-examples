# The geometry of the backward facing step (not to scale), after Kim & Moin (1985), Fig. 8
# used claude to generate schematic 

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

FONTS = '/usr/share/texmf/fonts/opentype/public/tex-gyre/'
for f in ('texgyrepagella-regular.otf', 'texgyrepagella-italic.otf'):
    font_manager.fontManager.addfont(FONTS + f)
plt.rcParams.update({'mathtext.fontset': 'custom',
                     'mathtext.it': 'TeX Gyre Pagella:italic',
                     'mathtext.rm': 'TeX Gyre Pagella',
                     'hatch.linewidth': 0.5})

INK = "#222222"
HATCH = "#9A9A9A"
FS = 9

H = 1.0      # step height
L = 10.0     # channel length as drawn (30h, shortened)
XR = 3.6     # reattachment length as drawn
X0 = -0.9    # start of the short stub of channel drawn upstream of the step
T = 0.16     # thickness of the hatched walls

# Drawn at the full text width (12.6 cm), so the labels print at FS points
fig = plt.figure(figsize=(4.96, 1.75))
ax = fig.add_axes([0, 0, 1, 1])

# Solid walls, hatched on the outside, and the step
hatch = dict(hatch='//////', fill=False, edgecolor=HATCH, lw=0, zorder=0)
ax.add_patch(Rectangle((X0, 2*H), L - X0, T, **hatch))
ax.add_patch(Rectangle((0, -T), L, T, **hatch))
ax.add_patch(Rectangle((X0, -T), -X0, H + T, **hatch))
wall = dict(color=INK, lw=1.0, zorder=2, solid_capstyle='projecting')
ax.plot([X0, L], [2*H, 2*H], **wall)
ax.plot([X0, 0, 0, L], [H, H, 0, 0], **wall)

# The outflow
ax.plot([L, L], [0, 2*H], color=INK, lw=0.6, ls=(0, (4, 3)), zorder=2)

# The parabolic inflow above the step
for yk in np.linspace(H, 2*H, 7)[1:-1]:
    uk = 6*(yk - H)*(2*H - yk)/H**2
    ax.annotate('', xy=(0.75*uk, yk), xytext=(0, yk),
                arrowprops=dict(arrowstyle='-|>,head_length=0.22,head_width=0.08',
                                color=INK, lw=0.6, shrinkA=0, shrinkB=0), zorder=4)
yy = np.linspace(H, 2*H, 60)
ax.plot(0.75*6*(yy - H)*(2*H - yy)/H**2, yy, color=INK, lw=0.6, zorder=4)
ax.plot([0, 0], [H, 2*H], color=INK, lw=0.6, zorder=4)

# The dividing streamline, from the corner of the step to the reattachment point
t = np.linspace(0, 1, 80)
m = -0.5
ax.plot(t*XR, (2*t**3 - 3*t**2 + 1)*H + (t**3 - t**2)*m*XR, color=INK, lw=0.6,
        zorder=3)

# Dimensions
dim = dict(arrowstyle='<->,head_length=0.25,head_width=0.08', color=INK, lw=0.6,
           shrinkA=0, shrinkB=0)
lab = dict(fontsize=FS, color=INK)
ax.annotate('', xy=(0.3, H), xytext=(0.3, 0), arrowprops=dim)
ax.text(0.42, 0.45*H, r'$h$', ha='left', va='center', **lab)
ax.annotate('', xy=(XR, -0.45), xytext=(0, -0.45), arrowprops=dim)
ax.text(0.5*XR, -0.52, r'$x_r$', ha='center', va='top', **lab)
ax.annotate('', xy=(L, -1.15), xytext=(0, -1.15), arrowprops=dim)
ax.text(0.5*L, -1.22, r'$30h$', ha='center', va='top', **lab)
for xe, ye in ((0, -1.25), (XR, -0.55), (L, -1.25)):
    ax.plot([xe, xe], [-T - 0.04, ye], color=INK, lw=0.4, zorder=1)

ax.set_xlim(-1.1, L + 0.2)
ax.set_ylim(-1.7, 2*H + T + 0.1)
ax.set_aspect('equal')
ax.axis('off')

out = Path(__file__).parent / "step_schematic.png"
plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
print(f"Saved {out}")

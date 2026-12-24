from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Colours of the Chapter 2 figures
DARK_BLUE = "#0D47A1"
FILL_BLUE = "#E3F2FD"
NUMBER = "#78909C"
TEXT = "#222222"

SECTION_COLOURS = {
    "3.3": ("#1B5E20", "#E8F5E9", "Boundary conditions"),
    "3.5": ("#E65100", "#FFF3E0", "Higher order in space"),
    "3.6": ("#4A148C", "#F3E5F5", "Time dependent problems"),
}

CELLS = [
    ("3.2", "Problems in one, two\nand three dimensions",
     r"$\mathtt{DMDA}$ and callback loop nests" "\n"
     r"for any $\mathtt{Grid}$, Dirichlet conditions"),
    ("3.3.1", "Neumann conditions", "user modified stencils in\nthe residual and Jacobian"),
    ("3.3.2", "Mixed conditions on\na rectangular grid",
     r"$\mathtt{EssentialBC}$s with modified" "\n"
     r"stencils, $\mathtt{DMDA}$ with $n_x \neq n_y$"),
    ("3.4", "Singular systems\nand null spaces", "null spaces attached\nto the Jacobian"),
    ("3.5.1", "Modified stencils\nat higher orders",
     r"callbacks and $\mathtt{DMDA}$ follow the" "\n"
     r"$\mathtt{space\_order}$, orders 2 to 8"),
    ("3.5.2", "Custom finite\ndifference weights",
     "compact schemes, user's\nweights in callbacks"),
    ("3.6.1", "Implicit time stepping",
     r"$\mathtt{SNESSolve}$ in time loop, residual" "\n"
     r"and Jacobian set by the $\mathtt{Eq}$"),
    ("3.6.2", "Time dependent\nboundary conditions",
     r"$\mathtt{time}$ updated in the user" "\n"
     r"context before each $\mathtt{SNESSolve}$"),
    ("3.6.3", "Second derivatives\nin time", "multiple time levels\nin the residual"),
    ("3.7", "Nonlinear problems", "nonlinear residuals, JFNK\nthrough solver options"),
    ("3.8", "Staggered grids",
     "unknowns between grid points,\npoints outside the domain\nremoved"),
    ("3.9", "Coupled systems",
     r"$\mathtt{DMDA}$ with dof > 1, one" "\n" "callback per Jacobian block"),
    ("3.10", "Solves alongside\nother computations",
     "solve, explicit updates\nand sparse operations\n" r"in one $\mathtt{Operator}$"),
    ("3.11", "Immersed boundaries\nwith Schism",
     "stencils from another library\nin an implicit solve"),
]
NCOL = 3
NROW = (len(CELLS) + NCOL - 1) // NCOL

W = 4.96          # figure width, in inches (the text width of the thesis)
margin = 0.02     # space around the grid
gap = 0.08        # space between squares
bw = (W - 2 * margin - (NCOL - 1) * gap) / NCOL
bh = 0.95         # height of a square
H = 2 * margin + NROW * bh + (NROW - 1) * gap

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(-H, 0)
ax.axis("off")


def colours(number):
    """Edge and fill of a square, from its section if that has subsections."""
    section = number.rsplit(".", 1)[0] if number.count(".") == 2 else None
    edge, fill, _ = SECTION_COLOURS.get(section, (DARK_BLUE, FILL_BLUE, None))
    return edge, fill


boxes = []
stacks = []
for k, (number, title, note) in enumerate(CELLS):
    row, col = divmod(k, NCOL)
    x0 = margin + col * (bw + gap)
    y1 = -margin - row * (bh + gap)
    edge, fill = colours(number)
    ax.add_patch(FancyBboxPatch((x0, y1 - bh), bw, bh,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                linewidth=0.9, edgecolor=edge, facecolor=fill))
    boxes.append((x0, y1 - bh, x0 + bw, y1))
    cx = x0 + bw / 2
    texts = [ax.text(cx, 0, number, ha="center", va="top", fontsize=6.5, color=NUMBER),
             ax.text(cx, 0, title, ha="center", va="top", fontsize=7.5, fontweight="bold",
                     color=TEXT, linespacing=1.15)]
    if note is None:
        texts.append(ax.text(cx, 0, "planned", ha="center", va="top", fontsize=6.5,
                             style="italic", color=NUMBER))
    else:
        texts.append(ax.text(cx, 0, note, ha="center", va="top", fontsize=6.5, color=TEXT,
                             linespacing=1.2))
    stacks.append((texts, y1, row))

# Line up the numbers, the titles and the notes across each row
fig.canvas.draw()
inv = ax.transData.inverted()


def extent(t):
    (a0, b0), (a1, b1) = inv.transform(t.get_window_extent().get_points())
    return a0, b0, a1, b1


top = 0.09               # from the top of a square to its number
spacing = [0.05, 0.07]   # after the number, after the tallest title of the row


def height(t):
    _, b0, _, b1 = extent(t)
    return b1 - b0


number_h = max(height(texts[0]) for texts, _, _ in stacks)
title_h = [max(height(texts[1]) for texts, _, r in stacks if r == row) for row in range(NROW)]
for (number, title, note), y1, row in stacks:
    y = y1 - top
    number.set_y(y)
    y -= number_h + spacing[0]
    title.set_y(y)
    y -= title_h[row] + spacing[1]
    note.set_y(y)

# Key, in the space left in the last row, for the sections with subsections
sw, sw_gap, line = 0.16, 0.07, 0.2   # swatch width, swatch to label, line spacing
x_key = margin + (len(CELLS) % NCOL) * (bw + gap) + 0.07
y_mid = -H + margin + bh / 2
cap = 0.73 * 6.5 / 72   # height of a capital letter, to centre it on its swatch
key_texts = []
for i, (edge, fill, label) in enumerate(SECTION_COLOURS.values()):
    y = y_mid + (len(SECTION_COLOURS) - 1) / 2 * line - i * line
    ax.add_patch(FancyBboxPatch((x_key, y - 0.05), sw, 0.1,
                                boxstyle="round,pad=0,rounding_size=0.02",
                                linewidth=0.8, edgecolor=edge, facecolor=fill))
    key_texts.append(ax.text(x_key + sw + sw_gap, y - cap / 2, label, ha="left",
                             va="baseline", fontsize=6.5, color=TEXT))

# Every text must stay inside its square, and the key inside the figure
fig.canvas.draw()
for (texts, _, _), (bx0, by0, bx1, by1) in zip(stacks, boxes):
    for t in texts:
        a0, b0, a1, b1 = extent(t)
        assert a0 > bx0 + 0.03 and a1 < bx1 - 0.03, t.get_text()
        assert b0 > by0 + 0.03 and b1 < by1 - 0.03, t.get_text()
for t in key_texts:
    a0, b0, a1, b1 = extent(t)
    assert a1 < W - 0.02 and b0 > -H + 0.02, t.get_text()

out_path = Path(__file__).with_suffix(".png")
plt.savefig(out_path, dpi=300, facecolor="white")
print(f"Saved {out_path}")

# The quantities of test case 2D-1 of Schafer and Turek (1996),

# python benchmark.py results/re20_221x42_dt0.03333.npz [more .npz files]
# python benchmark.py results/re20_661x124_dt0.01111.npz
# python benchmark.py results/re20_881x165_dt0.008333.npz

# Without arguments, every .npz file in results


import glob
import json
import sys

import numpy as np
from scipy.integrate import simpson


# The cylinder, in units of its diameter
CX, CY, RADIUS = 2., 2., 0.5

# The diameter (m) and kinematic viscosity (m^2/s) of Schafer and Turek, to give the
# results in their units. The density is 1 kg/m^3
D = 0.1
NU = 1e-3

# The boxes for the drag and lift (x_left, x_right, y_bottom, y_top), in units of D.
# The first, used in the thesis, is the square of side 2 centred on the cylinder at
# (2, 2). The others are larger, to check that the result does not depend on the box.
# All of them stay away from the walls at y = 0 and y = 4.1
BOXES = [(1., 3., 1., 3.), (0.9, 3.2, 0.9, 3.1), (0.8, 3.6, 0.8, 3.2), (0.7, 4., 0.7, 3.4)]

# The intervals that Schafer and Turek (1996, Table 3) estimate for the exact values
BOUNDS = dict(dP=(0.1172, 0.1176), cD=(5.57, 5.59), cL=(0.0104, 0.0110))


# Lagrange weights at x0 of the points xs
def lagrange(xs, x0):
    return np.array([np.prod([(x0 - b)/(a - b) for b in xs if b != a]) for a in xs])


# Fourth order average to the point halfway between two neighbouring points of a field,
# used to bring u, v and p to the nodes. Entry k of the result is at x, halfway between
# entries k - 1 and k of f, from the cubic through f[k - 2], ..., f[k + 1]
#
#       f[k-2]        f[k-1]         f[k]         f[k+1]
#          o-------------o------x------o-------------o
#         -1             9             9            -1      (weights, / 16)
#
# np.roll(f, k, axis) shifts f by k along the axis, so g(1) is f[k - 1], g(2) is f[k - 2]
# and g(-1) is f[k + 1]. It wraps around at the edges of the channel, which no box reaches
def mid4(f, axis):

    g = lambda k: np.roll(f, k, axis)
    return (9*(g(1) + f) - (g(2) + g(-1)))/16


# Fourth order centred first derivative at each point, from f[k - 2], ..., f[k + 2]
def d4(f, h, axis):
    g = lambda k: np.roll(f, k, axis)
    return (8*(g(-1) - g(1)) - (g(-2) - g(2)))/(12*h)


# For the numerical comparison of data, the forces around the cylinder are measured.
def box_forces(x, y, u, v, p, re_val, box):

    # The drag and lift coefficients, from the flux of momentum through a box around
    # the cylinder, with V = (u, v) as in the thesis. The x momentum equation gives
    # the drag coefficient cD, and the y momentum equation the lift coefficient cL
    #
    # 1. At steady state the x momentum equation, with H = div(V V) in conservative
    #    form, is
    #
    #      d(u u)/dx + d(u v)/dy = -dP/dx + (1/Re) (d2u/dx2 + d2u/dy2)
    #
    # 2. The continuity equation du/dx + dv/dy = 0 means its x derivative,
    #    d2u/dx2 + d2v/dxdy, is zero too. Adding this zero to the Laplacian does not
    #    change its value, but d2u/dx2 then appears twice. Grouping the terms as
    #    derivatives gives
    #
    #      d2u/dx2 + d2u/dy2 = d2u/dx2 + d2u/dy2 + (d2u/dx2 + d2v/dxdy)
    #                                              ^^^^^^^^^^^^^^^^^^^^ adding zero
    #                        = 2 d2u/dx2 + d2u/dy2 + d2v/dxdy
    #                        = d/dx (2 du/dx) + d/dy (du/dy + dv/dx)
    #
    # 3. Sub into 1 and move everything to the left, grouping the d/dx and d/dy terms gives
    #
    #      d/dx [u u + P - (2/Re) du/dx] + d/dy [u v - (1/Re)(du/dy + dv/dx)] = 0
    #
    #    and in the same way, adding d/dy of the continuity equation, for y
    #
    #      d/dx [u v - (1/Re)(du/dy + dv/dx)] + d/dy [v v + P - (2/Re) dv/dy] = 0
    #
    #    The brackets are xx, xy and yy below. Each is a flux of momentum, carried by
    #    the flow (u u, u v, v v), the pressure (P) and the viscous stress
    #
    # 4. The box is a rectangle around the whole cylinder, with its sides in the fluid
    #    and away from the walls of the channel (see BOXES). Write the x equation of
    #    step 3 as dA/dx + dB/dy = 0, with A = xx and B = xy, and integrate it over
    #    the fluid inside the box, between the box and the cylinder
    #
    #    Without the cylinder, this is the fundamental theorem of calculus in each
    #    direction. Integrating dA/dx from the left side of the box to the right gives
    #    A on the right side minus A on the left, and integrating dB/dy from the
    #    bottom to the top gives B on the top minus B on the bottom. So the integral is
    #
    #      box terms =   integral of A along the right side - along the left side
    #                  + integral of B along the top side   - along the bottom side
    #
    #    With the cylinder, a horizontal line through it has four points, L on the left
    #    side of the box, F at the front of the cylinder, K at the back of the cylinder
    #    and R on the right side of the box
    #
    #          +---------------------------------------------+
    #          |                                             |
    #          |                  .-------.                  |
    #          |                /           \                |
    #        L o------------- F o  cylinder o K -------------o R
    #          |                \           /                |
    #          |                  '-------'                  |
    #          |                                             |
    #          +---------------------------------------------+
    #
    #    The equation only holds in the fluid, so dA/dx is integrated from L to F and
    #    from K to R, but not through the cylinder. This gives
    #
    #      (A_F - A_L) + (A_R - A_K)
    #
    #    and regrouping the same four terms gives
    #
    #      (A_R - A_L) + (A_F - A_K)
    #
    #    The first bracket uses only the sides of the box, as for a line that misses
    #    the cylinder. The second is left over because the integral skips from F to K.
    #    At F and K u = v = 0, so A = P - (2/Re) du/dx there is the push of the fluid
    #    on the front and the back of the cylinder, and A_F - A_K is the net push in x
    #    along this line. In the same way, a vertical line through the cylinder gives
    #    B on the top side minus B on the bottom side, plus B at the bottom of the
    #    cylinder minus B at its top, where B = -(1/Re)(du/dy + dv/dx) is the viscous
    #    push of the flow sliding over the cylinder
    #
    #    Adding up all the lines, the first brackets give the box terms, and the
    #    leftovers add up the pushes of the fluid over the whole surface of the
    #    cylinder. That is the drag Fx, the force that Schafer and Turek integrate over
    #    the cylinder (this is the divergence theorem). Since dA/dx + dB/dy = 0 at
    #    every point of the fluid, everything added up over all the lines is zero, so
    #
    #      0 = box terms + Fx,   so   Fx = - box terms
    #
    #    Physically, this is Newton's second law for the fluid in the box. At steady
    #    state its x momentum does not change, so the x momentum that the flow carries
    #    out through the sides (u u and u v), minus the push of the fluid outside on
    #    the sides (the pressure and the viscous stress), equals the push of the
    #    cylinder on the fluid, which is minus the drag
    #
    #    The y equation gives the lift in the same way, with A = xy and B = yy
    #
    #      Fy = - (  integral of xy along the right side - along the left side
    #              + integral of yy along the top side   - along the bottom side)
    #
    #    Any box around the cylinder gives the same force, so the larger boxes check
    #    the result. The coefficients are cD = 2 Fx and cL = 2 Fy, in the units of
    #    the solver
    #
    dx, dy = x[1] - x[0], y[1] - y[0]
    nx, ny = len(x), len(y)

    # u, v and p are averaged to the nodes with mid4, so that they and their derivatives
    # are all at the same points. The averaging is fourth order, so its error falls
    # faster than the second order error of the solver. U, V and P are the values at
    # the nodes
    U = mid4(u, 1)[:nx-1, :ny-1]
    V = mid4(v, 0)[:nx-1, :ny-1]
    P = mid4(mid4(p, 0), 1)

    # compute xx, xy and yy at the nodes, as defined above in comments. Compute derivatives at 4th order. 
    Ux, Uy, Vx, Vy = d4(U, dx, 0), d4(U, dy, 1), d4(V, dx, 0), d4(V, dy, 1)
    xx = U*U + P - 2*Ux/re_val
    xy = U*V - (Uy + Vx)/re_val
    yy = V*V + P - 2*Vy/re_val

    # The sides of the box lie on lines of nodes, i1 and i2 in x and j1 and j2 in y.
    # Each integral along a side uses Simpson's rule
    i1, i2 = [int(round(a/dx)) for a in box[:2]]
    j1, j2 = [int(round(a/dy)) for a in box[2:]]
    I, J = slice(i1, i2 + 1), slice(j1, j2 + 1)
    sx = lambda a: simpson(a, dx=dx)
    sy = lambda a: simpson(a, dx=dy)

    # The box terms of step 4, A on the right side - A on the left side + B on the top
    # side - B on the bottom side. For the x equation A = xx and B = xy, and for the
    # y equation A = xy and B = yy
    box_terms_x = sy(xx[i2, J]) - sy(xx[i1, J]) + sx(xy[I, j2]) - sx(xy[I, j1])
    box_terms_y = sy(xy[i2, J]) - sy(xy[i1, J]) + sx(yy[I, j2]) - sx(yy[I, j1])

    # Step 4 gives the drag Fx = - box terms of the x equation, and the lift
    # Fy = - box terms of the y equation
    Fx, Fy = -box_terms_x, -box_terms_y

    # The benchmark defines cD = 2 F_D / (U_mean^2 L) and cL = 2 F_L / (U_mean^2 L),
    # with L = D and rho = 1. The solver measures velocities in units of U_mean and
    # lengths in units of D, so in its units U_mean = 1 and L = 1, and cD = 2 Fx and
    # cL = 2 Fy
    return 2*Fx, 2*Fy


# This computes Delta P in the table.
# Delta P needs P at the front point (1.5, 2) and the rear point (2.5, 2), on the line y=2 through the centre
# of the cylinder.
# y = 2 lies on a grid line on all four grids because 2/h is a whole number : h = 0.1 (ny=42), 0.05 (ny=83), 0.03333 (ny=124), 0.025 (ny=165)
# This means that the pressure at the cell centres are then at +-h/2 and +-3h/2 from it.
def pressure_difference(x, y, p, cells=6):

    # The pressure at the front point (CX - RADIUS, CY) = (1.5, 2) of the cylinder minus
    # that at the rear point (CX + RADIUS, CY) = (2.5, 2), in the units of the solver.
    # x and y are the coordinates of the nodes, in units of D, and p is at the cell
    # centres. On the grids used here both points lie on grid lines, so the nearest
    # pressure points are half a cell away from them in both x and y, and the pressure
    # there is found in two steps. For example, near the front point on the coarsest
    # grid (h = 0.1):
    #
    #   y = 2.15    .      .      .      .      .      .   |
    #   y = 2.05    .      .      .      .      .      .   |
    #   y = 2.00    x      x      x      x      x      x   o  front point (1.5, 2)
    #   y = 1.95    .      .      .      .      .      .   |
    #   y = 1.85    .      .      .      .      .      .   |  cylinder
    #             0.95   1.05   1.15   1.25   1.35   1.45 1.5   x
    #
    #   .  pressure points (cell centres)
    #   x  step 1 moves each column vertically onto the line y = 2
    #   o  step 2 extrapolates the six x along y = 2 to x = 1.5
    #
    # The rear point is found in the same way, from the columns at x = 2.55, 2.65, ...
    # behind the cylinder
    dx, dy = x[1] - x[0], y[1] - y[0]
    x_p, y_p = x[:-1] + dx/2, y[:-1] + dy/2

    # 1. Vertical interpolation onto the line y = CY through the centre of the
    # cylinder. CY lies on a grid line, so the two rows of cell centres below it and
    # the two above are at -3dy/2, -dy/2, dy/2 and 3dy/2 from it. The cubic through
    # them, with weights (-1, 9, 9, -1)/16, gives the pressure on the line at every
    # column of cell centres
    j = np.searchsorted(y_p, CY)
    rows = np.arange(j - 2, j + 2)
    line = p[:, rows] @ lagrange(y_p[rows], CY)

    # A column is used only if its four points are all in the fluid, since the
    # pressure at the cell centres inside the cylinder has no meaning
    fluid = np.hypot(x_p[:, None] - CX, y_p[rows][None, :] - CY) > RADIUS
    fluid = fluid.all(axis=1)

    # 2. Horizontal extrapolation along the line to each point, from the nearest
    # `cells` columns in the fluid. The cylinder lies on the other side of each point,
    # so the extrapolation is one sided. The nearest column is dx/2 from the point,
    # and with cells = 6 the polynomial is of fifth degree. A degree this high keeps
    # the error of the extrapolation well below that of the pressure itself
    front = np.where(fluid & (x_p < CX - RADIUS))[0][-cells:]
    rear = np.where(fluid & (x_p > CX + RADIUS))[0][:cells]
    p_front = line[front] @ lagrange(x_p[front], CX - RADIUS)
    p_rear = line[rear] @ lagrange(x_p[rear], CX + RADIUS)
    return p_front - p_rear


def benchmark(name):

    # The quantities in the units of Schafer and Turek, from the files name.npz and
    # name.json that run_cylinder.py writes
    f = np.load(f'{name}.npz')
    with open(f'{name}.json') as fj:
        re_val = json.load(fj)['re']
    x, y, u, v, p = f['x'], f['y'], f['u'], f['v'], f['p']

    u_mean = re_val*NU/D
    forces = [box_forces(x, y, u, v, p, re_val, box) for box in BOXES]
    return dict(cD=[float(c[0]) for c in forces], cL=[float(c[1]) for c in forces],
                dP=float(pressure_difference(x, y, p))*u_mean**2)


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(glob.glob('results/*.npz'))
    for name in names:
        name = name[:-4] if name.endswith('.npz') else name
        b = benchmark(name)
        print(name)

        # To four decimals, as in Table 3 of Schafer and Turek and in the thesis. cD and cL
        # are from the first box, the one in the thesis
        for k, (lo, hi) in BOUNDS.items():
            print(f'  {k:2s} {np.atleast_1d(b[k])[0]:.4f}   bounds {lo} to {hi}')

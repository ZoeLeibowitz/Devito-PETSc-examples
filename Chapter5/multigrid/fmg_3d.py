import os
import numpy as np

from devito import (Grid, Function, Eq, Operator, configuration, SubDomain)

from devito.petsc import petscsolve, EssentialBC, GridHierarchy
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 3D test, multigrid as a solver (Chapter 5)
# Solving -u_xx - u_yy - u_zz = f(x,y,z)
# Dirichlet BCs: u = 0 on the entire boundary (all 6 faces of the unit cube)
# Manufactured solution (3D extension of MMS4): u(x,y,z) = w(x)w(y)w(z),
# w(t) = t^4 - t^2, with corresponding RHS
#   f(x,y,z) = (2 - 12x^2)w(y)w(z) + (2 - 12y^2)w(x)w(z) + (2 - 12z^2)w(x)w(y)
# ref - PETSc SNES ex5.c tutorial, MMSSolution4/MMSForcing4 with -par 0.0,
# extended to 3D as a tensor product (see fmg_2d.py for the 2D version)
#
# Each grid is solved with a single full multigrid cycle ('ksp_type':
# 'preonly', 'pc_mg_type': 'full') from a zero initial guess, following
# Knepley course notes (CSBook, pp.127-129). After one full multigrid cycle
# the error should decrease at the order of the discretisation, 2

PetscInitialize()

# Smoothing iterations on each level, as in Knepley's experiment
SMOOTHING_ITS = 5


# Subdomains to implement BCs

# Subdomain for z = 1 (top)
class SubTop(SubDomain):
    name = 'subtop'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('middle', 1, 1), y: ('middle', 1, 1), z: ('right', 1)}


# Subdomain for z = 0 (bottom)
class SubBottom(SubDomain):
    name = 'subbottom'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('middle', 1, 1), y: ('middle', 1, 1), z: ('left', 1)}


# Subdomain for y = 1 (back)
class SubBack(SubDomain):
    name = 'subback'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('middle', 1, 1), y: ('right', 1), z: z}


# Subdomain for y = 0 (front)
class SubFront(SubDomain):
    name = 'subfront'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('middle', 1, 1), y: ('left', 1), z: z}


# Subdomain for x = 0 (left)
class SubLeft(SubDomain):
    name = 'subleft'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('left', 1), y: y, z: z}


# Subdomain for x = 1 (right)
class SubRight(SubDomain):
    name = 'subright'

    def define(self, dimensions):
        x, y, z = dimensions
        return {x: ('right', 1), y: y, z: z}


def w(t):
    return t**4 - t**2


def exact(x, y, z):
    return w(x)*w(y)*w(z)


Lx = np.float64(1.)
Ly = np.float64(1.)
Lz = np.float64(1.)

# n = 33, 65, 129, 257
n_values = [2**k + 1 for k in range(5, 9)]
h = np.array([Lx/(n-1) for n in n_values])
infinity_norms = []

for n in n_values:
    grid = Grid(
        shape=(n, n, n), extent=(Lx, Ly, Lz), dtype=np.float64
    )

    # Full depth hierarchy: coarsen by two until the coarsest grid is 3 x 3 x 3
    hierarchy = GridHierarchy(grid, nlevels=int(np.log2(n - 1)))

    u = Function(name='u', grid=grid, space_order=2)
    f = Function(name='f', grid=grid, space_order=2)
    bc = Function(name='bc', grid=grid, space_order=2)

    eqn = Eq(-u.laplace, f, subdomain=grid.interior)

    tmpx = np.linspace(0, Lx, n).astype(np.float64)
    tmpy = np.linspace(0, Ly, n).astype(np.float64)
    tmpz = np.linspace(0, Lz, n).astype(np.float64)

    X, Y, Z = np.meshgrid(tmpx, tmpy, tmpz, indexing="ij")

    f.data[:] = ((2 - 12*X**2)*w(Y)*w(Z) + (2 - 12*Y**2)*w(X)*w(Z)
                 + (2 - 12*Z**2)*w(X)*w(Y))

    # u = 0 on the entire boundary
    bc.data[:] = 0.

    # One SubDomain per face, which do not overlap at the edges and corners
    subdomains = (SubTop(grid=grid), SubBottom(grid=grid),
                  SubBack(grid=grid), SubFront(grid=grid),
                  SubLeft(grid=grid), SubRight(grid=grid))
    bcs = [EssentialBC(u, bc, subdomain=s) for s in subdomains]

    exprs = [eqn] + bcs

    # A single full multigrid cycle, from a zero initial guess
    petsc = petscsolve(
        exprs, target=u, hierarchy=hierarchy,
        solver_parameters={'ksp_type': 'preonly', 'pc_type': 'mg',
                           'pc_mg_type': 'full',
                           'mg_levels_ksp_max_it': SMOOTHING_ITS},
        options_prefix='fmg_3d'
    )

    op = Operator(petsc, language='petsc')
    op.apply()

    u_exact = Function(name='u_exact', grid=grid, space_order=2)
    u_exact.data[:] = exact(X, Y, Z)

    diff = Function(name='diff', grid=grid, space_order=2)
    diff.data[:] = u_exact.data[:] - u.data[:]

    # Compute infinity norm using numpy
    # TODO: Figure out how to compute the infinity norm using Devito
    infinity_norm = np.linalg.norm(diff.data[:].ravel(), ord=np.inf)
    infinity_norms.append(infinity_norm)


slope, intercept = np.polyfit(np.log(h), np.log(infinity_norms), 1)

print(f"{'n':>5} {'error':>12}")
for n, e in zip(n_values, infinity_norms):
    print(f"{n:>5} {e:>12.4e}")
print(f"observed order: {slope:.3f}")

# One full multigrid cycle converges at the order of the discretisation
assert slope > 1.9
assert slope < 2.1

# Plot
plt.figure(figsize=(6, 5))
plt.loglog(h, infinity_norms, 'o-',
           label=rf'Observed order $\hat{{q}} = {slope:.3f}$', color='orange')
plt.loglog(
    h, np.exp(intercept) * h**2,
    'k--',
    label='Reference line of slope 2'
)
plt.xlabel(r'Grid spacing $h$')
plt.ylabel(r'$\|e\|_\infty$')
plt.legend()
plt.tight_layout()
plt.savefig("fmg_3d.png", dpi=200)
plt.show()

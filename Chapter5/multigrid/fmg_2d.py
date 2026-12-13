import os
import numpy as np

from devito import (Grid, Function, Eq, Operator, configuration, SubDomain)

from devito.petsc import petscsolve, EssentialBC, GridHierarchy
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 2D test, multigrid as a solver (Chapter 5)
# Solving -u_xx - u_yy = f(x,y)
# Dirichlet BCs: u = 0 on the entire boundary
# Manufactured solution (MMS4): u(x,y) = (x^4 - x^2)(y^4 - y^2),
# with corresponding RHS
#   f(x,y) = 2x^2(x^2 - 1)(1 - 6y^2) + 2y^2(1 - 6x^2)(y^2 - 1)
# ref - PETSc SNES ex5.c tutorial, MMSSolution4/MMSForcing4 with -par 0.0
#
# Each grid is solved with a single full multigrid cycle ('ksp_type':
# 'preonly', 'pc_mg_type': 'full') from a zero initial guess, following
# Knepley course notes (CSBook, pp.127-129). After one full multigrid cycle
# the error should decrease at the order of the discretisation, 2

PetscInitialize()

# Smoothing iterations on each level, as in Knepley's experiment
SMOOTHING_ITS = 5


# Subdomains to implement BCs
class SubTop(SubDomain):
    name = 'subtop'

    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('right', 1)}


class SubBottom(SubDomain):
    name = 'subbottom'

    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: ('left', 1)}


class SubLeft(SubDomain):
    name = 'subleft'

    def define(self, dimensions):
        x, y = dimensions
        return {x: ('left', 1), y: y}


class SubRight(SubDomain):
    name = 'subright'

    def define(self, dimensions):
        x, y = dimensions
        return {x: ('right', 1), y: y}


def w(t):
    return t**4 - t**2


def exact(x, y):
    return w(x)*w(y)


Lx = np.float64(1.)
Ly = np.float64(1.)

# n = 17, 33, 65, 129, 257, 513, 1025
n_values = [2**k + 1 for k in range(4, 11)]
h = np.array([Lx/(n-1) for n in n_values])
infinity_norms = []

for n in n_values:
    grid = Grid(
        shape=(n, n), extent=(Lx, Ly), dtype=np.float64
    )

    # Full depth hierarchy: coarsen by two until the coarsest grid is 3 x 3
    hierarchy = GridHierarchy(grid, nlevels=int(np.log2(n - 1)))

    u = Function(name='u', grid=grid, space_order=2)
    f = Function(name='f', grid=grid, space_order=2)
    bc = Function(name='bc', grid=grid, space_order=2)

    eqn = Eq(-u.laplace, f, subdomain=grid.interior)

    tmpx = np.linspace(0, Lx, n).astype(np.float64)
    tmpy = np.linspace(0, Ly, n).astype(np.float64)

    Y, X = np.meshgrid(tmpx, tmpy)

    f.data[:] = (2 - 12*Y**2)*w(X) + (2 - 12*X**2)*w(Y)

    # u = 0 on the entire boundary
    bc.data[:] = 0.

    # One SubDomain per edge, which do not overlap at the corners
    subdomains = (SubTop(grid=grid), SubBottom(grid=grid),
                  SubLeft(grid=grid), SubRight(grid=grid))
    bcs = [EssentialBC(u, bc, subdomain=s) for s in subdomains]

    exprs = [eqn] + bcs

    # A single full multigrid cycle, from a zero initial guess
    petsc = petscsolve(
        exprs, target=u, hierarchy=hierarchy,
        solver_parameters={'ksp_type': 'preonly', 'pc_type': 'mg',
                           'pc_mg_type': 'full',
                           'mg_levels_ksp_max_it': SMOOTHING_ITS},
        options_prefix='fmg_2d'
    )

    op = Operator(petsc, language='petsc')
    op.apply()

    u_exact = Function(name='u_exact', grid=grid, space_order=2)
    u_exact.data[:] = exact(X, Y)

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
plt.savefig("fmg_2d.png", dpi=200)
plt.show()

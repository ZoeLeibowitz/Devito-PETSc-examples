import os
import numpy as np

from devito import (Grid, Function, Eq, Operator, switchconfig,
                    configuration, SubDomain, Border)

from devito.petsc import petscsolve, EssentialBC, GridHierarchy
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 2D test, geometric multigrid (Chapter 5)
# Solving -u_xx - u_yy = f(x,y), the 2D Poisson problem of Chapter 3
# Dirichlet BCs: u(0,y) = 0, u(1,y)=-e^y, u(x,0) = -x, u(x,1)=-xe
# Manufactured solution: u(x,y) = -xe^(y), with corresponding RHS f(x,y) = xe^(y)
# ref - https://github.com/bueler/p4pdes/blob/master/c/ch6/fish.c
#

# Compare the number of iterations as grid is refined for cg with and without multigrid.

PetscInitialize()

# Relative tolerance of both solves
RTOL = 1e-10

USE_BORDER = False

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


Lx = np.float64(1.)
Ly = np.float64(1.)

# n = 17, 33, 65, 129, 257, 513, 1025
n_values = [2**k + 1 for k in range(4, 11)]

solvers = ('none', 'mg')
ksp_iters = {s: [] for s in solvers}
# Condition number of the preconditioned operator, estimated by CG
kappa = {s: [] for s in solvers}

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

    f.data[:] = X*np.float64(np.exp(Y))

    bc.data[0, :] = 0.
    bc.data[-1, :] = -np.exp(tmpy)
    bc.data[:, 0] = -tmpx
    bc.data[:, -1] = -tmpx*np.exp(1)

    # Create boundary condition expressions
    if USE_BORDER:
        # Border selects the outermost layer of points on every edge
        bcs = [EssentialBC(u, bc, subdomain=Border(grid, 1))]
    else:
        # One SubDomain per edge, which do not overlap at the corners
        subdomains = (SubTop(grid=grid), SubBottom(grid=grid),
                      SubLeft(grid=grid), SubRight(grid=grid))
        bcs = [EssentialBC(u, bc, subdomain=s) for s in subdomains]

    exprs = [eqn] + bcs

    for solver in solvers:
        # Start both solves from the same initial guess
        u.data[:] = 0.

        prefix = f'poisson_2d_{solver}'
        if solver == 'none':
            petsc = petscsolve(
                exprs, target=u,
                solver_parameters={'ksp_rtol': RTOL, 'ksp_type': 'cg',
                                   'pc_type': 'none',
                                   'ksp_view_singularvalues': None},
                options_prefix=prefix,
                get_info=['KSPComputeExtremeSingularValues']
            )
        else:
            petsc = petscsolve(
                exprs, target=u, hierarchy=hierarchy,
                solver_parameters={'ksp_rtol': RTOL, 'ksp_type': 'cg',
                                   'pc_type': 'mg',
                                   'ksp_view_singularvalues': None},
                options_prefix=prefix,
                get_info=['KSPComputeExtremeSingularValues']
            )

        with switchconfig(log_level='DEBUG'):
            op = Operator(petsc, language='petsc')
            summary = op.apply()

        iters = summary.petsc[('section0', prefix)].KSPGetIterationNumber
        ksp_iters[solver].append(iters)

        sv = summary.petsc[('section0', prefix)].KSPComputeExtremeSingularValues
        kappa[solver].append(sv['emax']/sv['emin'])


print(f"{'n':>5} {'CG its':>7} {'CG+MG its':>10} {'kappa CG':>10} {'kappa CG+MG':>12}")
for i, n in enumerate(n_values):
    print(f"{n:>5} {ksp_iters['none'][i]:>7} {ksp_iters['mg'][i]:>10} "
          f"{kappa['none'][i]:>10.3e} {kappa['mg'][i]:>12.4f}")

# Multigrid converges in few iterations, which do not grow as the grid is refined
assert all(i <= 10 for i in ksp_iters['mg'])
assert all(b <= a for a, b in zip(ksp_iters['mg'], ksp_iters['mg'][1:]))
# The condition number with multigrid stays bounded as the grid is refined
assert all(k < 1.5 for k in kappa['mg'])

# Plot the iterations against n, without a preconditioner and with multigrid
plt.figure(figsize=(6, 5))
plt.loglog(n_values, ksp_iters['none'], 'o-', label='CG')
plt.loglog(n_values, ksp_iters['mg'], 'o-', label='CG + multigrid')
plt.xlabel(r'Grid points per dimension $n$')
plt.ylabel('CG iterations')
plt.legend()
plt.tight_layout()
plt.savefig("poisson_2d_mg_iterations.png", dpi=200)

# Plot the condition number against h, as in Figure 7.1 of Bueler (2021)
h = np.array([Lx/(n - 1) for n in n_values])
plt.figure(figsize=(6, 5))
plt.loglog(h, kappa['none'], 'ko', mfc='none', label='CG')
plt.loglog(h, kappa['mg'], '*', label='CG + multigrid')
plt.xlabel(r'$h$')
plt.ylabel(r'$\kappa(M^{-1}A)$')
plt.legend()
plt.tight_layout()
plt.savefig("poisson_2d_mg_kappa.png", dpi=200)
plt.show()



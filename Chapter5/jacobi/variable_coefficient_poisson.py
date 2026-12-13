import os
import numpy as np

from devito import (Grid, Function, Eq, Operator, switchconfig,
                    configuration, SubDomain, Border, Derivative)

from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 2D variable coefficient test (Chapter 5, Jacobi preconditioning)
# Solving -div(k grad u) = f(x,y) on the unit square,
# with the coefficient k(x,y) = exp(a sin(2 pi x) sin(2 pi y))
# Dirichlet BCs: u(0,y) = 0, u(1,y)=-e^y, u(x,0) = -x, u(x,1)=-xe
# Manufactured solution: u(x,y) = -xe^(y), with corresponding RHS
# f(x,y) = k e^y (x + 2 pi a (cos(2 pi x) sin(2 pi y) + x sin(2 pi x) cos(2 pi y)))
# For a = 0, k = 1 and this is the Chapter 3 2D Poisson problem
# (Chapter3/dimensions/poisson_2d/2d_poisson.py)
# Each problem is solved with CG, without a preconditioner and with Jacobi.
# Only pc_type differs between the two solves

PetscInitialize()

# The boundary points can be selected in two equivalent ways, with Devito's
# Border, which covers every edge of the grid at once, or with one user
# defined SubDomain per edge
USE_BORDER = True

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


def exact(x, y):
    return -x*np.float64(np.exp(y))


def coefficient(x, y, a):
    return np.exp(a*np.sin(2*np.pi*x)*np.sin(2*np.pi*y))


def source(x, y, a):
    return coefficient(x, y, a)*np.exp(y)*(
        x + 2*np.pi*a*(np.cos(2*np.pi*x)*np.sin(2*np.pi*y)
                       + x*np.sin(2*np.pi*x)*np.cos(2*np.pi*y))
    )


Lx = np.float64(1.)
Ly = np.float64(1.)

# The contrast max(k)/min(k) is e^(2a): 1, about 55 and about 3000
a_values = [0, 2, 4]
# n = 33, 65, 129, 257
n_values = [2**k + 1 for k in range(5, 9)]
h = np.array([Lx/(n-1) for n in n_values])
pc_types = ['none', 'jacobi']

ksp_iters = {}
infinity_norms = {}

for a in a_values:
    for pc in pc_types:
        ksp_iters[a, pc] = []
        infinity_norms[a, pc] = []

        for n in n_values:
            grid = Grid(
                shape=(n, n), extent=(Lx, Ly), dtype=np.float64
            )
            x, y = grid.dimensions

            u = Function(name='u', grid=grid, space_order=2)
            k = Function(name='k', grid=grid, space_order=2)
            f = Function(name='f', grid=grid, space_order=2)
            bc = Function(name='bc', grid=grid, space_order=2)

            # k on the face between each point and its east (north)
            # neighbour. At space_order 2 this is the average of the two
            # neighbouring values
            kx = Derivative(k, (x, 0), x0={x: x + x.spacing/2})
            ky = Derivative(k, (y, 0), x0={y: y + y.spacing/2})

            # div(k grad u) in conservative form. The inner derivative is the
            # forward difference (the gradient on the east (north) face), and
            # the outer derivative is the backward difference of the flux k
            # grad u, so the stencil is centred at each grid point
            div_k_grad_u = (kx*u.dx(x0=x + x.spacing/2)).dx(x0=x - x.spacing/2) \
                + (ky*u.dy(x0=y + y.spacing/2)).dy(x0=y - y.spacing/2)

            eqn = Eq(-div_k_grad_u, f, subdomain=grid.interior)

            tmpx = np.linspace(0, Lx, n).astype(np.float64)
            tmpy = np.linspace(0, Ly, n).astype(np.float64)

            Y, X = np.meshgrid(tmpx, tmpy)

            k.data[:] = coefficient(X, Y, a)
            f.data[:] = source(X, Y, a)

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
            # PETSc stops after 10000 iterations by default, which CG without
            # a preconditioner needs more than for a = 4 and n = 257
            petsc = petscsolve(
                exprs, target=u,
                solver_parameters={'ksp_rtol': 1e-12, 'ksp_type': 'cg', 'pc_type': pc,
                                   'ksp_max_it': 100000},
                options_prefix='poisson_2d'
            )

            with switchconfig(log_level='DEBUG'):
                op = Operator(petsc, language='petsc')
                summary = op.apply()

            # A positive reason means the solve converged
            reason = summary.petsc[('section0', 'poisson_2d')].KSPGetConvergedReason
            assert reason > 0

            iters = summary.petsc[('section0', 'poisson_2d')].KSPGetIterationNumber
            ksp_iters[a, pc].append(iters)

            infinity_norm = np.linalg.norm((exact(X, Y) - u.data[:]).ravel(), ord=np.inf)
            infinity_norms[a, pc].append(infinity_norm)


# Table of CG iterations without and with Jacobi, and the error
print(f"{'a':>3} {'n':>5} {'CG':>7} {'CG + Jacobi':>12} {'error':>12}")
for a in a_values:
    for i, n in enumerate(n_values):
        print(f"{a:>3} {n:>5} {ksp_iters[a, 'none'][i]:>7} "
              f"{ksp_iters[a, 'jacobi'][i]:>12} {infinity_norms[a, 'jacobi'][i]:>12.4e}")

for a in a_values:
    for pc in pc_types:
        slope, intercept = np.polyfit(np.log(h), np.log(infinity_norms[a, pc]), 1)
        print(f"a = {a}, pc_type {pc}: observed order {slope:.3f}")
        assert slope > 1.9
        assert slope < 2.1

    # Jacobi changes the iterations, not the solution
    assert np.allclose(infinity_norms[a, 'none'], infinity_norms[a, 'jacobi'],
                       rtol=1e-6, atol=0)


# KSP iterations of the Chapter 3 2D Poisson problem (fish.c, see
# Chapter3/dimensions/poisson_2d/2d_poisson.py) for n = 33, 65, 129, 257.
# With a = 0 the solve is the same, so the iterations must match
petsc4pdes_kspiters = [124, 246, 486, 956]
assert ksp_iters[0, 'none'] == petsc4pdes_kspiters

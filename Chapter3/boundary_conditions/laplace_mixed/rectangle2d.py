import os
import numpy as np
import matplotlib.pyplot as plt

from devito import (Grid, Function, Eq, Operator, switchconfig,
                    configuration, SubDomain, norm, mmax, mmin)
from devito.symbolics import retrieve_functions, INT

from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# python3 rectangle2d.py -ksp_converged_reason -ksp_type cg -pc_type none -ksp_max_it 500000 -ksp_rtol 1e-11
# Run in serial, or in parallel with MPI, e.g. on 4 ranks:
# DEVITO_MPI=1 mpiexec -n 4 python3 rectangle2d.py

# solves laplace equation in 2D with dirichlet and neumann boundary conditions
# u(0,y) = 0
# u(2,y) = cos(pi*y)
# du/dy(x,0) = 0
# du/dy(x,1) = 0

# yields analytical solution:
# u(x,y) = (1/sinh(2*pi)) * cos(pi*y) * sinh(pi*x)


PetscInitialize()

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


class SubMain(SubDomain):
    name = 'submain'

    def define(self, dimensions):
        x, y = dimensions
        return {x: ('middle', 1, 1), y: y}
    

def neumann_bottom(eq, subdomain):
    lhs, rhs = eq.evaluate.args

    # Get vertical subdimension and its parent
    yfs = subdomain.dimensions[-1]
    y = yfs.parent

    # Functions present in stencil
    funcs = retrieve_functions(lhs-rhs)

    mapper = {}
    for f in funcs:
        # Get the y index
        yind = f.indices[-1]
        if (yind - y).as_coeff_Mul()[0] < 0:
            mapper.update({f: f.subs({yind: INT(abs(yind))})})

    # Row scaled by one half to keep the Jacobian symmetric, as in the
    # modified Helmholtz problem
    return Eq(0.5*lhs.subs(mapper), 0.5*rhs.subs(mapper), subdomain=subdomain)


def neumann_top(eq, subdomain):
    lhs, rhs = eq.evaluate.args

    # Get vertical subdimension and its parent
    yfs = subdomain.dimensions[-1]
    y = yfs.parent

    # Functions present in stencil
    funcs = retrieve_functions(lhs-rhs)

    mapper = {}
    for f in funcs:
        # Get the y index
        yind = f.indices[-1]
        if (yind - y).as_coeff_Mul()[0] > 0:
            # Symmetric mirror
            tmp = y - INT(abs(y.symbolic_max - yind))
            mapper.update({f: f.subs({yind: tmp})})

    # Row scaled by one half to keep the Jacobian symmetric
    return Eq(0.5*lhs.subs(mapper), 0.5*rhs.subs(mapper), subdomain=subdomain)


def exact(x, y):
    tmp1 = np.float64(np.sinh(2.0*np.float64(np.pi)))
    tmp2 = np.float64(np.cos(np.float64(np.pi)*y))
    tmp3 = np.float64(np.sinh(np.float64(np.pi)*x))
    tmp4 = np.float64(1.)/tmp1

    return np.float64(tmp4*tmp2*tmp3)

Lx = np.float64(2.)
Ly = np.float64(1.)


k_vals = range(5, 11)
nx_values = [2**k + 1 for k in k_vals]
ny_values = [int(0.5 * (nx - 1) + 1) for nx in nx_values]

print("nx_values =", nx_values)
print("ny_values =", ny_values)

hx = np.array([Lx/(n-1) for n in nx_values])
hy = np.array([Ly/(n-1) for n in ny_values])
print("hx =", hx)
print("hy =", hy)


h = np.array([Lx/(n-1) for n in nx_values])
infinity_norms = []
discrete_l2_norms = []
ksp_iters = []

for nx, ny in zip(nx_values, ny_values):
    # Set up the rectangular grid and its SubDomains
    grid = Grid(shape=(nx, ny), extent=(Lx, Ly), dtype=np.float64)
    left, right = SubLeft(grid=grid), SubRight(grid=grid)
    bottom, top = SubBottom(grid=grid), SubTop(grid=grid)

    u = Function(name='u', grid=grid, space_order=2)
    f = Function(name='f', grid=grid, space_order=2)
    bc = Function(name='bc', grid=grid, space_order=2)

    eqn = Eq(-u.laplace, f, subdomain=grid.interior)

    tmpx = np.linspace(0, Lx, nx).astype(np.float64)
    tmpy = np.linspace(0, Ly, ny).astype(np.float64)

    X, Y = np.meshgrid(tmpx, tmpy, indexing='ij')

    f.data[:] = 0.0

    bc.data[0, :] = np.float64(0.) # u(0,y) = 0
    bc.data[nx-1, :] = np.float64(np.cos(np.float64(np.pi * tmpy))) # u(2,y) = cos(pi*y)

    # Dirichlet conditions on the left and right
    bcs = [EssentialBC(u, bc, subdomain=left)]
    bcs += [EssentialBC(u, bc, subdomain=right)]
    # Neumann conditions on the bottom and top
    bcs += [neumann_bottom(eqn, bottom)]
    bcs += [neumann_top(eqn, top)]

    params = {'ksp_rtol': 1e-11, 'ksp_type': 'cg', 'pc_type': 'none', 'ksp_max_it': 500000}
    petsc = petscsolve([eqn] + bcs, target=u, solver_parameters=params,
                       options_prefix='rectangle_2d')

    with switchconfig(log_level='DEBUG'):
        op = Operator(petsc, language='petsc')
        summary = op.apply()

    iters = summary.petsc[('section0', 'rectangle_2d')].KSPGetIterationNumber
    ksp_iters.append(iters)

    u_exact = Function(name='u_exact', grid=grid, space_order=2)
    u_exact.data[:] = exact(X, Y)

    diff = Function(name='diff', grid=grid, space_order=2)
    diff.data[:] = u_exact.data[:] - u.data[:]

    # Infinity norm of the error. mmax and mmin reduce over all MPI ranks
    infinity_norm = max(mmax(diff), -mmin(diff))
    infinity_norms.append(infinity_norm)

    # Compute discrete L2 norm (RMS error)
    n_interior = np.prod([s - 1 for s in grid.shape])
    discrete_l2_norm = norm(diff) / np.sqrt(n_interior)
    discrete_l2_norms.append(discrete_l2_norm)

    # Every rank holds the same values, so print them from rank 0 only
    if grid.distributor.myrank == 0:
        print(infinity_norm)
    # print(op.ccode)

slope, intercept = np.polyfit(np.log(h), np.log(infinity_norms), 1)
if grid.distributor.myrank == 0:
    print(infinity_norms)
    print(slope)
assert slope > 1.9
assert slope < 2.1

# The figure is made in serial runs only, so that parallel runs do not
# overwrite it
if grid.distributor.nprocs == 1:
    # Plot
    plt.figure(figsize=(6, 5))
    plt.loglog(h, infinity_norms, 'o-', label=rf'Observed order $\hat{{q}} = {slope:.3f}$', color='orange')
    plt.loglog(
        h, np.exp(intercept) * h**2,
        'k--',
        label='Reference line of slope 2'
    )
    plt.xlabel(r'Grid spacing $h$')
    plt.ylabel(r'$\|e\|_\infty$')
    plt.legend()
    plt.tight_layout()
    plt.savefig("laplace_mixed.png", dpi=200)
    plt.show()

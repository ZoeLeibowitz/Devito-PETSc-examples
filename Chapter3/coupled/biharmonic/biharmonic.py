# ref - https://github.com/bueler/p4pdes/blob/master/c/ch7/biharm.c

# Run in serial, or in parallel with MPI, e.g. on 4 ranks:
# DEVITO_MPI=1 mpiexec -n 4 python3 biharmonic.py


import os
import numpy as np

from devito import (Grid, Function, Eq, Operator, switchconfig,
                    configuration, Border, mmax, mmin)

from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


PetscInitialize()


def c(x):
    return x**3 * (1 - x)**3


def ddc(x):
    return 6.0 * x * (1 - x) * (1 - 5.0 * x + 5.0 * x**2)


def d4c(x):
    return -72.0 * (1 - 5.0 * x + 5.0 * x**2)


def u_exact_fcn(x, y):
    return c(x) * c(y)


def lap_u_exact_fcn(x, y):
    return -ddc(x) * c(y) - c(x) * ddc(y)


def f_fcn(x, y):
    return d4c(x) * c(y) + 2.0 * ddc(x) * ddc(y) + c(x) * d4c(y)


Lx = np.float64(1.)
Ly = np.float64(1.)

# n = 33, 65, 129, 257
n_values = [2**k + 1 for k in range(5, 9)]
dx = np.array([Lx/(n-1) for n in n_values])

u_errors = []
v_errors = []

for n in n_values:
    grid = Grid(
        shape=(n, n), extent=(Lx, Ly), dtype=np.float64
    )

    u = Function(name='u', grid=grid, space_order=2)
    v = Function(name='v', grid=grid, space_order=2)
    f = Function(name='f', grid=grid, space_order=2)

    u_exact = Function(name='u_exact', grid=grid, space_order=2)
    lap_u = Function(name='lap_u', grid=grid, space_order=2)

    # One Border for the boundary points of both fields
    border = Border(grid, 1)
    eqn_v = Eq(-v.laplace, f, subdomain=grid.interior)
    eqn_u = Eq(-u.laplace, v, subdomain=grid.interior)
    bc_v = EssentialBC(v, 0., subdomain=border)
    bc_u = EssentialBC(u, 0., subdomain=border)

    tmpx = np.linspace(0, Lx, n).astype(np.float64)
    tmpy = np.linspace(0, Ly, n).astype(np.float64)
    X, Y = np.meshgrid(tmpx, tmpy)

    f.data[:] = f_fcn(X, Y)

    # TODO: add initial guess callback for mixed systems
    # The block matrix is not symmetric, so GMRES is used
    params = {'ksp_type': 'gmres', 'pc_type': 'none', 'ksp_rtol': 1e-10}
    # Each target mapped to its equations
    solve = petscsolve({v: [eqn_v, bc_v], u: [eqn_u, bc_u]},
                       solver_parameters=params)

    with switchconfig(language='petsc'):
        op = Operator(solve)
        op.apply()

    u_exact.data[:] = u_exact_fcn(X, Y)
    lap_u.data[:] = lap_u_exact_fcn(X, Y)

    # Infinity norms of the errors in u and v = -lap(u). mmax and mmin reduce
    # over all MPI ranks
    diff = Function(name='diff', grid=grid, space_order=2)
    diff.data[:] = u_exact.data[:] - u.data[:]
    u_errors.append(max(mmax(diff), -mmin(diff)))
    diff.data[:] = lap_u.data[:] - v.data[:]
    v_errors.append(max(mmax(diff), -mmin(diff)))

u_slope, _ = np.polyfit(np.log(dx), np.log(u_errors), 1)
v_slope, _ = np.polyfit(np.log(dx), np.log(v_errors), 1)

# Every rank holds the same values, so print them from rank 0 only
if grid.distributor.myrank == 0:
    print(u_errors)
    print(v_errors)
    print(f"u slope: {u_slope}")
    print(f"v slope: {v_slope}")

assert u_slope > 1.9
assert u_slope < 2.1

assert v_slope > 1.9
assert v_slope < 2.1


# The figures are made in serial runs only, so that parallel runs do not
# overwrite them
if grid.distributor.nprocs == 1:
    # Assuming dx, u_errors, v_errors are already defined
    dx = np.array(dx)
    u_errors = np.array(u_errors)
    v_errors = np.array(v_errors)

    # Convergence Plot
    plt.figure(figsize=(6, 5))
    for name, errors, slope in [('u', u_errors, u_slope), ('v', v_errors, v_slope)]:
        plt.loglog(dx, errors, 'o-', label=rf'${name}$, $\hat{{q}} = {slope:.3f}$')
    for k, errors in enumerate([u_errors, v_errors]):
        plt.loglog(dx, errors[0]*(dx/dx[0])**2, 'k--', lw=0.8,
                   label='Reference lines of slope 2' if k == 1 else None)
    plt.xlabel(r'Grid spacing $h$')
    plt.ylabel(r'$\|e\|_\infty$')
    plt.legend()
    plt.tight_layout()
    plt.savefig("biharmonic_convergence.png", dpi=200)
    print(u_errors)
    print(v_errors)


    # Use the highest resolution for plotting
    n_plot = n_values[-1]
    tmpx = np.linspace(0, Lx, n_plot)
    tmpy = np.linspace(0, Ly, n_plot)
    X, Y = np.meshgrid(tmpx, tmpy)


    plt.figure(figsize=(12, 10))

    plt.subplot(2, 2, 1)
    cp1 = plt.contourf(X, Y, u.data[:], levels=50, cmap='plasma')
    plt.colorbar(cp1)
    plt.title(f'$u$ (numerical), n={n_plot}')
    plt.xlabel('$x$')
    plt.ylabel('$y$')

    plt.subplot(2, 2, 3)
    cp2 = plt.contourf(X, Y, u_exact.data[:], levels=50, cmap='plasma')
    plt.colorbar(cp2)
    plt.title(f'$u$ (exact), n={n_plot}')
    plt.xlabel('$x$')
    plt.ylabel('$y$')

    plt.subplot(2, 2, 2)
    cp3 = plt.contourf(X, Y, v.data[:], levels=50, cmap='plasma')
    plt.colorbar(cp3)
    plt.title(f'$v$ (numerical), n={n_plot}')
    plt.xlabel('$x$')
    plt.ylabel('$y$')

    plt.subplot(2, 2, 4)
    cp4 = plt.contourf(X, Y, lap_u.data[:], levels=50, cmap='plasma')
    plt.colorbar(cp4)
    plt.title(r'$v = -\nabla^{2} u$ (exact)' + f'\n$n = {n_plot}$', fontsize=12)
    plt.xlabel('$x$')
    plt.ylabel('$y$')

    plt.tight_layout()
    plt.savefig("3_3_1_solution.png", dpi=300)
    plt.show()

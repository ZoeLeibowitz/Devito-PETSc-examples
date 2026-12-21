import os
import numpy as np

from devito import (Grid, Function, TimeFunction, Eq, Operator, switchconfig,
                    configuration, SubDomain, mmax, mmin)
from devito.petsc import petscsolve, EssentialBC
from devito.petsc.initialize import PetscInitialize


configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 2D test
# Implicit scheme (the Laplacian at the new time level). The exact solution is linear
# in t and quadratic in space, so the scheme reproduces it to machine precision
# ref - https://hplgit.github.io/num-methods-for-PDEs/doc/pub/wave/pdf/wave-4print-A4-2up.pdf?
# ref - file:///Users/zoeleibowitz/Downloads/wave-4print-A4-2up.pdf


# Run in serial, or in parallel with MPI, e.g. on 4 ranks:
# DEVITO_MPI=1 mpiexec -n 4 python3 wave_2d.py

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


sub1 = SubTop()
sub2 = SubBottom()
sub3 = SubLeft()
sub4 = SubRight()

subdomains = (sub1, sub2, sub3, sub4)


def exact(x, y, t, Lx=2.5, Ly=2.5):
    return x*(Lx - x)*y*(Ly - y)*(1 + 0.5*t)

def I(x, y):
    return exact(x, y, 0)

def V(x, y):
    return 0.5*exact(x, y, 0)

def f(x, y, t, c=1.5, Lx=2.5, Ly=2.5):
    return 2.*(1. + 0.5*t)*(y*(Ly-y)+ x*(Lx-x))*(c**2)


Lx = np.float64(2.5)
Ly = np.float64(2.5)

n = 7  # Very coarse mesh for this exact test

dx = Lx/(n-1)
dy = Ly/(n-1)


ti = 0.
tf = 18.0

c = 1.5
stability_limit = (1/np.float64(c))*(1/np.sqrt(1/dx**2 + 1/dy**2))

dt = stability_limit

C = c*dt*(1/dx)  # Courant number
nt = int((tf - ti) / dt)


grid = Grid(
    shape=(n, n), extent=(Lx, Ly), subdomains=subdomains, dtype=np.float64
)

u = TimeFunction(name='u', grid=grid, space_order=2, time_order=2, save=nt+1)

bc = Function(name='bc', grid=grid, space_order=2)

tmpx = np.linspace(0, Lx, n).astype(np.float64)
tmpy = np.linspace(0, Ly, n).astype(np.float64)

Y, X = np.meshgrid(tmpx, tmpy)

# The first two time levels are built on the whole grid with NumPy and then
# assigned, which gives each MPI rank its own part
u0 = I(X, Y)
u1 = np.zeros_like(u0)

lap = (
    u0[1:-1, :-2] +  # left
    u0[1:-1, 2:]  +  # right
    u0[:-2, 1:-1] +  # down
    u0[2:, 1:-1]  -  # up
    4.0 * u0[1:-1, 1:-1]  # center
)

# First step
u1[1:-1, 1:-1] = (
    u0[1:-1, 1:-1]
    + dt * V(X[1:-1, 1:-1], Y[1:-1, 1:-1])
    + 0.5 * (C**2) * lap
    + 0.5 * dt**2 * f(X[1:-1, 1:-1], Y[1:-1, 1:-1], 0, c)
)

u.data[0] = u0
u.data[1] = u1

t = grid.time_dim
# Coordinates of the grid points, held in Functions, so that under MPI each
# rank has the coordinates of its own part of the grid
x, y = (Function(name=f'{d.name}_coord', grid=grid, space_order=2)
        for d in grid.dimensions)
x.data[:], y.data[:] = X, Y

# Implicit scheme: the Laplacian and the source at the new time level
eqn = Eq(u.dt2, (c**2)*u.forward.laplace + 2.*(1. + 0.5*((t+1)*dt))*(y*(Ly-y)+x*(Lx-x))*(c**2), subdomain=grid.interior)


bc.data[:] = np.float64(0.0)

# Create boundary condition expressions using subdomains
bcs = [EssentialBC(u.forward, bc, subdomain=sub1)]
bcs += [EssentialBC(u.forward, bc, subdomain=sub2)]
bcs += [EssentialBC(u.forward, bc, subdomain=sub3)]
bcs += [EssentialBC(u.forward, bc, subdomain=sub4)]

solver = petscsolve(
    [eqn] + bcs,
    target=u.forward,
    solver_parameters={'ksp_rtol': 1e-12, 'ksp_type': 'cg', 'pc_type': 'none'},
    options_prefix='wave_implicit'
)

with switchconfig(log_level='DEBUG'):
    op = Operator(solver, language='petsc')
    summary = op.apply(dt=dt)

# Infinity norm of the error at every time level, largest over all of them
# (as in Langtangen and Linge 2017, Sec. 2.3.3). mmax and mmin reduce over all
# MPI ranks
e = Function(name='e', grid=grid, space_order=2)
error = 0.
for k in range(nt+1):
    e.data[:] = exact(X, Y, k*dt, Lx, Ly)
    e.data[:] = u.data[k] - e.data[:]
    error = max(error, mmax(e), -mmin(e))
# Every rank holds the same value, so print it from rank 0 only
if grid.distributor.myrank == 0:
    print(f"Largest infinity norm of the error over all time levels: {error:.2e}")
assert error < 1e-12

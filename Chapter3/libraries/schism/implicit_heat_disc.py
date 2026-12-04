# 2D heat equation of heat_2d.py (BTCS, alpha = 0.1, T = 2) on a disc of radius R
# centred at (0.5, 0.5), with u = 0 on the circle imposed by Schism immersed
# boundary stencils
# Exact solution: u = exp(-alpha^2 j01^2 t/R^2) J0(j01 r/R), where r is the distance
# from the centre and j01 is the first positive zero of the Bessel function J0
import numpy as np
import os
from scipy.special import j0, jn_zeros

from devito import Grid, Function, TimeFunction, Eq, Operator, configuration
from schism import BoundaryConditions, BoundaryGeometry, Boundary

from devito.petsc import petscsolve
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


PetscInitialize()

alpha = 0.1
T = 2.0
# GMRES, since the Schism stencils make the operator nonsymmetric (CG in heat_2d.py)
solver_parameters = {'ksp_type': 'gmres', 'pc_type': 'none', 'ksp_rtol': 1e-12}

# Disc of radius R centred at (0.5, 0.5)
R = 0.25
j01 = jn_zeros(0, 1)[0] # First positive zero of J0


def exact(X, Y, t):
    r = np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)
    # Zero outside the disc
    return np.where(r < R, np.exp(-alpha**2*j01**2*t/R**2)*j0(j01*r/R), 0.)


###################### with immersed bcs ######################
n = 101
grid = Grid(shape=(n, n), extent=(1., 1.), dtype=np.float64)

x = np.linspace(0, 1., n)
X, Y = np.meshgrid(x, x, indexing='ij')

# Signed distance function of the disc (positive inside)
sdf = Function(name='sdf', grid=grid, space_order=2)
sdf.data[:] = R - np.sqrt((X - 0.5)**2 + (Y - 0.5)**2)

u = TimeFunction(name='u', grid=grid, space_order=2)
u.data[0] = exact(X, Y, 0.)

#### Boundary setup ####
# Override default cutoff (eta =0)
bg = BoundaryGeometry(sdf, cutoff={(0, 0): 0.})
# u = 0 on the circle, so also Lap u = 0 there, since du/dt = alpha^2 Lap u
bcs = BoundaryConditions([Eq(u, 0), Eq(u.laplace, 0)])
boundary = Boundary(bcs, bg)
subs = boundary.substitutions((u.forward.dx2 , u.forward.dy2))

#### Substitute stencils into RHS ####
# BTCS as in heat_2d.py, with the derivatives replaced by the Schism stencils.
# These impose the boundary condition, so there is no EssentialBC
eqn = Eq(u.dt, alpha**2 * (u.forward.dx2 + u.forward.dy2).subs(subs))
solve_u = petscsolve(eqn, target=u.forward, solver_parameters=solver_parameters)

# #####################################
op = Operator(solve_u, language='petsc')
print(op.ccode)
nt = (n-1)**2 // 8 # dt = T/nt = 16 h^2, as in heat_2d.py
op.apply(dt=T/nt, time_M=nt-1)

# u keeps two time levels, the last one is u.data[nt % 2]
print(np.abs(u.data[nt % 2] - exact(X, Y, T)).max())

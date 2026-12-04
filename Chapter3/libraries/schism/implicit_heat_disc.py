import devito as dv
import numpy as np
import os

import sympy as sp
from schism import BoundaryConditions, BoundaryGeometry, Boundary

from devito.petsc import petscsolve
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

dv.configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


PetscInitialize()

###################### with immersed bcs ######################
grid = dv.Grid(shape=(101 , 101), extent =(1., 1.), dtype=np.float64)
sdf = dv.Function(name='sdf', grid=grid, space_order=2)
x_msh , y_msh = np.meshgrid(*[np.linspace(-0.5, 0.5, 101) for d in grid.dimensions])
sdf.data[:] = 0.25 - np.sqrt(x_msh **2 + y_msh **2)

c = 1. # Diffusion constant
dt = 0.000025 # Timestep
u1 = dv.TimeFunction(name='u1', grid=grid , space_order =2, save=1000)
u1.data[0, 40: -40 , 40: -40] = 1.

#### Boundary setup ####
zero = sp.core.numbers.Zero()

# Override default cutoff (eta =0)
bg = BoundaryGeometry(sdf, cutoff={(zero, zero): 0.})
bcs = BoundaryConditions([dv.Eq(u1, 0), dv.Eq(u1.laplace, 0)])
boundary = Boundary(bcs, bg)
subs = boundary.substitutions((u1.forward.dx2 , u1.forward.dy2))

#### Substitute stencils into RHS ####
eq = dv.Eq(u1.dt, c*u1.forward.laplace.subs(subs))
petsc = petscsolve(eq, u1.forward)

# #####################################
# Run for 1000 timesteps
op = dv.Operator(petsc, language='petsc')
print(op.ccode)
op.apply(dt=dt)

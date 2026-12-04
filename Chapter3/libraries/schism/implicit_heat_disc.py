import numpy as np
import os

from devito import Grid, Function, TimeFunction, Eq, Operator, configuration
from schism import BoundaryConditions, BoundaryGeometry, Boundary

from devito.petsc import petscsolve
from devito.petsc.initialize import PetscInitialize

import matplotlib.pyplot as plt

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


PetscInitialize()

###################### with immersed bcs ######################
grid = Grid(shape=(101 , 101), extent =(1., 1.), dtype=np.float64)
sdf = Function(name='sdf', grid=grid, space_order=2)
x_msh , y_msh = np.meshgrid(*[np.linspace(-0.5, 0.5, 101) for d in grid.dimensions])
sdf.data[:] = 0.25 - np.sqrt(x_msh **2 + y_msh **2)

alpha = 0.1
# GMRES, since the Schism stencils make the operator nonsymmetric (CG in heat_2d.py)
solver_parameters = {'ksp_type': 'gmres', 'pc_type': 'none', 'ksp_rtol': 1e-12}
dt = 0.000025 # Timestep
u = TimeFunction(name='u', grid=grid , space_order =2, save=1000)
u.data[0, 40: -40 , 40: -40] = 1.

#### Boundary setup ####
# Override default cutoff (eta =0)
bg = BoundaryGeometry(sdf, cutoff={(0, 0): 0.})
bcs = BoundaryConditions([Eq(u, 0), Eq(u.laplace, 0)])
boundary = Boundary(bcs, bg)
subs = boundary.substitutions((u.forward.dx2 , u.forward.dy2))

#### Substitute stencils into RHS ####
# BTCS as in heat_2d.py, with the derivatives replaced by the Schism stencils.
# These impose the boundary condition, so there is no EssentialBC
eqn = Eq(u.dt, alpha**2 * (u.forward.dx2 + u.forward.dy2).subs(subs))
solve_u = petscsolve(eqn, target=u.forward, solver_parameters=solver_parameters)

# #####################################
# Run for 1000 timesteps
op = Operator(solve_u, language='petsc')
print(op.ccode)
op.apply(dt=dt)

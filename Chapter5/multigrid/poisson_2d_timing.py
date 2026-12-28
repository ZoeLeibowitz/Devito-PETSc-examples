import os
import sys

import numpy as np

from devito import (Grid, Function, Eq, Operator, switchconfig,
                    configuration, SubDomain, Border)

from devito.petsc import petscsolve, EssentialBC, GridHierarchy
from devito.petsc.initialize import PetscInitialize

configuration['compiler'] = 'custom'
os.environ['CC'] = 'mpicc'


# 2D test, geometric multigrid (Chapter 5)
# Solving -u_xx - u_yy = f(x,y), the 2D Poisson problem of Chapter 3
# Dirichlet BCs: u(0,y) = 0, u(1,y)=-e^y, u(x,0) = -x, u(x,1)=-xe
# Manufactured solution: u(x,y) = -xe^(y), with corresponding RHS f(x,y) = xe^(y)
# ref - https://github.com/bueler/p4pdes/blob/master/c/ch6/fish.c
#

# One solve with cg, without a preconditioner (none) or with multigrid (mg), to be
# timed with PETSc's -log_view. The time is that of the SNESSolve event.
#
# Usage: python3 poisson_2d_timing.py <n> <none or mg> -log_view


# for thesis results run this:
# export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# run() {
#   echo "n=$1 $2"
#   python3 poisson_2d_timing.py $1 $2 -log_view 2>/dev/null | grep -E "^(iterations|SNESSolve)" | cut -c1-45
# }

# for rep in 1 2 3; do
#   echo "=== repeat $rep"
#   for n in 17 33 65 129 257 513 1025; do
#     run $n none
#     run $n mg
#   done
#   run 2049 mg
#   run 4097 mg
# done


# on psycic-frog machine I ran this:
# cd ~/projects/ch5_timing
# mkdir -p tmp
# DOCK="docker run --rm --ipc=host --cap-add=SYS_NICE -u $(id -u):$(id -g) -v $PWD:/work -w /work -e HOME=/work -e TMPDIR=/work/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 zoeleibowitz/devito-petsc:geometric_multigrid mpiexec -n 1 --bind-to core"

# run() {
#   echo "n=$1 $2"
#   $DOCK python3 poisson_2d_timing.py $1 $2 -log_view 2>>errors.txt | grep -E "^(iterations|SNESSolve)" | cut -c1-45
# }

# for rep in 1 2 3; do
#   echo "=== repeat $rep"
#   for n in 17 33 65 129 257 513 1025; do
#     run $n none
#     run $n mg
#   done
#   run 2049 mg
#   run 4097 mg
# done 2>&1 | tee timings.txt


n = int(sys.argv[1])
solver = sys.argv[2]

# Passes the command line options, such as -log_view, on to PETSc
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

grid = Grid(
    shape=(n, n), extent=(Lx, Ly), dtype=np.float64
)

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

prefix = f'poisson_2d_{solver}'
solver_parameters = {'ksp_rtol': RTOL, 'ksp_type': 'cg', 'pc_type': solver}

if solver == 'none':
    petsc = petscsolve(
        exprs, target=u, solver_parameters=solver_parameters,
        options_prefix=prefix
    )
else:
    # Full depth hierarchy: coarsen by two until the coarsest grid is 3 x 3
    hierarchy = GridHierarchy(grid, nlevels=int(np.log2(n - 1)))
    petsc = petscsolve(
        exprs, target=u, hierarchy=hierarchy,
        solver_parameters=solver_parameters, options_prefix=prefix
    )

with switchconfig(log_level='DEBUG'):
    op = Operator(petsc, language='petsc')
    summary = op.apply()

iters = summary.petsc[('section0', prefix)].KSPGetIterationNumber
print(f'iterations {iters}')

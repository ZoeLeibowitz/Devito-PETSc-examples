#!/bin/bash
# Convergence of the 3D Poisson problem in serial and on 2, 4 and 8 MPI ranks,
# inside the thesis CI Docker image. Runs from this script's folder; each run
# saves results/poisson_3d_P<P>.json for plot_convergence.py.
# Usage: bash run_verification.sh
# Settings: PROCS="2 4 8" (the parallel runs, after the serial one)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROCS=${PROCS:-"2 4 8"}
IMG=zoeleibowitz/devito-petsc:geometric_multigrid
mkdir -p "$HERE/results" "$HERE/tmp"
DOCK="docker run --rm --ipc=host --cap-add=SYS_NICE -u $(id -u):$(id -g) -v $HERE:/work -w /work -e HOME=/work -e TMPDIR=/work/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1"
# The serial reference, with no DEVITO_MPI and no mpiexec
$DOCK $IMG python3 poisson_3d_mpi.py > "$HERE/results/poisson_3d_P1.out" 2>&1
echo "serial exit=$?"
for P in $PROCS; do
  $DOCK -e DEVITO_MPI=1 $IMG mpiexec --oversubscribe -n "$P" \
    python3 poisson_3d_mpi.py > "$HERE/results/poisson_3d_P$P.out" 2>&1
  echo "P=$P exit=$?"
done

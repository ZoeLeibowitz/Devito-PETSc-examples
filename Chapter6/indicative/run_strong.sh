#!/bin/bash
# Indicative timings for poisson_3d_mpi.py: CG without a preconditioner, rtol 1e-12,
# each run timed with PETSc -log_view, inside the thesis CI Docker image.
# Runs from this script's folder, so the Chapter6 folder can be copied to any
# machine with Docker and run there.
# Usage: bash run_strong.sh <run name>, e.g. strong_devito_20261216
# Settings (environment variables, psychic-frog's values by default):
#   PROCS="1 2 3 4 8 16 24"   numbers of MPI ranks
#   REPEATS=3                 repeats of each run
#   N=257                     grid points in each dimension
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:?usage: bash run_strong.sh <run name>}
PROCS=${PROCS:-"1 2 3 4 8 16 24"}
REPEATS=${REPEATS:-3}
N=${N:-257}
IMG=zoeleibowitz/devito-petsc:geometric_multigrid
OUT=logs/$NAME/devito
mkdir -p "$HERE/$OUT" "$HERE/tmp"
DOCK="docker run --rm --ipc=host --cap-add=SYS_NICE -u $(id -u):$(id -g) -v $HERE:/work -w /work -e HOME=/work -e TMPDIR=/work/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1"
MPI="mpiexec --map-by l3cache --bind-to core"
for rep in $(seq 1 "$REPEATS"); do
  for P in $PROCS; do
    name=n${N}_P${P}_rep${rep}
    $DOCK -e DEVITO_MPI=1 -e PETSC_OPTIONS="-log_view :$OUT/$name.txt" $IMG \
      $MPI -n "$P" python3 poisson_3d_mpi.py "$N" > "$HERE/$OUT/$name.out" 2>&1
    echo "devito $name exit=$?"
  done
done
echo "Done. After run_streams.sh ... after, make the table with:"
echo "   python3 indicative_table.py $OUT logs/<streams run name>"

#!/bin/bash
# STREAM memory bandwidth (PETSc's make streams) on 1 to NPMAX MPI ranks, inside
# the thesis CI Docker image, with the same process placement as run_strong.sh.
# Also records the image id and the machine load.
# Usage: bash run_streams.sh <run name> <label>, e.g. streams_20261216 before
# Settings: NPMAX=24 (the number of cores), REPEATS=3
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:?usage: bash run_streams.sh <run name> <label>}
LABEL=${2:?usage: bash run_streams.sh <run name> <label>}
NPMAX=${NPMAX:-24}
REPEATS=${REPEATS:-3}
IMG=zoeleibowitz/devito-petsc:geometric_multigrid
OUT=$HERE/logs/$NAME
mkdir -p "$OUT"
docker inspect -f '{{.Id}} {{.Created}}' $IMG > "$OUT/image.txt"
uptime > "$OUT/uptime_$LABEL.txt"
for rep in $(seq 1 "$REPEATS"); do
  docker run --rm -u root --ipc=host --cap-add=SYS_NICE \
    -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 $IMG \
    bash -c "cd \$PETSC_DIR && make streams NPMAX=$NPMAX MPI_BINDING='--map-by l3cache --bind-to core'" 2>&1 \
    | grep -a -E "^ *[0-9]+ |failed|unrecognized" > "$OUT/${LABEL}_rep${rep}.txt"
  echo "streams $LABEL rep $rep: $(tail -1 "$OUT/${LABEL}_rep${rep}.txt")"
done

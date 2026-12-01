# Run the backward facing step for all the Reynolds numbers in the thesis
# bash run_all.sh

cd "$(dirname "$0")" || exit 1
mkdir -p results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for re in 100 200 300 400 500 600 700 800; do
    name="re${re}_101x101_dt0.0075"
    if [ -e "results/$name.json" ]; then
        echo "Re = $re skipped, results/$name.json already exists"
    else
        nohup python run_step.py $re 101 101 0.0075 > "results/log_$name.txt" 2>&1 &
        echo "Re = $re started"
    fi
done

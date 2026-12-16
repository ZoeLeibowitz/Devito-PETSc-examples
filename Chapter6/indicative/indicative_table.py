"""
The thesis table of indicative timings (Table tab:mpi-timings), from the logs
of run_strong.sh and run_streams.sh, as the LaTeX rows of the table.

Usage: python3 indicative_table.py <timing folder> <streams folder>
For the thesis table, from this folder:
    python3 indicative_table.py logs/strong_devito_20261216/devito logs/streams_20261216
"""
import glob
import os
import re
import sys
from collections import defaultdict


def read_runs(folder):
    """Number of ranks -> list of (KSPSolve time, iterations), one per run."""
    runs = defaultdict(list)
    # The -log_view files of run_strong.sh, e.g. n257_P8_rep1.txt
    for log in sorted(glob.glob(os.path.join(folder, 'n*_P*_rep*.txt'))):
        text = open(log).read()
        ranks = re.search(r' with (\d+) process', text)
        ksp = re.search(r'^KSPSolve\s+(\d+)\s+\S+\s+(\S+)', text, re.M)
        if not (ranks and ksp) or int(ksp.group(1)) != 1:
            print(f'Skipping {log}: not the -log_view of one solve')
            continue
        # poisson_3d_mpi.py prints its iterations as a list, e.g. "[1234]"
        out = log[:-len('.txt')] + '.out'
        found = re.findall(r'^\[(\d+)\]$', open(out).read(), re.M) \
            if os.path.exists(out) else []
        its = found[-1] if found else '?'
        runs[int(ranks.group(1))].append((float(ksp.group(2)), its))
    return runs


def read_streams(folder):
    """Number of ranks -> the best STREAM rate (MB/s) over all repeats."""
    best = {}
    for log in sorted(glob.glob(os.path.join(folder, '*_rep*.txt'))):
        for line in open(log):
            fields = line.split()
            # Lines such as " 24  91992.9   Rate (MB/s)    2.3"
            if len(fields) >= 2 and fields[0].isdigit():
                P, rate = int(fields[0]), float(fields[1])
                best[P] = max(rate, best.get(P, 0.0))
    return best


if len(sys.argv) != 3:
    sys.exit(__doc__)
runs, streams = read_runs(sys.argv[1]), read_streams(sys.argv[2])

# The fastest repeat for each number of ranks, against the best STREAM rate
t1, b1 = min(runs[1])[0], streams[1]
lines = ['% P & Time (s) & Speedup & STREAM (GB/s) & STREAM ratio']
for P in sorted(runs):
    t = min(runs[P])[0]
    lines.append(f'{P} & {t:.1f} & {t1 / t:.2f} & {streams[P] / 1000:.1f} '
                 f'& {streams[P] / b1:.2f} \\\\')

# Check that every run took the same number of iterations
its = {r[1] for P in runs for r in runs[P]}
repeats = {len(runs[P]) for P in runs}
lines.append(f'% {sum(len(r) for r in runs.values())} runs, '
             f'{"/".join(map(str, sorted(repeats)))} repeats on each number '
             f'of ranks, iterations: {"/".join(sorted(its))}')

table = '\n'.join(lines)
with open(os.path.join(sys.argv[1], 'indicative_table.txt'), 'w') as fh:
    fh.write(table + '\n')
print(table)

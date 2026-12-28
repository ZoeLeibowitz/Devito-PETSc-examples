import matplotlib.pyplot as plt

# Table of the timings in timings.txt, the output of poisson_2d_timing.py on
# each grid with cg (none) and cg with multigrid (mg), repeated three times.
#
# timings.txt has three lines for each solve:
#   n=17 none
#   iterations 54
#   SNESSolve              1 1.0 1.8549e-04 1.0 1

iters = {}
times = {}

with open('timings.txt') as f:
    for line in f:
        words = line.split()
        if line.startswith('n='):
            n = int(words[0][2:])
            solver = words[1]
        elif line.startswith('iterations'):
            iters[n, solver] = int(words[1])
        elif line.startswith('SNESSolve'):
            # The fourth column is the time in seconds. Keep all the repeats
            times.setdefault((n, solver), []).append(float(words[3]))

header = ['n', 'CG its', 'CG+MG its', 'CG (ms)', 'CG+MG (ms)',
          'CG (us/N)', 'CG+MG (us/N)', 'CG / CG+MG']
rows = []

for n in sorted({n for n, _ in times}):
    N = n**2
    # The fastest of the repeats
    mg = min(times[n, 'mg'])
    if (n, 'none') in times:
        cg = min(times[n, 'none'])
        rows.append([n, iters[n, 'none'], iters[n, 'mg'],
                     f'{1e3*cg:.4g}', f'{1e3*mg:.4g}',
                     f'{1e6*cg/N:.3f}', f'{1e6*mg/N:.3f}', f'{cg/mg:.2f}'])
    else:
        # The finest grids are solved with multigrid only
        rows.append([n, '-', iters[n, 'mg'], '-', f'{1e3*mg:.4g}',
                     '-', f'{1e6*mg/N:.3f}', '-'])

for row in [header] + rows:
    print(''.join(f'{str(i):>19}' for i in row))

fig, ax = plt.subplots(figsize=(13, 4))
ax.axis('off')
table = ax.table(cellText=rows, colLabels=header, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.6)
plt.savefig('timing_table.png', dpi=200, bbox_inches='tight')

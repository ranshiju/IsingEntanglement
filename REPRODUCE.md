# Reproduction guide

Run all commands from the source checkout after installing `python -m pip install ".[figures]"`. Use a separate output directory when comparing runs. Python assertions must be enabled. The scripts use no remote services.

Run `python reproduce/verify.py` to check the example, run unit tests, rebuild all figures and tables and replay the archived controls. The PyTorch test is optional and runs when the optimizer extra is installed.

## Archived data path

~~~bash
python reproduce/tables.py
python reproduce/figures.py
python -m unittest discover -s tests -v
~~~

The figure command includes the table step. It writes PDFs, PNGs, intermediate summaries and five CSV tables in `out/`.

| Output | Calculation |
|---|---|
| Fig. 1 | Permute the eight-site Majorana matching after each ideal nested kick and drift. Check that the cross counts are 0, 2, 4, 6 and 8. |
| Fig. 2 | Pivot the 256 labeled schedules by their six-bit tree masks. Check the 64/192 depth split. Draw two examples with the same crossing bonds. |
| Fig. 3 | Plot the first-time maximum and the two-time difference quotient for 21 representatives. Retain the fixed thresholds 3.70 and 0.05. |
| Fig. 4 | Compute class minima, maxima, and differences of maxima from the two independent 101-point scans. Audit the pulse values against density-matrix results. |
| Table I | Interpolate the 3.99-ebit crossing before and after nine bisections of the same control shape. Report the upper endpoint and its entropy. |
| Tables II and III | Read the eight-start results and align the seven 16-start reruns by label. |
| Table IV | Match both times by label and graph mask, then compute g = (E₂.₄ − E₂.₀)/0.4 in ebits per t₀ using unrounded inputs. |
| Table V | Pivot the nine runs by label and regularization weight. Subtract the minimum of each row from its maximum. |

## Recalculate the spin protocols

~~~bash
export OPENBLAS_NUM_THREADS=4
python reproduce/check_protocols.py out/protocols
python reproduce/finite_chain_pulses.py out/finite
python reproduce/mixed_tree_scan.py data/trees/tree_tree_topology.csv out/noise
python reproduce/mixed_matched.py data/trees/tree_tree_topology.csv out/noise
~~~

The chain and tree script uses a second implementation of the binary generator updates and checks them against full spin evolution for both signs of J. The finite-width script compares Majorana covariances and full spin vectors for 2–10 sites and continues the covariance calculation to 32 sites. The two noise scripts check 216 and 2,048 density-matrix outputs, respectively. The reference scans used NumPy 1.26.4 and SciPy 1.15.2. Compare entropies to within 10⁻¹⁰. Degenerate maximizing pulses can differ across builds.

The tests also compute the exact two-layer maximum for all 4,096 internal masks and replay the stored witnesses. They verify the quarter-turn solutions by their induced Clifford action. This avoids repeating a brute-force enumeration of all redundant pulse patterns.

## Table I controls

Run `python reproduce/check_crossings.py` with NumPy and SciPy. It independently propagates the six kick schedules and the 226-sample field at all 77 distinct protocol/time pairs. It checks both endpoints of every archived bracket. The lower point on a trajectory does not establish a lower bound on achievable time.

The same command checks five additional fields on mask 2665. These came from five bisections of the original [2.86, 2.88] interval, optimizing a new field at each time with seed 42 and λ = 0.05. The final bracket in units of t₀ is [2.878125, 2.87875]. Linear interpolation gives 2.878521 with Strang steps and 2.878478 with direct evolution under the full Hamiltonian. The comparison tests the original field search. Table I follows a single selected field through nine bisections, giving 2.878251. Keep the two procedures separate when estimating the interpolation error.

To repeat the searches, first install the package with the PyTorch extra. The commands below use a fresh working directory on Linux, Python 3.12, a C++17 compiler and up to six CPU workers. The reference run used NumPy 1.26.4 and SciPy 1.15.2. Search results depend on the floating-point environment. Use an empty output directory for each repeat.

~~~bash
python -m pip install ".[optimize]"
src="$PWD/reproduce/refinement"
mkdir -p out/refinement
cd out/refinement
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
g++ -O3 -march=native -fno-math-errno -std=c++17 -fPIC -shared "$src/fast_x_adjoint.cpp" -o fast_x_adjoint.so
python "$src/crossing_controls.py" 42 1200 80 s42
python "$src/crossing_controls.py" 314 1200 80 s314
python "$src/transfer_controls.py" transfer 1800 5
python "$src/polish_controls.py"
python "$src/check_field_grid.py" 2.86 2.87 2.8775 2.87875 2.88
python "$src/check_field_grid.py" 2.875 2.878125 2.8784375 2.87859375 2.87890625
python "$src/field_replay.py" fields
python "$src/final_controls.py"
cd ../..
~~~

The kick search minimizes duration subject to an entropy of 3.99 ebits. It alternates three augmented Lagrangian stages with penalty parameters 30, 100 and 300. Each pass starts with multiplier 5. The two initial searches split existing segments, add perturbations and try fresh random starts. The next pass also transfers schedules downwards by dropping short intervals and merging adjacent rotations. The last two passes add the 160-segment case and test the effect of 2,400 further iterations per stage. The last script uses the field training time chosen in the reference run, evaluates the full piecewise-constant Hamiltonian and writes the bracket histories to `final/`. Some searches exhaust their iteration budget. The reported gain with resolution includes the effects of local optimization and initialization.

## Original numerical scans and representative networks

Install a compatible PyTorch build for your device, then run the short CPU check.

~~~bash
python -m pip install ".[optimize]"
python reproduce/optimize.py smoke
python -m unittest discover -s tests -p test_optimization.py
~~~

The smoke run checks the execution paths with deliberately tiny budgets. To perform full searches, run the following separately on appropriate hardware. Each job can take many GPU hours. The commands save NumPy archives under `out/controls/`. Supply `--out` for an alternate destination. These jobs do not change the archived inputs used by the figure and table commands.

~~~bash
python reproduce/optimize.py kicks --device cuda
python reproduce/optimize.py fields --device cuda
python reproduce/optimize.py field-checks --device cuda
python reproduce/optimize.py representatives --device cuda
~~~

- **Kicks** follows the descending warm-start scan for the five-segment bracket, comparing 3–5 segments with fixed and variable durations. The 7- and 9-segment brackets use separate variable-duration searches. Defaults are 32 starts, 3,000 steps and base seed 42. Durations in the saved array are in units of t₀ and angles are in radians.
- **Fields** uses the single-start VEEF kernel at the sampled times on mask 2665. The resolution target is round(T/0.01) in units with |J| = 1. The field array has axes start, step, site. Entries are coefficients of X, with no extra factor of 1/2. Duration per step is T/K.
- **Field-checks** repeats the five independent single-start optimizations at the recorded bisection times, in the original order. It keeps those times fixed even if a new optimizer trajectory would have chosen a different midpoint.
- **Representatives** repeats the 21 networks at the two times, the 16-start refinements and the regularization tests. The L1 penalty uses mean absolute field. Only masks and settings enter the optimizer. Topological class labels are used in scoring.

### Reproducibility details

The original Adam fast-X scan uses independent per-start seeds 42 + 9973s. Batched VEEF draws the entire initial tensor from **one CPU generator seeded with 42**. Keep batch size and order fixed. Later stages interpolate earlier fields. The path at 2.4t₀ is 10 → 20 → 40 → 80 → 160 → 188. The reference VEEF kernels retain the post-update field when the pre-update entropy improves and evaluate the retained field again before reporting. For batched VEEF, optimization stops when all starts have reached their patience limit at least once or the iteration budget expires.

The reference kernels use complex128 arithmetic. Optimizer trajectories can depend on device, linear algebra libraries and PyTorch version. The reported scores are numerical observations. A replay of the archived table and an independent optimization answer different reproducibility questions.

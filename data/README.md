# Data dictionary

All paths below are relative to this directory. CSV files use a header and LF line endings. Energies use |J| = 1. Entropies and base-two logarithmic negativities are computed across sites 1–4 versus 5–8, except in the variable-length open-chain file.

## Graphs and kicks

The crossing edges are always (3,6) and (4,5). Internal graph masks encode edges in the following order from least to most significant bit.

~~~text
1–2  1–3  1–4  2–3  2–4  3–4  5–6  5–7  5–8  6–7  6–8  7–8
~~~

A graph ID is the letter c followed by its hexadecimal mask. In a binary kick mask, bit j−1 indicates a π/2 rotation of site j. The archived ensemble used the opposite convention. The original integer is preserved separately so the transformation can be checked.

| File | Contents |
|---|---|
| trees/ensemble_bin_L2.csv | All 4,096 masks. The explicit optimal_pulse_pattern uses site 1 in the low bit. The original legacy_msb_pattern uses site 1 in the high bit. |
| trees/tree_tree_X4.csv | Optimal quarter-turn patterns. Two bits per site encode 0, 1, 2 or 3 quarter turns, starting at the low end. |
| trees/tree_tree_topology.csv | Labeled internal tree types, distances, two-layer yields and depths. |
| trees/tree_schedules.csv | Edges on each side and chronological one-based site lists. Use two_layer_P1 for E2_max. For four ebits use for_4_P1 then for_4_P2. An empty second kick column means stop at two layers. The count of successful three-layer candidates matters only if depth_for_4 is 3. |
| trees/paired_orbits.csv | Smallest mask under matching-preserving relabelings. Empty VEEF_sample denotes a class outside the 21-representative test. |

## Coherent finite pulses and dephasing

- **open_chain.csv** contains the chain size, sign of J, driven set, width as a fraction of t₀, entropy, deficit, largest local covariance singular value and independent spin check when available.
- **noise/mixed.csv** contains two sweeps, one varying the initial X polarization m (η in the paper) at x = 0 and one varying x = γt₀ at m = 1. The ideal point occurs in both. The fields first and best give one-layer and optimized two-layer logarithmic negativity. The pulse column records a maximizing binary mask. The final two columns restrict kicks to interface sites or to exactly sites 3, 4, 5.
- **noise/validation.csv** compares selected Walsh-transform scores with direct partial-transpose diagonalization.
- **noise/matched.csv** includes the matched-state comparison and two additional checks at low polarization. The prep and noise runs share the same midpoint state on each graph when m = exp(−x) in the preparation-only run and x denotes the noisy run's dephasing strength.

## Numerical controls

The current Table I uses these files under **controls/**.

| Input | Meaning |
|---|---|
| brackets.csv | At each resolution, step 0 gives a bracket of width 0.05 and steps 1–9 halve it. Times are in units of t₀. The fixed shapes are the same for all ten rows of each series. |
| kicks.csv | Read each group by segment number. Evolve for the listed fraction of the total time, then rotate sites 1–8 about X through the listed angles in radians. The last row has zero angles. |
| field.csv | 226 consecutive rows of eight X-field amplitudes in units of the coupling magnitude. Each row acts for T/226 together with the Ising drift. The selected field was optimized at T/t₀ = 2.8784375. |
| field_checks.csv | Comparison of symmetric splitting and direct piecewise-constant Hamiltonian evolution at ten training times. |
| budget.csv | The crossing of each selected kick schedule before and after the last optimization pass. A final solver status of 1 indicates the iteration limit in the last penalty stage. |

Two additional files document a separate GPU check of the original VEEF bracket. These data do not enter Table I.

| Input | Meaning |
|---|---|
| gpu_checks.csv | Five successive midpoint times in units of t₀ and their step counts. E_Strang is the GPU result, E_replay the independent spin replay of the splitting, and E_expm the full piecewise-constant Hamiltonian calculation. The last column is E_expm minus E_Strang in ebits. |
| gpu_fields.csv | One independently optimized field per midpoint, ordered by one-based step. Columns h1 through h8 are X coefficients on sites 1 through 8. Use a duration T/K for every step. |

The remaining files in **controls/** contain the scan points and run summaries for the original searches and the two-time diagnostic. They retain full available precision. The kick data are filtered to mask 2665. Host-specific timings and redundant historical grouping or seed labels were omitted where unnecessary. The total elapsed time in the field summaries is retained for the refinement criterion.

| Inputs | Use |
|---|---|
| kick_fine_combined.csv | Original five-segment bracket at 2.85 and 2.90 from the same warm-start sweep. |
| kick_C_M79_T2.85.csv, kick_M_convergence.csv | Original independent seven- and nine-segment brackets. The separate five-segment point at 2.90 does not belong to the warm-start sweep. |
| veef_c2665_fine_lam0.05.csv | Original VEEF bracket at 2.86 and 2.88. |
| stage2_T2.0t0_summary.csv | Eight starts per representative. E_std is the population standard deviation. |
| stage2_refined_T2.0t0.csv | Seven 16-start reruns at the first time. |
| stage2b_T2.4t0_summary.csv, stage2c_T2.4t0_summary.csv | Nine initial cases and twelve additional cases at the second time. |
| stage2c_full_scored.csv | Rounded diagnostic values from the original scoring run, used for validation. |
| lambda_robustness_summary.csv | Three regularization weights on each of three representatives. |

Run summaries are sufficient to recreate the plotted statistics. The selected Table I controls are included. Individual restart traces for the original scans are outside this snapshot.

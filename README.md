# IsingEntanglement

**How much entanglement can a fixed interface add the second time it is used?**

Keep the two orange Ising bonds fixed. Start all eight spins in the plus state and apply one Ising layer of duration $t_0 = \pi/(4|J|)$. **All three networks generate exactly two ebits across the dashed cut in the first layer.** How much can the second layer add? Apply a simultaneous X rotation by π/2 to the circled sites, then repeat the Ising layer for the same duration.

![All three networks generate 2 ebits in layer one. Pulsing sites 3, 4 and 5 gives gains of 0 and 1 ebit on the left and middle networks. Pulsing sites 3, 4, 5 and 6 on the right gives 2 more ebits.](docs/reuse.png)

In the first network, both interiors connect to the upper crossing bond. Move just one internal link, from (6,7) to (5,7), and the two interiors now connect to different crossing bonds. **With exactly the same pulse on sites 3, 4 and 5, that one change unlocks an extra ebit.** Both internal ranks stay at one. In the third network, each side can supply both crossing bonds independently. The second layer adds two more ebits.

## What sets the gain?

**Interface capacity** limits how fast the fixed couplings can generate entanglement. For pure fermionic Gaussian dynamics, we bound the total speed of the entanglement angles by half the sum of the singular values of the cross-boundary Majorana coupling matrix. Uniform Ising chains attain this bound with instantaneous X pulses.

**Architectural replenishment** describes how the internal connections bring fresh degrees of freedom to the interface. Consider two Ising layers of duration $t_0$ starting from the all-plus state, with simultaneous X quarter-turns available at the interface. Suppose the crossing adjacency is square and invertible over GF(2). The second layer can repeat the full first-layer yield exactly when the interface-to-interior adjacency matrices on both sides have full row rank over GF(2). For two disjoint crossing bonds, the code also computes the exact gain when reuse is incomplete.

## How much does the target matter?

Among all 256 labeled pairs of four-site trees with these crossing bonds, **234** reach at least three ebits in two layers. Only **64** reach four. The [pulse table](data/trees/tree_schedules.csv) gives a shortest four-ebit protocol for every pair under binary X control.

With mixed inputs or local dephasing, the network ranking can change when entanglement is measured by logarithmic negativity. The [reproduction guide](REPRODUCE.md) covers these scans, finite-width pulses and numerical optimization with finer time resolution.

## Try the three networks

From the repository root, create an environment with Python 3.10 or later. The basic package needs NumPy and SciPy.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/quickstart.py
python -m unittest discover -s tests -v
~~~

On Windows, activate with `.venv\Scripts\Activate.ps1`. The optimizer test skips automatically if PyTorch is absent.

~~~python
from ising_entanglement import from_mask, entropy, optimal_two_layer

for mask, sites in [(2665, (3, 4, 5)), (2281, (3, 4, 5)), (876, (3, 4, 5, 6))]:
    graph = from_mask(mask)
    first = entropy(graph)
    total = entropy(graph, [sites])
    best, _ = optimal_two_layer(graph)
    assert total == best
    print(mask, first, sites, total - first, total)
~~~

Each row gives the graph mask, first-layer entropy, pulse sites, second-layer gain and final entropy. Entropies and gains are in ebits. The binary rank test verifies that each displayed pulse attains the maximum over arbitrary on-site X angles. Optimal pulses can be nonunique. For example, pulsing only sites 3 and 4 also gives a final entropy of two ebits on the left network.

## Reach four ebits on the left network

~~~python
from ising_entanglement import Network, interface, optimal_two_layer, tree_schedule, entropy

edges = [(j, j+1) for j in range(1, 8)] + [(3, 6)]
g = Network(8, edges, left=[1, 2, 3, 4])
print(interface(g).capacity)       # 2 ebits per Clifford layer
print(optimal_two_layer(g))        # (2, (3, 4))
kicks = tree_schedule(g)
print(kicks)                       # ((2, 3, 4, 6, 7), (3, 4, 6))
assert entropy(g, kicks) == 4
~~~

Sites start at **1**. Prepare the all-plus product state. Run one Ising layer, apply the first kick on the listed sites simultaneously, run a second layer, apply the next kick, and finish with one layer. The example takes three layers. A kick rotates each selected spin by π/2 about X. A layer lasts t₀ = π/(4|J|) under H = J Σ ZᵢZⱼ over all edges. No final kick is needed.

## Choose the calculation

| Function | Result and scope |
|---|---|
| `capacity(k_ab)` | Half the nuclear norm of a real cross-boundary Majorana block, in angular units per time. Its speed interpretation assumes pure Gaussian dynamics. |
| `interface(g)` | Cut rank and the two internal ranks over GF(2). The full-reuse test assumes a nonempty invertible square cross-adjacency. |
| `optimal_two_layer(g)` | Exact maximum and attaining kick for two disjoint crossing bonds, equal Clifford-time layers and one midpoint product of X rotations. |
| `tree_schedule(g)` | Minimum-depth four-ebit schedule for the eight-site tree pairs with crossing bonds (3,6) and (4,5). Tests at most 16 three-layer candidates after the two-layer test. |
| `entropy(g, kicks)` | Exact stabilizer entropy in ebits for a sequence of binary kicks. |
| `spin_entropy(*chain(6, ring=True))` | Direct spin evolution, including the terminal half layer on this ring. |
| `finite_entropy(8, 0.1)` | Open-chain output at 4t₀ for centered global pulses of width 0.1t₀. Choose `mode="nested"` for shrinking support. |
| `best_binary(g, eta=1, x=0.1)` | Best two-layer logarithmic negativity and midpoint sites, enumerating all subsets for up to ten spins. |
| `logarithmic_negativity(g, sites, eta, x)` | Evaluate a specified binary pulse using a Walsh transform. The initial X polarization is η and x = γt₀ measures local Z dephasing per layer. |
| `optimization.fast_x`, `optimization.veef` | Numerical eight-site controls for the 4+4 cut, with no claim of a global optimum. |

## Rebuild the paper results

Version 0.1.0 accompanies *Interface Capacity and Architectural Replenishment in Entanglement Generation on Ising Networks* by Shi-Ju Ran.

~~~bash
python -m pip install ".[figures]"
python reproduce/figures.py
~~~

To also run the quick example, unit tests and control replays in one command, use `python reproduce/verify.py` after installing the figures extra.

The figure script writes four figures and five tables to `out/`. Figures 1–3 are programmatic redrawings. Their layouts and graphical details differ from the manuscript. Figure 4 uses the original plotting procedure. The tables use archived optimizer results, so no GPU or optimization run is needed. For full recalculation see [Reproduction guide](REPRODUCE.md) and [Data dictionary](data/README.md).

To regenerate the [three-network illustration](docs/reuse.png) at the top of this page, run `python reproduce/interface_demo.py`. It writes PNG and PDF files to `out/`.

The two-time numerical diagnostic covers **21 tested representatives**. Preserving the physical matching yields **27 equivalence classes**. The discrete and noisy scans cover all 256 labeled graphs. Table I follows six kick resolutions from 5 to 160 segments. The 160-segment protocol produces 3.990013 ebits at 2.7213867188 t₀. The regularized field example crosses 3.99 ebits near 2.87825 t₀. Both are feasible protocols. The global minimum time remains open.

At fixed total time, arbitrarily many instantaneous X kicks and piecewise-constant X fields with no common amplitude bound have the same supremum of entanglement. The later crossing found by the regularized field search therefore describes the chosen field. Run `python reproduce/check_crossings.py` to replay all 77 samples of Table I and the [five independent field optimizations](data/controls/gpu_checks.csv).

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata. When reporting results, include the software revision, controls, cut and target. This software is distributed under the [MIT License](LICENSE).

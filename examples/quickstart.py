"""Quick example using the six-site ring and two eight-site networks."""

from ising_entanglement import (
    Network,
    chain,
    entropy,
    finite_entropy,
    from_mask,
    interface,
    optimal_two_layer,
    spin_entropy,
    tree_schedule,
)

print("Six-site ring:", spin_entropy(*chain(6, ring=True)), "ebits")
print("Six-site open chain, width 0.1 t0:", finite_entropy(6, 0.1))
path = Network(8, [(j, j + 1) for j in range(1, 8)] + [(3, 6)], (1, 2, 3, 4))
assert path == from_mask(2665)
for graph in (path, from_mask(2281)):
    two, pulse = optimal_two_layer(graph)
    kicks = tree_schedule(graph)
    print(
        "Cut rank:",
        interface(graph).capacity,
        "two layers:",
        two,
        "kick:",
        pulse,
        "four-ebit schedule:",
        kicks,
    )
    assert entropy(graph, [pulse]) == two
    assert entropy(graph, kicks) == 4

"""Binary stabilizer calculations. Site 1 is the least significant bit."""

from dataclasses import dataclass
from itertools import combinations, product
from numbers import Integral


def _bits(sites, n):
    x = 0
    for j in sites:
        if not isinstance(j, Integral) or not 1 <= j <= n:
            raise ValueError(f"Expected a site from 1 through {n}, got {j!r}")
        bit = 1 << (int(j) - 1)
        if x & bit:
            raise ValueError(f"Duplicate site {j}")
        x |= bit
    return x


def _rank(rows):
    pivots = {}
    for x in rows:
        while x:
            k = x.bit_length()
            if k not in pivots:
                pivots[k] = x
                break
            x ^= pivots[k]
    return len(pivots)


@dataclass(frozen=True)
class Network:
    """A simple undirected graph on sites 1..n with a nonempty proper left side."""

    n: int
    edges: tuple
    left: tuple

    def __post_init__(self):
        if not isinstance(self.n, Integral) or self.n < 2:
            raise ValueError("At least two sites are required")
        object.__setattr__(self, "n", int(self.n))
        left = tuple(sorted(self.left))
        _bits(left, self.n)
        if not 0 < len(left) < self.n:
            raise ValueError("Both sides must contain at least one site")
        edges = []
        for u, v in self.edges:
            _bits((u, v), self.n)
            edges.append(tuple(sorted((int(u), int(v)))))
        if len(set(edges)) != len(edges):
            raise ValueError("Duplicate edge")
        object.__setattr__(self, "edges", tuple(sorted(edges)))
        object.__setattr__(self, "left", left)

    @property
    def crossing(self):
        a = set(self.left)
        return tuple(
            (u, v) if u in a else (v, u) for u, v in self.edges if (u in a) != (v in a)
        )

    def laplacian(self, x):
        """Apply the binary graph Laplacian to packed X coordinates."""
        z = 0
        for u, v in self.edges:
            if ((x >> (u - 1)) ^ (x >> (v - 1))) & 1:
                z ^= (1 << (u - 1)) | (1 << (v - 1))
        return z


@dataclass(frozen=True)
class Interface:
    capacity: int
    left_rank: int
    right_rank: int
    left_sites: tuple
    right_sites: tuple

    @property
    def full_reuse(self):
        """Full two-layer test for square invertible cross-adjacency only."""
        r = self.capacity
        if not r or len(self.left_sites) != r or len(self.right_sites) != r:
            raise ValueError(
                "Theorem 2 requires nonempty square invertible cross-adjacency"
            )
        return self.left_rank == self.right_rank == r


def interface(g):
    """One-layer cut rank in ebits and internal ranks over GF(2)."""
    a = tuple(sorted({u for u, v in g.crossing}))
    b = tuple(sorted({v for u, v in g.crossing}))
    left = _bits(g.left, g.n)
    right = ((1 << g.n) - 1) ^ left

    def block(rows, cols):
        return _rank(g.laplacian(1 << (i - 1)) & cols for i in rows)

    return Interface(
        block(a, right),
        block(a, left ^ _bits(a, g.n)),
        block(b, right ^ _bits(b, g.n)),
        a,
        b,
    )


def entropy(g, kicks=()):
    """Exact ebits after one layer, followed by a layer after every binary kick."""
    masks = tuple(_bits(s, g.n) for s in kicks)
    left = _bits(g.left, g.n)

    def projected():
        for j in range(g.n):
            x = 1 << j
            z = g.laplacian(x)
            for p in masks:
                x ^= p & z
                z ^= g.laplacian(x)
            yield (x & left) | ((z & left) << g.n)

    return _rank(projected()) - len(g.left)


def optimal_two_layer(g):
    """Return (ebits, sites) for exactly two disjoint crossing bonds, Theorem 3."""
    info = interface(g)
    if len(g.crossing) != 2 or info.capacity != 2:
        raise ValueError("Exactly two disjoint crossing bonds required")
    left = _bits(g.left, g.n)
    sides = (left, ((1 << g.n) - 1) ^ left)
    sites = sorted(info.left_sites + info.right_sites)
    columns = {j: g.laplacian(1 << (j - 1)) for j in sites}
    for k in (4, 3, 2):
        for chosen in combinations(sites, k):
            if all(_rank(columns[j] & side for j in chosen) == k for side in sides):
                return k, chosen
    raise RuntimeError("No common independent pair found")


INTERNAL = tuple(combinations(range(1, 5), 2)) + tuple(combinations(range(5, 9), 2))
CROSS = ((3, 6), (4, 5))


def from_mask(mask):
    """Eight spins, 12 optional internal edges, crossing edges (3,6), (4,5)."""
    if not isinstance(mask, Integral) or not 0 <= mask < 4096:
        raise ValueError("Use a 12-bit internal edge mask")
    return Network(
        8,
        CROSS + tuple(e for i, e in enumerate(INTERNAL) if mask >> i & 1),
        (1, 2, 3, 4),
    )


def tree_schedule(g):
    """Shortest binary kick list reaching four ebits for the 256 labeled tree pairs."""
    if g.n != 8 or g.left != (1, 2, 3, 4) or g.crossing != CROSS:
        raise ValueError("Use the eight-site cut and matching of Eq. (33)")
    for side in (g.left, (5, 6, 7, 8)):
        bonds = [_bits(e, 8) for e in g.edges if set(e) <= set(side)]
        if len(bonds) != 3 or _rank(bonds) != 3:
            raise ValueError("Both induced graphs must be trees")
    k, sites = optimal_two_layer(g)
    if k == 4:
        return (sites,)
    for q, i, j in product(combinations(range(3, 7), 3), (1, 2), (7, 8)):
        kicks = ((i, *q, j), q)
        if entropy(g, kicks) == 4:
            return kicks
    raise RuntimeError("No three-layer witness found")

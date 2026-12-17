"""Synthetic prior: random DAG + linear-Gaussian SCM, a median-cut binary target, and the
true conditional-independence graph over the observed columns (features first, y last)."""

from itertools import combinations

import networkx as nx
import numpy as np


# --------------------------------------------------------------------------------------
# DAG + SCM sampling
# --------------------------------------------------------------------------------------
def sample_dag(rng: np.random.Generator, n_nodes: int, p_edge: float) -> np.ndarray:
    """Strictly upper-triangular binary adjacency (adj[i, j] = 1 means i -> j), each edge
    present with prob. p_edge."""
    return np.triu(rng.random((n_nodes, n_nodes)) < p_edge, k=1).astype(int)


def sample_weights(rng, adj_dag, w_low, w_high):
    """w_ij ~ +-U(w_low, w_high) on the edges, 0 elsewhere."""
    w = rng.uniform(w_low, w_high, adj_dag.shape) * rng.choice([-1.0, 1.0], adj_dag.shape)
    return w * adj_dag


def sample_scm(rng, adj_dag, weights, n_rows, noise_std) -> np.ndarray:
    """(n_rows, n_nodes) samples of the linear SCM. Node index order is a topological
    order (upper-triangular DAG). Roots ~ N(0, 1); children = sum_i w_ij x_i + N(0, s^2).
    Every node is standardised right after it is computed, before its children use it."""
    n = adj_dag.shape[0]
    x = np.zeros((n_rows, n))
    for j in range(n):
        parents = np.nonzero(adj_dag[:, j])[0]
        if len(parents) == 0:
            xj = rng.standard_normal(n_rows)
        else:
            xj = x[:, parents] @ weights[parents, j] + noise_std * rng.standard_normal(n_rows)
        x[:, j] = (xj - xj.mean()) / (xj.std() + 1e-8)
    return x


def sample_target(rng, adj_dag) -> int | None:
    """A node with at least one neighbour in the moral graph. A node has a moral
    neighbour iff it has a parent or a child, so: a non-isolated node."""
    candidates = np.nonzero(adj_dag.sum(0) + adj_dag.sum(1) > 0)[0]
    return None if len(candidates) == 0 else int(rng.choice(candidates))


def feature_nodes(n_nodes: int, target: int) -> list[int]:
    return [v for v in range(n_nodes) if v != target]


# --------------------------------------------------------------------------------------
# True graph
# --------------------------------------------------------------------------------------
def moral_graph(adj_dag: np.ndarray) -> np.ndarray:
    """Boolean symmetric adjacency of the moral graph: parent-child pairs plus co-parents."""
    m = (adj_dag + adj_dag.T + adj_dag @ adj_dag.T) > 0
    np.fill_diagonal(m, False)
    return m


def true_graph(adj_dag: np.ndarray, target: int) -> np.ndarray:
    """(C, C) binary symmetric adjacency of the observed columns, C = n_nodes, y last:
    two columns are adjacent iff they are dependent given all other columns.

    The feature columns are the non-target nodes. The target t itself is latent; the label
    y = 1[x_t > median(x_t)] is an observed leaf t -> y. Every node is an ancestor of an
    observed column, so this is the moral graph of the DAG (plus the leaf) with t
    eliminated: the moral graph among the features, y adjacent to t's moral neighbours,
    and those neighbours joined into a clique.
    """
    m = moral_graph(adj_dag)
    feats = feature_nodes(len(adj_dag), target)
    nb = m[target, feats]
    adj = np.zeros((len(feats) + 1,) * 2, dtype=bool)
    adj[:-1, :-1] = m[np.ix_(feats, feats)] | np.outer(nb, nb)
    adj[-1, :-1] = adj[:-1, -1] = nb
    np.fill_diagonal(adj, False)
    return adj.astype(int)


# --------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------
def sample_dataset(rng: np.random.Generator, n_nodes, p_edge, noise_std, w_low, w_high,
                   n_rows, max_tries=1000):
    """One dataset. Returns a dict with x (n_rows, n_nodes-1), y (n_rows,) in {0, 1},
    adj_dag, weights, target, adj_true (C, C) and n_rejected.

    Rejection: a DAG without edges (no valid target), or an adj_true without edges or
    without non-edges (graph ROC AUC undefined), is resampled.
    """
    for n_rejected in range(max_tries):
        adj_dag = sample_dag(rng, n_nodes, p_edge)
        target = sample_target(rng, adj_dag)
        if target is None:
            continue
        adj_true = true_graph(adj_dag, target)
        off = adj_true[~np.eye(len(adj_true), dtype=bool)]
        if off.min() == off.max():  # no edges, or no non-edges
            continue
        weights = sample_weights(rng, adj_dag, w_low, w_high)
        xs = sample_scm(rng, adj_dag, weights, n_rows, noise_std)
        y = (xs[:, target] > np.median(xs[:, target])).astype(int)
        x = xs[:, feature_nodes(n_nodes, target)]
        return dict(x=x, y=y, adj_dag=adj_dag, weights=weights, target=target,
                    adj_true=adj_true, n_rejected=n_rejected)
    raise RuntimeError("Too many rejections, check p_edge.")


def sample_batch(rng: np.random.Generator, batch_size: int, **prior_kwargs):
    """A training batch: x (B, R, F) and y (B, R) as float32 numpy arrays. Uses the same
    generator (and rejection rule) as the evaluation datasets."""
    datasets = [sample_dataset(rng, **prior_kwargs) for _ in range(batch_size)]
    x = np.stack([d["x"] for d in datasets]).astype(np.float32)
    y = np.stack([d["y"] for d in datasets]).astype(np.float32)
    return x, y


# --------------------------------------------------------------------------------------
# Checks of the true-graph construction (run in the notebook)
# --------------------------------------------------------------------------------------
def run_graph_checks(n_random=500, seed=0):
    """true_graph against its definition on random DAGs: two columns are adjacent iff they
    are d-connected given all other columns, in the DAG with the leaf t -> y added.
    Then a collider and a chain by hand."""
    rng = np.random.default_rng(seed)
    n = 6
    for _ in range(n_random):
        adj_dag = sample_dag(rng, n, 0.4)
        target = sample_target(rng, adj_dag)
        if target is None:
            continue
        g = nx.from_numpy_array(np.pad(adj_dag, (0, 1)), create_using=nx.DiGraph)
        g.add_edge(target, n)  # the label leaf t -> y
        cols = feature_nodes(n, target) + [n]
        expected = np.zeros((n, n), dtype=int)
        for i, j in combinations(range(n), 2):
            rest = set(cols) - {cols[i], cols[j]}
            expected[i, j] = expected[j, i] = not nx.is_d_separator(g, {cols[i]}, {cols[j]}, rest)
        assert np.array_equal(true_graph(adj_dag, target), expected)

    # Collider a -> c <- b, c the target: a - b. Columns: a, b, y.
    adj = np.zeros((3, 3), int); adj[0, 2] = adj[1, 2] = 1
    assert true_graph(adj, target=2)[0, 1] == 1
    # ... and with the collider observed (target a): b - y via the moral edge a - b.
    assert true_graph(adj, target=0)[0, 2] == 1  # columns: b, c, y(a)

    # Chain a -> t -> c, t the median-cut target: a - c. Columns: a, c, y.
    adj = np.zeros((3, 3), int); adj[0, 1] = adj[1, 2] = 1
    assert np.array_equal(true_graph(adj, target=1), np.ones((3, 3)) - np.eye(3))
    # ... while with t observed (target c), a and c (= y) are separated by t.
    assert true_graph(adj, target=2)[0, 2] == 0  # columns: a, t, y(c)

    return True

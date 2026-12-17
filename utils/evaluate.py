"""Evaluation: predictive performance, attention -> weighted adjacency, graph ROC AUCs, plots."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from .model import get_feature_attention, set_store_attention

# One fixed colour per model.
COLORS = {"trained": "#257de0", "untrained": "#f47230", "logreg": "#00b894"}
GREY = "#666666"


# --------------------------------------------------------------------------------------
# Forward passes
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_and_attend(model, datasets, device, chunk=50):
    """Runs the model on all datasets (same shape, split at n_rows // 2).
    Returns test-row probabilities of class 1 (N, R_test) and the feature attention
    (N, L, R, H, C, C), float32, for all rows (train rows first)."""
    model.eval()
    model.to(device)
    set_store_attention(model, True)
    probs, attn = [], []
    for i in range(0, len(datasets), chunk):
        part = datasets[i:i + chunk]
        x = torch.tensor(np.stack([d["x"] for d in part]), dtype=torch.float32, device=device)
        y = torch.tensor(np.stack([d["y"] for d in part]), dtype=torch.float32, device=device)
        split = x.shape[1] // 2
        out = model((x, y[:, :split]), train_test_split_index=split)
        probs.append(F.softmax(out, dim=-1)[..., 1].cpu().numpy())
        attn.append(get_feature_attention(model).transpose(0, 1).numpy())  # (B, L, R, H, C, C)
    set_store_attention(model, False)
    return np.concatenate(probs), np.concatenate(attn)


def logreg_probs(datasets):
    """Logistic regression fitted on the train rows; class-1 probabilities on the test rows."""
    out = []
    for d in datasets:
        split = len(d["y"]) // 2
        clf = LogisticRegression(max_iter=1000).fit(d["x"][:split], d["y"][:split])
        out.append(clf.predict_proba(d["x"][split:])[:, 1])
    return np.stack(out)


def predictive_scores(datasets, probs):
    """Per-dataset ROC AUC and accuracy on the test rows."""
    auc, acc = [], []
    for d, p in zip(datasets, probs):
        y_test = d["y"][len(d["y"]) // 2:]
        auc.append(roc_auc_score(y_test, p))
        acc.append(accuracy_score(y_test, p > 0.5))
    return dict(roc_auc=np.array(auc), acc=np.array(acc))


# --------------------------------------------------------------------------------------
# Attention -> adjacency, graph ROC AUC
# --------------------------------------------------------------------------------------
def denormalize(a: np.ndarray) -> np.ndarray:
    """Softmax-normalised attention (..., C, C) to a weighted adjacency: zero the diagonal,
    then divide each row by its maximum (rows that are all 0 stay 0)."""
    a = a * (1 - np.eye(a.shape[-1]))
    row_max = a.max(axis=-1, keepdims=True)
    return a / np.where(row_max == 0, 1, row_max)


def attention_to_adjacency(attn, rows="test", layers=None):
    """attn: (L, R, H, C, C) of one dataset. Mean over the chosen rows ('test' = second
    half, 'train' = first half), all heads and the chosen layers (default all), then
    denormalise. Returns the weighted (C, C) adjacency (row = query column)."""
    n_rows = attn.shape[1]
    sl = slice(n_rows // 2, None) if rows == "test" else slice(None, n_rows // 2)
    a = attn[:, sl] if layers is None else attn[list(layers), sl]  # (L', R', H, C, C)
    return denormalize(a.mean(axis=(0, 1, 2)))


def offdiag(m):
    return m[~np.eye(m.shape[0], dtype=bool)]


def graph_roc_auc(adj_true, a_pred):
    """ROC AUC over all off-diagonal entries (both directions count)."""
    return roc_auc_score(offdiag(adj_true), offdiag(a_pred))


def target_roc_auc(adj_true, a_pred):
    """Only the y row and column: does attention between y and the features single out
    y's true neighbours (its Markov blanket)? NaN if y is adjacent to all or none."""
    labels = np.concatenate([adj_true[-1, :-1], adj_true[:-1, -1]])
    scores = np.concatenate([a_pred[-1, :-1], a_pred[:-1, -1]])
    return np.nan if labels.min() == labels.max() else roc_auc_score(labels, scores)


def features_roc_auc(adj_true, a_pred):
    """The complement of target_roc_auc: only the feature-feature block (y dropped).
    NaN if that block has no edges or no non-edges."""
    t, p = offdiag(adj_true[:-1, :-1]), offdiag(a_pred[:-1, :-1])
    return np.nan if t.min() == t.max() else roc_auc_score(t, p)


def graph_scores(datasets, attn):
    """Per-dataset graph ROC AUCs from the feature attention (N, L, R, H, C, C)."""
    n_layers = attn.shape[1]
    res = dict(main=[], train_rows=[], target=[], features=[], per_layer=[])
    for d, a in zip(datasets, attn):
        A = attention_to_adjacency(a, rows="test")
        res["main"].append(graph_roc_auc(d["adj_true"], A))
        res["train_rows"].append(graph_roc_auc(d["adj_true"], attention_to_adjacency(a, rows="train")))
        res["target"].append(target_roc_auc(d["adj_true"], A))
        res["features"].append(features_roc_auc(d["adj_true"], A))
        res["per_layer"].append([graph_roc_auc(d["adj_true"], attention_to_adjacency(a, "test", [l]))
                                 for l in range(n_layers)])
    return {k: np.array(v) for k, v in res.items()}


def column_profile_scores(datasets, attn):
    """Is the attention map a graph, or one relevance score per column? Per dataset:
    - `profile_auc`: graph ROC AUC when A is replaced by its key-column profile (each
      column's mean attention over the other query columns, the same for every query);
    - `row_col_r2`: share of the off-diagonal variance of A explained by additive
      row (query) + column (key) effects; pairwise structure lives in the remainder;
    - `top_in_mb`: whether the feature with the highest key-column profile (over feature
      queries) is a true neighbour of y (NaN if y is adjacent to all or none)."""
    res = dict(profile_auc=[], row_col_r2=[], top_in_mb=[], mb_base_rate=[])
    for d, a in zip(datasets, attn):
        A = attention_to_adjacency(a)
        C = len(A)
        off = ~np.eye(C, dtype=bool)
        profile = np.array([A[off[:, j], j].mean() for j in range(C)])
        res["profile_auc"].append(graph_roc_auc(d["adj_true"], np.tile(profile, (C, 1))))
        X = np.array([np.r_[np.eye(C)[i], np.eye(C)[j]] for i in range(C) for j in range(C) if i != j])
        beta = np.linalg.lstsq(X, A[off], rcond=None)[0]
        res["row_col_r2"].append(1 - (A[off] - X @ beta).var() / A[off].var())
        nb = d["adj_true"][-1, :-1]
        feat_profile = np.array([A[:-1][off[:-1, j], j].mean() for j in range(C - 1)])
        ok = 0 < nb.sum() < C - 1
        res["top_in_mb"].append(nb[feat_profile.argmax()] if ok else np.nan)
        res["mb_base_rate"].append(nb.mean() if ok else np.nan)
    return {k: np.array(v, dtype=float) for k, v in res.items()}


def print_table(columns: dict[str, dict[str, str]]):
    """Prints {column: {row: value}} as an aligned text table."""
    rows = list(next(iter(columns.values())))
    w0 = max(map(len, rows))
    widths = [max(len(c), *(len(v[r]) for r in rows)) for c, v in columns.items()]
    print(" " * w0, *(c.rjust(w) for c, w in zip(columns, widths)), sep="   ")
    for r in rows:
        print(r.ljust(w0), *(v[r].rjust(w) for v, w in zip(columns.values(), widths)), sep="   ")


def summary(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return f"{v.mean():.3f} ± {v.std():.3f} (n={len(v)})"


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def plot_loss(losses, window=50, ax=None):
    ax = ax or plt.subplots(figsize=(7, 3.2))[1]
    steps = np.arange(1, len(losses) + 1)
    ax.plot(steps, losses, color=COLORS["trained"], alpha=0.25, lw=1, label="per step")
    smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
    ax.plot(steps[window - 1:], smooth, color=COLORS["trained"], lw=2, label=f"moving mean ({window})")
    ax.axhline(np.log(2), color=GREY, ls="--", lw=1)
    ax.text(len(losses), np.log(2), "chance (ln 2)", color=GREY, ha="right", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ticks = [0.3, 0.4, 0.5, 0.7, 1.0]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlabel="training step", ylabel="cross-entropy (test rows, log scale)", title="Pretraining loss")
    ax.legend(frameon=False)
    _style(ax)
    return ax


def plot_distributions(groups: dict, ylabel, title, ref=0.5, ax=None, ylim=(0, 1.02)):
    """Box + jittered points per group; `groups` maps a name (a COLORS key) to values."""
    ax = ax or plt.subplots(figsize=(6, 3.8))[1]
    rng = np.random.default_rng(0)
    for i, (name, vals) in enumerate(groups.items()):
        vals = np.asarray(vals, dtype=float)
        vals = vals[~np.isnan(vals)]
        color = COLORS.get(name, GREY)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=10, color=color, alpha=0.45, lw=0)
        ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color="#191919", lw=1.5), boxprops=dict(color="#191919", lw=1),
                   whiskerprops=dict(color="#191919", lw=1), capprops=dict(color="#191919", lw=1))
    if ref is not None:
        ax.axhline(ref, color=GREY, ls="--", lw=1)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set(ylabel=ylabel, title=title, ylim=ylim)
    _style(ax)
    return ax


def plot_per_layer(per_layer: dict, ax=None):
    """per_layer: name -> (N, L) graph ROC AUCs. Mean ± std per layer."""
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    for k, (name, v) in enumerate(per_layer.items()):
        layers = np.arange(1, v.shape[1] + 1)
        x = layers + (k - (len(per_layer) - 1) / 2) * 0.08
        ax.errorbar(x, v.mean(0), yerr=v.std(0), color=COLORS[name], marker="o", ms=7, lw=2,
                    capsize=3, label=name)
    ax.axhline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xticks(layers, [f"layer {l}" for l in layers])
    ax.set(ylabel="graph ROC AUC (mean ± std)", title="Graph ROC AUC per layer (no averaging over layers)",
           ylim=(0, 1))
    ax.legend(frameon=False)
    _style(ax)
    return ax


def column_labels(d):
    n = d["adj_dag"].shape[0]
    return [f"x{v}" for v in range(n) if v != d["target"]] + [f"y (x{d['target']})"]


def plot_example(d, preds: dict, aucs: dict, axes):
    """DAG (target highlighted), true adjacency, and one predicted adjacency per model."""
    n = d["adj_dag"].shape[0]
    g = nx.from_numpy_array(d["adj_dag"], create_using=nx.DiGraph)
    pos = nx.circular_layout(g)
    colors = ["#f2a600" if v == d["target"] else "#e5e5e5" for v in range(n)]
    nx.draw_networkx(g, pos, ax=axes[0], node_color=colors, edgecolors="#191919", node_size=450,
                     labels={v: f"x{v}" for v in range(n)}, font_size=9, arrowsize=14, width=1.2)
    axes[0].set_title(f"DAG (target x{d['target']} → y, median cut)", fontsize=10)
    axes[0].axis("off")
    labels = column_labels(d)
    mats = [("true graph", d["adj_true"])] + [(f"{k}: AUC {aucs[k]:.2f}", v) for k, v in preds.items()]
    for ax, (title, m) in zip(axes[1:], mats):
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
    return im

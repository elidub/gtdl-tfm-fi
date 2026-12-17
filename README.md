# Does the attention of a tabular foundation model recover the true feature graph?

A small, self-contained experiment. We pretrain [nanoTabPFN](https://github.com/automl/nanoTabPFN), a minimal tabular foundation model (TFM), on synthetic data with a known graph. We then check two things:

1. whether it predicts well;
2. whether its feature attention recovers the true conditional-independence graph over the columns.

It accompanies [*The Role of Feature Interactions in Graph-based Tabular Deep Learning*](https://openreview.net/forum?id=olGaiwoZHZ) (Dubbeldam et al., TMLR 2026). That paper runs this analysis on graph-based tabular deep learning models.

## Setup

- **Prior.**
  - Random DAGs over 6 scalar nodes, each edge present with probability 0.35.
  - A linear-Gaussian structural causal model on each DAG.
  - The label is $y = 1[x_t > \mathrm{median}(x_t)]$ for a random non-isolated node $t$. The other 5 nodes are the features.
  - 128 rows per dataset: 64 train, 64 test.
- **True graph.** The conditional-independence graph over the 6 observed columns (features and $y$). Obtained in three steps:
  1. add the label to the DAG as a leaf $t \to y$;
  2. moralise;
  3. eliminate the unobserved $t$.
- **Model.** nanoTabPFN at its default size (embedding 96, 4 heads, 3 layers). It is pretrained for 1200 steps on datasets sampled on the fly from the prior, which takes a few minutes on a laptop.
- **Attention → graph.** The feature attention of the test rows is averaged over rows, heads and layers. Then the diagonal is set to 0 and each row is divided by its maximum. We report the ROC AUC against the true adjacency matrix, per dataset, over 200 held-out datasets. As a reference we also report an untrained model.

## Results

| | trained nanoTabPFN | untrained nanoTabPFN | logistic regression |
|---|---|---|---|
| Predictive test ROC AUC | 0.93 | 0.49 | 0.93 |
| Graph ROC AUC of the feature attention | 0.63 ± 0.12 | 0.53 ± 0.13 | – |

- **The model predicts as well as logistic regression,** which is near-optimal for this prior.
- **Its feature attention does not recover the graph.** The maps are almost entirely per-column effects: the same key columns are attended to from every query column.
- **Those columns are the features that matter for $y$.** In 94% of the datasets, the most-attended feature is a true neighbour of $y$.
- **Why the graph ROC AUC is still somewhat above 0.5.** In the true graph, $y$'s neighbours form a clique, so the relevant features are also the most connected ones.

See the notebook for the details, per-layer results and examples.

## Contents

```
LICENSE          # Apache License 2.0
tfm-demo.ipynb   # the experiment: prior → pretraining → evaluation → conclusion (saved with outputs)
utils/
├── data.py      # DAG + linear SCM prior, true graph (moralise and marginalise), checks
├── model.py     # nanoTabPFN with capture of the feature-attention weights
├── train.py     # pretraining loop on the on-the-fly prior
└── evaluate.py  # predictive metrics, attention → adjacency, graph ROC AUCs, plots
```

## Running it

With [uv](https://docs.astral.sh/uv/) and Python 3.11:

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace tfm-demo.ipynb
```

Training uses CUDA or Apple MPS if available, otherwise the CPU. The trained weights are saved to `checkpoints/nanotabpfn.pt`. On later runs the notebook loads them if they match its configuration, so only the evaluation is rerun; delete the file to retrain.

To open the notebook interactively, use VS Code or install Jupyter with `uv pip install jupyterlab`.

## Citation

```bibtex
@article{dubbeldam2026the,
  title={The Role of Feature Interactions in Graph-based Tabular Deep Learning},
  author={Elias Dubbeldam and Reza Mohammadi and Marit Schoonhoven and Ilker Birbil},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=olGaiwoZHZ}
}
```

## Credits and license

`utils/model.py` is nanoTabPFN's `model.py` (commit `6bb3ca5`, Apache License 2.0), with lines added to store the feature-attention weights. These lines are marked `# [attention capture]`. The training loop in `utils/train.py` follows nanoTabPFN's `train.py`. This repository is released under the same license, the [Apache License 2.0](LICENSE).

```bibtex
@article{pfefferle2025nanotabpfn,
  title={nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN},
  author={Pfefferle, Alexander and Hog, Johannes and Purucker, Lennart and Hutter, Frank},
  journal={arXiv preprint arXiv:2511.03634},
  year={2025}
}
```

"""Pretraining on batches sampled on the fly from the prior (utils.data.sample_batch).
The training loop follows nanoTabPFN's train.py (https://github.com/automl/nanoTabPFN)."""

import random
import time

import numpy as np
import schedulefree
import torch
from torch import nn

from .data import sample_batch


def set_randomness_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_default_device():
    device = "cpu"
    if torch.backends.mps.is_available(): device = "mps"
    if torch.cuda.is_available(): device = "cuda"
    return device


def train(model, n_steps: int, prior_kwargs: dict, batch_size: int = 32, lr: float = 4e-3,
          device=None, prior_seed: int = 0, log_every: int = 250):
    """Trains `model` on `n_steps` batches freshly sampled from the prior (`prior_kwargs`, the
    arguments of utils.data.sample_dataset). Cross-entropy on the test rows
    (the second half of every dataset), gradient clipping at 1.0, AdamWScheduleFree.

    Returns the model (in eval mode, with the optimiser in eval mode, i.e. with the
    schedule-free averaged weights swapped in) and the per-step training loss.
    """
    device = device or get_default_device()
    rng = np.random.default_rng(prior_seed)  # own RNG stream for the training prior
    model.to(device)
    optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    model.train()
    optimizer.train()

    losses = []
    start = time.time()
    for step in range(n_steps):
        x, y = sample_batch(rng, batch_size, **prior_kwargs)
        split = x.shape[1] // 2
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)

        output = model((x, y[:, :split]), train_test_split_index=split)
        loss = criterion(output.reshape(-1, output.shape[-1]), y[:, split:].reshape(-1).long())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())

        if (step + 1) % log_every == 0:
            print(f"step {step + 1:5d} | time {time.time() - start:6.1f}s | "
                  f"loss (mean of last {log_every}) {np.mean(losses[-log_every:]):.4f}")

    # Schedule-free: evaluation must use the averaged weights.
    model.eval()
    optimizer.eval()
    return model, np.array(losses)

"""Frozen-replication predictors and controls for the token context study.

Adds new predictors next to the unchanged development-pilot predictors in
`context_prediction.py`. Legacy modes still use `TokenPredictor` directly:

* ``frozen_order2``: fixed order-two table trained on A only (64 cells).
* ``mixed_order1``: fixed order-one table trained on A and B combined
  (same training data as the context banks, 16 cells).
* ``mixed_order2``: fixed order-two table trained on A and B combined
  (64 cells).
* ``iid_seen``: fixed uniform distribution over the symbols seen during
  training (0, 1, 2), with the probability floor also applied to the
  unseen reserved symbol (4 cells).

All predictors expose only ``observe(token)`` and return probabilities formed
before the current observation; no scenario, phase or label enters them.
"""

from __future__ import annotations

import numpy as np

from chuff_mpu.context_prediction import ALPHABET, TokenPredictor, distribution, fit, row_index

LEGACY_MODES = ("frozen", "online_order1", "online_order2", "bank2", "bank3")
NEW_MODES = ("frozen_order2", "mixed_order1", "mixed_order2", "iid_seen")
MODES = ("frozen", "online_order1", "online_order2", "frozen_order2",
         "mixed_order1", "mixed_order2", "bank2", "bank3", "iid_seen")

# Stored probability cells and training observations per predictor. These are
# explicit representation comparisons, not total RAM usage (banks also carry
# likelihood windows, priors, beliefs and token history).
RESOURCE_COUNTS = {
    "frozen": {"probability_cells": 16, "training_observations": 6000},
    "online_order1": {"probability_cells": 16, "training_observations": 6000},
    "online_order2": {"probability_cells": 64, "training_observations": 6000},
    "frozen_order2": {"probability_cells": 64, "training_observations": 6000},
    "mixed_order1": {"probability_cells": 16, "training_observations": 12000},
    "mixed_order2": {"probability_cells": 64, "training_observations": 12000},
    "bank2": {"probability_cells": 32, "training_observations": 12000},
    "bank3": {"probability_cells": 48, "training_observations": 12000},
    "iid_seen": {"probability_cells": 4, "training_observations": 0},
}


def noisy_tokens(latent, seed, probability, namespace):
    """Identical corruption stream to the frozen development pilot."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, namespace, 1]))
    corrupted = rng.random(len(latent)) < probability
    alternatives = rng.integers(0, 3, len(latent))
    return np.where(corrupted, alternatives, latent).astype(int), corrupted


def _fit_sequences(sequences, order, floor):
    counts = np.ones((ALPHABET ** order, ALPHABET), dtype=float)
    for sequence in sequences:
        for step in range(order, len(sequence)):
            counts[row_index(sequence[step - order:step], order), sequence[step]] += 1
    return distribution(counts, floor)


def build_training(plan):
    """Build legacy A/B/order2 tables plus mixed training-budget controls."""
    sequences = []
    for name, seed in zip(("A", "B"), plan["training_seeds"]):
        pattern = plan["patterns"][name]
        latent = np.array([pattern[step % len(pattern)] for step in range(plan["training_length"])])
        values, _ = noisy_tokens(latent, seed, plan["training_noise"], plan["namespace"])
        sequences.append(values.tolist())
    floor = plan["settings"]["probability_floor"]
    return dict(
        A=fit(sequences[0], 1, floor),
        B=fit(sequences[1], 1, floor),
        order2=fit(sequences[0], 2, floor),
        seen=sorted(set(sequences[0] + sequences[1])),
        mixed_order1=_fit_sequences(sequences, 1, floor),
        mixed_order2=_fit_sequences(sequences, 2, floor),
    )


def _validate_token(token):
    if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or not 0 <= token < ALPHABET:
        raise ValueError("expected integer token in the declared alphabet")
    return int(token)


def _result(probabilities, token, seen, context=None, posterior=None):
    probabilities = np.asarray(probabilities, dtype=float)
    return dict(probabilities=probabilities.tolist(),
                nll=float(-np.log(probabilities[token])),
                entropy=float(-np.sum(probabilities * np.log(probabilities))),
                first_seen=token not in seen, context=context, posterior=posterior)


class FixedOrderPredictor:
    """Fixed order-1 or order-2 table; scores before recording the token."""

    def __init__(self, mode, order, table, seen):
        self.mode, self.order = mode, order
        self.table = np.asarray(table, dtype=float).copy()
        self.seen = set(seen)
        self.history = []

    def observe(self, token):
        token = _validate_token(token)
        if not self.history or len(self.history) < self.order:
            probabilities = np.full(ALPHABET, 1 / ALPHABET)
        else:
            probabilities = self.table[row_index(self.history, self.order)].copy()
        result = _result(probabilities, token, self.seen)
        self.seen.add(token)
        self.history = (self.history + [token])[-2:]
        return result


class IIDSeenPredictor:
    """Fixed uniform distribution over seen training symbols plus floor."""

    def __init__(self, training, settings):
        self.mode = "iid_seen"
        self.seen = set(training["seen"])
        seen_symbols = sorted(training["seen"])
        floor = settings["probability_floor"]
        probabilities = np.full(ALPHABET, floor)
        probabilities[seen_symbols] += (1 - ALPHABET * floor) / len(seen_symbols)
        self.probabilities = probabilities
        self.history = []

    def observe(self, token):
        token = _validate_token(token)
        result = _result(self.probabilities, token, self.seen)
        self.seen.add(token)
        self.history = (self.history + [token])[-2:]
        return result


def make_predictor(mode, training, settings):
    if mode in LEGACY_MODES:
        return TokenPredictor(mode, training, settings)
    if mode == "frozen_order2":
        return FixedOrderPredictor(mode, 2, training["order2"], training["seen"])
    if mode == "mixed_order1":
        return FixedOrderPredictor(mode, 1, training["mixed_order1"], training["seen"])
    if mode == "mixed_order2":
        return FixedOrderPredictor(mode, 2, training["mixed_order2"], training["seen"])
    if mode == "iid_seen":
        return IIDSeenPredictor(training, settings)
    raise ValueError(f"unknown replication predictor: {mode}")

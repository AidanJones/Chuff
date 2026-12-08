"""Small token-only prediction baselines; no simulator context enters observe()."""

from collections import deque

import numpy as np


ALPHABET = 4  # Three trained symbols and one reserved, previously unseen slot.
MODES = ("frozen", "online_order1", "online_order2", "bank2", "bank3")


def row_index(history, order):
    index = 0
    for token in history[-order:]:
        index = ALPHABET*index+token
    return index


def distribution(values, floor):
    values = np.asarray(values, dtype=float)
    return floor+(1-ALPHABET*floor)*values/values.sum(axis=-1, keepdims=True)


def fit(tokens, order, floor):
    counts = np.ones((ALPHABET**order, ALPHABET), dtype=float)
    for step in range(order, len(tokens)):
        counts[row_index(tokens[step-order:step], order), tokens[step]] += 1
    return distribution(counts, floor)


class TokenPredictor:
    """Prequential probabilities followed by an update using only the current token."""

    def __init__(self, mode, training, settings):
        if mode not in MODES:
            raise ValueError("unknown token predictor")
        self.mode, self.settings = mode, settings
        self.order = 2 if mode == "online_order2" else 1
        bank_mode = mode.startswith("bank")
        self.table = None if bank_mode else training["order2" if self.order == 2 else "A"].copy()
        self.history = []
        self.seen = set(training["seen"])
        self.bank = np.stack([training["A"], training["B"]]) if bank_mode else None
        if mode == "bank3":
            self.bank = np.concatenate((self.bank, np.full((1, ALPHABET, ALPHABET), 1/ALPHABET)))
        self.prior = np.array(settings[mode+"_prior"], dtype=float) if bank_mode else None
        self.weights = self.prior.copy() if bank_mode else None
        self.evidence = deque(maxlen=settings["context_window"]) if bank_mode else None

    def observe(self, token):
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or not 0 <= token < ALPHABET:
            raise ValueError("expected integer token in the declared alphabet")
        token = int(token)
        bank_mode = self.mode.startswith("bank")
        if not self.history or (not bank_mode and len(self.history) < self.order):
            probabilities = np.full(ALPHABET, 1/ALPHABET)
        elif bank_mode:
            probabilities = self.weights @ self.bank[:, self.history[-1], :]
        else:
            probabilities = self.table[row_index(self.history, self.order)].copy()
        result = dict(probabilities=probabilities.tolist(), nll=float(-np.log(probabilities[token])),
            entropy=float(-np.sum(probabilities*np.log(probabilities))), first_seen=token not in self.seen,
            context=None, posterior=None)
        if bank_mode:
            if self.history:
                self.evidence.append(np.log(self.bank[:, self.history[-1], token]))
                scores = np.log(self.prior)+np.sum(self.evidence, axis=0)
                weights = np.exp(scores-scores.max())
                self.weights = weights/weights.sum()
            index = int(self.weights.argmax())
            result["context"] = ("A", "B", "unexplained")[index] if self.weights[index] >= self.settings["context_confidence"] else "uncertain"
            result["posterior"] = self.weights.tolist()
        elif self.mode.startswith("online") and len(self.history) >= self.order:
            index = row_index(self.history, self.order)
            updated = (1-self.settings["update_rate"])*self.table[index]
            updated[token] += self.settings["update_rate"]
            self.table[index] = distribution(updated, self.settings["probability_floor"])
        self.seen.add(token)
        self.history = (self.history+[token])[-2:]
        return result

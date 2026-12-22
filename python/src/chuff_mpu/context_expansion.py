"""Known-rule switching and selective temporal model expansion predictors."""

from __future__ import annotations

from collections import deque

import numpy as np

from chuff_mpu.context_prediction import ALPHABET, row_index
from chuff_mpu.context_replication import make_predictor as make_replication_predictor


SOURCE_MODES = ("frozen", "online_order1", "online_order2", "frozen_order2",
                "mixed_order1", "mixed_order2", "bank2", "bank3", "iid_seen")
NEW_MODES = ("switch_bank", "selective")
MODES = SOURCE_MODES + NEW_MODES


def _probability(model):
    if model.mode == "iid_seen":
        return np.asarray(model.probabilities, dtype=float).copy()
    if model.mode.startswith("bank"):
        if not model.history:
            return np.full(ALPHABET, 1 / ALPHABET)
        return model.weights @ model.bank[:, model.history[-1], :]
    if len(model.history) < model.order:
        return np.full(ALPHABET, 1 / ALPHABET)
    return model.table[row_index(model.history, model.order)].copy()


def _result(probabilities, token):
    p = np.asarray(probabilities, dtype=float)
    return dict(
        probabilities=p.tolist(),
        nll=float(-np.log(p[token])),
        entropy=float(-np.sum(p * np.log(p))),
    )


class SwitchBankPredictor:
    """Bayesian filter over fixed A/B/uniform components with switching hazard.

    Unlike a sliding-window bank, component beliefs transition every step:
    known rule switches can be tracked without introducing a new temporal table.
    """

    mode = "switch_bank"
    order = 0

    def __init__(self, training, settings):
        self.settings = settings
        c = settings
        self.hazard = float(c["switch_hazard"])
        self.leak = float(c["switch_uniform_leak"])
        uniform = np.full((ALPHABET, ALPHABET), 1 / ALPHABET)
        self.bank = np.stack([training["A"], training["B"], uniform])
        self.weights = np.asarray(c["switch_prior"], dtype=float)
        self.weights /= self.weights.sum()
        self.history = []
        h, u = self.hazard, self.leak
        self._transition = np.array([
            [1 - h - u, h, u],
            [h, 1 - h - u, u],
            [(1 - u) / 2, (1 - u) / 2, u],
        ])

    def _probabilities(self):
        if not self.history:
            return np.full(ALPHABET, 1 / ALPHABET)
        return self.weights @ self.bank[:, self.history[-1], :]

    def observe(self, token):
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or not 0 <= token < ALPHABET:
            raise ValueError("expected integer token in the declared alphabet")
        token = int(token)
        p = self._probabilities()
        result = _result(p, token)
        result.update(context="uncertain", posterior=self.weights.tolist(), first_seen=False)
        if self.history:
            likelihood = self.bank[:, self.history[-1], token]
            self.weights = self.weights * likelihood
            self.weights /= max(float(self.weights.sum()), 1e-300)
        self.weights = self.weights @ self._transition
        self.history = (self.history + [token])[-1:]
        return result


class SelectiveExpansionPredictor:
    """Start with known rules/null; expand to order-1/order-2 only on sustained evidence.

    All candidate experts are updated prequentially on every observed token.
    A rolling window of prequential log scores is adjusted by an explicit
    complexity/memory cost per probability cell and compared with hysteresis;
    a transition into an expanded model is recorded as a proposal event.
    """

    mode = "selective"
    order = 0

    def __init__(self, training, settings, expansion):
        self.settings = settings
        self.window = int(expansion["selection_window"])
        self.penalty_per_cell = float(expansion["complexity_penalty_per_cell"])
        self.margin = float(expansion["switch_margin"])
        self.sustain = int(expansion["sustained_steps"])
        self.penalty = {
            "order1": 16 * self.penalty_per_cell,
            "order2": 64 * self.penalty_per_cell,
        }
        self.models = {
            "bank3": make_replication_predictor("bank3", training, settings),
            "switch": SwitchBankPredictor(training, settings),
            "iid": make_replication_predictor("iid_seen", training, settings),
            "order1": make_replication_predictor("online_order1", training, settings),
            "order2": make_replication_predictor("online_order2", training, settings),
        }
        self.active = "known"
        self.logs = {name: deque(maxlen=self.window) for name in self.models}
        self.history = []
        self.best_candidate = None
        self.best_streak = 0
        self.proposals = []
        self.transitions = []
        self.state_counts = {"known": 0, "null": 0, "order1": 0, "order2": 0}
        self.expert_counts = {name: 0 for name in self.models}

    def _rolling(self, name):
        return float(sum(self.logs[name]))

    def _expert_probabilities(self):
        if self.active == "known":
            bank_score = self._rolling("bank3")
            switch_score = self._rolling("switch")
            expert = "switch" if self.logs["bank3"] and switch_score > bank_score else "bank3"
            return expert, _probability(self.models["bank3"]) if expert == "bank3" else self.models["switch"]._probabilities()
        expert = {"null": "iid", "order1": "order1", "order2": "order2"}[self.active]
        return expert, _probability(self.models[expert])

    def _decide(self):
        known_score = (max(self._rolling("bank3"), self._rolling("switch"))
                       if self.logs["bank3"] else 0.0)
        scores = {
            "known": known_score,
            "null": self._rolling("iid"),
            "order1": self._rolling("order1") - self.penalty["order1"],
            "order2": self._rolling("order2") - self.penalty["order2"],
        }
        best = max(scores, key=scores.get)
        transition = None
        if best != self.active and scores[best] - scores[self.active] > self.margin:
            if self.best_candidate == best:
                self.best_streak += 1
            else:
                self.best_candidate, self.best_streak = best, 1
            if self.best_streak >= self.sustain:
                previous = self.active
                self.active = best
                transition = (previous, best)
                self.transitions.append(dict(step=len(self.history), previous=previous, current=best,
                                             evidence=float(scores[best] - scores[previous])))
                if best in ("order1", "order2"):
                    self.proposals.append(dict(step=len(self.history), previous=previous,
                                               model=best, evidence=float(scores[best] - scores[previous])))
                self.best_candidate, self.best_streak = None, 0
        else:
            self.best_candidate, self.best_streak = None, 0
        return scores, transition

    def observe(self, token):
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or not 0 <= token < ALPHABET:
            raise ValueError("expected integer token in the declared alphabet")
        token = int(token)
        scores, transition = self._decide()
        expert, probabilities = self._expert_probabilities()
        before = {name: (_probability(model) if name != "switch"
                         else model._probabilities())
                  for name, model in self.models.items()}
        result = _result(probabilities, token)
        result.update(
            context=("expanded" if self.active in ("order1", "order2") else
                     ("null" if self.active == "null" else "known")),
            posterior=None, first_seen=False,
            active_model=self.active, expert=expert,
            transition_from=transition[0] if transition else None,
            transition_to=transition[1] if transition else None,
            proposed=bool(transition and transition[1] in ("order1", "order2")),
            adjusted_scores={key: float(value) for key, value in scores.items()},
        )
        for name, model in self.models.items():
            model.observe(token)
            p = before[name]
            self.logs[name].append(float(np.log(max(float(p[token]), 1e-300))))
        self.history.append(token)
        self.state_counts[self.active] += 1
        self.expert_counts[expert] += 1
        return result


def make_predictor(mode, training, settings, expansion):
    """Construct replication baselines or new switching/selective predictors."""
    if mode in SOURCE_MODES:
        return make_replication_predictor(mode, training, settings)
    if mode == "switch_bank":
        return SwitchBankPredictor(training, settings)
    if mode == "selective":
        return SelectiveExpansionPredictor(training, settings, expansion)
    raise ValueError(f"unknown expansion predictor: {mode}")

"""Opt-in pitch/duration-tolerant foreground learner matching layer.

Separate schema `chuff.foreground.aligned-band.v1`. Default foreground/band
learners are untouched. Matching reads only stored prototype vectors and the
current observation embedding; bounded frequency alignment and bounded
multi-exemplar banks never use labels or oracle transform parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from chuff_mpu.attention import Observation, _Pattern
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner


STRATEGIES = ("cosine", "aligned", "multi", "aligned_multi")


@dataclass(frozen=True)
class AlignedAttentionConfig(BandAttentionConfig):
    strategy: str = "aligned_multi"
    alignment_min_scale: float = .9
    alignment_max_scale: float = 1.1
    alignment_scale_count: int = 21
    exemplar_bank_max: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.strategy not in STRATEGIES:
            raise ValueError("unknown matching strategy")
        if not (np.isfinite(self.alignment_min_scale) and np.isfinite(self.alignment_max_scale)
                and 0 < self.alignment_min_scale <= self.alignment_max_scale <= 2):
            raise ValueError("invalid alignment scale bounds")
        if type(self.alignment_scale_count) is not int or self.alignment_scale_count < 3:
            raise ValueError("alignment_scale_count must be an integer >=3")
        if type(self.exemplar_bank_max) is not int or self.exemplar_bank_max < 1:
            raise ValueError("exemplar_bank_max must be a positive integer")


def _cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else 0.0


def _band_frequencies(settings):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(100), mel(settings.sample_rate / 2),
        settings.bands + 2) / 2595) - 1)
    return edges[1:-1]


def aligned_similarity(exemplar, query, settings):
    exemplar = np.asarray(exemplar, dtype=np.float64).reshape(3, settings.bands)
    query = np.asarray(query, dtype=np.float64).reshape(3, settings.bands)
    frequencies = _band_frequencies(settings)
    best = -1.0
    for scale in np.geomspace(settings.alignment_min_scale, settings.alignment_max_scale,
                              settings.alignment_scale_count):
        aligned = np.concatenate([
            np.interp(frequencies / scale, frequencies, exemplar[segment])
            for segment in range(3)])
        score = _cosine(aligned, query.reshape(-1))
        if score > best:
            best = score
    return best


class AlignedBandForegroundLearner(BandForegroundLearner):
    """Band learner with opt-in bounded frequency alignment/exemplar banks."""

    FEATURE_SCHEMA = "chuff.foreground.aligned-band.v1"
    SETTINGS_CLASS = AlignedAttentionConfig

    def __init__(self, settings=None):
        super().__init__(settings)
        self.match_calls = 0
        self.bank_appends = 0

    @property
    def strategy(self):
        return self.settings.strategy

    def _vector_score(self, query, vector):
        if self.strategy in ("cosine", "multi"):
            return _cosine(query, vector)
        return aligned_similarity(vector, query, self.settings)

    def _pattern_score(self, query, pattern):
        vectors = getattr(pattern, "bank", None) or [pattern.embedding]
        return max(self._vector_score(query, vector) for vector in vectors)

    def _maybe_append(self, pattern, query):
        if self.strategy not in ("multi", "aligned_multi"):
            return
        bank = getattr(pattern, "bank", None)
        if bank is None:
            bank = [pattern.embedding.copy()]
            pattern.bank = bank
        if len(bank) < self.settings.exemplar_bank_max and all(
                _cosine(query, vector) < .999 for vector in bank):
            bank.append(np.asarray(query, dtype=np.float32).copy())
            self.bank_appends += 1

    def _remember(self, embedding, salience):
        self.match_calls += 1
        threshold = 1.0 - self.settings.match_distance
        best_pattern, best_score = None, -1.0
        for pattern in self._patterns:
            score = self._pattern_score(embedding, pattern)
            if score > best_score:
                best_pattern, best_score = pattern, score
        if best_pattern is not None and best_score >= threshold:
            best_pattern.hits += 1
            best_pattern.last_seen = self._tick
            self._maybe_append(best_pattern, embedding)
            novelty = float(np.clip(1 - best_score, 0, 2))
            return Observation("recognised", salience, novelty,
                               best_pattern.identifier, embedding)
        novelty = float(np.clip(1 - max(0.0, best_score), 0, 2))
        best_candidate, best_candidate_score = None, -1.0
        for pattern in self._candidates:
            score = self._pattern_score(embedding, pattern)
            if score > best_candidate_score:
                best_candidate, best_candidate_score = pattern, score
        if best_candidate is not None and best_candidate_score >= threshold:
            pattern = best_candidate
            if self._tick - pattern.last_seen >= 2:
                pattern.hits += 1
            pattern.last_seen = self._tick
            self._maybe_append(pattern, embedding)
            novelty = float(np.clip(1 - best_candidate_score, 0, 2))
        else:
            pattern = _Pattern(np.asarray(embedding, dtype=np.float32).copy(), 1, self._tick, -1)
            pattern.bank = [pattern.embedding.copy()]
            if len(self._candidates) >= self.settings.capacity:
                self._candidates.remove(min(self._candidates, key=lambda item: item.last_seen))
            self._candidates.append(pattern)
        if pattern.hits < self.settings.confirmations or not self._admission_allowed(pattern.embedding):
            return Observation("candidate", salience, novelty, embedding=embedding)
        self._candidates.remove(pattern)
        if len(self._patterns) >= self.settings.capacity:
            self._patterns.remove(min(self._patterns, key=lambda item: item.last_seen))
        pattern.identifier = self._next_id
        self._next_id += 1
        self._patterns.append(pattern)
        return Observation("learned", salience, novelty, pattern.identifier, embedding)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        patterns = sorted(self._patterns, key=lambda pattern: pattern.last_seen)
        metadata = json.dumps({"schema": self.FEATURE_SCHEMA,
                               "settings": asdict(self.settings),
                               "next_id": self._next_id}, allow_nan=False)
        features = (np.stack([pattern.embedding for pattern in patterns])
                    if patterns else np.empty((0, 3 * self.settings.bands)))
        banks = [np.asarray(getattr(pattern, "bank", [pattern.embedding]), dtype=np.float32)
                 for pattern in patterns]
        counts = np.array([len(bank) for bank in banks], dtype=np.int64)
        flat = np.concatenate(banks) if banks else np.empty((0, 3 * self.settings.bands), dtype=np.float32)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(handle, metadata=np.array(metadata),
                    features=features.astype(np.float32),
                    identifiers=np.array([pattern.identifier for pattern in patterns], dtype=np.int64),
                    hits=np.array([pattern.hits for pattern in patterns], dtype=np.int64),
                    bank_counts=counts, bank_vectors=flat.astype(np.float32))
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            expected = {"metadata", "features", "identifiers", "hits",
                        "bank_counts", "bank_vectors"}
            if set(data.files) != expected:
                raise ValueError("not an aligned foreground snapshot")
            metadata = json.loads(str(data["metadata"].item()))
            if metadata["schema"] != cls.FEATURE_SCHEMA:
                raise ValueError("unsupported aligned foreground schema")
            settings = cls.SETTINGS_CLASS(**metadata["settings"])
            features = np.asarray(data["features"], dtype=np.float32)
            identifiers = data["identifiers"]
            hits = data["hits"]
            counts = data["bank_counts"]
            flat = np.asarray(data["bank_vectors"], dtype=np.float32)
            number = len(features)
            if (features.shape != (number, 3 * settings.bands)
                    or flat.shape != (int(counts.sum()), 3 * settings.bands)
                    or any(count < 1 or count > settings.exemplar_bank_max for count in counts)
                    or number > settings.capacity
                    or not np.isfinite(features).all() or not np.isfinite(flat).all()):
                raise ValueError("invalid aligned snapshot dimensions or counts")
            hit_values = [int(hit) for hit in hits]
            if any(hit < settings.confirmations for hit in hit_values):
                raise ValueError("invalid aligned snapshot hits")
            learner = cls(settings)
            learner._next_id = int(metadata["next_id"])
            if (identifiers.shape != (number,) or len(set(identifiers.tolist())) != number
                    or (number and learner._next_id <= int(identifiers.max()))):
                raise ValueError("invalid aligned snapshot identifiers")
            offset = 0
            patterns = []
            for index in range(number):
                count = int(counts[index])
                bank = [flat[offset + inner].copy() for inner in range(count)]
                offset += count
                pattern = _Pattern(features[index].copy(), hit_values[index], 0,
                                   int(identifiers[index]))
                pattern.bank = bank
                patterns.append(pattern)
            learner._patterns = patterns
        return learner

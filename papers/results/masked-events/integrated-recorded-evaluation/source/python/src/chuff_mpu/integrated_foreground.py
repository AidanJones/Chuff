"""Opt-in integrated foreground learner with mixture-only admission evidence.

Schema `chuff.foreground.integrated-band.v1` combines the validated pieces:

* sustained-band tracking, prior-bed tonality evidence, floor-persistence
  safeguards and contested-floor promotion deferral from
  `SustainedBandForegroundLearner`;
* bounded aligned/multi-exemplar prototype matching from
  `aligned_foreground.AlignedBandForegroundLearner`;
* a mixture-only admission-evidence gate computed only from the candidate
  embedding (finite unit vector, band entropy, peak-band fraction and
  temporal similarity) before permanent promotion.

Default learners and existing archived schemas are untouched. Matching and
gating see only stored embeddings and current observation embeddings; no
labels, stems, transform parameters or evaluator probes enter any decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from chuff_mpu.attention import Observation, _Pattern, _distance
from chuff_mpu.aligned_foreground import STRATEGIES, _cosine, aligned_similarity
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig


@dataclass(frozen=True)
class IntegratedConfig(SustainedConfig):
    strategy: str = "aligned_multi"
    alignment_min_scale: float = .9
    alignment_max_scale: float = 1.1
    alignment_scale_count: int = 21
    exemplar_bank_max: int = 4
    evidence_sightings: int = 2
    min_band_entropy: float = .15
    max_peak_band_fraction: float = .985
    max_temporal_cosine: float = .9995

    def __post_init__(self):
        super().__post_init__()
        if self.strategy not in STRATEGIES:
            raise ValueError("unknown integrated matching strategy")
        if not (np.isfinite(self.alignment_min_scale) and np.isfinite(self.alignment_max_scale)
                and 0 < self.alignment_min_scale <= self.alignment_max_scale <= 2):
            raise ValueError("invalid alignment scale bounds")
        if type(self.alignment_scale_count) is not int or self.alignment_scale_count < 3:
            raise ValueError("alignment_scale_count must be an integer >=3")
        if type(self.exemplar_bank_max) is not int or self.exemplar_bank_max < 1:
            raise ValueError("exemplar_bank_max must be positive")
        if type(self.evidence_sightings) is not int or self.evidence_sightings < 1:
            raise ValueError("evidence_sightings must be a positive integer")
        for name in ("min_band_entropy", "max_peak_band_fraction", "max_temporal_cosine"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


class IntegratedBandForegroundLearner(SustainedBandForegroundLearner):
    """Sustained detection + bounded aligned/multi matching + evidence gate."""

    FEATURE_SCHEMA = "chuff.foreground.integrated-band.v1"
    SETTINGS_CLASS = IntegratedConfig

    def __init__(self, settings=None):
        super().__init__(settings)
        self.match_calls = 0
        self.bank_appends = 0
        self.evidence_checks = 0
        self.evidence_rejections = 0
        self.recent_attention: list[bool] = []

    @property
    def strategy(self):
        return self.settings.strategy

    def observe(self, clip):
        observation = super().observe(clip)
        self.recent_attention.append(observation.status in ("candidate", "learned", "recognised"))
        if len(self.recent_attention) > 10:
            self.recent_attention.pop(0)
        return observation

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

    def evidence_features(self, embedding):
        vector = np.asarray(embedding, dtype=np.float64)
        expected = 3 * self.settings.bands
        if vector.ndim != 1 or vector.shape[0] != expected:
            return dict(valid=False, band_entropy=0.0, peak_band_fraction=1.0,
                        temporal_cosine=1.0, norm=0.0)
        norm = float(np.linalg.norm(vector))
        if (not np.isfinite(vector).all() or norm < 1e-6 or np.any(vector < -1e-6)
                or np.all(vector == 0)):
            return dict(valid=False, band_entropy=0.0, peak_band_fraction=1.0,
                        temporal_cosine=1.0, norm=norm)
        view = vector.reshape(3, self.settings.bands)
        entropies, peaks = [], []
        for segment in view:
            energy = segment ** 2
            total = float(energy.sum())
            if total <= 1e-15:
                return dict(valid=False, band_entropy=0.0, peak_band_fraction=1.0,
                            temporal_cosine=1.0, norm=norm)
            energy = energy / total
            entropies.append(max(0.0, float(-np.sum(energy * np.log(energy + 1e-12))
                                            / np.log(self.settings.bands))))
            peaks.append(float(np.sort(energy)[-4:].sum()))
        a, b = view[0], view[2]
        cosine = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))
        return dict(valid=True, band_entropy=float(np.mean(entropies)),
                    peak_band_fraction=float(np.mean(peaks)),
                    temporal_cosine=float(cosine), norm=norm)

    def _evidence_gate(self, embedding):
        self.evidence_checks += 1
        features = self.evidence_features(embedding)
        allowed = bool(features["valid"]
            and features["band_entropy"] >= self.settings.min_band_entropy
            and features["peak_band_fraction"] <= self.settings.max_peak_band_fraction
            and features["temporal_cosine"] <= self.settings.max_temporal_cosine)
        if not allowed:
            self.evidence_rejections += 1
        return allowed

    def _remember(self, embedding, salience):
        embedding = np.asarray(embedding, dtype=np.float32)
        c = self.settings
        threshold = 1.0 - c.match_distance
        self.match_calls += 1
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
            if len(self._candidates) >= c.capacity:
                self._candidates.remove(min(self._candidates, key=lambda item: item.last_seen))
            self._candidates.append(pattern)
        required = max(c.confirmations, c.evidence_sightings)
        if (pattern.hits < required or not self._allow_promotion
                or not self._admission_allowed(pattern.embedding)
                or not self._evidence_gate(pattern.embedding)):
            return Observation("candidate", salience, novelty, embedding=embedding)
        self._candidates.remove(pattern)
        if len(self._patterns) >= c.capacity:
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
                    if patterns else np.empty((0, 3 * self.settings.bands), dtype=np.float32))
        banks = [np.asarray(getattr(pattern, "bank", [pattern.embedding]), dtype=np.float32)
                 for pattern in patterns]
        counts = np.array([len(bank) for bank in banks], dtype=np.int64)
        flat = (np.concatenate(banks) if banks else
                np.empty((0, 3 * self.settings.bands), dtype=np.float32))
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(handle, metadata=np.array(metadata),
                    features=features.astype(np.float32),
                    identifiers=np.array([p.identifier for p in patterns], dtype=np.int64),
                    hits=np.array([p.hits for p in patterns], dtype=np.int64),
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
                raise ValueError("not an integrated foreground snapshot")
            metadata = json.loads(str(data["metadata"].item()))
            if metadata.get("schema") != cls.FEATURE_SCHEMA:
                raise ValueError("unsupported integrated foreground schema")
            settings = cls.SETTINGS_CLASS(**metadata["settings"])
            features = np.asarray(data["features"], dtype=np.float32)
            identifiers = np.asarray(data["identifiers"], dtype=np.int64)
            hits = np.asarray(data["hits"], dtype=np.int64)
            counts = np.asarray(data["bank_counts"], dtype=np.int64)
            flat = np.asarray(data["bank_vectors"], dtype=np.float32)
            number = len(features)
            dimension = 3 * settings.bands
            required = max(settings.confirmations, settings.evidence_sightings)
            if (features.shape != (number, dimension)
                    or flat.shape != (int(counts.sum()), dimension)
                    or identifiers.shape != (number,) or hits.shape != (number,)
                    or any(count < 1 or count > settings.exemplar_bank_max for count in counts)
                    or number > settings.capacity
                    or not np.isfinite(features).all() or not np.isfinite(flat).all()
                    or np.any(features < 0) or np.any(flat < 0)
                    or any(hit < required for hit in hits)
                    or len(set(identifiers.tolist())) != number):
                raise ValueError("invalid integrated snapshot dimensions or counts")
            if number and not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
                raise ValueError("integrated stored features must be unit vectors")
            learner = cls(settings)
            learner._next_id = int(metadata["next_id"])
            if (learner._next_id < 0
                    or (number and learner._next_id <= int(identifiers.max()))):
                raise ValueError("invalid integrated snapshot identifiers")
            offset = 0
            patterns = []
            for index in range(number):
                count = int(counts[index])
                bank = [flat[offset + inner].copy() for inner in range(count)]
                offset += count
                pattern = _Pattern(features[index].copy(), int(hits[index]), 0,
                                   int(identifiers[index]))
                pattern.bank = bank
                patterns.append(pattern)
            learner._patterns = patterns
        return learner

"""Waveform-only token observation frontend for paired context-audio scenes.

This module receives only a mono mixture clip in `observe()`. It never sees
evaluator tokens, regime labels, phase metadata or clean stems. It estimates a
within-clip low-quantile ambience floor, tracks an exponential background
estimate, extracts a three-segment band-energy embedding and classifies it
against fixed source templates learned before evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import stft


@dataclass(frozen=True)
class WaveformTokenConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop: int = 160
    bands: int = 32
    warmup_clips: int = 4
    background_rate: float = 0.15
    subtraction: float = 2.0
    min_excess_ratio: float = 0.8
    min_duration_s: float = 0.06
    max_duration_s: float = 0.75
    max_flatness: float = 0.35
    min_similarity: float = 0.55
    temperature: float = 0.10

    def __post_init__(self):
        if self.sample_rate < 4000 or self.n_fft < 32 or not 0 < self.hop <= self.n_fft:
            raise ValueError("invalid sample rate or FFT/hop sizes")
        if self.bands < 4 or self.warmup_clips < 0:
            raise ValueError("invalid band count or warmup")
        if not 0 < self.background_rate <= 1 or self.subtraction < 1:
            raise ValueError("invalid background rate or subtraction")
        if not 0 < self.min_duration_s < self.max_duration_s or self.min_excess_ratio <= 0:
            raise ValueError("invalid duration or excess threshold")
        if not 0 < self.max_flatness <= 1 or not -1 <= self.min_similarity <= 1 or self.temperature <= 0:
            raise ValueError("invalid flatness, similarity or temperature")


@dataclass
class WaveformObservation:
    status: str
    salience: float = 0.0
    embedding: np.ndarray | None = None
    token: int | None = None
    similarity: float | None = None
    scores: list[float] | None = None
    posterior: list[float] | None = None


class WaveformTokenFrontend:
    """Stateful waveform-only token observer with fixed class templates."""

    def __init__(self, settings: WaveformTokenConfig | None = None,
                 templates: np.ndarray | None = None) -> None:
        self.settings = settings or WaveformTokenConfig()
        c = self.settings
        frequencies = np.fft.rfftfreq(c.n_fft, 1 / c.sample_rate)
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        edges = 700 * (10 ** (np.linspace(mel(100), mel(c.sample_rate / 2), c.bands + 2) / 2595) - 1)
        self._filters = np.array([
            np.maximum(0, np.minimum((frequencies - a) / (b - a), (d - frequencies) / (d - b)))
            for a, b, d in zip(edges[:-2], edges[1:-1], edges[2:])
        ])
        self._background: np.ndarray | None = None
        self._tick = 0
        if templates is not None:
            templates = np.asarray(templates, dtype=np.float64)
            if templates.ndim != 2 or templates.shape != (3, 3 * c.bands):
                raise ValueError("expected three template vectors of length 3*bands")
            norms = np.linalg.norm(templates, axis=1, keepdims=True)
            if not np.isfinite(templates).all() or (norms <= 1e-12).any():
                raise ValueError("templates must be finite nonzero vectors")
            templates = templates / norms
        self.templates = templates

    def observe(self, clip: np.ndarray) -> WaveformObservation:
        """Consume one mixture window and optionally emit a source-token decision."""
        c = self.settings
        clip = np.asarray(clip, dtype=np.float64)
        if clip.ndim != 1 or len(clip) < c.n_fft or not np.isfinite(clip).all():
            raise ValueError("expected a finite mono clip at least one FFT window long")
        self._tick += 1
        _, _, spectrum = stft(clip, fs=c.sample_rate, nperseg=c.n_fft,
                              noverlap=c.n_fft - c.hop, boundary=None, padded=False)
        power = np.abs(spectrum) ** 2
        floor = np.maximum(np.quantile(power, .3, axis=1) / -np.log(.7), 1e-12)
        if self._background is None:
            self._background = floor.copy()
        background = np.maximum(self._background, floor)
        self._background += c.background_rate * (floor - self._background)
        if self._tick <= c.warmup_clips:
            return WaveformObservation("calibrating")
        excess = np.maximum(power - c.subtraction * background[:, None], 0)
        band_excess = self._filters @ excess
        band_background = self._filters @ background
        ratio = band_excess.sum(axis=0) / max(float(band_background.sum()), 1e-12)
        active = ratio >= c.min_excess_ratio
        salience = float(np.max(ratio))
        indices = np.flatnonzero(active)
        if not len(indices):
            return WaveformObservation("background", salience)
        duration = len(indices) * c.hop / c.sample_rate
        span = (indices[-1] - indices[0] + 1) * c.hop / c.sample_rate
        if len(indices) < 3 or duration < c.min_duration_s or span > c.max_duration_s:
            return WaveformObservation("background", salience)
        profile = band_excess[:, active].mean(axis=1) + 1e-12
        flatness = float(np.exp(np.log(profile).mean()) / profile.mean())
        if flatness > c.max_flatness:
            return WaveformObservation("unstructured", salience)
        region = band_excess[:, indices[0]:indices[-1] + 1]
        features = []
        for segment in np.array_split(region, 3, axis=1):
            vector = segment.mean(axis=1)
            vector = np.sqrt(vector / max(float(vector.sum()), 1e-12))
            features.append(vector)
        embedding = np.concatenate(features)
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            return WaveformObservation("background", salience)
        embedding = embedding / norm
        if self.templates is None:
            return WaveformObservation("active", salience, embedding=embedding)
        scores = self.templates @ embedding
        best = int(np.argmax(scores))
        similarity = float(scores[best])
        if similarity < c.min_similarity:
            return WaveformObservation("uncertain", salience, embedding=embedding,
                                       similarity=similarity, scores=scores.tolist())
        logits = (scores - scores.max()) / c.temperature
        posterior = np.exp(logits)
        posterior = posterior / posterior.sum()
        return WaveformObservation("token", salience, embedding=embedding, token=best,
                                   similarity=similarity, scores=scores.tolist(),
                                   posterior=posterior.tolist())


def fit_templates(vectors_by_class):
    """Fit one normalized centroid template per source token class."""
    if set(vectors_by_class) != {0, 1, 2}:
        raise ValueError("three source-token classes required")
    templates = []
    for token in range(3):
        vectors = np.asarray(vectors_by_class[token], dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError(f"missing training embeddings for token {token}")
        centroid = vectors.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-12:
            raise ValueError("zero template centroid")
        templates.append(centroid / norm)
    return np.stack(templates)

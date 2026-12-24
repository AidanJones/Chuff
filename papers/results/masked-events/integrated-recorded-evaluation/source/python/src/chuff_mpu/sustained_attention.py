"""Sustained-event foreground tracking with robust background updates.

Experimental opt-in schema `chuff.foreground.sustained-band.v1`. The default
band foreground learner and all frozen archives are unchanged.

Additions over `BandForegroundLearner`:

* a weak-but-sustained tonal detector following the dominant mel band over
  time, evaluated against the prior tracked bed so a full-window foreground
  cannot enter the quiet-frame floor and suppress itself;
* a loud-floor persistence tracker: while the floor is elevated, background
  updates are frozen; after `background_adapt_windows` consecutive elevated
  windows the change is absorbed as background (rolling back any provisional
  memories from that run), so stationary hum/fan changes do not become
  permanent foreground;
* cross-window feature carry/merge for tones that start near the end of one
  window and continue into the next.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal import stft

from chuff_mpu.attention import Observation, _Pattern, _distance
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner


@dataclass(frozen=True)
class SustainedConfig(BandAttentionConfig):
    sustained_ratio: float = 3.0
    sustained_min_fraction: float = .55
    sustained_min_mode_fraction: float = .55
    sustained_closing_frames: int = 11
    sustained_min_duration_s: float = .45
    background_fit_ratio: float = 1.5
    background_adapt_windows: int = 3
    max_cross_window_duration_s: float = 2.2

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.sustained_ratio) or self.sustained_ratio <= 1:
            raise ValueError("sustained_ratio must be finite and >1")
        if not 0 < self.sustained_min_fraction <= 1:
            raise ValueError("sustained_min_fraction must be in (0, 1]")
        if not 0 < self.sustained_min_mode_fraction <= 1:
            raise ValueError("sustained_min_mode_fraction must be in (0, 1]")
        if type(self.sustained_closing_frames) is not int or self.sustained_closing_frames < 1:
            raise ValueError("sustained_closing_frames must be a positive integer")
        if not np.isfinite(self.sustained_min_duration_s) or self.sustained_min_duration_s <= 0:
            raise ValueError("sustained_min_duration_s must be positive")
        if np.isfinite(self.background_fit_ratio) and self.background_fit_ratio <= 1:
            raise ValueError("background_fit_ratio must be finite and >1")
        if type(self.background_adapt_windows) is not int or self.background_adapt_windows < 1:
            raise ValueError("background_adapt_windows must be a positive integer")
        if (not np.isfinite(self.max_cross_window_duration_s)
                or self.max_cross_window_duration_s <= self.max_duration_s):
            raise ValueError("max_cross_window_duration_s must exceed max_duration_s")


class SustainedBandForegroundLearner(BandForegroundLearner):
    FEATURE_SCHEMA = "chuff.foreground.sustained-band.v1"
    SETTINGS_CLASS = SustainedConfig

    def __init__(self, settings=None):
        super().__init__(settings)
        self._carry = None
        self._elevated_windows = 0
        self._elevated_patterns = None
        self._elevated_next_id = None
        self.frozen_background_windows = 0
        self.background_resets = 0
        self.cross_window_merges = 0
        self.sustained_regions = 0
        self.last_floor_energy_ratio = 1.0
        self._allow_promotion = True

    def _candidate_floor(self, power):
        c = self.settings
        energy = uniform_filter1d(power.sum(axis=0), c.smoothing_frames, mode="nearest")
        quiet = energy <= np.quantile(energy, 0.2)
        return np.maximum(power[:, quiet].mean(axis=1), 1e-12)

    def _regions(self, relative, smoothed, sustained_smoothed, duration_s):
        c = self.settings
        evidence = np.maximum(smoothed.max(axis=0) / c.local_threshold,
                              smoothed.mean(axis=0) / c.broad_threshold)
        instantaneous = np.maximum(relative.max(axis=0) / c.local_threshold,
                                   relative.mean(axis=0) / c.broad_threshold)
        strong_active = binary_closing(evidence > 1, structure=np.ones(3))
        # Sustained tonal evidence follows the dominant mel band over time.
        # A persistent narrowband track has a stable argmax; broadband noise
        # changes bands frame to frame. The modal band must hold above-
        # threshold energy for sustained_min_fraction of the region and the
        # tracking band must stay dominant for sustained_min_mode_fraction,
        # avoiding isolated frame-level noise peaks.
        dominant = sustained_smoothed.argmax(axis=0)
        modal_band = int(np.bincount(dominant,
            minlength=sustained_smoothed.shape[0]).argmax())
        trace = sustained_smoothed[modal_band]
        sustained_raw = trace > c.sustained_ratio
        sustained_active = binary_closing(
            sustained_raw, structure=np.ones(c.sustained_closing_frames))
        candidates = []
        for kind, mask in (("strong", strong_active), ("sustained", sustained_active)):
            edges = np.diff(np.r_[False, mask, False].astype(int))
            starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            for a, b in zip(starts, stops):
                a, b = int(a), int(b)
                span = (b - a) * c.hop / c.sample_rate
                if kind == "strong":
                    if not (c.min_duration_s <= span <= c.max_duration_s
                            and np.count_nonzero(instantaneous[a:b] > 1) * c.hop / c.sample_rate >= c.min_duration_s
                            and b - a >= 3):
                        continue
                else:
                    if span < max(c.min_duration_s, c.sustained_min_duration_s):
                        continue
                    if float(sustained_raw[a:b].mean()) < c.sustained_min_fraction:
                        continue
                    if float((dominant[a:b] == modal_band).mean()) < c.sustained_min_mode_fraction:
                        continue
                score = float(evidence[a:b].sum()) if kind == "strong" else float(trace[a:b].sum())
                candidates.append((kind, a, b, score))
        if not candidates:
            return None, evidence, instantaneous
        strong = [item for item in candidates if item[0] == "strong"]
        pool = strong or candidates
        kind, start, stop, _ = max(pool, key=lambda item: item[3])
        if kind == "sustained":
            self.sustained_regions += 1
        return (kind, start, stop), evidence, instantaneous

    def _embedding(self, features, start, stop):
        vectors = []
        for segment in np.array_split(features[:, start:stop], 3, axis=1):
            vector = segment.mean(axis=1)
            vector = np.sqrt(vector / max(float(vector.sum()), 1e-12))
            vectors.append(vector)
        embedding = np.concatenate(vectors)
        length = float(np.linalg.norm(embedding))
        if length < 1e-12:
            return None
        return (embedding / length).astype(np.float32)

    def _remember(self, embedding, salience):
        """Remember with permanent admission deferred while the floor is contested."""
        c = self.settings
        distances = [_distance(p.embedding, embedding) for p in self._patterns]
        novelty = min(distances, default=1.0)
        if distances and novelty < c.match_distance:
            pattern = self._patterns[int(np.argmin(distances))]
            pattern.hits += 1
            pattern.last_seen = self._tick
            return Observation("recognised", salience, novelty, pattern.identifier, embedding)
        distances = [_distance(p.embedding, embedding) for p in self._candidates]
        if distances and min(distances) < c.match_distance:
            pattern = self._candidates[int(np.argmin(distances))]
            if self._tick - pattern.last_seen >= 2:
                pattern.hits += 1
            pattern.last_seen = self._tick
        else:
            pattern = _Pattern(embedding.copy(), 1, self._tick, -1)
            if len(self._candidates) >= c.capacity:
                self._candidates.remove(min(self._candidates, key=lambda item: item.last_seen))
            self._candidates.append(pattern)
        if (pattern.hits < c.confirmations or not self._allow_promotion
                or not self._admission_allowed(pattern.embedding)):
            return Observation("candidate", salience, novelty, embedding=embedding)
        self._candidates.remove(pattern)
        if len(self._patterns) >= c.capacity:
            self._patterns.remove(min(self._patterns, key=lambda item: item.last_seen))
        pattern.identifier = self._next_id
        self._next_id += 1
        self._patterns.append(pattern)
        return Observation("learned", salience, novelty, pattern.identifier, embedding)

    def _absorb_background(self, floor):
        self._background = floor.copy()
        if self._elevated_patterns is not None:
            self._patterns = deepcopy(self._elevated_patterns)
            self._next_id = self._elevated_next_id
        self._candidates = []
        self._carry = None
        self._elevated_windows = 0
        self._elevated_patterns = None
        self._elevated_next_id = None
        self.background_resets += 1

    def observe(self, clip):
        c = self.settings
        clip = np.asarray(clip, dtype=np.float64)
        if clip.ndim != 1 or len(clip) < c.n_fft or not np.isfinite(clip).all():
            raise ValueError("expected a finite mono clip at least one FFT window long")
        self._tick += 1
        self._candidates = [p for p in self._candidates
                            if self._tick - p.last_seen <= c.candidate_ttl]
        _, _, spectrum = stft(clip, fs=c.sample_rate, nperseg=c.n_fft,
                              noverlap=c.n_fft - c.hop, boundary=None, padded=False)
        power = self._prepare_power(np.abs(spectrum) ** 2)
        floor = self._candidate_floor(power)
        if self._is_calibrating():
            self._carry = None
            if self._background is None:
                self._background = floor.copy()
            else:
                self._background += c.background_rate * (floor - self._background)
            return Observation("calibrating")
        if self._background is None:
            self._background = floor.copy()
        prior = self._background.copy()
        filtered_floor = np.maximum(self._filters @ floor, 1e-12)
        filtered_prior = np.maximum(self._filters @ prior, 1e-12)
        floor_energy_ratio = float(filtered_floor.sum() / filtered_prior.sum())
        self.last_floor_energy_ratio = floor_energy_ratio
        elevated = (not np.isfinite(c.background_fit_ratio)
                    or floor_energy_ratio > c.background_fit_ratio)
        if elevated:
            if self._elevated_windows == 0:
                self._elevated_patterns = deepcopy(self._patterns)
                self._elevated_next_id = self._next_id
            self._elevated_windows += 1
        else:
            self._elevated_windows = 0
            self._elevated_patterns = None
            self._elevated_next_id = None
        # Strong detection retains the default learner's max(history, floor)
        # rule; sustained tonal detection uses the prior tracked bed so a
        # full-window foreground cannot enter the floor and suppress itself.
        background = np.maximum(prior, floor)
        bands = self._filters @ power
        noise = np.maximum(self._filters @ background, 1e-12)
        relative = self._detection_relative(power, bands, noise)
        smoothed = uniform_filter1d(relative, c.smoothing_frames, axis=1, mode="nearest")
        noise_prior = np.maximum(self._filters @ prior, 1e-12)
        relative_prior = self._detection_relative(power, bands, noise_prior)
        smoothed_prior = uniform_filter1d(relative_prior, c.smoothing_frames,
                                          axis=1, mode="nearest")
        region, evidence, instantaneous = self._regions(
            relative, smoothed, smoothed_prior, len(clip) / c.sample_rate)
        salience = float(evidence.max())
        if elevated and self._elevated_windows >= c.background_adapt_windows:
            self._absorb_background(floor)
            return Observation("background", salience)
        loud = elevated or (region is not None and region[0] == "sustained")
        if loud:
            self.frozen_background_windows += 1
        else:
            self._background += c.background_rate * (floor - self._background)
        if region is None:
            self._carry = None
            return Observation("background", salience)
        kind, start, stop = region
        frame_count = len(evidence)
        if kind == "sustained":
            features = self._feature_matrix(power, prior, smoothed_prior)
        else:
            features = self._feature_matrix(power, background, smoothed)
        touches_end = frame_count - stop <= 2
        merged = False
        if self._carry is not None and start == 0:
            previous_features, _ = self._carry
            duration = ((previous_features.shape[1] + stop - start)
                        * c.hop / c.sample_rate)
            if duration <= c.max_cross_window_duration_s:
                features = np.concatenate((previous_features, features[:, start:stop]), axis=1)
                start, stop = 0, features.shape[1]
                merged = True
                self.cross_window_merges += 1
        if touches_end:
            limit = int(round(c.max_cross_window_duration_s * c.sample_rate / c.hop))
            self._carry = (features[:, max(0, stop - limit):stop].copy(),
                           0 if merged else start)
        else:
            self._carry = None
        embedding = self._embedding(features, start, stop)
        if embedding is None:
            return Observation("background", salience)
        self._allow_promotion = (not elevated) or kind == "strong"
        observation = self._remember(embedding, salience)
        region_start = 0.0 if merged else float(start * c.hop / c.sample_rate)
        region_stop = float(((stop - 1) * c.hop + c.n_fft) / c.sample_rate)
        return replace(observation, region_start_s=region_start, region_stop_s=region_stop)

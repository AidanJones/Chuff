"""Matched-region selected-feature probes alongside full reselection.

The frozen historical evaluator reruns an entire feature pipeline on the
intervention waveform, allowing the detector to choose a different region.
This module adds evaluator-only fixed-region extraction at the actual
observation's region mask using a clone of the prior learner state, with the
same counterfactual preprocessing/noise-estimator update boundary as the
existing full-reselection probe. It never changes the actual trajectory.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from chuff_mpu.attention import Observation
from chuff_mpu.sim.feature_probes import (
    FeatureProbeEvaluator, feature_hash, feature_packet, region_iou, waveform_hash)


def region_frames(settings, start_s, stop_s, frame_count):
    if start_s is None or stop_s is None:
        return None
    start = int(round(start_s * settings.sample_rate / settings.hop))
    stop = int(round((stop_s * settings.sample_rate - settings.n_fft) / settings.hop)) + 1
    if not 0 <= start < stop <= frame_count:
        return None
    mask = np.zeros(frame_count, dtype=bool)
    mask[start:stop] = True
    return mask


def mask_hash(mask):
    if mask is None:
        return None
    return feature_hash(np.asarray(mask, dtype=np.uint8))


def extract_fixed_region(model_before, clip, start_s, stop_s):
    """Recompute feature at the actual region mask on an intervention clip.

    Preprocessing and the noise estimator advance on `clip` from a clone of
    `model_before` (the state immediately before the actual observation),
    matching the full-reselection probe's state boundary. Region detection is
    bypassed; `_remember` is never called and the branch is discarded.
    """
    clone = deepcopy(model_before)
    c = clone.settings
    clip = np.asarray(clip, dtype=np.float64)
    if clip.ndim != 1 or len(clip) < c.n_fft or not np.isfinite(clip).all():
        raise ValueError("expected finite mono intervention clip")
    clone._tick += 1
    clone._candidates = [p for p in clone._candidates
                         if clone._tick - p.last_seen <= c.candidate_ttl]
    _, _, spectrum = stft(clip, fs=c.sample_rate, nperseg=c.n_fft,
                          noverlap=c.n_fft - c.hop, boundary=None, padded=False)
    frame_count = int(spectrum.shape[1])
    mask = region_frames(c, start_s, stop_s, frame_count)
    if mask is None:
        return None, frame_count, None
    power = np.abs(spectrum) ** 2
    if not np.any(clip):
        return np.zeros(3 * c.bands, dtype=np.float32), frame_count, mask
    power = clone._prepare_power(power)
    background = clone._noise_background(power)
    if clone._is_calibrating():
        return None, frame_count, mask
    bands = clone._filters @ power
    noise = np.maximum(clone._filters @ background, 1e-12)
    relative = clone._detection_relative(power, bands, noise)
    smoothed = uniform_filter1d(relative, c.smoothing_frames, axis=1, mode="nearest")
    features = clone._feature_matrix(power, background, smoothed)
    indices = np.flatnonzero(mask)
    start, stop = int(indices[0]), int(indices[-1]) + 1
    vectors = []
    for segment in np.array_split(features[:, start:stop], 3, axis=1):
        vector = segment.mean(axis=1)
        vector = np.sqrt(vector / max(float(vector.sum()), 1e-12))
        vectors.append(vector)
    embedding = np.concatenate(vectors)
    length = float(np.linalg.norm(embedding))
    if length <= 1e-12:
        return np.zeros(3 * c.bands, dtype=np.float32), frame_count, mask
    return (embedding / length).astype(np.float32), frame_count, mask


def fixed_packet(vector, stored, actual, radius, mask, actual_mask, frame_count):
    zero = vector is None or (np.asarray(vector).size and not np.any(np.asarray(vector)))
    packet = dict(
        feature_sha256=None if vector is None or zero else feature_hash(np.asarray(vector, dtype=np.float32)),
        feature_norm=None if vector is None else float(np.linalg.norm(np.asarray(vector, dtype=np.float64))),
        distance_to_stored=None, distance_to_actual=None,
        matches_stored=False, exact_actual_feature=False,
        zero_feature=bool(vector is not None and zero), absent=vector is None,
        mask_sha256=mask_hash(actual_mask), actual_mask_sha256=mask_hash(mask),
        mask_frames=frame_count,
        mask_overlap_iou=(None if mask is None or actual_mask is None else
                          float(np.sum(mask & actual_mask) / max(1, np.sum(mask | actual_mask)))))
    if vector is not None:
        vector = np.asarray(vector, dtype=np.float32)
        packet["distance_to_stored"] = float(np.clip(1 - np.dot(vector, stored), 0, 2))
        packet["distance_to_actual"] = float(np.clip(1 - np.dot(vector, actual), 0, 2))
        packet["matches_stored"] = packet["distance_to_stored"] < radius
        packet["exact_actual_feature"] = feature_hash(vector) == feature_hash(actual)
    return packet


class FixedRegionFeatureProbeEvaluator(FeatureProbeEvaluator):
    """FeatureProbeEvaluator plus fixed-region counterfactual feature extraction."""

    def __init__(self, model, expected_steps):
        super().__init__(model, expected_steps)
        self.fixed_vectors = {key: [] for key in
                              ("fixed_bed", "fixed_without_current")}
        self.masks = {key: [] for key in
                      ("actual", "bed_reselected", "without_current_reselected",
                       "fixed_bed", "fixed_without_current")}

    def observe(self, audio):
        n = self.settings.sample_rate
        if self._bed is None or self._offset + n > len(self._bed) or len(audio) != n:
            raise ValueError("set intervention frame before each one-second observation")
        expected = self.step in self.expected_steps
        before = deepcopy(self.model) if expected else None
        history = len(self.model._provenance_history)
        observation = self.model.observe(audio)
        new_events = self.model._provenance_history[history:]
        observed = [event.row() for event in new_events if event.kind == "candidate_observed"]
        if len(observed) != int(expected):
            raise ValueError("actual candidate-observation slots differ from archived schedule")
        if expected:
            event = observed[0]
            stored = next((pattern.embedding.copy() for pattern, origin in self.model._provenance_objects.items()
                           if origin.candidate_id == event["candidate_id"]), None)
            if stored is None or feature_hash(stored) != event["stored_feature_sha256"]:
                raise ValueError("stored candidate does not match trace")
            actual = np.asarray(observation.embedding, dtype=np.float32).copy()
            if feature_hash(actual) != event["observed_feature_sha256"]:
                raise ValueError("current feature does not match trace")
            section = slice(self._offset, self._offset + n)
            without_current, bed = self._without_current[section], self._bed[section]
            probes = {"actual": observation,
                      "without_current": deepcopy(before).observe(without_current),
                      "bed": deepcopy(before).observe(bed)}
            packets = {name: feature_packet(probe, stored, actual, self.settings.match_distance)
                       for name, probe in probes.items()}
            for name in packets:
                packets[name]["region_iou"] = region_iou(packets["actual"], packets[name])
            hashes = {"actual": waveform_hash(audio),
                      "without_current": waveform_hash(without_current), "bed": waveform_hash(bed)}
            for name in ("without_current", "bed"):
                if hashes[name] == hashes["actual"] and packets[name] != packets["actual"]:
                    raise ValueError("identical-audio probe did not reproduce the actual observation")
            # Fixed-region extraction uses the actual region mask and matching
            # prior-state clone/preprocessing boundary.
            c = self.settings
            frame_count = 1 + (len(audio) - c.n_fft) // c.hop
            actual_mask = region_frames(c, observation.region_start_s, observation.region_stop_s, frame_count)
            fixed = {}
            fixed_masks = {}
            for role, clip in (("bed", bed), ("without_current", without_current)):
                vector, count, mask = extract_fixed_region(
                    before, clip, observation.region_start_s, observation.region_stop_s)
                if count != frame_count:
                    raise ValueError("fixed-region frame count differs")
                fixed[role] = fixed_packet(vector, stored, actual, self.settings.match_distance,
                                           mask, actual_mask, frame_count)
                fixed_masks[role] = mask
                self.fixed_vectors["fixed_" + role].append(
                    np.zeros_like(actual) if vector is None else np.asarray(vector, dtype=np.float32))
            record = dict(step=self.step, vector_index=len(self.records),
                candidate_id=event["candidate_id"], birth_tick=event["birth_tick"],
                prototype_id=event["prototype_id"], hits_before=event["hits_before"],
                hits_after=event["hits_after"],
                previous_observation_tick=event["previous_observation_tick"],
                is_birth=event["hits_before"] == 0,
                is_confirmation=event["hits_before"] > 0 and event["hits_after"] > event["hits_before"],
                is_admission=observation.status == "learned",
                stored_feature_sha256=feature_hash(stored),
                stored_feature_norm=float(np.linalg.norm(stored.astype(float))),
                match_distance=self.settings.match_distance,
                waveform_sha256=hashes,
                removed_current_rms=float(np.sqrt(np.mean((np.asarray(audio, dtype=float) - without_current) ** 2))),
                removed_foreground_rms=float(np.sqrt(np.mean((np.asarray(audio, dtype=float) - bed) ** 2))),
                observations=packets, fixed_region=fixed,
                state_boundary="clone before actual observation; intervention preprocessing/noise update; detector region selection bypassed; _remember not called")
            self.records.append(record)
            self.vectors["stored"].append(stored.astype(np.float32))
            for name, probe in probes.items():
                self.vectors[name].append(
                    np.zeros_like(actual) if probe.embedding is None
                    else probe.embedding.astype(np.float32).copy())
            self.masks["actual"].append(np.zeros(frame_count, dtype=bool) if actual_mask is None else actual_mask)
            for role in ("bed", "without_current"):
                probe_obs = probes[role]
                rmask = region_frames(c, probe_obs.region_start_s, probe_obs.region_stop_s, frame_count)
                self.masks[role + "_reselected"].append(
                    np.zeros(frame_count, dtype=bool) if rmask is None else rmask)
                fm = fixed_masks[role]
                self.masks["fixed_" + role].append(np.zeros(frame_count, dtype=bool) if fm is None else fm)
            self.visited.add(self.step)
        self.step += 1
        self._offset += n
        return observation

    def finish_fixed(self, path=None):
        if self.visited != self.expected_steps or self._bed is None or self._offset != len(self._bed):
            raise ValueError("incomplete intervention/probe schedule")
        vectors = {name: (np.stack(values) if values else
                          np.empty((0, self.settings.bands * 3), dtype=np.float32))
                   for name, values in self.fixed_vectors.items()}
        masks = {name: (np.stack(values) if values else np.empty((0, 0), dtype=bool))
                 for name, values in self.masks.items()}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.savez_compressed(stream, **{**{"fixed__" + k: v for k, v in vectors.items()},
                                               **{"mask__" + k: v for k, v in masks.items()}})
        return vectors, masks

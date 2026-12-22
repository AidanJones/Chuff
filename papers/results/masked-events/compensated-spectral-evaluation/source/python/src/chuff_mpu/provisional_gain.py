"""First-changed-window and broadband-preserving provisional admission guard.

Experimental follow-up to `GuardedGainForegroundLearner` (ch-6w4.10.4.2.2.3).
A single abrupt gain-CV excursion immediately activates uncertainty so a
changed first window cannot admit an unconfirmed prototype. Moderate 2/3
uncertainty activation does not reject the very window that reveals it,
protecting recurring broadband foregrounds whose own bursts raise gain CV.
No live default changes; all decisions use mixture audio only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chuff_mpu.guarded_gain import GuardedGainConfig, GuardedGainForegroundLearner


@dataclass(frozen=True)
class ProvisionalGuardedGainConfig(GuardedGainConfig):
    abrupt_cv_threshold: float = .30
    broadband_entropy_threshold: float = .75

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.abrupt_cv_threshold) or not self.gain_cv_threshold < self.abrupt_cv_threshold <= 10:
            raise ValueError("abrupt_cv_threshold must be finite and above gain_cv_threshold")
        if not np.isfinite(self.broadband_entropy_threshold) or not 0 <= self.broadband_entropy_threshold <= 1:
            raise ValueError("broadband_entropy_threshold must be in [0, 1]")


class ProvisionalGuardedGainForegroundLearner(GuardedGainForegroundLearner):
    """Guarded gain with abrupt first-window activation and moderate deferral."""

    FEATURE_SCHEMA = "chuff.foreground.guarded-gain-band.v3"
    SETTINGS_CLASS = ProvisionalGuardedGainConfig

    def __init__(self, settings=None):
        super().__init__(settings)
        self.abrupt_uncertainty_active = False
        self.moderate_activation_deferred = False
        self._defer_moderate_gate = False
        self._uncertain_before = False

    def _prepare_power(self, power):
        self._uncertain_before = self.gain_uncertain
        prepared = super()._prepare_power(power)
        c = self.settings
        self.abrupt_uncertainty_active = False
        self.moderate_activation_deferred = False
        self._defer_moderate_gate = False
        if not self._compensate and self._gain_profile_windows >= c.warmup_clips and self._tick > c.warmup_clips:
            parent_uncertain = self.gain_uncertain
            if self._gain_cv is not None and self._gain_cv >= c.abrupt_cv_threshold:
                self.gain_uncertain = True
                self._recovery_count = 0
                if not self._uncertain_before:
                    self.abrupt_uncertainty_active = True
            elif parent_uncertain and not self._uncertain_before:
                # Moderate activation from 2/3 history: gate future windows,
                # not the particular window whose foreground burst triggered it.
                self._defer_moderate_gate = True
                self.moderate_activation_deferred = True
        return prepared

    def _band_entropy(self, embedding):
        bands = self.settings.bands
        values = np.asarray(embedding, dtype=np.float64).reshape(3, bands)
        result = []
        for segment in values:
            p = segment ** 2
            total = float(p.sum())
            if total <= 1e-12:
                return 0.0
            p = p / total
            result.append(-np.sum(p * np.log(p + 1e-12)) / np.log(bands))
        return float(np.mean(result))

    def _admission_allowed(self, candidate_embedding):
        if self._defer_moderate_gate:
            self._defer_moderate_gate = False
            if self._band_entropy(candidate_embedding) >= self.settings.broadband_entropy_threshold:
                self.admission_check_required = False
                self.admission_support = True
                return True
        return super()._admission_allowed(candidate_embedding)

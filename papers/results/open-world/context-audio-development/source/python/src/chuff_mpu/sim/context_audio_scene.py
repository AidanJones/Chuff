"""Paired context-change audio scenes with evaluator-only source tokens.

Each post-warmup window contains one complete procedural source episode whose
category follows a token program. The same schedule can be rendered under
reference conditions or with background, room/microphone, source-identity or
temporal-rule changes. Schedule/rule truth, source parameters and clean stems
remain evaluator metadata; only the mixture reaches waveform learners.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import butter, lfilter

from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.varied_scene import VariedScene


PATTERNS = {
    "A": (0, 1, 2),
    "B": (0, 2, 1),
    "unsupported_rule": (0, 1, 2, 0, 2, 1),
}
SOURCE_LABELS = ("chime", "rise", "fall")
TOKEN_BY_LABEL = {label: token for token, label in enumerate(SOURCE_LABELS)}
CASES = (
    "unchanged",
    "known_context",
    "unsupported_rule",
    "stochastic",
    "background_change",
    "channel_change",
    "source_change",
    "joint_change",
)
WARMUP = 4
PHASE_LENGTH = 32
CHANGE_STEP = WARMUP + PHASE_LENGTH
SOURCE_SHIFT_RANGE = (1.22, 1.34)


def _profile_rng(profile_set, index):
    offset = {"train": 0, "evaluation": 10000}[profile_set]
    return np.random.default_rng(np.random.SeedSequence([501, offset, index]))


def identity_profile(profile_set, index):
    """Held-out source-identity profiles; training and evaluation indices disjoint."""
    if profile_set not in ("train", "evaluation"):
        raise ValueError("profile_set must be train or evaluation")
    rng = _profile_rng(profile_set, index)
    return dict(
        profile_set=profile_set,
        identity_index=int(index),
        pitch=float(np.exp(rng.uniform(np.log(.90), np.log(1.10)))),
        harmonic=float(rng.uniform(.14, .40)),
        decay=float(rng.uniform(.88, 1.12)),
        duration=float(rng.uniform(.92, 1.08)),
    )


def phase_of(step, plan_warmup=WARMUP, phase_length=PHASE_LENGTH):
    """Return -1 during calibration warmup, else phase 0, 1 or 2."""
    if step < plan_warmup:
        return -1
    index = (step - plan_warmup) // phase_length
    return index if index <= 2 else 3


def token_program(case, seed, namespace, control=False, plan_warmup=WARMUP, phase_length=PHASE_LENGTH):
    """Complete deterministic source schedule; None marks warmup/no-target windows."""
    if case not in CASES:
        raise ValueError("unknown context-audio case")
    length = plan_warmup + 3 * phase_length
    program = [None] * length
    for phase in range(3):
        if case in ("unchanged", "background_change", "channel_change", "source_change"):
            pattern = PATTERNS["A"]
        elif case in ("known_context", "joint_change"):
            pattern = PATTERNS["A" if phase != 1 else "B"]
        elif case == "unsupported_rule":
            pattern = PATTERNS["A" if phase != 1 else "unsupported_rule"]
        else:
            pattern = PATTERNS["A" if phase != 1 else "A"]
        if phase == 1 and case == "stochastic":
            rng = np.random.default_rng(np.random.SeedSequence([seed, namespace, 0]))
            middle = rng.integers(0, 3, phase_length).tolist()
        else:
            middle = [pattern[index % len(pattern)] for index in range(phase_length)]
        for index, token in enumerate(middle):
            if not control:
                program[plan_warmup + phase * phase_length + index] = SOURCE_LABELS[int(token)]
    return program


class ContextAudioScene(VariedScene):
    """Complete 1-second source episodes with independent schedule/environment RNGs.

    `identity_index` selects a held-out source-identity profile. Conditions
    differ only in the declared middle-phase temporal rule and/or nuisance
    changes at `change_step`; all paired reference values stay identical.
    """

    def __init__(self, seed, settings, *, environment_seed, case, namespace=911,
                 control=False, profile_set="train", identity_index=0,
                 warmup=WARMUP, phase_length=PHASE_LENGTH):
        if case not in CASES:
            raise ValueError("unknown context-audio case")
        if settings.duration_s != 1.0 or settings.rounds != warmup + 3 * phase_length:
            raise ValueError("context-audio scene requires 1 s windows and complete three-phase program")
        if settings.background_change or settings.nuisance_probability:
            raise ValueError("context-audio scenes control their own changes and exclude random nuisance")
        if settings.warmup != warmup:
            raise ValueError("scene warmup must match token warmup")
        c = replace(settings, sample_rate=16000, duration_s=1.0, warmup=warmup,
                    room_decay_s=float(settings.room_decay_s), background_change=False,
                    nuisance_probability=0.0, collect_stems=True, snr_reference="input")
        super().__init__(seed, c, environment_seed=environment_seed, condition="reference")
        self.case = case
        self.control = bool(control)
        self.phase_length = phase_length
        self.warmup = warmup
        self.change_step = warmup + phase_length
        self.namespace = namespace
        self.profile_set = profile_set
        self.identity_index = int(identity_index)
        self.identity = identity_profile(profile_set, identity_index)
        self.program = token_program(case, seed, namespace, control, warmup, phase_length)
        # Independent RNGs for channel alternative and source-identity shift.
        shift_rng = np.random.default_rng(np.random.SeedSequence([seed, environment_seed, 602]))
        magnitude = float(np.exp(shift_rng.uniform(np.log(SOURCE_SHIFT_RANGE[0]), np.log(SOURCE_SHIFT_RANGE[1]))))
        sign = -1.0 if shift_rng.random() < .5 else 1.0
        self.source_shift = 1 / magnitude if sign < 0 else magnitude
        self._alt_ir, self._alt_b, self._alt_a = self._build_alt_channel(
            seed, environment_seed, len(self._ir), c.sample_rate)
        self._alt_noise_state = np.zeros(1)
        self._current_source_parameters = None
        self.parameters.pop("condition", None)
        self.parameters.update(
            case=case, control=self.control, change_step=self.change_step,
            source_identity_profile=self.identity, source_identity_shift=self.source_shift,
            source_program="A/A/A or A/B/A token schedule after 4-window background-only warmup",
            snr_reference="input active interval before room/microphone channel",
            temporal_change=case in ("known_context", "joint_change"),
            background_change=case in ("background_change", "joint_change"),
            channel_change=case in ("channel_change", "joint_change"),
            source_change=case in ("source_change", "joint_change"),
        )

    @staticmethod
    def _build_alt_channel(seed, environment_seed, length, sample_rate):
        rng = np.random.default_rng(np.random.SeedSequence([seed, environment_seed, 601]))
        ir = np.zeros(length)
        ir[0] = 1.0
        for _ in range(36):
            delay = int(rng.uniform(.004, max(.005, length / sample_rate)) * sample_rate)
            delay = min(delay, length - 1)
            ir[delay] += rng.uniform(-.55, .55) * np.exp(-4 * delay / length)
        low = float(rng.uniform(220, 620))
        high = float(rng.uniform(1700, 3400))
        b, a = butter(2, [low, high], btype="bandpass", fs=sample_rate)
        return ir, b, a

    def phase(self, step):
        return phase_of(step, self.warmup, self.phase_length)

    def _background(self, n):
        c = self.settings
        t = (self._step * n + np.arange(n)) / c.sample_rate
        white = self.background_rng.normal(size=n)
        if self.case in ("background_change", "joint_change") and self._step >= self.change_step:
            coloured, self._alt_noise_state = lfilter(
                [np.sqrt(1 - self._colour ** 2)], [1, -self._colour], white, zi=self._alt_noise_state)
            noise = .8 * coloured + .2 * white + .4 * np.sin(2 * np.pi * self._hum * t)
            noise *= 1 + .45 * np.sin(2 * np.pi * .17 * t + self._hum_phase)
            noise = (noise + .8 * np.sin(2 * np.pi * self._fan * t)) * self._jump
            return noise * c.background_rms
        coloured, self._noise_state = lfilter([.12], [1, -.88], white, zi=self._noise_state)
        noise = .65 * coloured / .253 + .35 * white
        hum = .32 * np.sin(2 * np.pi * 100 * t + self._hum_phase)
        hum += .12 * np.sin(2 * np.pi * 200 * t + self._hum_phase)
        drift = 1 + .2 * np.sin(2 * np.pi * .035 * t + self._hum_phase)
        return (noise + hum) * drift * c.background_rms

    def _event(self, label):
        c = self.settings
        token = TOKEN_BY_LABEL[label]
        rng = self.source_rng
        base_duration = float(rng.uniform(.28, .36))
        occurrence_scale = float(rng.uniform(.96, 1.04))
        identity = self.identity
        pitch = identity["pitch"] * occurrence_scale
        harmonic = identity["harmonic"]
        decay = identity["decay"]
        duration = base_duration * identity["duration"]
        changed = self.case in ("source_change", "joint_change") and self._step >= self.change_step
        if changed:
            pitch *= self.source_shift
            harmonic = float(np.clip(.72 - harmonic * .6, .08, .72))
            duration *= .9 if self.source_shift > 1 else 1.1
        n = int(duration * c.sample_rate)
        t = np.arange(n) / c.sample_rate
        if token == 0:
            f1, f2 = 950 * pitch, 1430 * pitch
            envelope = np.exp(-18 * t / decay)
            envelope += (t >= duration / 2) * np.exp(-22 / decay * np.maximum(0, t - duration / 2))
            event = (np.sin(2 * np.pi * f1 * t) + harmonic * np.sin(2 * np.pi * f2 * t)) * envelope
        else:
            start, end = ((650, 2400) if token == 1 else (2400, 650))
            phase = 2 * np.pi * (pitch * (start * t + (end - start) * t ** 2 / (2 * duration)))
            event = (np.sin(phase) + harmonic * np.sin(2 * phase)) * np.sin(np.pi * t / duration) ** 2
        ramp = min(int(.008 * c.sample_rate), n // 2)
        event[:ramp] *= np.linspace(0, 1, ramp)
        event[-ramp:] *= np.linspace(1, 0, ramp)
        self._current_source_parameters = dict(
            token=token, label=label, pitch=pitch, harmonic=harmonic, duration=duration,
            occurrence_scale=occurrence_scale, source_changed=bool(changed),
            source_shift=self.source_shift if changed else 1.0,
            identity_index=identity["identity_index"], profile_set=identity["profile_set"])
        return event

    def next_frame(self):
        step = self._step
        if self.case in ("channel_change", "joint_change") and step == self.change_step:
            self._ir = self._alt_ir.copy()
            self._mic_b, self._mic_a = self._alt_b, self._alt_a
            self.parameters["channel_changed_at"] = step
        target = self.program[step] if step < len(self.program) else None
        old_settings, old_labels = self.settings, self.event_labels
        if target is not None:
            self.settings = replace(old_settings, event_probability=1.0, nuisance_probability=0.0)
            self.event_labels = (target,)
        else:
            self.settings = replace(old_settings, event_probability=0.0, nuisance_probability=0.0)
        self._current_source_parameters = None
        try:
            frame = super().next_frame()
        finally:
            self.settings, self.event_labels = old_settings, old_labels
        return replace(
            frame,
            background_changed=bool(
                self.case in ("background_change", "joint_change") and step == self.change_step),
            source_parameters=self._current_source_parameters)

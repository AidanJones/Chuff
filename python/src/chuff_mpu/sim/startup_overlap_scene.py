"""Independent target/masker scheduling and deliberately contaminated startup.

Extends the transition benchmark with a second independently scheduled source
(masker) and optional target events during initial calibration. Stems retain
current-target-only removal: `without_current_source_audio` can still contain
the simultaneous/earlier masker and prior target tails. Target post-channel
residual SNR is calibrated against that residual and recorded for every target.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from chuff_mpu.sim.challenge_scene import EXTENDED_EVENTS
from chuff_mpu.sim.scene import SceneFrame
from chuff_mpu.sim.transition_scene import TransitionScene


CASES = (
    "stationary_clean_single",
    "stationary_contaminated_single",
    "stationary_clean_overlap",
    "stationary_contaminated_overlap",
    "stationary_fast_clean_single",
    "stationary_fast_clean_overlap",
    "stationary_fast_contaminated_overlap",
)


def parse_case(case):
    if case not in CASES:
        raise ValueError("unknown startup/overlap case")
    transition = "stationary_fast" if case.startswith("stationary_fast") else "stationary"
    return transition, "contaminated" in case, "overlap" in case


class StartupOverlapScene(TransitionScene):
    def __init__(self, seed, settings, *, environment_seed, case, control=False,
                 masker_probability=.30, masker_snr_db=0.0):
        transition, contaminated, overlap = parse_case(case)
        if settings.rounds < 10 or settings.warmup < 3:
            raise ValueError("need at least 10 rounds and 3 warmup windows")
        if not settings.collect_stems or settings.nuisance_probability:
            raise ValueError("startup-overlap scene requires stems and no random nuisance")
        super().__init__(seed, settings, environment_seed=environment_seed, case=transition)
        self.startup_overlap_case = case
        self.transition_case = transition
        self.contaminated = contaminated
        self.overlap = overlap
        self.control = bool(control)
        self.masker_probability = float(masker_probability)
        self.masker_snr_db = float(masker_snr_db)
        children = np.random.SeedSequence([seed, 701]).spawn(6)
        (self._target_rng, self._masker_rng, self._target_synth_rng,
         self._masker_synth_rng, self._warmup_rng, self._warmup_synth_rng) = [
            np.random.default_rng(child) for child in children]
        self._event_labels = EXTENDED_EVENTS
        length = len(self._ir) - 1
        mic_shape = np.zeros_like(self._mic_state).shape
        self._comp_state = {
            "background": (np.zeros(length), np.zeros(mic_shape)),
            "target": (np.zeros(length), np.zeros(mic_shape)),
            "masker": (np.zeros(length), np.zeros(mic_shape)),
        }
        self.parameters.update(case=case, transition_case=transition,
                               contaminated_startup=contaminated, overlap=overlap,
                               control=self.control, masker_probability=masker_probability,
                               masker_snr_db=masker_snr_db,
                               stem_note=("without_current_source_audio removes only the current target; "
                                          "simultaneous or earlier masker and prior target tails remain"))

    def phase(self, step):
        angle = self.settings.warmup if self.transition_case == "silent_fast" else self.settings.rounds // 2
        return "before" if step < angle else "after"

    def _draw_event(self, rng):
        label = str(rng.choice(EXTENDED_EVENTS))
        old = self.source_rng
        self.source_rng = rng
        try:
            event = self._event(label)
        finally:
            self.source_rng = old
        return label, np.asarray(event, dtype=np.float64)

    def _place(self, event, rng, n, rate):
        available = n / rate - len(event) / rate
        if available <= 0:
            return None
        margin = min(.10, available / 3)
        start = int(rng.uniform(margin, available - margin) * rate)
        start = max(0, min(start, n - len(event)))
        return start

    def _render(self, signal, state):
        filtered, tail, mic_state = self._render_component(signal, state[0].copy(), state[1].copy())
        return filtered, tail, mic_state

    def next_frame(self):
        c = self.settings
        n = int(c.duration_s * c.sample_rate)
        rate = c.sample_rate
        background = self._background(n)
        step = self._step
        target_label = target_params = None
        masker_label = masker_params = None
        target_raw = np.zeros(n)
        masker_raw = np.zeros(n)
        target_section = None
        target_start = target_stop = None
        warmup_contamination = self.contaminated and step < min(3, c.warmup)
        if not self.control and warmup_contamination:
            label, event = self._draw_event(self._warmup_synth_rng)
            start = self._place(event, self._warmup_rng, n, rate)
            if start is not None:
                target_label = label
                target_section = slice(start, start + len(event))
                target_raw[target_section] = event
                target_start = start / rate
                target_stop = (start + len(event)) / rate
                target_params = dict(label=label, start_sample=start,
                                     duration_s=len(event) / rate,
                                     contaminated_initial=True)
        elif not self.control and step >= c.warmup:
            draw = self._target_rng.random()
            if draw < c.event_probability:
                label, event = self._draw_event(self._target_synth_rng)
                start = self._place(event, self._target_rng, n, rate)
                if start is not None:
                    target_label = label
                    target_section = slice(start, start + len(event))
                    target_raw[target_section] = event
                    target_start = start / rate
                    target_stop = (start + len(event)) / rate
                    target_params = dict(label=label, start_sample=start,
                                         duration_s=len(event) / rate,
                                         contaminated_initial=False)
        if self.overlap and step >= c.warmup:
            if self._masker_rng.random() < self.masker_probability:
                label, event = self._draw_event(self._masker_synth_rng)
                start = self._place(event, self._masker_rng, n, rate)
                if start is not None:
                    section = slice(start, start + len(event))
                    bg_rms = float(np.sqrt(np.mean(background[section] ** 2)))
                    ev_rms = max(float(np.sqrt(np.mean(event ** 2))), 1e-12)
                    scale = bg_rms * 10 ** (self.masker_snr_db / 20) / ev_rms
                    masker_raw[section] = event * scale
                    masker_label = label
                    masker_params = dict(label=label, start_sample=start,
                                         duration_s=len(event) / rate,
                                         input_snr_db=self.masker_snr_db)
        # Render independently from each component's private continuous state.
        bg_audio, bg_tail, bg_state = self._render(background, self._comp_state["background"])
        masker_audio, masker_tail, masker_state = self._render(
            masker_raw, self._comp_state["masker"])
        target_tail_audio, _, _ = self._render(np.zeros(n), self._comp_state["target"])
        current_target = np.zeros(n)
        if target_label is not None and target_section is not None:
            zero_tail = np.zeros(len(self._ir) - 1)
            zero_state = np.zeros_like(self._mic_state)
            unmasked, _, _ = self._render(target_raw, (zero_tail, zero_state))
            without_current_preview = bg_audio + masker_audio + target_tail_audio
            residual_rms = float(np.sqrt(np.mean(without_current_preview[target_section] ** 2)))
            current_rms = float(np.sqrt(np.mean(unmasked[target_section] ** 2)))
            if residual_rms <= 1e-15 or current_rms <= 1e-15:
                raise ValueError("cannot calibrate target post-channel residual SNR")
            scale = residual_rms * 10 ** (c.snr_db / 20) / current_rms
            target_signal = target_raw * scale
            current_target, _, _ = self._render(target_signal, (zero_tail, zero_state))
            target_audio, target_tail, target_state = self._render(
                target_signal, self._comp_state["target"])
            post_residual = float(20 * np.log10(
                np.sqrt(np.mean(current_target[target_section] ** 2))
                / np.sqrt(np.mean(without_current_preview[target_section] ** 2))))
            post_background = float(20 * np.log10(
                np.sqrt(np.mean(current_target[target_section] ** 2))
                / max(np.sqrt(np.mean(bg_audio[target_section] ** 2)), 1e-15)))
            active_snr = float(20 * np.log10(
                np.sqrt(np.mean(target_raw[target_section] ** 2))
                / max(np.sqrt(np.mean(background[target_section] ** 2)), 1e-15)))
        else:
            target_audio, target_tail, target_state = self._render(
                np.zeros(n), self._comp_state["target"])
            post_residual = post_background = active_snr = None
        self._comp_state = {
            "background": (bg_tail, bg_state),
            "target": (target_tail, target_state),
            "masker": (masker_tail, masker_state),
        }
        mixture = bg_audio + masker_audio + target_audio
        without_current = mixture - current_target
        source_audio = target_audio + masker_audio
        changed = self.case not in ("stationary", "slow", "fast", "shallow")
        frame = SceneFrame(
            mixture.astype(np.float32), target_label,
            bool(target_label is None and masker_label is not None), changed and step == self.change_step,
            active_snr, target_start, target_stop,
            max(0., self._source_tail_until_s - step * c.duration_s),
            bg_audio.astype(np.float32), source_audio.astype(np.float32),
            current_target.astype(np.float32), without_current.astype(np.float32),
            post_background, post_residual,
            dict(target=target_params, masker=masker_params,
                 overlap=bool(target_params and masker_params),
                 target_stem_only=bool(target_params and not masker_params),
                 masker_residual=bool(target_params and masker_params),
                 contaminated_initial=bool(warmup_contamination),
                 source_removal_residual_contains_masker=bool(target_params and masker_params)))
        self._step += 1
        return frame

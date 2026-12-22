"""Opt-in frame-to-window adapter.

Consumes samples through `ContinuousSTFT` (so every frame is produced
and consumed exactly once) and reassembles fixed, sample-aligned
windows, then delegates each completed window to a clip-based
learner's `observe()` unchanged. Existing clip learners and their
frozen APIs/method hashes are untouched.

Schema: `chuff.continuous-frame-windows.v1`.

Semantics defined here (the issue's "define decision ownership,
latency, smoothing and within-window floor" step):

* Frame ownership: frame `i` has start `i*hop` and exclusive stop
  `i*hop + n_fft`. It belongs to window
  `frame_window_index(stop_sample) = (stop_sample - 1) // window_samples`.
  A frame whose stop falls in `(w*window_samples, (w+1)*window_samples]`
  belongs to window `w`, so the frames of window `w` are exactly the
  frames a clip of length `window_samples` starting at
  `w*window_samples` would contain.
* Window clip: samples
  `[w*window_samples, (w+1)*window_samples)`.
* Decision latency: window `w`'s clip is complete once the input
  sample count reaches `(w+1)*window_samples`; its Observation is
  emitted at that point (or later pushes never change it).
* Tail: samples beyond the last complete window are not turned into
  a clip (no padding, no invented tail observation).
* Within-window floor, smoothing, duration and flatness semantics
  are the clip learner's own: each window is exactly one clip for
  the underlying learner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chuff_mpu.streaming_stft import ContinuousSTFT


SCHEMA = "chuff.continuous-frame-windows.v1"


def frame_window_index(stop_sample: int, window_samples: int) -> int:
    """Owning window of a frame whose exclusive stop is `stop_sample`.

    Frame `i` has exclusive stop `i*hop + n_fft`. The frame belongs
    to the window `w` with `w*window_samples < stop_sample <=
    (w+1)*window_samples`, i.e. `w = (stop_sample - 1) // window_samples`.
    """
    if type(stop_sample) is not int or stop_sample <= 0:
        raise ValueError("stop_sample must be a positive int")
    if type(window_samples) is not int or window_samples <= 0:
        raise ValueError("window_samples must be a positive int")
    return (stop_sample - 1) // window_samples


def window_bounds(window_index: int, window_samples: int) -> tuple[int, int]:
    """Absolute half-open sample span of window `window_index`."""
    if type(window_index) is not int or window_index < 0:
        raise ValueError("window_index must be a nonnegative int")
    if type(window_samples) is not int or window_samples <= 0:
        raise ValueError("window_samples must be a positive int")
    start = window_index * window_samples
    return start, start + window_samples


@dataclass(frozen=True)
class FrameWindowSettings:
    """Geometry of the frame stream and the sample-aligned window length."""

    sample_rate: int
    n_fft: int
    hop: int
    window_samples: int

    def __post_init__(self) -> None:
        for name in ("sample_rate", "n_fft", "hop", "window_samples"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an int")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.n_fft < 2:
            raise ValueError("n_fft must be >= 2")
        if not 0 < self.hop <= self.n_fft:
            raise ValueError("hop must satisfy 0 < hop <= n_fft")
        if self.window_samples < self.n_fft:
            raise ValueError("window_samples must be >= n_fft")
        if self.window_samples % self.hop != 0:
            raise ValueError("window_samples must be a multiple of hop (windows align to the frame grid)")


class ContinuousFrameWindowAdapter:
    """Reassemble sample-aligned windows from ContinuousSTFT frames.

    The adapter requires a clip-based learner: any object with an
    `observe(clip)` method. Each completed window is handed to
    `observe()` unchanged, so all within-window statistics (floor,
    smoothing, duration, flatness, admission rules) remain the clip
    learner's own.
    """

    def __init__(self, learner, settings: FrameWindowSettings) -> None:
        if not hasattr(learner, "observe"):
            raise TypeError("learner must provide observe(clip)")
        self._learner = learner
        self._settings = settings
        self._framer = ContinuousSTFT(n_fft=settings.n_fft, hop=settings.hop)
        self._pending = np.empty(0, dtype=np.float64)
        self._input_samples = 0
        self._windows_done = 0
        self._observations: list = []
        self._frame_window_assignments: list[int] = []
        self._frames_consumed = 0
        self._finished = False

    # -- state -----------------------------------------------------------

    @property
    def input_samples(self) -> int:
        return self._input_samples

    @property
    def windows_done(self) -> int:
        return self._windows_done

    @property
    def observations(self) -> list:
        return list(self._observations)

    @property
    def frames_consumed(self) -> int:
        return self._frames_consumed

    @property
    def frame_window_assignments(self) -> list[int]:
        """Window index of each consumed frame, in frame order."""
        return list(self._frame_window_assignments)

    # -- stream interface ------------------------------------------------

    def push(self, samples) -> list:
        """Push mono samples; return Observations for windows completed.

        Windows completed by this push are returned (in order).
        """
        if self._finished:
            raise ValueError("stream is finished; reset before pushing again")
        values = np.asarray(samples)
        if (values.ndim != 1 or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()):
            raise ValueError("expected finite real mono samples")
        values = values.astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("sample conversion overflow")
        frames = self._framer.push(values)
        for index in range(frames.spectrum.shape[1]):
            stop = int(frames.stop_samples[index])
            self._frame_window_assignments.append(
                frame_window_index(stop, self._settings.window_samples)
            )
        self._frames_consumed += int(frames.spectrum.shape[1])
        if values.size:
            if self._pending.size:
                self._pending = np.concatenate((self._pending, values))
            else:
                self._pending = values.copy()
        self._input_samples += int(values.size)
        observations = []
        while self._pending.size >= self._settings.window_samples:
            clip = np.array(self._pending[: self._settings.window_samples],
                             dtype=np.float64)
            self._pending = self._pending[self._settings.window_samples:]
            observation = self._learner.observe(clip)
            self._observations.append(observation)
            self._windows_done += 1
            observations.append(observation)
        return observations

    def finish(self) -> dict:
        """Close the stream and report tail accounting.

        Samples beyond the last complete window are the uncovered
        tail; they are not turned into a clip.
        """
        self._framer.finish()
        result = {
            "schema": SCHEMA,
            "input_samples": self._input_samples,
            "windows_completed": self._windows_done,
            "frames_consumed": self._frames_consumed,
            "uncovered_tail_samples": int(self._pending.size),
        }
        self._pending = np.empty(0, dtype=np.float64)
        self._finished = True
        return result

    def reset(self) -> None:
        """Clear the stream and all adapter state."""
        self._framer.reset()
        self._pending = np.empty(0, dtype=np.float64)
        self._input_samples = 0
        self._windows_done = 0
        self._observations = []
        self._frame_window_assignments = []
        self._frames_consumed = 0
        self._finished = False

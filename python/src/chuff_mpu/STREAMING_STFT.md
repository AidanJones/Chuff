# Continuous STFT v1

`streaming_stft.ContinuousSTFT` is an independent framing primitive. Existing
clip learners and frozen experiment methods do not use it. It introduces no
new memory, admission rule or learned feature representation.

```python
framer = ContinuousSTFT(n_fft=512, hop=160)
frames = framer.push(mono_samples)
# frames.spectrum: complex128, frequency bins by frames
# frames.start_samples / stop_samples: absolute int64 half-open spans
tail = framer.finish()
```

Frame starts are `0, hop, 2*hop, ...`. The periodic Hann window and division
by its sum match SciPy `stft(..., boundary=None, padded=False,
scaling="spectrum", detrend=False)`. Real mono inputs convert to float64;
NaNs, infinities, complex/object/bool arrays and invalid geometry are rejected
before stream state changes. Spectral overflow is also rejected before state
advances. No centering, start padding or final padding occurs.

A frame becomes available when its last required sample has arrived. For a
push spanning absolute input lengths `old` to `new`, it owns frames satisfying
`old < stop_sample <= new`; the frame may start in an earlier chunk. Its
center is `start_sample + n_fft/2`, but it cannot be emitted until
`stop_sample`. At 16 kHz the default 512-sample frame spans 32 ms. The caller
owns sample-rate validation and conversion of absolute sample spans to time.
Empty chunks emit no frames. Short chunks accumulate until a full frame is
available. Persistent pending state contains fewer than `n_fft` samples.

`finish()` is idempotent, reports input/frame counts and samples **after the
last complete frame**, then clears pending samples and closes the stream.
Buffered overlap already covered by a frame is not counted as uncovered
tail. A stream shorter than one frame has its entire input uncovered. Pushes
after finish fail; `reset()` starts a fresh stream at sample zero. There is
no implicit padding/flush that could invent a tail observation.

Tests compare complex spectra and centers to one-shot SciPy for 512/160,
512/128, odd 511/127 and nonoverlapping 32/32 geometry. They exercise
single-sample chunks, empty/irregular/whole-stream chunks, frame ownership,
invalid-input state preservation, input aliasing, reset and tail accounting.
A unit impulse at sample 15,999 is omitted by separate unpadded one-second
clips, but appears in the continuous frame emitted after the next push.
This establishes framing behavior, not improved event identity or relevance.

Beads ch-6w4.7.3.1 delivered this primitive. Learner integration
(`ch-6w4.7.3.2`, section below) explicitly defines decision ownership, floor
estimation, smoothing, latency and schema before using these frames with
PCEN/MCRA. Repartitioning frames alone does not guarantee chunk-invariant
learner decisions: the detector's within-window statistics and candidate tick
timing depended on clip boundaries. That integration and the separately frozen
behavior comparison are archived under
`papers/results/masked-events/continuous-frame-window-comparison/` and
documented in paper 08; parent ch-6w4.7 is closed.

## Continuous frame window adapter (ch-6w4.7.3.2)

`continuous_frame_windows.ContinuousFrameWindowAdapter` is the opt-in
schema that consumes these frames exactly once and reassembles
fixed, sample-aligned windows, then hands each completed window to a
clip-based learner's `observe()` unchanged.

```python
from chuff_mpu.continuous_frame_windows import (
    FrameWindowSettings, ContinuousFrameWindowAdapter,
)

settings = FrameWindowSettings(sample_rate=16000, n_fft=512, hop=160,
                               window_samples=16000)
adapter = ContinuousFrameWindowAdapter(my_clip_learner, settings)
adapter.push(samples)  # each completed window's clip is given to observe()
```

Semantics (schema `chuff.continuous-frame-windows.v1`):

- Frame ownership: frame `i` (exclusive stop `i*hop + n_fft`) belongs to
  window `w = (stop - 1) // window_samples`.
- Window clip: samples `[w*window_samples, (w+1)*window_samples)`.
- Decision latency: window `w`'s clip is complete once the input sample
  count reaches `(w+1)*window_samples`; its Observation is emitted then.
- Tail: samples beyond the last complete window are not turned into a
  clip (no padding, no invented tail observation).
- Within-window floor, smoothing, duration and flatness semantics are
  the clip learner's own: each window is exactly one clip for the
  underlying learner.

`window_bounds(w, window_samples)` gives a window's absolute sample span;
`frame_window_index(stop_sample, window_samples)` gives a frame's
owning window.

Tests (`python/tests/test_continuous_frame_windows.py`) cover the
ownership rule, window slicing, tail handling, an event crossing a
window boundary being split at the boundary, no-op chunk
repartitioning (identical windows/observations), frame-consumption
accounting, and one end-to-end run with `attention.ForegroundLearner`.

## Frozen clip-API comparison (ch-6w4.7.3)

`sim.continuous_frame_comparison` pushed source-disjoint fold-3 recorded
streams (seeds 4500–4501, positive/no-target, 210 windows each) through the
adapter in 16,000-sample and 137-sample chunks for quiet-band and adaptive-gain
learners. Every observation (status, salience, novelty, prototype ID, region
timing, embedding, memory size) exactly matched direct frozen clip-API calls;
counts and background/identity behavior are identical. Decision latency was
0 samples for aligned 16,000-sample pushes and at most 136 samples (mean 67.4)
for 137-sample chunks, with no padded tail. Evidence is archived in
`papers/results/masked-events/continuous-frame-window-comparison/`; existing
clip learners and archived comparisons are unchanged.

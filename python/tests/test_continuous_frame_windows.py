"""Frame-to-window adapter: ownership rule, window slicing, latency,
tail handling and chunk repartition invariance."""

import unittest

import numpy as np

from chuff_mpu.continuous_frame_windows import (
    ContinuousFrameWindowAdapter,
    FrameWindowSettings,
    frame_window_index,
    window_bounds,
)


class _StubObservation:
    def __init__(self, clip):
        self.status = "background"
        self.salience = float(len(clip))


class _StubLearner:
    """Records every clip it is asked to observe; returns canned observations."""

    def __init__(self):
        self.clips = []
        self.observations = []

    def observe(self, clip):
        self.clips.append(np.array(clip, dtype=np.float64))
        observation = _StubObservation(clip)
        self.observations.append(observation)
        return observation


def _settings(window_samples=64):
    return FrameWindowSettings(sample_rate=16000, n_fft=32, hop=8, window_samples=window_samples)


def _run(signal, pattern, window_samples=64):
    """Push `signal` through a fresh adapter using the chunk pattern; return
    (clips, observations, finish_result)."""
    learner = _StubLearner()
    adapter = ContinuousFrameWindowAdapter(learner, _settings(window_samples=window_samples))
    offset = 0
    for size in pattern:
        adapter.push(signal[offset:offset + size])
        offset += size
    if offset < len(signal):
        adapter.push(signal[offset:])
    result = adapter.finish()
    return learner.clips, learner.observations, result


class FrameWindowIndexTests(unittest.TestCase):
    def test_frame_window_index_follows_stop_sample(self):
        # n_fft=32, hop=8: frame i has exclusive stop i*8+32.
        stops = [32, 40, 48, 56, 64, 72, 80, 16000 + 32, 32000 + 32]
        expected = [0, 0, 0, 0, 0, 0, 0, 1, 2]
        for stop, window in zip(stops, expected):
            with self.subTest(stop=stop):
                self.assertEqual(frame_window_index(stop, 16000), window)

    def test_frame_window_index_rejects_nonpositive_stop(self):
        for bad in (0, -1, 1.5, "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    frame_window_index(bad, 16000)


class WindowBoundsTests(unittest.TestCase):
    def test_window_bounds(self):
        self.assertEqual(window_bounds(0, 64), (0, 64))
        self.assertEqual(window_bounds(1, 64), (64, 128))
        with self.assertRaises(ValueError):
            window_bounds(-1, 64)
        with self.assertRaises(ValueError):
            window_bounds(0, 0)


class FrameWindowSettingsTests(unittest.TestCase):
    def test_window_samples_must_be_a_multiple_of_hop(self):
        with self.assertRaises(ValueError):
            _settings(window_samples=63)  # 63 is not a multiple of hop=8

    def test_window_samples_must_be_at_least_n_fft(self):
        with self.assertRaises(ValueError):
            _settings(window_samples=16)  # < n_fft=32

    def test_hop_must_not_exceed_n_fft(self):
        with self.assertRaises(ValueError):
            FrameWindowSettings(sample_rate=16000, n_fft=32, hop=40, window_samples=64)


class ContinuousFrameWindowAdapterTests(unittest.TestCase):
    def test_window_clip_is_the_sample_slice(self):
        learner = _StubLearner()
        adapter = ContinuousFrameWindowAdapter(learner, _settings(window_samples=64))
        signal = np.zeros(64)
        adapter.push(signal)
        self.assertEqual(len(learner.clips), 1)
        np.testing.assert_array_equal(learner.clips[0], signal)
        self.assertEqual(adapter.windows_done, 1)
        self.assertEqual(adapter.observations[0].status, "background")

    def test_tail_is_not_padded_into_a_clip(self):
        learner = _StubLearner()
        adapter = ContinuousFrameWindowAdapter(learner, _settings(window_samples=64))
        adapter.push(np.zeros(50))
        self.assertEqual(learner.clips, [])
        result = adapter.finish()
        self.assertEqual(result["uncovered_tail_samples"], 50)
        self.assertEqual(result["windows_completed"], 0)

    def test_event_crossing_the_window_boundary_is_split(self):
        learner = _StubLearner()
        adapter = ContinuousFrameWindowAdapter(learner, _settings(window_samples=64))
        signal = np.zeros(128)
        signal[60:70] = 1.0  # crosses the 64-sample window boundary
        adapter.push(signal)
        self.assertEqual(len(learner.clips), 2)
        np.testing.assert_array_equal(learner.clips[0][-4:], np.ones(4))  # samples 60..63
        np.testing.assert_array_equal(learner.clips[1][:6], np.ones(6))  # samples 64..69

    def test_frame_window_assignments_recorded(self):
        adapter = ContinuousFrameWindowAdapter(_StubLearner(), _settings(window_samples=64))
        signal = np.zeros(200)
        adapter.push(signal)
        # frames with exclusive stop <= 200: i*8+32 <= 200 -> i <= 21
        self.assertEqual(adapter.frames_consumed, 22)
        self.assertEqual(len(adapter.frame_window_assignments), 22)
        expected = [(stop - 1) // 64 for stop in (i * 8 + 32 for i in range(22))]
        self.assertEqual(adapter.frame_window_assignments, expected)

    def test_no_op_chunk_repartitionion_gives_identical_windows(self):
        signal = np.sin(np.linspace(0, 40 * np.pi, 200))
        signal[150:170] = 0.5
        patterns = [[200], [1] * 200, [64, 64, 64, 8], [7, 13, 0, 100, 80]]
        base_clips, base_observations, base_result = _run(signal, [200])
        for pattern in patterns:
            clips, observations, result = _run(signal, pattern)
            self.assertEqual(len(clips), len(base_clips))
            for a, b in zip(clips, base_clips):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(result["windows_completed"], base_result["windows_completed"])
            self.assertEqual(result["uncovered_tail_samples"], base_result["uncovered_tail_samples"])

    def test_push_after_finish_raises(self):
        adapter = ContinuousFrameWindowAdapter(_StubLearner(), _settings(window_samples=64))
        adapter.push(np.zeros(64))
        adapter.finish()
        with self.assertRaises(ValueError):
            adapter.push(np.zeros(1))


if __name__ == "__main__":
    unittest.main()


class ContinuousFrameWindowAdapterIntegrationTests(unittest.TestCase):
    """End-to-end check with the real clip learner (attention.ForegroundLearner)."""

    def test_adapter_feeds_each_window_to_the_clip_learner(self):
        from chuff_mpu.attention import AttentionConfig, ForegroundLearner

        settings = FrameWindowSettings(
            sample_rate=16000, n_fft=512, hop=160, window_samples=16000
        )
        learner = ForegroundLearner(AttentionConfig(sample_rate=16000, n_fft=512, hop=160))
        adapter = ContinuousFrameWindowAdapter(learner, settings)
        signal = np.zeros(32000)  # two windows
        observations = adapter.push(signal)
        self.assertEqual(len(observations), 2)
        self.assertEqual(learner.memory_size, 0)
        for observation in observations:
            self.assertIn(observation.status, {"calibrating", "background"})
        result = adapter.finish()
        self.assertEqual(result["windows_completed"], 2)
        self.assertEqual(result["uncovered_tail_samples"], 0)

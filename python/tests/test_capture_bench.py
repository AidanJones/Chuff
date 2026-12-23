import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chuff_mpu.attention import ForegroundLearner
from chuff_mpu.selective import SelectiveController
from chuff_mpu.sim import capture_bench as cb


def clips():
    quiet = np.random.default_rng(21).normal(0, .01, 16000).astype(np.float32)
    event = quiet.copy()
    t = np.arange(4000) / 16000
    event[4000:8000] += .1 * np.sin(2 * np.pi * 1600 * t) * np.hanning(4000)
    novel = quiet.copy()
    novel[4000:8000] += .1 * np.sin(2 * np.pi * 650 * t) * np.hanning(4000)
    return quiet, event, novel


class CaptureBenchTests(unittest.TestCase):
    def _run(self, events=()):
        quiet, event, novel = clips()
        sequence = [quiet, quiet, quiet, event, quiet, event, quiet, novel, quiet, quiet]
        state = {"now": 0.0, "played": 0}
        def clock():
            return state["now"]
        def capture(duration, rate):
            state["now"] += duration
            if abs(duration - 1.0) < 1e-9:
                return sequence.pop(0)
            if abs(duration - .25) < 1e-9:
                return np.zeros(int(duration * rate), dtype=np.float32)
            raise AssertionError(f"unexpected capture duration {duration}")
        def play(samples, rate):
            state["played"] += 1
            state["now"] += len(samples) / rate
        controller = SelectiveController(ForegroundLearner(), learning_cue=True)
        return cb.run_session(controller, capture, play, clock,
                              scenario="foreground_with_cue", max_windows=10,
                              events=events, play_learning_cue=True)

    def test_session_logs_timing_guard_and_post_cue_probe(self):
        session, rows = self._run()
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(row["status"] == "learned" for row in rows), 1)
        guards = [row for row in rows if row["guard_start_s"] is not None]
        self.assertEqual(len(guards), 1)
        self.assertAlmostEqual(guards[0]["guard_end_s"] - guards[0]["guard_start_s"], .25,
                               places=6)
        self.assertEqual(guards[0]["guard_samples"], 4000)
        self.assertTrue(any(row["cue_play_start_s"] is not None for row in rows))
        analysis = cb.analyze_log(session, rows)
        self.assertGreater(analysis["duty_cycle"], .5)
        self.assertLess(analysis["duty_cycle"], 1.0)
        self.assertEqual(analysis["cue_count"], 1)
        self.assertGreaterEqual(analysis["self_cue_false_candidates"], 1)
        self.assertEqual(analysis["guard_capture_s"], .25)

    def test_scheduled_event_missed_in_guard_and_playback_are_distinguished(self):
        session, rows = self._run()
        guard = next(row for row in rows if row["guard_start_s"] is not None)
        cue = next(row for row in rows if row["cue_play_start_s"] is not None)
        cap = rows[0]
        events = [
            dict(label="known_foreground", onset_s=cap["capture_start_s"] + .05,
                 stop_s=cap["capture_start_s"] + .45),
            dict(label="distractor", onset_s=guard["guard_start_s"] + .04,
                 stop_s=guard["guard_end_s"] - .04),
            dict(label="novel_foreground", onset_s=cue["cue_play_start_s"] + .01,
                 stop_s=cue["cue_play_end_s"] - .01),
        ]
        session, rows = self._run(events=events)
        analysis = cb.analyze_log(session, rows)
        self.assertEqual(analysis["events_total"], 3)
        self.assertEqual(analysis["events_captured"], 1)
        self.assertEqual(analysis["missed_events"], 2)
        self.assertEqual(analysis["missed_during_guard"], 1)
        self.assertEqual(analysis["missed_during_playback"], 1)
        self.assertEqual(analysis["missed_during_processing"], 0)

    def test_log_write_load_hash_and_protocol(self):
        session, rows = self._run()
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "bench"
            cb.write_log(folder, session, rows, {"room_id": "test-room"})
            loaded_session, loaded_rows, manifest = cb.load_log(folder)
            self.assertEqual(loaded_session["scenario"], "foreground_with_cue")
            self.assertEqual(len(loaded_rows), 10)
            self.assertEqual(manifest["schema"], "chuff.capture-bench-archive.v1")
            analysis = json.loads((folder / "analysis.json").read_text())
            self.assertEqual(analysis["schema"], "chuff.capture-bench-analysis.v1")
            (folder / "analysis.json").write_text("{}")
            with self.assertRaises(ValueError):
                cb.load_log(folder)
        plan = cb.protocol()
        self.assertEqual(plan["schema"], "chuff.capture-bench-protocol.v1")
        self.assertEqual(plan["task"], "ch-6w4.11.4")
        self.assertEqual(plan["cue_guard_s"], .25)
        self.assertEqual(len(plan["rooms"]), 3)


if __name__ == "__main__":
    unittest.main()

"""Reproducible hardware-bench harness for capture gaps and learning-cue echo.

This is preparation for the supervised bench work in HUMAN_TODO.md /
ch-6w4.5, not hardware validation. The runner instruments the same
capture -> process -> optional cue -> guard loop as `chuff-selective`, logs
monotonic timestamps for every phase, and analyzes capture duty cycle, gaps,
missed scheduled events and post-cue false attention/admissions.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from chuff_mpu import audio_safety
from chuff_mpu.audio import capture_clip
from chuff_mpu.attention import ForegroundLearner
from chuff_mpu.selective import SelectiveController


SCHEMA = "chuff.capture-bench-protocol.v1"
ROOMS = ("quiet_small", "reverberant_large", "near_fan")
SCENARIOS = ("background_calibration", "silent_startup", "foreground_events",
             "foreground_with_cue", "later_environment_change")
EVENT_LABELS = ("known_foreground", "novel_foreground", "distractor")
SOURCE_FILES = (
    "python/src/chuff_mpu/sim/capture_bench.py",
    "python/src/chuff_mpu/selective.py",
    "python/src/chuff_mpu/selective_demo.py",
    "python/src/chuff_mpu/audio.py",
    "python/src/chuff_mpu/audio_safety.py",
    "python/src/chuff_mpu/attention.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    return dict(
        schema=SCHEMA, task="ch-6w4.11.4", blocks="ch-6w4.5",
        sample_rate=16000, window_s=1.0, cue_guard_s=0.25,
        cue_duration_s=0.12, echo_monitor_s=3.0, min_capture_fraction=.5,
        max_windows_per_scenario=60, rooms=list(ROOMS), scenarios=list(SCENARIOS),
        comparison_arms=["current_blocking_capture_with_250ms_guard",
                         "continuous_buffered_capture_with_async_processing",
                         "cue_echo_aware_suppression_or_canceller"],
        event_schema=dict(label="known_foreground|novel_foreground|distractor",
                          onset_s="monotonic seconds from session t0", stop_s="monotonic seconds from session t0"),
        session_metadata=["room_id", "room_notes", "device_model", "microphone",
                          "speaker", "serial_port", "sample_rate", "frontend",
                          "room_condition", "operator", "date"],
        output_schema=dict(session="session.json", observations="observations.jsonl.gz",
                           analysis="analysis.json", manifest="manifest.json"),
        metrics=["capture duty cycle", "discarded guard fraction", "max capture/processing gap",
                 "cue playback duration", "scheduled event capture coverage/misses",
                 "missed during guard/playback", "post-cue false candidates/admissions",
                 "end-to-end display latency (MCU serial timestamps)"],
        checklist="HUMAN_TODO.md section ch-6w4.11.4 / ch-6w4.5",
        scope="Prepared instrumentation and analysis only; no real microphone, speaker or MCU validation is claimed until the supervised bench session produces archived logs.",
    )


def _overlap(a_start, a_stop, b_start, b_stop):
    return max(0.0, min(a_stop, b_stop) - max(a_start, b_start))


def run_session(controller, capture, play, clock, *, scenario, max_windows,
                room_metadata=None, events=(), play_learning_cue=True):
    """Run an instrumented capture loop; capture/play/clock are injectable."""
    if max_windows < 1:
        raise ValueError("max_windows must be positive")
    rate = controller.listener.settings.sample_rate
    now0 = float(clock())
    rows = []
    capture_intervals, guard_intervals, playback_intervals = [], [], []
    last_cue_start = None
    for count in range(max_windows):
        cap0 = float(clock())
        window = np.asarray(capture(1.0, rate))
        cap1 = float(clock())
        capture_intervals.append((cap0 - now0, cap1 - now0))
        proc0 = float(clock())
        update = controller.process(window)
        proc1 = float(clock())
        cue_play0 = cue_play1 = guard0 = guard1 = None
        cue_samples = guard_samples = 0
        if update.cue is not None and play_learning_cue:
            cue_play0 = float(clock())
            play(update.cue, rate)
            cue_play1 = float(clock())
            playback_intervals.append((cue_play0 - now0, cue_play1 - now0))
            guard0 = float(clock())
            guard = np.asarray(capture(controller.settings.cue_guard_s, rate))
            guard1 = float(clock())
            guard_intervals.append((guard0 - now0, guard1 - now0))
            cue_samples, guard_samples = int(len(update.cue)), int(len(guard))
            last_cue_start = cue_play0 - now0
        row = dict(type="observation", scenario=scenario, window=count,
            capture_start_s=cap0 - now0, capture_end_s=cap1 - now0,
            process_start_s=proc0 - now0, process_end_s=proc1 - now0,
            cue_play_start_s=None if cue_play0 is None else cue_play0 - now0,
            cue_play_end_s=None if cue_play1 is None else cue_play1 - now0,
            guard_start_s=None if guard0 is None else guard0 - now0,
            guard_end_s=None if guard1 is None else guard1 - now0,
            cue_samples=cue_samples, guard_samples=guard_samples,
            seconds_since_last_cue=None if last_cue_start is None else cap0 - now0 - last_cue_start,
            status=update.observation.status,
            novelty=update.observation.novelty,
            salience=update.observation.salience,
            prototype_id=update.observation.prototype_id,
            memory_size=controller.listener.memory_size,
            mood=update.mood.mood.value, energy=update.mood.energy)
        rows.append(row)
    elapsed = float(clock()) - now0
    event_results = []
    for event in events:
        onset, stop = float(event["onset_s"]), float(event["stop_s"])
        if stop <= onset:
            raise ValueError("event stop must exceed onset")
        active = stop - onset
        captured = sum(_overlap(onset, stop, a, b) for a, b in capture_intervals)
        guarded = sum(_overlap(onset, stop, a, b) for a, b in guard_intervals)
        played = sum(_overlap(onset, stop, a, b) for a, b in playback_intervals)
        missed = captured < active * .5
        event_results.append(dict(label=event.get("label", "event"), onset_s=onset,
            stop_s=stop, captured_fraction=captured / active, guard_overlap_s=guarded,
            playback_overlap_s=played, missed=missed,
            missed_during_guard=bool(missed and guarded > 0),
            missed_during_playback=bool(missed and played > 0 and guarded == 0),
            missed_during_processing=bool(missed and guarded == 0 and played == 0)))
    session = dict(type="session", schema=SCHEMA, scenario=scenario,
        room_metadata=dict(room_metadata or {}), max_windows=max_windows,
        windows_completed=len(rows), elapsed_s=elapsed,
        capture_intervals=capture_intervals, guard_intervals=guard_intervals,
        playback_intervals=playback_intervals, events=list(events),
        event_results=event_results, memory_size=controller.listener.memory_size,
        statuses=dict(Counter(row["status"] for row in rows)))
    return session, rows


def analyze_log(session, rows, plan=None):
    plan = plan or protocol()
    capture_total = sum(end - start for start, end in session["capture_intervals"])
    guard_total = sum(end - start for start, end in session["guard_intervals"])
    playback_total = sum(end - start for start, end in session["playback_intervals"])
    # Audio-observation intervals include learning captures and discarded guards.
    all_intervals = sorted(session["capture_intervals"] + session["guard_intervals"])
    gaps = [max(0.0, all_intervals[i + 1][0] - all_intervals[i][1])
            for i in range(len(all_intervals) - 1)]
    processing = [row["process_end_s"] - row["process_start_s"] for row in rows]
    cue_windows = [row for row in rows if row.get("cue_play_start_s") is not None]
    echo_rows = [row for row in rows if row.get("seconds_since_last_cue") is not None
                 and row["seconds_since_last_cue"] <= plan["echo_monitor_s"]]
    false_candidates = sum(row["status"] == "candidate" for row in echo_rows)
    false_admissions = sum(row["status"] == "learned" for row in echo_rows)
    events = session.get("event_results", [])
    elapsed = max(float(session.get("elapsed_s", 0.0)), 1e-12)
    return dict(
        schema="chuff.capture-bench-analysis.v1", scenario=session.get("scenario"),
        windows=int(session.get("windows_completed", len(rows))),
        elapsed_s=float(session["elapsed_s"]),
        learning_capture_s=capture_total, duty_cycle=capture_total / elapsed,
        guard_capture_s=guard_total, guard_fraction=guard_total / elapsed,
        cue_playback_s=playback_total, cue_count=len(cue_windows),
        max_unobserved_gap_s=max(gaps, default=0.0),
        mean_processing_s=float(np.mean(processing)) if processing else 0.0,
        max_processing_s=float(np.max(processing)) if processing else 0.0,
        statuses=dict(Counter(row["status"] for row in rows)),
        events=events, events_total=len(events),
        events_captured=sum(not event["missed"] for event in events),
        missed_events=sum(event["missed"] for event in events),
        missed_during_guard=sum(event["missed_during_guard"] for event in events),
        missed_during_playback=sum(event["missed_during_playback"] for event in events),
        missed_during_processing=sum(event["missed_during_processing"] for event in events),
        self_cue_echo_window_rows=len(echo_rows),
        self_cue_false_candidates=false_candidates,
        self_cue_false_admissions=false_admissions,
        memory_size=int(session.get("memory_size", 0)),
        limits="Software instrumentation/analysis only; real device/room/microphone/MCU validation requires the supervised bench run in HUMAN_TODO.md.")


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def write_log(folder, session, rows, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    protocol_path = folder / "protocol.json"
    protocol_path.write_text(json.dumps(protocol(), indent=2) + "\n", encoding="utf-8")
    session_path = folder / "session.json"
    session_path.write_text(json.dumps(session, indent=2, allow_nan=False), encoding="utf-8")
    obs_path = folder / "observations.jsonl.gz"
    with gzip.open(obs_path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    analysis = analyze_log(session, rows)
    analysis_path = folder / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2, allow_nan=False), encoding="utf-8")
    manifest = dict(schema="chuff.capture-bench-archive.v1", metadata=metadata,
        input_sha256={"protocol.json": _digest(protocol_path.read_bytes())},
        output_sha256={name: _digest((folder / name).read_bytes())
                       for name in ("session.json", "observations.jsonl.gz", "analysis.json")})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_log(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            if _digest((folder / name).read_bytes()) != expected:
                raise ValueError(f"capture-bench hash mismatch: {name}")
    session = json.loads((folder / "session.json").read_text())
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return session, rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("protocol")
    p.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--scenario", choices=SCENARIOS, required=True)
    r.add_argument("--room-id", required=True)
    r.add_argument("--room-notes", default="")
    r.add_argument("--device-model", default="unrecorded")
    r.add_argument("--microphone", default="unrecorded")
    r.add_argument("--speaker", default="unrecorded")
    r.add_argument("--serial-port", default=None)
    r.add_argument("--max-windows", type=int, default=protocol()["max_windows_per_scenario"])
    r.add_argument("--event-schedule", type=Path, default=None)
    r.add_argument("--input-wav", type=Path, default=None,
                   help="Headless replay for mocked/harness tests; mic is used when omitted")
    r.add_argument("--play-learning-cue", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "protocol":
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(protocol(), indent=2) + "\n", encoding="utf-8")
        return
    if args.action == "analyze":
        session, rows, _ = load_log(args.folder)
        analysis = analyze_log(session, rows)
        (args.folder / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
        print(json.dumps(analysis, indent=2))
        return
    events = json.loads(args.event_schedule.read_text()) if args.event_schedule else []
    controller = SelectiveController(ForegroundLearner(), learning_cue=args.play_learning_cue)
    if args.input_wav:
        from scipy.io import wavfile
        rate, samples = wavfile.read(args.input_wav)
        if int(rate) != 16000:
            raise ValueError("bench WAV must be 16 kHz")
        values = samples.astype(np.float64)
        if values.dtype.kind == 'i':
            values = values / (2 ** (8 * samples.dtype.itemsize - 1))
        values = values.astype(np.float32)
        cursor = {"index": 0}
        def capture(duration, sample_rate):
            pos = cursor["index"]
            n = int(duration * sample_rate)
            if pos + n > len(values):
                raise EOFError("bench WAV ended before max-windows")
            cursor["index"] = pos + n
            return values[pos:pos + n]
    else:
        capture = capture_clip
    def play(samples, sample_rate):
        audio_safety.safe_play(samples, sample_rate)
    metadata = dict(room_id=args.room_id, room_notes=args.room_notes,
        device_model=args.device_model, microphone=args.microphone,
        speaker=args.speaker, serial_port=args.serial_port, sample_rate=16000,
        frontend=controller.listener.FEATURE_SCHEMA, operator="human-supervised-bench")
    session, rows = run_session(controller, capture, play, time.perf_counter,
        scenario=args.scenario, max_windows=args.max_windows,
        room_metadata=metadata, events=events, play_learning_cue=args.play_learning_cue)
    write_log(args.output, session, rows, metadata)


if __name__ == "__main__":
    main()

# Capture-gap and self-echo bench harness (`ch-6w4.11.4`)

Preparation for the supervised hardware task `ch-6w4.5`. No real
microphone/speaker/MCU measurement is claimed until bench logs are collected
and analyzed.

## Protocol

`papers/data/capture-bench-protocol.json` fixes rooms, scenarios, timing
fields, event schema and comparison arms. The harness wraps the same
`SelectiveController` capture/process/cue/guard loop as `chuff-selective`,
instrumenting monotonic timestamps around every phase.

## Commands

From `python/` (on the bench laptop, after recording device/room metadata):

```powershell
uv run --no-sync python -m chuff_mpu.sim.capture_bench run --output ../papers/results/masked-events/capture-bench-<room>-<scenario> --room-id <id> --room-notes "..." --device-model "..." --microphone "..." --speaker "..." --serial-port <port> --scenario foreground_with_cue --max-windows 60 --play-learning-cue
uv run --no-sync python -m chuff_mpu.sim.capture_bench analyze --folder ../papers/results/masked-events/capture-bench-<room>-<scenario>
```

Use `--input-wav <16kHz PCM WAV>` only for mocked/headless harness checks; real
bench runs omit it and capture from the microphone. `--event-schedule` accepts
a JSON list of `{label, onset_s, stop_s}` times measured from session t0.

Output: `session.json`, `observations.jsonl.gz`, `analysis.json`,
`manifest.json` with input/output hashes. Analysis reports learning-capture
duty cycle, discarded guard fraction, max unobserved gap, processing latency,
scheduled event capture/miss categories (guard/playback/processing), post-cue
false candidates/admissions and status counts.

## Scope

Mocked-device tests verify routing, timing, guard and self-cue probe logic.
The real bench still needs a person, actual hardware, multiple rooms and
recorded measurements; see `HUMAN_TODO.md`.

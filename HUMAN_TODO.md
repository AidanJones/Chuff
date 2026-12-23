# Human input and bench work

Requested by Aidan on 25 October 2026. Beads remains the engineering task
tracker; this file lists the parts that need a person or physical equipment.
Software and simulation work can continue without these items.

- [ ] For **ch-6w4.5** (prepared by **ch-6w4.11.4**), arrange a supervised
  microphone/speaker/MCU bench session. Record the device models, audio
  settings, serial port and room; the experiment needs real capture timing
  and cue-echo measurements. Include representative initial background
  calibration, silent/foreground startup cases, and later environment changes
  when testing gain frontends.
  - [ ] **Bench preparation checklist:** run `cd python && uv run --no-sync
    python -m chuff_mpu.sim.capture_bench protocol --output
    ../papers/data/capture-bench-protocol.json` if protocol refresh is needed.
  - [ ] Record room id/notes, microphone, speaker, MCU/device model, serial
    port, sample rate and date in the `run` metadata; keep settings identical
    across the three rooms except room placement.
  - [ ] For each room in `quiet_small`, `reverberant_large`, `near_fan`, run
    `background_calibration`, `silent_startup`, `foreground_events`,
    `foreground_with_cue`, and `later_environment_change` (up to 60 windows
    each) with `--play-learning-cue`. Use an external known/novel foreground
    source at documented times; supply the on/off times in `--event-schedule`
    relative to session start, or retain the stimulus log and convert it
    afterward.
  - [ ] Confirm `session.json` records capture/process/play/guard intervals,
    `analysis.json` reports duty cycle, guard fraction, max gaps, missed
    events (guard/playback/processing) and post-cue false candidates/admissions,
    and `manifest.json` hashes verify.
  - [ ] Repeat with `input_wav` replay only as a software check; do not treat
    replay as hardware evidence. Archive each room's logs under
    `papers/results/masked-events/capture-bench-<room>-<scenario>/`, record
    MCU serial/display latency separately if present, and decide whether
    continuous buffered capture or echo suppression is needed.
  - [ ] Related software prep: `ch-6w4.11.4`; post-bench archive/write-up:
    `ch-6w4.11.5`.
- [ ] For **ch-11, ch-15 and ch-16**, confirm the actual ESP32 board,
  microphone, microSD module and servo, and their wiring before physical
  capture, persistence and motion tests. Simulation cannot validate wiring.
- [ ] For **ch-17**, provide or confirm enclosure dimensions and access to
  a printer for fit testing after the electronics layout is known.
- [ ] For **ch-18**, choose whether to retain the inherited face sprites or
  use a chough appearance. This is a product/art direction decision.

For the recorded-audio benchmark (**ch-6w4.1**), owned recordings are welcome
if available, with explicit permission to store and publish them. Publicly
licensed sources can also be investigated, so this is not currently a required
human dependency. Do not supply private speech without the speakers' consent.

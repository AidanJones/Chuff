# Extended recorded inputs: speech, footsteps and sustained alarms

This catalog extends the ESC-10 pilot with three recorded categories it lacks:
`speech`, `footsteps` and `sustained_alarm`. It contains 20 full-duration clips:

- 12 FSDD speech clips (development speakers `jackson`, `george`, `theo`;
  evaluation speakers `nicolas`, `yweweler`, `lucas`), two digit utterances
  per speaker.
- 4 Freesound CC0 footstep recordings (development: `SecureSubset`,
  `craigsmith`; evaluation: `The_Underdog`, `Fission9`).
- 4 Wikimedia Commons sustained alarm recordings (development: Swiss Federal
  Office for Civil Protection, `Heggyhomolit`; evaluation: `Work With Sounds /
  Konrad Gutkowski`, `Techtonic`).

`catalog.json` (schema `chuff.recorded.extended-catalog.v1`) pins every clip's
immutable URL, byte count, SHA-256 hash, format/audio metadata, license,
attribution, source group, split and recording scope. Development and
evaluation splits have disjoint source or speaker groups within each category,
and every split has at least two distinct source recordings per category.
`source/extended_catalog.py` is the exact builder/auditor, and `upstream/`
archives the pinned FSDD README/metadata and the Freesound/Commons metadata
records. Audio is not committed to git and is materialized in the ignored
`data/cache/` path.

## Scope and limits

- **Speech (FSDD)**: Free Spoken Digit Dataset at commit
  `26eb9aaf76e81b692f806f9140c2d2777410d7a1`, 8 kHz mono trimmed digit
  utterances (0.3–0.64 s). FSDD declares CC BY-SA 4.0 in its README at this
  revision; no separate LICENSE file exists at the pinned commit, and the
  Zenodo record metadata says `other-open`, so attribution/share-alike follows
  the repository README declaration. Whole trimmed clips; digit labels are
  filename-only and are not onset/clean-source claims.
- **Footsteps**: Freesound CC0 sound pages verified per clip; files are the
  public HQ Ogg previews derived by Freesound (not original masters), full
  duration. They contain footsteps in recorded ambience, not isolated clean
  steps, and carry no onset annotations.
- **Sustained alarms**: original Wikimedia Commons Ogg files, full duration
  (all > 10 s; 14–76 s), sustained alarm/siren signals rather than cropped
  excerpts; per-clip licenses (public domain, CC0, CC BY 4.0) and creators are
  recorded in `catalog.json`. CC BY / CC BY-SA clips require attribution.

No learner evaluation, onset annotations, clean-source guarantee or semantic
importance claim is made here. Data licenses apply separately from the
project's code license. Seeds/catalog items are recorded inputs, not accuracy
results.

## Commands

From `python/`:

```powershell
uv run python -m chuff_mpu.sim.extended_catalog audit --catalog ../papers/data/extended-recorded --cache ../data/cache/extended
uv run python -m chuff_mpu.sim.extended_catalog fetch --catalog ../papers/data/extended-recorded --cache ../data/cache/extended
```

`audit` verifies pinned upstream/catalog checksums, source-group disjointness,
audio format/frame metadata and cached clip hashes. `fetch` restores missing
cached clips against the pinned hashes. A separate `prepare` creates a new
catalog directory from the pinned selection; it never overwrites an existing
catalog.

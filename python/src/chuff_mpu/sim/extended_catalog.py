"""Pinned extended recorded catalog: speech, footsteps and sustained alarms.

Extends `recorded_catalog`'s ESC-10 environmental catalog with the three
categories it lacks. Every clip is a complete file (no cropping), pinned by
URL, byte count and SHA-256 hash with explicit license, attribution,
source-group and recording-scope records. Development and evaluation splits
use disjoint speaker/creator source groups within each category.

Scope and limits (also recorded per clip in `catalog.json`):

* Speech: Free Spoken Digit Dataset (FSDD) at a pinned git commit. Clips are
  short trimmed digit utterances (8 kHz mono WAV); speaker groups are disjoint
  across splits. FSDD declares CC BY-SA 4.0 in its README at that revision;
  there is no separate LICENSE file at the pinned commit.
* Footsteps: Freesound CC0 recordings, downloaded as Freesound's public HQ
  Ogg preview files (not original masters); each is a full recording that
  contains footstep events in recorded ambience, not isolated clean steps and
  not onset-annotated. Creators are disjoint across splits.
* Sustained alarms: original Wikimedia Commons Ogg files, full duration
  (all >10 s), sustained alarm/siren signals rather than cropped excerpts;
  licenses and creators are recorded per clip and disjoint across splits.

No onset annotations, clean-source claims or learner-evaluation results are
claimed by this catalog. Audio is cached separately (ignored `data/cache/`);
data licenses do not replace the project's code license.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import wave

SCHEMA = "chuff.recorded.extended-catalog.v1"
MAX_DOWNLOAD_BYTES = 8_000_000
SUSTAINED_ALARM_MIN_SECONDS = 10.0
CATEGORIES = ("speech", "footsteps", "sustained_alarm")
SPLITS = ("development", "evaluation")

FSDD_REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
FSDD_REPOSITORY = "https://github.com/Jakobovski/free-spoken-digit-dataset"
FSDD_BASE = f"https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/{FSDD_REVISION}/"
FSDD_LICENSE = {
    "name": "CC BY-SA 4.0",
    "url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "attribution_required": True,
    "note": "Declared in FSDD README at the pinned commit; no separate LICENSE file exists at that revision.",
}
FREESOUND_CC0 = {
    "name": "CC0 1.0",
    "url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "attribution_required": False,
    "note": "Verified on the Freesound sound page; file is the Freesound HQ Ogg preview, not the original upload.",
}

UPSTREAM_FILES = {
    "upstream/fsdd-README.md": {
        "url": FSDD_BASE + "README.md",
        "sha256": "523de3cafa0f54707a0ab2760a2d32b640ccfe834a081d7d35c894f1fb6d79f5",
    },
    "upstream/fsdd-metadata.py": {
        "url": FSDD_BASE + "metadata.py",
        "sha256": "b7fcb538c27ec10ef94031de437b6b9da4724e8fdd2a1c6f25e7b3d76a067c76",
    },
}

_SOURCE_FILES = ["python/src/chuff_mpu/sim/extended_catalog.py"]


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "chuff-extended-catalog/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"catalog download exceeds limit: {url}")
    return content


def _audio(format_name: str, sample_rate: int, channels: int, frames: int,
           sample_width_bytes: int | None = None) -> dict:
    record = dict(format=format_name, sample_rate=sample_rate, channels=channels, frames=frames,
                  duration_s=round(frames / sample_rate, 6))
    if sample_width_bytes is not None:
        record["sample_width_bytes"] = sample_width_bytes
    return record


def _speech(filename: str, split: str, speaker: str, sha256: str, size: int, frames: int) -> dict:
    return dict(
        filename=filename, category="speech", split=split, source_group=f"fsdd:{speaker}",
        source_dataset="Free Spoken Digit Dataset (FSDD)",
        title=filename, creator=f"{speaker} (FSDD speaker)",
        page_url=f"{FSDD_REPOSITORY}/blob/{FSDD_REVISION}/recordings/{filename}",
        url=f"{FSDD_BASE}recordings/{filename}", sha256=sha256, bytes=size,
        audio=_audio("WAV", 8000, 1, frames, sample_width_bytes=2),
        license=dict(FSDD_LICENSE),
        attribution=(f"Free Spoken Digit Dataset (FSDD), {FSDD_REPOSITORY}, commit "
                     f"{FSDD_REVISION}; recording {filename} by speaker {speaker}; CC BY-SA 4.0"),
        scope=("Complete trimmed digit utterance as distributed in FSDD (near-minimal silence, "
               "8 kHz mono WAV); whole clip, no onset annotation; digit label is the filename "
               "digit only and is not an onset/clean-source claim."),
        full_duration=True,
    )


def _footstep(sound_id: str, username: str, title: str, page_url: str, url: str,
              sha256: str, size: int, sample_rate: int, channels: int, frames: int,
              split: str) -> dict:
    return dict(
        filename=f"freesound_{sound_id}.ogg", category="footsteps", split=split,
        source_group=f"freesound:{username}", source_dataset="Freesound (CC0)",
        title=title, creator=username, page_url=page_url, url=url,
        sha256=sha256, bytes=size,
        audio=_audio("OGG", sample_rate, channels, frames),
        license=dict(FREESOUND_CC0),
        attribution=(f"Freesound sound {sound_id} '{title}' by {username} "
                     f"({page_url}), CC0 1.0"),
        scope=("Complete Freesound HQ Ogg preview derived by Freesound from the original upload "
               "(not the original master); full file duration; footsteps in recorded ambience, "
               "not isolated clean steps; no onset annotation."),
        full_duration=True,
    )


def _alarm(filename: str, title: str, split: str, creator: str, license_name: str,
           license_url: str, attribution_required: bool, page_url: str, url: str,
           sha256: str, size: int, sample_rate: int, channels: int, frames: int,
           description: str) -> dict:
    return dict(
        filename=filename, category="sustained_alarm", split=split,
        source_group=f"commons:{creator}", source_dataset="Wikimedia Commons",
        title=title, creator=creator, page_url=page_url, url=url,
        sha256=sha256, bytes=size,
        audio=_audio("OGG", sample_rate, channels, frames),
        license={"name": license_name, "url": license_url,
                 "attribution_required": attribution_required,
                 "note": "License/creator copied from the pinned Wikimedia Commons file metadata."},
        attribution=(f"Wikimedia Commons {title} by {creator} "
                     f"({page_url}), {license_name}. {description}"),
        scope=("Complete original Wikimedia Commons Ogg recording; sustained alarm/siren over the "
               "full file duration; not a cropped excerpt and not onset-annotated."),
        full_duration=True,
    )


_COMMONS = "https://commons.wikimedia.org/wiki/"
_UPLOAD = "https://upload.wikimedia.org/wikipedia/commons/"

CLIPS = (
    # Speech: FSDD, speaker-disjoint splits (development: jackson, george, theo;
    # evaluation: nicolas, yweweler, lucas), two digit utterances per speaker.
    _speech("0_jackson_0.wav", "development", "jackson",
            "eea86018ce1730baaf7f5dd6ec88c1f727dd90203521a9115b489310a248ea05", 10340, 5148),
    _speech("7_jackson_5.wav", "development", "jackson",
            "1f67b679bcd596bb1c0aec3a00ea1f5466534fed27da8fd56b7a09b39a04ae40", 7176, 3566),
    _speech("0_george_0.wav", "development", "george",
            "228ab63fccdf262d2e05817b6ec918b15e7d9e4bfb6bb20183c46ae088405240", 4812, 2384),
    _speech("7_george_5.wav", "development", "george",
            "72db22c1e246c6f5dc85cca33956ccdd13203827df547439d8435731d6c65f2d", 9964, 4960),
    _speech("0_theo_0.wav", "development", "theo",
            "d5833196a91e5da8703a8afe1f944cbf0d0bae55e5af6a4eb7e92e62070bf280", 6328, 3142),
    _speech("7_theo_5.wav", "development", "theo",
            "ccba509c1dbfc27df45ed6435de96c5ea8511472f0fbabc2b7cef76c0e3c07af", 5888, 2922),
    _speech("0_nicolas_0.wav", "evaluation", "nicolas",
            "527b1d27c2b931204b24995f035580dd248b908978a27756b4698ce0aa7e1aa8", 7044, 3500),
    _speech("7_nicolas_5.wav", "evaluation", "nicolas",
            "5aeb58629aa736d5f065df5a4b2ec1fe615e8f6ebb15002d8373318a4b45a6f5", 4932, 2444),
    _speech("0_yweweler_0.wav", "evaluation", "yweweler",
            "c2d53137898d6d32ae86e9703676bcaf595080a1f4e2e3efa5ede5a49f54b6a5", 6250, 3103),
    _speech("7_yweweler_5.wav", "evaluation", "yweweler",
            "983225e728ea5647a32b41bc702c934bf2db70850c1d6148c127e66ebc00d1e7", 7600, 3778),
    _speech("0_lucas_0.wav", "evaluation", "lucas",
            "1d942e79c200ae1f84618314f2669d9c154718276b38ccf341630635073f7c06", 10210, 5083),
    _speech("7_lucas_5.wav", "evaluation", "lucas",
            "8b38116a18776e8d40471829c5a914c0e61b337a9947529e3d8e7c46000a2e1b", 8672, 4314),
    # Footsteps: Freesound CC0 HQ previews, creator-disjoint splits.
    _footstep("813622", "SecureSubset", "Footsteps - Stone, Rock, Concrete, Cement",
              "https://freesound.org/people/SecureSubset/sounds/813622/",
              "https://cdn.freesound.org/previews/813/813622_16752880-hq.ogg",
              "d362a9f031471250a95c918605b46bc0735c4f06422de276fdadcf77414e0383", 43452,
              48000, 1, 322134, "development"),
    _footstep("480610", "craigsmith", "R10-26-Slow Footsteps on Tile and Wooden Floor.wav",
              "https://freesound.org/people/craigsmith/sounds/480610/",
              "https://cdn.freesound.org/previews/480/480610_2524442-hq.ogg",
              "5156038e49a851a71488eef6896e9d6daccf1f6f76795f37a7e7d8d0894ce367", 142647,
              48000, 1, 703900, "development"),
    _footstep("628810", "The_Underdog", "Binaural Suburban Footsteps 2",
              "https://freesound.org/people/The_Underdog/sounds/628810/",
              "https://cdn.freesound.org/previews/628/628810_12493979-hq.ogg",
              "14a1f012a0c36acc55b96d6d67b2eaee05f29f3777ffec43ad28dd5a45549d19", 160943,
              44100, 2, 288760, "evaluation"),
    _footstep("521590", "Fission9", "Hiking Boot Footsteps on Stone",
              "https://freesound.org/people/Fission9/sounds/521590/",
              "https://cdn.freesound.org/previews/521/521590_9395330-hq.ogg",
              "b0185b24490d7d59f7241bcc4e1cc581257c4f0781366d53585c71ab4d8751ec", 26312,
              48000, 1, 170356, "evaluation"),
    # Sustained alarms: full-duration Wikimedia Commons Ogg originals,
    # creator/license-disjoint splits.
    _alarm("BABS_-_Allgemeiner_Alarm.ogg", "BABS - Allgemeiner Alarm.ogg", "development",
           "Swiss Federal Office for Civil Protection (FOCP)", "Public domain", "", False,
           _COMMONS + "File:BABS_-_Allgemeiner_Alarm.ogg",
           _UPLOAD + "4/43/BABS_-_Allgemeiner_Alarm.ogg",
           "94ec8d352d75659063ae70428b450de73c4d4e098df8624129972f8a63e460a0", 364222,
           44100, 1, 2732015,
           'Sirenensignal "Allgemeiner Alarm" in der Schweiz; original source '
           'http://www.bevoelkerungsschutz.admin.ch/internet/bs/en/home/themen/alarmierung/alarmierungszeichen.html.'),
    _alarm("Whelen.ogg", "Whelen.ogg", "development", "Heggyhomolit", "CC0",
           "http://creativecommons.org/publicdomain/zero/1.0/deed.en", False,
           _COMMONS + "File:Whelen.ogg",
           _UPLOAD + "b/b2/Whelen.ogg",
           "3262ec3727d7847313238c12ea1a6db550f09219d1c0540bbb49af3e091fa433", 96542,
           44100, 2, 635264,
           "Whelen emergency siren tones Wail/Yelp/Piercer used on a fire engine; own work."),
    _alarm("WWS_Siren.ogg", "WWS Siren.ogg", "evaluation",
           "Work With Sounds / Konrad Gutkowski", "CC BY 4.0",
           "https://creativecommons.org/licenses/by/4.0", True,
           _COMMONS + "File:WWS_Siren.ogg",
           _UPLOAD + "9/97/WWS_Siren.ogg",
           "808a98799d9e51bdafa15bff4c1913b8809d300dc01ed6f674229dcf5e98f579", 441025,
           44100, 2, 1333184,
           "Electric siren Elektror S0 KB (1960s) used as factory/civil-defense siren; "
           "provided by Work With Sounds to Wikimedia Commons."),
    _alarm("Civil-defense-siren-constant.ogg", "Civil-defense-siren-constant.ogg", "evaluation",
           "Techtonic", "Public domain", "", False,
           _COMMONS + "File:Civil-defense-siren-constant.ogg",
           _UPLOAD + "d/da/Civil-defense-siren-constant.ogg",
           "cbd455eddcea034bb0b7474842757c38691bb08eb0259f4b7aedfffd94085eaa", 713950,
           44100, 1, 3335083,
           "Recording of a civil defense siren in St. Paul, Minnesota (constant-volume rotating siren); own work."),
)


def cache_path(cache: Path, clip: dict) -> Path:
    if clip["category"] not in CATEGORIES:
        raise ValueError("unknown clip category")
    return Path(cache) / clip["category"] / clip["filename"]


def _upstream_derived() -> dict[str, bytes]:
    """Deterministic provenance JSON derived from the pinned clip records."""
    freesound = [
        dict(sound_id=clip["filename"].removeprefix("freesound_").removesuffix(".ogg"),
             username=clip["creator"], title=clip["title"], page_url=clip["page_url"],
             preview_url=clip["url"], license=clip["license"], attribution=clip["attribution"])
        for clip in CLIPS if clip["source_dataset"] == "Freesound (CC0)"
    ]
    commons = [
        dict(title=clip["title"], creator=clip["creator"], page_url=clip["page_url"],
             url=clip["url"], license=clip["license"], attribution=clip["attribution"])
        for clip in CLIPS if clip["source_dataset"] == "Wikimedia Commons"
    ]
    return {
        "upstream/freesound-metadata.json": (json.dumps(freesound, indent=2, sort_keys=True) + "\n").encode(),
        "upstream/commons-metadata.json": (json.dumps(commons, indent=2, sort_keys=True) + "\n").encode(),
    }


def validate_selection(clips) -> None:
    clips = list(clips)
    if not clips:
        raise ValueError("empty clip selection")
    if len({clip["filename"] for clip in clips}) != len(clips):
        raise ValueError("duplicate clip filenames")
    for clip in clips:
        if clip["category"] not in CATEGORIES or clip["split"] not in SPLITS:
            raise ValueError("invalid category or split")
        if clip["audio"]["format"] not in ("WAV", "OGG"):
            raise ValueError("unsupported audio format")
        if not clip["sha256"] or len(clip["sha256"]) != 64 or clip["bytes"] <= 0:
            raise ValueError("invalid checksum/size")
        if clip["license"]["attribution_required"] and not clip["attribution"]:
            raise ValueError("attributed clip needs attribution")
        if not clip["license"]["name"]:
            raise ValueError("license name required")
    for category in CATEGORIES:
        for split in SPLITS:
            selected = [clip for clip in clips if clip["category"] == category and clip["split"] == split]
            if len(selected) < 2 or len({clip["source_group"] for clip in selected}) < 2:
                raise ValueError(f"{category}/{split} requires at least two distinct source recordings")
        development = {clip["source_group"] for clip in clips
                       if clip["category"] == category and clip["split"] == "development"}
        evaluation = {clip["source_group"] for clip in clips
                      if clip["category"] == category and clip["split"] == "evaluation"}
        if development & evaluation:
            raise ValueError(f"source groups cross splits in {category}")
    for clip in clips:
        if clip["category"] == "sustained_alarm":
            if (not clip["full_duration"]
                    or clip["audio"]["duration_s"] < SUSTAINED_ALARM_MIN_SECONDS):
                raise ValueError("sustained alarms must be full-duration recordings >= 10 s")


def _audio_info(content: bytes, format_name: str) -> dict:
    if format_name == "WAV":
        with wave.open(io.BytesIO(content), "rb") as handle:
            return dict(format="WAV", sample_rate=handle.getframerate(),
                        channels=handle.getnchannels(), frames=handle.getnframes(),
                        sample_width_bytes=handle.getsampwidth())
    if content[:4] != b"OggS":
        raise ValueError("expected Ogg container")
    import soundfile as sf
    info = sf.info(io.BytesIO(content))
    if info.format != "OGG":
        raise ValueError("unexpected audio format")
    return dict(format="OGG", sample_rate=info.samplerate,
                channels=info.channels, frames=info.frames)


def expected_clip_record(clip: dict) -> dict:
    record = dict(clip)
    record["audio"] = dict(clip["audio"])
    record["license"] = dict(clip["license"])
    return record


def prepare(folder: Path, cache: Path, *, fetch_audio: bool = True) -> dict:
    folder, cache = Path(folder), Path(cache)
    validate_selection(CLIPS)
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, spec in UPSTREAM_FILES.items():
        content = download(spec["url"])
        if digest(content) != spec["sha256"]:
            raise ValueError(f"upstream checksum mismatch: {name}")
        destination = folder / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        hashes[name] = spec["sha256"]
    for name, content in _upstream_derived().items():
        destination = folder / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        hashes[name] = digest(content)
    source = Path(__file__).read_bytes()
    destination = folder / "source/extended_catalog.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source)
    manifest = dict(
        schema=SCHEMA,
        scope=("Pinned full-duration recorded inputs for speech, footsteps and sustained alarms; "
               "no learner evaluation, onset annotations or clean-source claim. Audio is cached "
               "separately under the ignored data/cache path; data licenses do not replace the "
               "project code license."),
        selection=("FSDD speech (speaker-disjoint splits), Freesound CC0 HQ Ogg preview footstep "
                   "recordings (creator-disjoint splits), Wikimedia Commons full-duration "
                   "sustained alarms (creator-disjoint splits)"),
        categories=list(CATEGORIES),
        source_datasets={
            "FSDD": {"repository": FSDD_REPOSITORY, "revision": FSDD_REVISION,
                     "license": dict(FSDD_LICENSE)},
            "Freesound": {"license": dict(FREESOUND_CC0),
                          "note": "CC0 verified per sound page; files are public HQ Ogg previews."},
            "Wikimedia Commons": {"note": "Original Ogg files; per-clip license/attribution recorded."},
        },
        upstream_sha256=hashes,
        builder_sha256=digest(source),
        clips=[expected_clip_record(clip) for clip in CLIPS],
    )
    catalog_path = folder / "catalog.json"
    catalog_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if fetch_audio:
        for clip in CLIPS:
            destination = cache_path(cache, clip)
            if destination.exists():
                if destination.read_bytes() != download(clip["url"]):
                    raise ValueError(f"cache conflict for {clip['filename']}")
            else:
                content = download(clip["url"])
                if digest(content) != clip["sha256"] or len(content) != clip["bytes"]:
                    raise ValueError(f"downloaded clip mismatch: {clip['filename']}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
    return audit(folder, cache, fetch=False)


def audit(folder: Path, cache: Path, *, fetch: bool = False) -> dict:
    folder, cache = Path(folder), Path(cache)
    manifest = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported extended catalog schema")
    if manifest.get("categories") != list(CATEGORIES):
        raise ValueError("unexpected category list")
    if digest((folder / "source/extended_catalog.py").read_bytes()) != manifest.get("builder_sha256"):
        raise ValueError("builder checksum mismatch")
    if not manifest.get("upstream_sha256"):
        raise ValueError("missing upstream checksums")
    for name, expected in manifest["upstream_sha256"].items():
        if digest((folder / name).read_bytes()) != expected:
            raise ValueError(f"upstream checksum mismatch: {name}")
    derived = _upstream_derived()
    for name, content in derived.items():
        if (folder / name).read_bytes() != content:
            raise ValueError(f"derived metadata differs from pinned records: {name}")
    for name, spec in UPSTREAM_FILES.items():
        if manifest["upstream_sha256"].get(name) != spec["sha256"]:
            raise ValueError(f"pinned upstream hash differs: {name}")
    clips = manifest["clips"]
    validate_selection(clips)
    if clips != [expected_clip_record(clip) for clip in CLIPS]:
        raise ValueError("catalog clips differ from pinned selection")
    for clip in clips:
        destination = cache_path(cache, clip)
        if fetch and not destination.exists():
            content = download(clip["url"])
            if digest(content) != clip["sha256"] or len(content) != clip["bytes"]:
                raise ValueError(f"downloaded clip mismatch: {clip['filename']}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        content = destination.read_bytes()
        if digest(content) != clip["sha256"] or len(content) != clip["bytes"]:
            raise ValueError(f"cached clip checksum/size mismatch: {clip['filename']}")
        info = _audio_info(content, clip["audio"]["format"])
        expected_audio = {key: clip["audio"][key] for key in info}
        if info != expected_audio:
            raise ValueError(f"audio metadata mismatch: {clip['filename']}")
    counts = {category: sum(clip["category"] == category for clip in clips) for category in CATEGORIES}
    print(f"{len(clips)} extended clips verified: {counts}; disjoint source groups and pinned hashes/licenses valid")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fetch", "audit"))
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.catalog, args.cache)
    else:
        audit(args.catalog, args.cache, fetch=args.action == "fetch")


if __name__ == "__main__":
    main()

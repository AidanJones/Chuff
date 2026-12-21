"""Extended recorded catalog: pinned selection, disjointness and audit checks."""

import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
import soundfile as sf

from chuff_mpu.sim import extended_catalog as ec


def _wav_bytes(sample_rate=8000, channels=1, frames=80):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setparams((channels, 2, sample_rate, frames, "NONE", "not compressed"))
        handle.writeframes(b"\0\0" * frames * channels)
    return buffer.getvalue()


def _ogg_bytes(sample_rate=8000, channels=1, frames=80):
    buffer = io.BytesIO()
    data = np.zeros((frames, channels), dtype=np.float32)
    sf.write(buffer, data, sample_rate, format="OGG", subtype="VORBIS")
    info = sf.info(io.BytesIO(buffer.getvalue()))
    return buffer.getvalue(), dict(format="OGG", sample_rate=info.samplerate,
                                  channels=info.channels, frames=info.frames,
                                  duration_s=round(info.frames / info.samplerate, 6))


def _tiny_clip(category, split, group, filename, content, audio, index):
    license_info = (dict(ec.FSDD_LICENSE) if category == "speech"
                    else dict(ec.FREESOUND_CC0))
    return dict(
        filename=filename, category=category, split=split, source_group=group,
        source_dataset=("Free Spoken Digit Dataset (FSDD)" if category == "speech"
                        else "Freesound (CC0)" if category == "footsteps"
                        else "Wikimedia Commons"),
        title=filename, creator=group, page_url=f"https://example.org/{index}",
        url=f"https://example.org/files/{filename}",
        sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), audio=audio,
        license=license_info,
        attribution=f"attribution {index}", scope="test clip", full_duration=True,
    )


def _tiny_fixture():
    clips, downloads = [], {}
    wav_content = _wav_bytes()
    wav_audio = dict(format="WAV", sample_rate=8000, channels=1, frames=80,
                     duration_s=round(80 / 8000, 6), sample_width_bytes=2)
    ogg_content, ogg_audio = _ogg_bytes()
    alarm_content, alarm_audio = _ogg_bytes(frames=80000)  # 10 seconds
    for category in ("speech", "footsteps", "sustained_alarm"):
        for split in ("development", "evaluation"):
            for index in range(2):
                filename = f"{category}_{split}_{index}.{'wav' if category == 'speech' else 'ogg'}"
                group = f"{category}:{split}:{index}"
                if category == "speech":
                    content, audio = wav_content, wav_audio
                elif category == "footsteps":
                    content, audio = ogg_content, ogg_audio
                else:
                    content, audio = alarm_content, alarm_audio
                clip = _tiny_clip(category, split, group, filename, content, audio, len(clips))
                clips.append(clip)
                downloads[clip["url"]] = content
    upstream = {"upstream/fsdd-README.md": {
        "url": "https://example.org/README.md",
        "sha256": hashlib.sha256(b"readme").hexdigest()}}
    downloads["https://example.org/README.md"] = b"readme"
    return tuple(clips), upstream, downloads


class ExtendedSelectionTests(unittest.TestCase):
    def test_pinned_selection_has_three_categories_and_disjoint_groups(self):
        ec.validate_selection(ec.CLIPS)
        self.assertEqual(len(ec.CLIPS), 20)
        self.assertEqual(len([c for c in ec.CLIPS if c["category"] == "speech"]), 12)
        self.assertEqual(len([c for c in ec.CLIPS if c["category"] == "footsteps"]), 4)
        self.assertEqual(len([c for c in ec.CLIPS if c["category"] == "sustained_alarm"]), 4)
        for category in ec.CATEGORIES:
            development = {c["source_group"] for c in ec.CLIPS
                           if c["category"] == category and c["split"] == "development"}
            evaluation = {c["source_group"] for c in ec.CLIPS
                          if c["category"] == category and c["split"] == "evaluation"}
            self.assertFalse(development & evaluation)
        self.assertEqual(ec.FSDD_REVISION, "26eb9aaf76e81b692f806f9140c2d2777410d7a1")
        self.assertEqual(ec.FSDD_LICENSE["name"], "CC BY-SA 4.0")

    def test_cross_split_source_group_rejected(self):
        clips = [copy.deepcopy(c) for c in ec.CLIPS]
        development_alarm = next(c for c in clips
                                 if c["category"] == "sustained_alarm" and c["split"] == "development")
        clips[-1]["source_group"] = development_alarm["source_group"]
        with self.assertRaises(ValueError):
            ec.validate_selection(clips)

    def test_too_few_sources_per_split_rejected(self):
        clips = [copy.deepcopy(c) for c in ec.CLIPS if not
                 (c["category"] == "footsteps" and c["split"] == "evaluation" and c["filename"].endswith("628810.ogg"))]
        with self.assertRaises(ValueError):
            ec.validate_selection(clips)

    def test_short_alarm_rejected(self):
        clips = [copy.deepcopy(c) for c in ec.CLIPS]
        alarm = next(c for c in clips if c["category"] == "sustained_alarm")
        alarm["audio"]["duration_s"] = 2.0
        alarm["full_duration"] = False
        with self.assertRaises(ValueError):
            ec.validate_selection(clips)


class ExtendedPrepareAuditTests(unittest.TestCase):
    def _prepare(self, directory, fetch_audio=True):
        clips, upstream, downloads = _tiny_fixture()
        folder, cache = Path(directory) / "catalog", Path(directory) / "cache"
        with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream), \
                patch.object(ec, "download", side_effect=lambda url: downloads[url]):
            ec.prepare(folder, cache, fetch_audio=fetch_audio)
        return folder, cache, clips, upstream, downloads

    def test_prepare_and_audit_roundtrip_and_fetch_restores_missing_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, cache, clips, upstream, downloads = self._prepare(directory)
            self.assertTrue((folder / "catalog.json").exists())
            self.assertTrue((folder / "upstream/fsdd-README.md").exists())
            self.assertTrue((folder / "upstream/freesound-metadata.json").exists())
            self.assertTrue((folder / "upstream/commons-metadata.json").exists())
            self.assertTrue((folder / "source/extended_catalog.py").exists())
            self.assertEqual(len(list(cache.rglob("*.*"))), len(clips))
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream), \
                    patch.object(ec, "download", side_effect=lambda url: downloads[url]):
                ec.audit(folder, cache)
                missing = ec.cache_path(cache, clips[0])
                missing.unlink()
                with self.assertRaises(FileNotFoundError):
                    ec.audit(folder, cache)
                ec.audit(folder, cache, fetch=True)
                self.assertTrue(missing.exists())

    def test_prepare_rejects_checksum_mismatch_and_does_not_overwrite_existing_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            clips, upstream, downloads = _tiny_fixture()
            folder, cache = Path(directory) / "catalog", Path(directory) / "cache"
            bad = dict(downloads)
            bad[clips[0]["url"]] = b"not the pinned clip"
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream), \
                    patch.object(ec, "download", side_effect=lambda url: bad[url]):
                with self.assertRaises(ValueError):
                    ec.prepare(folder, cache)
            good_folder, good_cache = Path(directory) / "good", Path(directory) / "good-cache"
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream), \
                    patch.object(ec, "download", side_effect=lambda url: downloads[url]):
                ec.prepare(good_folder, good_cache)
                with self.assertRaises(FileExistsError):
                    ec.prepare(good_folder, good_cache)

    def test_audit_rejects_mutated_catalog_and_cross_split_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, cache, clips, upstream, downloads = self._prepare(directory)
            original = (folder / "catalog.json").read_bytes()
            manifest = json.loads(original)
            manifest["clips"][0]["source_group"] = manifest["clips"][2]["source_group"]
            (folder / "catalog.json").write_text(json.dumps(manifest))
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream):
                with self.assertRaises(ValueError):
                    ec.audit(folder, cache)
            (folder / "catalog.json").write_bytes(original)
            (folder / "upstream/fsdd-README.md").write_bytes(b"tampered")
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream):
                with self.assertRaises(ValueError):
                    ec.audit(folder, cache)
            (folder / "upstream/fsdd-README.md").write_bytes(b"readme")
            (folder / "catalog.json").write_bytes(original)
            # Corrupted cached bytes must fail even though catalog metadata matches.
            corrupted = ec.cache_path(cache, clips[0])
            corrupted.write_bytes(b"corrupted")
            with patch.object(ec, "CLIPS", clips), patch.object(ec, "UPSTREAM_FILES", upstream), \
                    patch.object(ec, "download", side_effect=lambda url: downloads[url]):
                with self.assertRaises(ValueError):
                    ec.audit(folder, cache)


if __name__ == "__main__":
    unittest.main()

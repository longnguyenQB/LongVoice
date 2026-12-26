"""No model downloads. FFmpeg really decodes the WAV, only ASR is mocked."""
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from lv import audio


def recording(path, seconds=15, quiet=False):
    rate = 16_000
    t = np.arange(seconds * rate) / rate
    samples = 2000 * np.sin(2 * np.pi * 233 * t)
    if quiet:
        samples[:] = 0
    elif seconds > 10:
        samples[(t < 1) | ((t > 7.4) & (t < 8))] = 0
    with wave.open(str(path), "wb") as writer:
        writer.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(np.repeat(samples.astype("<i2"), 2).tobytes())


def segment(start, sentence, confidence=.98):
    words = [SimpleNamespace(start=start+i, end=start+i+1, word=" "+word,
                             probability=confidence)
             for i, word in enumerate(sentence.split())]
    return SimpleNamespace(no_speech_prob=.02, avg_logprob=-.12, compression_ratio=1.1,
                           words=words)


class AudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "Giọng thật.wav"
        self.folder = Path(tmp.name) / "kết quả"

    def test_decode_and_preserve(self):
        recording(self.source)
        before = self.source.read_bytes()
        ref = audio.prepare(self.source, self.folder)
        with wave.open(str(ref), "rb") as reader:
            self.assertEqual(reader.getparams()[:3], (1, 2, 48000))
            self.assertTrue(3 <= reader.getnframes() / reader.getframerate() <= 8)
            data = np.frombuffer(reader.readframes(reader.getnframes()), "<i2")
            self.assertLessEqual(np.max(np.abs(data)), 26001)
            self.assertGreater(np.max(np.abs(data)), 25000)
        with self.assertRaises(FileExistsError):
            audio.prepare(self.source, self.folder)
        self.assertEqual(self.source.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "10 phút"):
            audio.dataset(self.folder)

    def test_minimum_and_silence(self):
        recording(self.source, 2)
        with self.assertRaises(ValueError):
            audio.prepare(self.source, self.folder)
        recording(self.source, 7, quiet=True)
        with self.assertRaises(ValueError):
            audio.prepare(self.source, self.folder)
        recording(self.source, 3)
        ref = audio.prepare(self.source, self.folder)
        with wave.open(str(ref), "rb") as reader:
            self.assertEqual(reader.getnframes(), 3 * audio.RATE)

    def test_training_excludes_reference_duplicates_and_uncertain_text(self):
        recording(self.source, 45)
        audio.prepare(self.source, self.folder)
        span = json.loads((self.folder / "ref_span.json").read_text(encoding="utf-8"))
        self.assertLess(span["end"], 9)
        segments = [
            segment(span["start"], "Đoạn mẫu để riêng."),
            segment(11, "Tôi mới về quê."),
            segment(18, "Tôi mới về quê."),
            segment(25, "Bản thu chưa rõ.", .44),
            segment(32, "Ngồi xuống uống trà."),
        ]
        whisper = Mock()
        whisper.WhisperModel.return_value.transcribe.return_value = (iter(segments), None)
        with patch.dict(sys.modules, {"faster_whisper": whisper}), patch.object(audio, "MIN_TRAIN_SEC", 40):
            result = audio.dataset(self.folder)
        self.assertEqual(result["clips"], 2)
        self.assertAlmostEqual(result["seconds"], 8.4)
        whisper.WhisperModel.assert_called_once_with("small", device="cpu", compute_type="int8")
        root = self.folder / "dataset"
        self.assertEqual((root / "metadata.csv").read_text(encoding="utf-8").splitlines(),
                         ["voice_00001.wav|Tôi mới về quê.", "voice_00002.wav|Ngồi xuống uống trà."])
        with wave.open(str(root / "raw_audio/voice_00001.wav"), "rb") as clip:
            self.assertEqual(clip.getnframes(), round(4.2 * audio.RATE))
        audit = [json.loads(line) for line in (root / "asr_segments.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual(len(audit), len(segments))
        self.assertEqual(audit[3]["words"][0]["probability"], .44)
        clips = [json.loads(line) for line in (root / "clips.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual(len(clips), 2)
        self.assertEqual((clips[0]["start"], clips[0]["end"]), (10.92, 15.12))
        self.assertEqual((clips[0]["speech_start"], clips[0]["speech_end"]), (11, 15))
        self.assertEqual(clips[0]["confidence_min"], .98)
        with self.assertRaises(FileExistsError):
            audio.dataset(self.folder)

    def test_padding_stays_outside_reference_and_source_and_max_duration(self):
        rate = audio.RATE
        bounds = lambda start, stop: audio._padded_bounds(
            round(start * rate), round(stop * rate), 30 * rate, (10, 15))
        self.assertEqual(bounds(0, 4), (0, round(4.12 * rate)))
        self.assertEqual(bounds(6, 9.95), (round(5.92 * rate), 10 * rate))
        self.assertEqual(bounds(15.03, 19), (15 * rate, round(19.12 * rate)))
        self.assertEqual(bounds(26, 30), (round(25.92 * rate), 30 * rate))
        start, stop = bounds(15, 30)
        self.assertEqual(stop - start, 15 * rate)
        with self.assertRaises(ValueError):
            bounds(9, 16)

    def test_zero_duration_word_remains_in_transcript(self):
        phrase = segment(11, "Bây giờ chúng ta đọc.")
        phrase.words[1].end = phrase.words[1].start
        for word in phrase.words[2:]:
            word.start -= 1
            word.end -= 1
        chunks = list(audio._phrases([phrase], (0, 7)))
        self.assertEqual(len(chunks), 1)
        self.assertEqual("".join(w.word for w in chunks[0]).strip(), "Bây giờ chúng ta đọc.")
        self.assertIs(chunks[0][1], phrase.words[1])

    def test_cuda_selection_and_lazy_asr_keeps_dll_context_alive(self):
        recording(self.source, 45)
        audio.prepare(self.source, self.folder)
        whisper = Mock()
        dll_context = Mock()
        dll_context.__enter__ = Mock()
        dll_context.__exit__ = Mock()
        def generated():
            dll_context.__enter__.assert_called_once()
            dll_context.__exit__.assert_not_called()
            yield segment(11, "Tôi đang thử giọng.")
        whisper.WhisperModel.return_value.transcribe.return_value = (generated(), None)
        with (patch.dict(sys.modules, {"faster_whisper": whisper}),
              patch.object(audio, "MIN_TRAIN_SEC", 40),
              patch.object(audio, "_asr_dlls", return_value=dll_context)):
            result = audio.dataset(self.folder, "large-v3", device="cuda")
        whisper.WhisperModel.assert_called_once_with("large-v3", device="cuda", compute_type="float16")
        dll_context.__exit__.assert_called_once()
        self.assertEqual(result["asr_device"], "cuda")


if __name__ == "__main__":
    unittest.main()

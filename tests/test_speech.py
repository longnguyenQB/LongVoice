"""Contract tests. No SDK installation, network requests or real voice required."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from lv.speech import RATE, _chunks, synthesize


class SpeechTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ref = self.folder / "thu âm.wav"
        self.ref.touch()
        self.wav = self.folder / "bài đọc.wav"
        self.tts = Mock(sample_rate=RATE, backend="onnx")
        self.tts.get_preset_voice.return_value = {"speaker_emb": [0.5, 0.25]}
        self.tts.add_voice.return_value = "Long"
        self.signal = 0.6 * np.sin(np.arange(RATE // 4) / 24.0)
        self.tts.infer.side_effect = lambda text, **kw: kw["content_guard"](self.signal, RATE, text)
        self.sdk = Mock()
        self.sdk.Vieneu.return_value = self.tts
        modules = patch.dict(sys.modules, {"vieneu": self.sdk})
        modules.start()
        self.addCleanup(modules.stop)

    def _merged(self):
        m = self.folder / "đã gộp"
        (m / "update").mkdir(parents=True)
        (m / "update/model.safetensors").touch()
        data = {"presets": {"Long": {"speaker_emb": [0.5, 0.25]}}}
        (m / "voices_v3_turbo.json").write_text(json.dumps(data), encoding="utf8")
        self.tts.backend = "pytorch"
        return m

    def test_vietnamese_long_script_preserves_words_and_numbers(self):
        sentence = 'Sáng nay tôi mua một bó hoa hết 15.000 đồng. Vui thật! '
        text = sentence * 50 + 'Gần nhà.'
        parts = _chunks('\ufeff' + text)
        self.assertEqual(" ".join(p for p, _ in parts), text)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 480 for p, _ in parts))
        self.assertTrue(all(p.endswith((".", "!")) for p, _ in parts))

    def test_render_once_per_paragraph_and_enroll_once_per_script(self):
        notify = Mock()
        info = synthesize("Về quê.\r\n\r\nTrời mưa.", self.wav, reference=self.ref, progress=notify)
        self.sdk.Vieneu.assert_called_once_with(mode="v3turbo", device="cpu", backend="onnx", precision="fp32")
        self.tts.add_voice.assert_called_once_with("Long", str(self.ref), denoise=True, save=False)
        self.assertEqual([c.kwargs["voice"] for c in self.tts.infer.call_args_list], ["Long", "Long"])
        self.assertEqual(info["chunks"], 2)
        self.assertAlmostEqual(info["seconds"], .92)
        notify.assert_called_with(2, 2)
        with wave.open(str(self.wav), "rb") as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, RATE, 44160))
            samples = np.frombuffer(wav.readframes(44160), dtype="<i2")
        self.assertFalse(samples[12000:32160].any())
        self.assertGreater(samples.max(), 20000)
        self.assertLess(samples.max(), 32767)
        with self.assertRaises(FileExistsError):
            synthesize("Lần thứ hai.", self.wav, reference=self.ref)
        self.assertEqual(self.sdk.Vieneu.call_count, 1)

    def test_merged_on_cpu_no_reference_enrollment(self):
        model = self._merged()
        self.ref.unlink()
        info = synthesize("Giọng của tôi.", self.wav, reference=self.ref, merged=model)
        self.assertEqual(info["mode"], "merged")
        self.tts.add_voice.assert_not_called()
        self.sdk.Vieneu.assert_called_once_with(mode="v3turbo", device="cpu", backend="pytorch",
                                              backbone_repo=str(model.resolve()), model_subfolder="update",
                                              dtype="float32", max_batch_size=1)

    def test_cuda(self):
        self.tts.backend = "pytorch"
        info = synthesize("Xin chào.", self.wav, reference=self.ref, device="cuda")
        self.assertEqual(info["device"], "cuda")
        self.assertEqual(self.sdk.Vieneu.call_args.kwargs["device"], "cuda")

    def test_no_fallback_to_other_voice(self):
        model = self._merged()
        self.tts.get_preset_voice.return_value = {"speaker_emb": [1, 0]}
        with self.assertRaisesRegex(RuntimeError, "khác giọng"):
            synthesize("Xin chào.", self.wav, reference=self.ref, merged=model)
        self.tts.infer.assert_not_called()
        (model / "voices_v3_turbo.json").write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "thiếu"):
            synthesize("Xin chào.", self.wav, reference=self.ref, merged=model)
        self.assertFalse(self.wav.exists())

    def test_refuses_silence_and_partial_outputs(self):
        for bad in (np.zeros(3000), np.full(5000, np.nan), self.signal[:15], self.signal[:0]):
            with self.subTest(length=bad.size):
                self.tts.infer.side_effect = [self.signal, bad]
                with self.assertRaisesRegex(RuntimeError, "đoạn 2/2"):
                    synthesize("Thử nói.\nCâu hai.", self.wav, reference=self.ref)
                self.assertFalse(self.wav.exists())
                self.assertEqual(list(self.folder.iterdir()), [self.ref])

    def test_rejects_bad_input_before_sdk_import(self):
        for value in ("", "   \r\n...", "abc\0", "x" * 481):
            with self.assertRaises(ValueError):
                synthesize(value, self.wav, reference=self.ref)
        self.ref.unlink()
        with self.assertRaises(FileNotFoundError):
            synthesize("Thử câu này.", self.wav, reference=self.ref)
        self.sdk.Vieneu.assert_not_called()


if __name__ == "__main__":
    unittest.main()

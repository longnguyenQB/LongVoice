"""Exercise the CLI, real codec and voice handoff, never ship an imitation TTS."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
import zipfile

import numpy as np
import longvoice as lv
import kit
from lv import transfer
from lv.runtime import ensure as real_ensure


def reference(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        signal = np.sin(np.arange(5 * 48000) * .034) * 8500
        out.writeframes(signal.astype("<i2").tobytes())
    return path


def fake_merged(target):
    weights = target / "update"
    weights.mkdir(parents=True)
    for file in ("config.json", "tokenizer.json", "model.safetensors"):
        (weights / file).write_bytes(b"fixture")
    (target / "speaker_encoder.onnx").write_bytes(b"fixture")
    transfer.write_json(target / "voices_v3_turbo.json", {"presets": {"Long": {"speaker_emb": [1]*192}}})
    return target


class Workflow(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory(prefix="LongVoice thử ")
        self.addCleanup(td.cleanup)
        self.main = Path(td.name)
        self.pc, self.laptop, self.share = [self.main / n for n in ("RTX", "Zenbook", "chung")]
        self.share.mkdir()
        self.voice = reference(self.main / "giọng thử.wav")
        self.text = self.main / "kịch bản.txt"
        self.text.write_text("Hôm nay tôi về quê.\nTrời đẹp.", encoding="utf-8-sig")
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.enterContext(patch.dict(lv.os.environ))
        self.enterContext(patch.object(lv.runtime, "ensure", return_value=Path(sys.executable)))

    def host(self, path, *argv):
        path.mkdir(exist_ok=True)
        args = lv.parser().parse_args(list(map(str, argv)))
        with patch.multiple(lv, ROOT=path, STATE=path/".longvoice", OUTPUT=path/"output"):
            return lv.execute(args)

    def test_pc_zenbook_offline_text_only(self):
        # Real subprocess boundary + ffmpeg + real file I/O. Stand-in SDK is temporary.
        # No access to the network or to any of the owner's files in this test.
        mock = """
import numpy as np
class Vieneu:
    def __init__(self, **kw):
        assert kw['backend'] == ('pytorch' if kw['device']=='cuda' else 'onnx')
        self.backend = kw['backend']
        self.sample_rate = 48000
    def add_voice(self, name, path, **kw): return name
    def get_preset_voice(self, name): return {'speaker_emb':[1.0]*192}
    def encode_reference(self, path): return np.ones(192), None
    def infer(self, text, **kw):
        assert kw['voice']=='Long'
        return kw['content_guard'](.4*np.sin(np.arange(24000)*.061), 48000, text)
"""
        for root in (self.pc, self.laptop):
            shutil.copytree(lv.ROOT / "lv", root / "lv", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(lv.ROOT / "requirements", root / "requirements")
            (root / "vieneu.py").write_text(mock, encoding="utf-8")
        self.host(self.pc, "--device", "cuda", "--voice", self.voice, "--share", self.share)
        z, = self.share.glob("LongVoice-*.lv.zip")
        with zipfile.ZipFile(z) as body:
            self.assertEqual(set(body.namelist()), {"manifest.json", "ref.wav"})
        self.host(self.laptop, "--device", "cpu", "--share", self.share, "--text", self.text)
        # PC and share unavailable, no more recording supplied.
        self.share.rename(self.main / "mất kết nối")
        self.pc.rename(self.main / "PC tắt")
        self.host(self.laptop, "--device", "cpu", "--offline", "--text", self.text)
        results = list((self.laptop / "output").glob("*.wav"))
        self.assertEqual(len(results), 2)
        for out in results:
            with wave.open(str(out), "rb") as r:
                self.assertEqual(r.getparams()[:4], (1, 2, 48000, 68160))
            self.assertEqual(lv.load(out.with_suffix(".json"))["mode"], "reference")

    def test_portable_kit_imports_without_pc_files(self):
        package = transfer.pack(self.voice, None, self.share / "LongVoice-id.lv.zip")
        handoff = kit.build(self.share / "Zenbook.zip", package)
        with zipfile.ZipFile(handoff) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual([p for p in z.namelist() if p.endswith(".zip")],
                             ["LongVoice/exchange/LongVoice-id.lv.zip"])
            self.assertFalse(any("local-share.txt" in p or p.endswith(".wav") or
                                 "/.longvoice/" in p or "__pycache__" in p for p in z.namelist()))
            self.assertIn("LongVoice/AGENTS.md", z.namelist())
            z.extractall(self.laptop)
        bundle = self.laptop / "LongVoice/exchange/LongVoice-id.lv.zip"
        # A fresh source checkout must load dependency manifests without access
        # to the PC tree or any speech libraries. --doctor uses the stdlib only.
        probe = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c",
                                "import runpy,sys; sys.path.insert(0,'.'); "
                                "sys.argv=['longvoice.py','--device','cpu','--doctor']; "
                                "runpy.run_path('longvoice.py',run_name='__main__')"],
                               cwd=self.laptop / "LongVoice", capture_output=True,
                               text=True, encoding="utf-8", check=True)
        self.assertEqual(json.loads(probe.stdout)["device"], "cpu")
        ref = transfer.unpack(bundle, self.main / "fresh") / "ref.wav"
        self.assertEqual(transfer.digest(ref), transfer.digest(self.voice))

    def test_offline_mode_requires_existing_runtime(self):
        with self.assertRaisesRegex(RuntimeError, "cài đủ"):
            real_ensure(self.main / "set-up", "onnx", False, True)
        self.assertFalse((self.main / "set-up").exists())

    def test_reference_preferred_when_offline_tuned_probe_fails(self):
        def preview(*args, **kwargs):
            if kwargs["tuned"] and kwargs["offline"]:
                raise RuntimeError("missing cache")
            return {"similarity": 0.95 if kwargs["tuned"] else 0.7}
        model = fake_merged(self.main / "merged")
        with patch.object(lv, "render", side_effect=preview):
            chosen = lv.audit(model.parent, lv.parser().parse_args(["--device", "cpu"]))
        self.assertEqual(chosen["mode"], "reference")
        self.assertFalse(chosen["checks"]["merged"]["offline"])

    def test_bundle_merged_and_no_source(self):
        model = fake_merged(self.main / "merged")
        (model / "run.py").write_bytes(b"raise Exception()")
        (model / "raw.wav").touch()
        z = transfer.pack(self.voice, model, self.share / "profile.lv.zip")
        target = transfer.unpack(z, self.laptop)
        self.assertTrue((target / "merged/update/model.safetensors").exists())
        self.assertFalse((target / "merged/run.py").exists())
        self.assertFalse((target / "merged/raw.wav").exists())

    def test_damaged_or_malicious_bundle_is_not_activated(self):
        for case in ("../outside.txt", "merged/../../outside.txt", "merged/update/CON.json", "bad_hash"):
            z = self.share / "bundle.zip"
            with zipfile.ZipFile(z, "w") as out:
                out.writestr("manifest.json", json.dumps({"format": transfer.FORMAT, "sha256": {"ref.wav": "0"}}))
                out.write(self.voice, "ref.wav")
                if case != "bad_hash":
                    out.writestr(case, "X")
            with self.assertRaises(ValueError):
                transfer.unpack(z, self.laptop)
            self.assertFalse(self.laptop.exists())
            self.assertFalse((self.main / "outside.txt").exists())

    def test_tuned_failure_explicit_fallback(self):
        def preview(*args, **kwargs):
            if kwargs["tuned"]:
                raise RuntimeError("CPU unsupported")
            return {"similarity": 0.75}
        model = fake_merged(self.main / "merged")
        args = lv.parser().parse_args(["--device", "cpu"])
        with patch.object(lv, "render", side_effect=preview):
            chosen = lv.audit(model.parent, args)
        self.assertEqual(chosen["mode"], "reference")
        self.assertTrue(chosen["checks"]["reference"]["offline"])
        self.assertIn("error", chosen["checks"]["merged"])

    def test_train_only_if_enough_clean_data(self):
        args = lv.parser().parse_args(["--device", "cuda"])
        folder = self.pc
        folder.mkdir()
        with patch.object(lv, "worker", side_effect=[{"seconds": 900}, {"clips": 99, "seconds": 800}]), \
                patch.object(lv.training, "train") as trainer:
            result = lv.enroll(folder, self.voice, args)
            trainer.assert_not_called()
            self.assertEqual(result["training"], "not_enough_clean_data")
        with patch.object(lv, "worker", side_effect=[{"seconds": 900}, {"clips": 120, "seconds": 800}]), \
                patch.object(lv.training, "train", return_value=fake_merged(self.main / "model")) as trainer:
            result = lv.enroll(folder, self.voice, args)
            self.assertEqual(result["training"], "merged")
            trainer.assert_called_once()
            self.assertTrue((folder / "merged/voices_v3_turbo.json").is_file())

    def test_text_without_voice_no_download(self):
        self.enterContext(patch.dict(lv.os.environ, LONGVOICE_SHARE=""))
        with patch.object(lv, "worker") as worker:
            with self.assertRaisesRegex(ValueError, "bản thu"):
                self.host(self.laptop, "--device", "cpu", "--text", self.text)
            worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()

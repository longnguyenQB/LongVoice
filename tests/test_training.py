import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from lv import training


class TrainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="thử giọng ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "VieNeu local"
        (self.repo / "finetune").mkdir(parents=True)
        for script in ("make_voice.py", "train_lora.py", "prepare_dataset.py"):
            (self.repo / "finetune" / script).touch()
        (self.repo / "pyproject.toml").touch()
        (self.repo / "uv.lock").touch()
        self.ds = self.base / "bản thu"
        (self.ds / "raw_audio").mkdir(parents=True)
        (self.ds / "metadata.csv").write_text("01.wav|Mình về quê.\n", encoding="utf-8")
        self.ref = self.ds / "raw_audio/01.wav"
        self.ref.write_bytes(b"clip")
        self.work = self.base / "công việc"
        self.calls = []
        self.oom = self.no_weights = False
        self.tokenizer = {"version": "1.0", "model": {"vocab": {"<|pad|>": 0, "a": 1}}}
        self.tokenizer_config = {"tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "<|pad|>"}
        which = patch.object(training.shutil, "which", side_effect=lambda name: name)
        which.start()
        self.addCleanup(which.stop)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def simulate(self, root, cmd, log):
        self.calls.append(cmd)
        self.assertNotIn("--push-to-hub", cmd)
        self.assertTrue(log.is_relative_to(self.work))
        if cmd[0] == "git":
            if "clone" in cmd:
                training.shutil.copytree(self.repo, root / "src")
            return
        self.assertEqual(cmd[:9], ["uv", "run", "--frozen", "--python", "3.11", "--extra",
                                    "finetune", "--extra", "cuda"])
        args = cmd[cmd.index("python") + 1:]
        self.assertNotEqual(root, self.repo)
        if args[0] == "-c":
            if args[1] == training._PROBE:
                self.assertIn("torch.cuda.is_available()", args[1])
            else:
                self.assertEqual(args[1], training._TOKENIZER_BASE)
                target = root / args[2]
                target.mkdir(parents=True)
                (target / "tokenizer.json").write_text(json.dumps(self.tokenizer))
                (target / "tokenizer_config.json").write_text(json.dumps(self.tokenizer_config))
                (target / "special_tokens_map.json").write_text('{"pad_token": "<|pad|>"}')
        elif args[0] == "finetune/prepare_dataset.py":
            data = root / args[-1]
            self.assertEqual((data / "raw_audio/01.wav").read_bytes(), b"clip")
            (data / "train.parquet").write_bytes(b"train")
        elif args[0] == "finetune/train_lora.py":
            name = args[args.index("--run") + 1]
            self.assertIn("--merge", args)
            if self.oom and name == "long":
                raise training._OutOfMemory("CUDA out of memory")
            merged = root / "finetune/output" / name / "merged"
            weights = merged / "update"
            weights.mkdir(parents=True)
            for rel in ["speaker_encoder.onnx", "update/config.json", "update/tokenizer.json"]:
                (merged / rel).write_bytes(b"ok")
            (weights / "tokenizer.json").write_text(json.dumps(self.tokenizer))
            exported = {**self.tokenizer_config, "tokenizer_class": "TokenizersBackend"}
            (weights / "tokenizer_config.json").write_text(json.dumps(exported))
            if not self.no_weights:
                (weights / "model.safetensors").write_bytes(b"weights")
        elif args[0] == "finetune/make_voice.py":
            self.assertEqual(args[args.index("--name") + 1], "Long")
            self.assertEqual((root / args[args.index("--audio") + 1]).read_bytes(), b"clip")
            presets = {"Long": {"speaker_emb": [1.0] * 192}}
            (root / args[-1] / "voices_v3_turbo.json").write_text(json.dumps({"presets": presets}))
        else:
            self.fail(str(args))

    def invoke(self, *, official=False):
        with patch.object(training, "_run", side_effect=self.simulate):
            return training.train(self.ds, self.ref, self.work, repo=None if official else self.repo)

    def test_local_isolation_and_rerun(self):
        model = self.invoke()
        self.assertNotEqual(self.invoke(), model)
        self.assertEqual(model.parent.name, "long")
        self.assertFalse((self.repo / "finetune/lvdata").exists())
        self.assertFalse((self.ds / "train.parquet").exists())
        self.assertTrue((model / "voices_v3_turbo.json").exists())
        config = json.loads((model / "update/tokenizer_config.json").read_text())
        self.assertEqual(config, self.tokenizer_config)
        self.assertTrue((model / "update/special_tokens_map.json").is_file())

    def test_tokenizer_restore_refuses_changed_vocabulary_or_special_tokens(self):
        model = self.invoke()
        original = model.parents[2] / "lvdata/tokenizer_base"
        config_path = model / "update/tokenizer_config.json"
        exported = {**self.tokenizer_config, "tokenizer_class": "TokenizersBackend"}
        config_path.write_text(json.dumps(exported))
        tokens = model / "update/tokenizer.json"
        tokens.write_text('{"model": {"vocab": {"different": 0}}}')
        with self.assertRaisesRegex(RuntimeError, "Tokenizer đã thay đổi"):
            training._restore_tokenizer(model, original)
        self.assertEqual(json.loads(config_path.read_text()), exported)
        tokens.write_text(json.dumps(self.tokenizer))
        exported["pad_token"] = "different"
        config_path.write_text(json.dumps(exported))
        with self.assertRaisesRegex(RuntimeError, "pad_token"):
            training._restore_tokenizer(model, original)
        self.assertEqual(json.loads(config_path.read_text()), exported)

    def test_official_clone_and_retry(self):
        self.oom = True
        self.assertEqual(self.invoke(official=True).parent.name, "long_lowmem")
        self.assertIn(training.UPSTREAM, self.calls[0])
        self.assertIn("rev-parse", self.calls[1])
        self.assertIn("--grad-checkpoint", self.calls[-2])
        self.assertIn("--batch-size", self.calls[-2])
        self.assertEqual(sum("finetune/train_lora.py" in c for c in self.calls), 2)
        attempts = [c for c in self.calls if "finetune/train_lora.py" in c]
        for args in attempts:
            batch = int(args[args.index("--batch-size") + 1])
            accumulation = int(args[args.index("--grad-accum") + 1])
            self.assertEqual(batch * accumulation, 16)
            self.assertEqual(args[args.index("--eval-ratio") + 1], "0.1")
        self.assertNotIn("--grad-checkpoint", attempts[0])
        self.assertIn("--grad-checkpoint", attempts[1])

    def test_validation_and_checkpoints_exist_before_small_run_ends(self):
        self.invoke()
        args = next(c for c in self.calls if "finetune/train_lora.py" in c)
        value = lambda option: args[args.index(option) + 1]
        effective_batch = int(value("--batch-size")) * int(value("--grad-accum"))
        self.assertEqual(effective_batch, 16)
        self.assertEqual(value("--target"), "backbone")
        self.assertEqual(value("--epochs"), "3")
        # A representative 150-clip corpus must produce several held-out
        # measurements and corresponding adapters, not just a final measurement.
        heldout = int(150 * float(value("--eval-ratio")))
        steps = training.math.ceil((150 - heldout) / effective_batch) * int(value("--epochs"))
        interval = int(value("--eval-every"))
        self.assertGreaterEqual(heldout, 15)
        self.assertGreaterEqual((steps - 1) // interval, 3)
        self.assertEqual(int(value("--save-every")), interval)
        self.assertEqual(value("--num-workers"), "0")

    def test_missing_weights(self):
        self.no_weights = True
        with self.assertRaisesRegex(RuntimeError, "trọng số"):
            self.invoke()

    def test_no_path_escape(self):
        (self.ds / "metadata.csv").write_text("../metadata.csv|text")
        with self.assertRaises(ValueError):
            self.invoke()

    def test_subprocess_failure_classification(self):
        for message, cls in [("CUDA out of memory.", training._OutOfMemory), ("driver error", RuntimeError)]:
            cmd = [sys.executable, "-c", f"raise SystemExit({message!r})"]
            with self.assertRaises(RuntimeError) as caught:
                training._run(self.base, cmd, self.base / "train.log")
            self.assertIs(type(caught.exception), cls)
            self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()

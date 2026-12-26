"""Train a private, single-speaker VieNeu v3 Turbo LoRA in a fresh job folder."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

UPSTREAM = "https://github.com/pnnbao97/VieNeu-TTS.git"

# The small, single-speaker corpus needs validation during training, not only at
# its end. Keep every evaluated adapter so the operator can compare speech from
# an earlier checkpoint if the held-out loss stops improving. Upstream currently
# merges the final adapter; it does not implement best-checkpoint selection.
_TRAIN_OPTIONS = (
    "--r", "16", "--alpha", "32", "--target", "backbone",
    "--lr", "0.0002", "--epochs", "3", "--seed", "42",
    "--eval-ratio", "0.1", "--eval-every", "5", "--save-every", "5",
    "--log-every", "5", "--num-workers", "0",
)

# The upstream lockfile selects the PyTorch cu128 index on Windows and Linux.
_PROBE = """
import torch
print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
if not torch.version.cuda or not torch.cuda.is_available():
    raise SystemExit('Chưa nhận CUDA. Kiểm tra driver NVIDIA, GPU và bản PyTorch CUDA.')
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
torch.ones(1, device='cuda').sum().item()
import peft, pyarrow, accelerate, transformers, safetensors, onnxruntime, vieneu
print('transformers', transformers.__version__, 'peft', peft.__version__)
"""

# Keep the public tokenizer metadata before Transformers 5 re-serializes it.
# The SDK's CPU runtime also supports Transformers 4, whose loader does not know
# the renamed TokenizersBackend class. Only public tokenizer files are fetched;
# prepare_dataset need not have cached them yet on a fresh machine.
_TOKENIZER_BASE = """
from pathlib import Path
import shutil, sys
from huggingface_hub import hf_hub_download
target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
    source = hf_hub_download('pnnbao-ump/VieNeu-TTS-v3-Turbo', 'update/' + name)
    shutil.copyfile(source, target / name)
"""


class _OutOfMemory(RuntimeError):
    pass


def _run(cwd: Path, cmd: list[str], log: Path) -> None:
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", WANDB_MODE="disabled",
               HF_HUB_DISABLE_PROGRESS_BARS="1", GIT_TERMINAL_PROMPT="0")
    tail = ""
    with log.open("a", encoding="utf-8") as out:
        out.write("\n> " + subprocess.list2cmdline(cmd) + "\n")
        out.flush()
        with subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                out.write(line)
                out.flush()
                print(line, end="", flush=True)
                tail = (tail + line)[-8192:]
            if proc.wait():
                msg = f"Lệnh thất bại ({proc.returncode}). Nhật ký: {log}\n{tail[-1200:]}"
                if any(s in tail.lower() for s in ("cuda out of memory", "cuda error: out of memory",
                                                  "cuda.outofmemoryerror")):
                    raise _OutOfMemory(msg)
                raise RuntimeError(msg)


def _stage(dataset: Path, reference: Path, root: Path) -> None:
    """Keep all trainer paths relative to the checkout and never edit the originals."""
    target = root / "finetune/lvdata"
    (target / "raw_audio").mkdir(parents=True)
    source = (dataset / "raw_audio").resolve()
    metadata = (dataset / "metadata.csv").read_text(encoding="utf-8-sig")
    count = 0
    for row in metadata.splitlines():
        if not row.strip() or row.strip() == "file_name|text":
            continue
        name, sep, words = row.partition("|")
        path = (source / name).resolve()
        if not sep or not words.strip() or not path.is_relative_to(source) or not path.is_file():
            raise ValueError(f"Kiểm tra metadata.csv và raw_audio, dòng {count + 1}: {name!r}")
        dest = target / "raw_audio" / path.relative_to(source)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
        count += 1
    if not count:
        raise ValueError("metadata.csv chưa có câu huấn luyện.")
    (target / "metadata.csv").write_text(metadata, encoding="utf-8")
    shutil.copyfile(reference, target / "reference.wav")


def _validate(merged: Path) -> None:
    weights = merged / "update" if (merged / "update/model.safetensors").is_file() else merged
    if not (weights / "model.safetensors").is_file() or not (weights / "model.safetensors").stat().st_size:
        raise RuntimeError(f"Chưa có trọng số đã gộp tại {weights}.")
    required = [weights / "config.json", weights / "tokenizer.json",
                merged / "speaker_encoder.onnx", merged / "voices_v3_turbo.json"]
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Thiếu tệp mô hình hoặc tệp rỗng: {path}")
    try:
        voice = json.loads(required[-1].read_text(encoding="utf-8"))["presets"]["Long"]
        vector = voice["speaker_emb"]
        if len(vector) != 192 or not all(math.isfinite(x) for x in vector) or not any(vector):
            raise ValueError("speaker_emb")
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Hồ sơ giọng Long không hợp lệ tại {required[-1]}") from exc


def _restore_tokenizer(merged: Path, original: Path) -> bool:
    """Restore official portable metadata only when the tokenizer is unchanged.

    Fine-tuning changes model weights, not the vocabulary or tokenization. A
    strict comparison avoids relabelling a genuinely different tokenizer class.
    Both the original config and its full special-token map are preserved.
    """
    weights = merged / "update" if (merged / "update/tokenizer.json").is_file() else merged
    config_path = weights / "tokenizer_config.json"
    exported = json.loads(config_path.read_text(encoding="utf-8"))
    if exported.get("tokenizer_class") != "TokenizersBackend":
        return False
    base_config = original / "tokenizer_config.json"
    compatible = json.loads(base_config.read_text(encoding="utf-8"))
    if compatible.get("tokenizer_class") != "PreTrainedTokenizerFast":
        raise RuntimeError("Tokenizer gốc không có lớp tương thích đã xác minh.")
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    if read(weights / "tokenizer.json") != read(original / "tokenizer.json"):
        raise RuntimeError("Tokenizer đã thay đổi; không thể khôi phục metadata gốc an toàn.")
    for key in ("bos_token", "eos_token", "unk_token", "pad_token", "model_max_length",
                "padding_side", "truncation_side", "clean_up_tokenization_spaces"):
        if key in exported and exported[key] != compatible.get(key):
            raise RuntimeError(f"Cấu hình tokenizer đã thay đổi: {key}.")
    shutil.copyfile(base_config, config_path)
    special = original / "special_tokens_map.json"
    if special.is_file():
        shutil.copyfile(special, weights / special.name)
    return True


def train(dataset: Path, reference: Path, work: Path, *, repo: Path | None = None) -> Path:
    """Run the official trainer. Return the whole merged model, never just the adapter."""
    dataset, reference, work = dataset.resolve(), reference.resolve(), work.resolve()
    if not (dataset / "metadata.csv").is_file() or not (dataset / "raw_audio").is_dir():
        raise ValueError(f"Cần metadata.csv và thư mục raw_audio trong {dataset}.")
    if not reference.is_file() or reference.suffix.lower() != ".wav":
        raise ValueError("Cần tệp WAV giọng mẫu rõ, dài 3–8 giây.")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Chưa tìm thấy uv. Cài uv và mở lại cửa sổ dòng lệnh.")
    if repo is not None:
        repo = repo.resolve()
        if not (repo / "pyproject.toml").is_file() or work.is_relative_to(repo):
            raise ValueError("Cần thư mục mã nguồn VieNeu-TTS. Đặt thư mục làm việc bên ngoài nó.")
    work.mkdir(exist_ok=True, parents=True)
    job = Path(tempfile.mkdtemp(prefix="lv-", dir=work))
    root, log = job / "src", job / "train.log"
    print(f"Nhật ký huấn luyện: {log}", flush=True)
    if repo is None or (repo / ".git").exists():
        git = shutil.which("git")
        if not git:
            raise RuntimeError("Cần Git để tải hoặc sao chép kho mã nguồn VieNeu-TTS.")
        _run(job, [git, "clone", "--no-local", "--depth", "1", "--", str(repo or UPSTREAM), "src"], log)
        _run(root, [git, "rev-parse", "HEAD"], log)
    else:
        # An extracted, trusted source archive can be supplied without Git.
        shutil.copytree(repo, root, ignore=shutil.ignore_patterns(".venv", "__pycache__", "output",
                                                                 "dataset", "lvdata", ".git"))
        digest = hashlib.sha256((root / "pyproject.toml").read_bytes()).hexdigest()
        log.write_text(f"Nguồn cục bộ: {repo}\npyproject.toml SHA256: {digest}\n", encoding="utf-8")
    scripts = ("prepare_dataset.py", "train_lora.py", "make_voice.py")
    if not (root / "uv.lock").is_file() or not all((root / "finetune" / s).is_file() for s in scripts):
        raise RuntimeError("Thiếu uv.lock hoặc bộ finetune của VieNeu v3 Turbo.")
    # The upstream lock pins ORT 1.24.4, which rejects valid external-data
    # symlinks in the current HF cache on Windows. Use the tested newer runtime
    # as an explicit overlay; do not disable path validation or edit the lock.
    cmd = [uv, "run", "--frozen", "--python", "3.11", "--extra", "finetune",
           "--extra", "cuda", "--with", "onnxruntime==1.32.0", "python"]

    def run(*args: str) -> None:
        _run(root, [*cmd, *args], log)

    run("-c", _PROBE)
    _stage(dataset, reference, root)
    run("finetune/prepare_dataset.py", "--dataset-dir", "finetune/lvdata")
    data = "finetune/lvdata/train.parquet"
    if not (root / data).is_file() or not (root / data).stat().st_size:
        raise RuntimeError(f"Chưa tạo được dữ liệu huấn luyện. Xem {log}")
    tokenizer_base = "finetune/lvdata/tokenizer_base"
    run("-c", _TOKENIZER_BASE, tokenizer_base)
    name = "long"
    print("LoRA: batch hiệu dụng 16; giữ riêng 10% dữ liệu; kiểm tra và lưu mỗi 5 bước.",
          flush=True)
    try:
        # Batch 2 leaves more headroom on an 8-GiB RTX 4060 than upstream's 4.
        # Accumulation retains the upstream effective batch and learning rate.
        run("finetune/train_lora.py", "--data", data, "--run", name, "--merge",
            *_TRAIN_OPTIONS, "--batch-size", "2", "--grad-accum", "8")
    except _OutOfMemory:
        print("CUDA thiếu bộ nhớ. Thử lại với batch 1, tích lũy 16 và gradient checkpointing.",
              flush=True)
        name = "long_lowmem"
        run("finetune/train_lora.py", "--data", data, "--run", name, "--merge",
            *_TRAIN_OPTIONS, "--batch-size", "1", "--grad-accum", "16",
            "--grad-checkpoint")
    merged = f"finetune/output/{name}/merged"
    if not (root / merged).is_dir():
        raise RuntimeError(f"Chưa có mô hình đã gộp tại {root / merged}. Xem {log}")
    if _restore_tokenizer(root / merged, root / tokenizer_base):
        print("Đã giữ metadata tokenizer gốc để tương thích CPU Transformers 4/5.", flush=True)
    run("finetune/make_voice.py", "--audio", "finetune/lvdata/reference.wav",
        "--name", "Long", "--out", merged)
    _validate(root / merged)
    return root / merged

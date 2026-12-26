"""One managed runtime per machine. No global Python package installs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements"


def _requirements(name: str) -> list[str]:
    # Plain package specifications only; backend-specific wheel indexes are
    # selected below. These same files travel with every Zenbook source kit.
    return [line.strip() for line in (REQUIREMENTS / name).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


BASE = _requirements("base.txt")
ASR = _requirements("asr.txt")
TORCH = _requirements("torch.txt")
EXTRAS = _requirements("pytorch.txt")


def configure(offline=False):
    cache = Path(__file__).resolve().parents[1] / ".longvoice" / "cache"
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("UV_CACHE_DIR", str(cache / "uv"))
    # pip --user installs uv outside PATH in an already running Windows session.
    if not shutil.which("uv"):
        try:
            import uv
            os.environ["PATH"] = str(Path(uv.find_uv_bin()).parent) + os.pathsep + os.environ.get("PATH", "")
        except ImportError:
            pass
    os.environ.update(PYTHONUTF8="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
                      GRADIO_ANALYTICS_ENABLED="False", WANDB_MODE="disabled",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    if offline:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1",
                          PIP_NO_INDEX="1", HF_DATASETS_OFFLINE="1")


def has_cuda() -> bool:
    try:
        probe = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, timeout=10)
        return probe.returncode == 0 and bool(probe.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure(state: Path, kind: str, asr: bool, offline: bool) -> Path:
    # An installed environment can run offline without any package manager.
    env = state / ("env-" + kind)
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    flag = env / "lv-installed.json"
    spec = {"kind": kind, "base": BASE, "asr": ASR if asr else [],
            "torch": TORCH + EXTRAS if kind != "onnx" else []}
    if py.is_file() and flag.is_file():
        previous = json.loads(flag.read_text(encoding="utf8"))
        if not asr and previous.get("asr") == ASR:
            spec["asr"] = ASR
        if previous == spec:
            return py
    if offline:
        raise RuntimeError(f"Chưa cài đủ bộ chạy {kind}. Codex cần chuẩn bị lần đầu khi có mạng.")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Codex cần cài uv ở phạm vi người dùng, sau đó chạy lại.")
    state.mkdir(exist_ok=True, parents=True)
    if not py.is_file():
        subprocess.run([uv, "venv", "--no-project", "--python", "3.11", str(env)], check=True)
    install = [uv, "pip", "install", "--python", str(py)]
    packages = BASE + spec["asr"]
    if kind != "onnx":
        variant = "cu128" if kind == "cuda" else "cpu"
        subprocess.run(install + TORCH + ["--index-url", "https://download.pytorch.org/whl/" + variant],
                       check=True)
        packages += EXTRAS
    subprocess.run(install + packages, check=True)
    imports = "import vieneu, numpy, imageio_ffmpeg, onnxruntime"
    if kind != "onnx":
        imports += "\nimport torch, transformers"
    if kind == "cuda":
        imports += "\nassert torch.cuda.is_available(), 'PyTorch khong nhan CUDA'\nprint(torch.cuda.get_device_name(0))"
    if asr:
        imports += "\nimport faster_whisper"
    subprocess.run([str(py), "-X", "utf8", "-c", imports], check=True)
    flag.write_text(json.dumps(spec), encoding="utf8")
    return py

"""A data-only voice bundle. Never installs modules from the bundle."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import uuid
import wave
import zipfile

FORMAT = "longvoice-v1"
MAX_BYTES = 6 * 1024**3
MODEL_PART = re.compile(r"merged/(?:update/)?[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}\.(?:json|onnx|safetensors|txt|model|data)")
BAD_NAME = re.compile(r"^(?:con|aux|nul|prn|com[1-9]|lpt[1-9])\.", re.I)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    temp = path.with_name("." + uuid.uuid4().hex + ".part")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _allowed(key: str) -> bool:
    return key == "ref.wav" or (bool(MODEL_PART.fullmatch(key))
                                  and not BAD_NAME.match(key.split("/")[-1]))


def _check(folder: Path):
    with wave.open(str(folder / "ref.wav"), "rb") as wav:
        if (wav.getparams()[:3] != (1, 2, 48000)
                or not 3*48000 <= wav.getnframes() <= 8*48000
                or len(wav.readframes(wav.getnframes())) != 2 * wav.getnframes()):
            raise ValueError("Giọng mẫu trong gói không hợp lệ.")
    if (folder / "merged").exists():
        from .training import _validate
        _validate(folder / "merged")


def pack(reference: Path, merged: Path | None, dest: Path) -> Path:
    files = {"ref.wav": reference}
    if merged:
        for p in sorted(merged.rglob("*")):
            key = "merged/" + p.relative_to(merged).as_posix()
            if p.is_file() and _allowed(key) and not p.is_symlink():
                files[key] = p
        if not any(k.endswith("/model.safetensors") for k in files):
            raise ValueError("Thiếu model.safetensors. Không gói trọng số dạng pickle.")
    if len(files) > 100 or sum(p.stat().st_size for p in files.values()) > MAX_BYTES:
        raise ValueError("Gói giọng vượt giới hạn.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name("." + uuid.uuid4().hex + ".part")
    try:
        meta = {"format": FORMAT, "sha256": {k: digest(p) for k, p in files.items()}}
        with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_STORED) as z:
            z.writestr("manifest.json", json.dumps(meta))
            for key, p in files.items():
                z.write(p, key)
        if dest.exists():
            raise FileExistsError(dest)
        temp.rename(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def unpack(src: Path, dest: Path):
    """Only accept own artifacts from a trusted share. Checksums detect copy errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with zipfile.ZipFile(src) as z, tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        body = Path(temp) / "profile"
        body.mkdir()
        names = z.namelist()
        if (len(names) > 101 or len(set(k.casefold() for k in names)) != len(names)
                or sum(i.file_size for i in z.infolist()) > MAX_BYTES + 65536
                or "manifest.json" not in names or "ref.wav" not in names
                or z.getinfo("manifest.json").file_size > 65536
                or z.getinfo("ref.wav").file_size > 850000
                or any(not _allowed(k) for k in names if k != "manifest.json")):
            raise ValueError("Cấu trúc gói giọng không hợp lệ.")
        meta = json.loads(z.read("manifest.json"))
        if meta.get("format") != FORMAT or set(meta.get("sha256", {})) != set(names) - {"manifest.json"}:
            raise ValueError("Danh sách tệp trong gói không khớp.")
        for key, expected in meta["sha256"].items():
            p = body / key
            p.parent.mkdir(exist_ok=True, parents=True)
            with z.open(key) as remote, p.open("xb") as local:
                shutil.copyfileobj(remote, local, 1024 * 1024)
            if digest(p) != expected:
                raise ValueError("Gói bị lỗi khi sao chép: " + key)
        _check(body)
        body.rename(dest)
    return dest

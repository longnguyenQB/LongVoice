"""Narration from one local voice. All model resources stay in the SDK's local cache."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import wave

import numpy as np

RATE = 48_000
VOICE = "Long"


def _chunks(text: str, limit: int = 480) -> list[tuple[str, int]]:
    """Return (original words with normalized whitespace, preceding pause in ms).

    Keep ordinary sentences together for the SDK's Vietnamese normalization, prosody
    and batching. Bound each call so that a long script can be streamed to disk.
    """
    text = unicodedata.normalize("NFC", text.lstrip("\ufeff"))
    if "\x00" in text or "\ufffd" in text:
        raise ValueError("Kiểm tra lại mã hóa văn bản. Hãy dùng UTF-8.")
    out = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if not any(c.isalnum() for c in line):
            continue
        gap = 420 if out else 0
        while len(line) > limit:
            # Split only at whitespace, avoiding decimals, URLs and numbers like 1.000.000.
            window = line[:limit + 1]
            spaces = [m.start() for m in re.finditer(r" ", window)]
            if not spaces:
                raise ValueError(f"Một từ dài quá {limit} ký tự. Hãy kiểm tra văn bản.")
            cut, after = spaces[-1], 110
            for chars, delay in ((".!?…", 250), (",;:", 150)):
                options = [p for p in spaces if p >= limit // 3 and
                           line[:p].rstrip('”’»"\')]').endswith(tuple(chars))]
                if options:
                    cut, after = options[-1], delay
                    break
            out.append((line[:cut], gap))
            line, gap = line[cut + 1:], after
        out.append((line, gap))
    if not out:
        raise ValueError("Kịch bản trống hoặc không có chữ hay số để đọc.")
    return out


def _engine(reference: Path, merged: Path | None, device: str):
    if device not in {"cpu", "cuda"}:
        raise ValueError("Thiết bị phải là cpu hoặc cuda.")
    backend = "pytorch" if merged is not None or device == "cuda" else "onnx"
    options = dict(mode="v3turbo", backend=backend, device=device)
    if backend == "onnx":
        options["precision"] = "fp32"
    elif device == "cpu":
        options.update(dtype="float32", max_batch_size=1)
    else:
        options.update(max_batch_size=4)

    if merged is not None:
        merged = Path(merged).resolve()
        data = json.loads((merged / "voices_v3_turbo.json").read_text(encoding="utf-8-sig"))
        expected = np.asarray(data.get("presets", {}).get(VOICE, {}).get("speaker_emb", []),
                              dtype=np.float32).reshape(-1)
        if not expected.size or not np.isfinite(expected).all() or not expected.any():
            raise ValueError("Gói mô hình thiếu đặc trưng giọng Long hợp lệ.")
        sub = "update" if (merged / "update" / "model.safetensors").is_file() else ""
        if not (merged / sub / "model.safetensors").is_file():
            raise FileNotFoundError("Thiếu trọng số của mô hình đã gộp LoRA.")
        options.update(backbone_repo=str(merged), model_subfolder=sub)
    elif not Path(reference).is_file():
        raise FileNotFoundError(reference)

    from vieneu import Vieneu
    tts = Vieneu(**options)
    if tts.backend != backend or tts.sample_rate != RATE:
        raise RuntimeError("VieNeu không nạp đúng cấu hình v3 Turbo 48 kHz.")
    if merged is None:
        if tts.add_voice(VOICE, str(reference), denoise=True, save=False) != VOICE:
            raise RuntimeError("VieNeu chưa nạp mẫu giọng Long.")
    voice = tts.get_preset_voice(VOICE)
    actual = np.asarray(voice.get("speaker_emb", []), dtype=np.float32).reshape(-1)
    if not actual.size or not np.isfinite(actual).all() or not actual.any():
        raise RuntimeError("Không đọc được đặc trưng giọng Long.")
    if merged is not None and not np.array_equal(expected, actual):
        raise RuntimeError("Giọng trong bộ nhớ khác giọng Long trong gói đã huấn luyện.")
    return tts


def _validated(samples, rate=RATE, _text=None):
    x = np.asarray(samples, dtype=np.float32).squeeze()
    if rate != RATE or x.ndim != 1 or x.size < RATE // 25 or not np.isfinite(x).all():
        raise ValueError("Âm thanh sai định dạng, trống hoặc quá ngắn.")
    if x.std() < 0.0001:
        raise ValueError("Đoạn âm thanh gần như im lặng.")
    return x


def synthesize(text: str, output: Path, *, reference: Path, merged: Path | None = None,
               device: str = "cpu", progress=None, check_similarity=False) -> dict:
    """Render a new mono PCM16 WAV, reporting progress(completed, total).

    A failed segment cancels publication. The caller decides whether to retry a
    model. This function never substitutes a preset, cloud voice or other model.
    """
    start = time.perf_counter()
    output = Path(output)
    if output.suffix.lower() != ".wav":
        raise ValueError("Đầu ra phải là tệp .wav.")
    if output.exists():
        raise FileExistsError(output)
    chunks = _chunks(text)
    output.parent.mkdir(parents=True, exist_ok=True)
    tts = _engine(reference, merged, device)
    peak = 0.
    frames = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".voice-") as tmp:
        staged = Path(tmp) / "speech.wav"
        # Two passes preserve relative dynamics with one shared gain, bounded RAM.
        with tempfile.TemporaryFile(dir=tmp) as raw:
            for index, (part, delay) in enumerate(chunks, 1):
                try:
                    x = _validated(tts.infer(part, voice=VOICE, temperature=0.8,
                                             max_chars=220, content_guard=_validated))
                except Exception as exc:
                    raise RuntimeError(f"Không tạo được đoạn {index}/{len(chunks)}: {exc}") from exc
                gap = RATE * delay // 1000
                raw.write(bytes(gap * 4))
                raw.write(x.tobytes())
                frames += gap + x.size
                peak = max(peak, float(np.max(np.abs(x))))
                if progress is not None:
                    progress(index, len(chunks))
            gain = min(3.0, 0.94 / peak)
            raw.seek(0)
            with wave.open(str(staged), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                while block := raw.read(RATE * 4):
                    data = np.frombuffer(block, dtype=np.float32)
                    wav.writeframesraw(np.rint(data * (gain * 32767)).astype("<i2").tobytes())
        with wave.open(str(staged), "rb") as check:
            if check.getparams()[:4] != (1, 2, RATE, frames):
                raise RuntimeError("Số mẫu âm thanh trong WAV không khớp.")
            check.setpos(frames - 1)
            if len(check.readframes(1)) != 2:
                raise RuntimeError("Tệp WAV bị cắt khi ghi.")
        # Windows rename and POSIX hardlink both fail if another job took the filename.
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)
    elapsed = time.perf_counter() - start
    seconds = frames / RATE
    # A local heuristic for ranking two previews of the same text only.
    # A cosine score is neither a percentage nor a substitute for listening.
    similarity = None
    if check_similarity:
        try:
            original = np.asarray(tts.encode_reference(str(reference))[0], dtype=np.float64).ravel()
            generated = np.asarray(tts.encode_reference(str(output))[0], dtype=np.float64).ravel()
            scale = float(np.linalg.norm(original) * np.linalg.norm(generated))
            if scale > 0 and original.shape == generated.shape:
                value = float(original @ generated) / scale
                if math.isfinite(value):
                    similarity = round(value, 5)
        except Exception as exc:
            print(f"Không đo được điểm so giọng ({type(exc).__name__}).", flush=True)
    return dict(similarity=similarity, seconds=round(seconds, 3), sample_rate=RATE, chunks=len(chunks), device=device,
                backend=tts.backend, voice=VOICE, mode="merged" if merged is not None else "reference",
                elapsed=round(elapsed, 3), rtf=round(elapsed / seconds, 4),
                peak_dbfs=round(20 * math.log10(gain * peak), 2))

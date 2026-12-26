"""Local reference selection and optional single-speaker VieNeu v3 LoRA dataset."""
from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager, ExitStack
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 48_000
FRAME = RATE // 50  # 20 ms
MIN_TRAIN_SEC = 600


def _decoder() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError("Cần cài ffmpeg hoặc imageio-ffmpeg để đọc bản thu.") from exc
    return get_ffmpeg_exe()


def _measure(reader):
    """Frame statistics without keeping the original recording in RAM."""
    powers, peaks, absolute_peak = [], [], 0.
    while block := reader.readframes(5 * RATE):
        values = np.abs(np.frombuffer(block, dtype="<i2").astype(np.float32))
        absolute_peak = max(absolute_peak, float(values.max()))
        frames = values[:values.size // FRAME * FRAME].reshape(-1, FRAME)
        if frames.size:
            powers.append(np.sqrt(np.mean(frames ** 2, axis=1)))
            peaks.append(frames.max(axis=1))
    if not powers or sum(map(len, powers)) < 150:
        raise ValueError("Cần bản thu ít nhất 3 giây, tốt nhất 6–8 giây nói rõ.")
    rms, peak = np.concatenate(powers), np.concatenate(peaks)
    if peak.max() < 96 or (rms >= 30).sum() < 60:
        raise ValueError("Bản thu quá nhỏ hoặc không có đủ tiếng nói.")
    return rms, peak, absolute_peak


def _reference(rms, peak):
    """Choose an active passage with quiet edges, ideally a complete phrase."""
    # Prefer a natural pause on each side, but allow continuous speech.
    level = max(30, float(np.percentile(rms[rms >= 30], 75)) * .10)
    active = rms >= level
    cumulative = np.r_[0, np.cumsum(active)]
    clipped = np.r_[0, np.cumsum(peak >= 32760)]
    quiet = np.r_[True, ~active, True]
    best, chosen = -np.inf, None
    for size in range(150, min(400, len(rms)) + 1, 5):
        density = (cumulative[size:] - cumulative[:-size]) / size
        distortion = (clipped[size:] - clipped[:-size]) / size
        edges = quiet[:len(density)].astype(float) + quiet[size+1:]
        score = density + .14 * edges - abs(size - 325) / 900 - 1.5 * distortion
        score[density < .38] = -np.inf
        start = int(np.argmax(score))
        if score[start] > best:
            best, chosen = score[start], (start * FRAME, (start + size) * FRAME)
    if chosen is None:
        raise ValueError("Không tìm thấy đoạn nói liền mạch 3–8 giây. Hãy thu lại ở nơi yên tĩnh.")
    return chosen


def _output(path):
    stream = wave.open(str(path), "wb")
    stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
    return stream


def _cut(reader, path, start, stop):
    reader.setpos(start)
    with _output(path) as out:
        out.writeframes(reader.readframes(stop - start))


def prepare(source: Path, folder: Path) -> Path:
    """Decode once, peak-normalize and reserve a short reference for listening."""
    source, folder = Path(source).resolve(strict=True), Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    files = ("source.wav", "ref.wav", "ref_span.json")
    for name in files:
        if (folder / name).exists():
            raise FileExistsError(f"Đã có {name}. Vui lòng chọn thư mục mới.")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        decoded = stage / "decoded.wav"
        result = subprocess.run(
            [_decoder(), "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
             "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
             "-c:a", "pcm_s16le", str(decoded)],
            capture_output=True,
        )
        if result.returncode:
            detail = result.stderr.decode("utf-8", "replace")[-300:]
            raise ValueError(f"Không giải mã được âm thanh. {detail}")
        with wave.open(str(decoded), "rb") as reader:
            rms, peaks, peak = _measure(reader)
            start, stop = _reference(rms, peaks)
            # Bound gain to avoid strongly amplifying noise. Preserve dynamics.
            gain = min(12., 26_000 / peak)
            reader.rewind()
            with _output(stage / "source.wav") as out:
                while block := reader.readframes(5 * RATE):
                    signal = np.frombuffer(block, dtype="<i2").astype(np.float32) * gain
                    out.writeframesraw(np.clip(signal, -32767, 32767).astype("<i2").tobytes())
        with wave.open(str(stage / "source.wav"), "rb") as reader:
            _cut(reader, stage / "ref.wav", start, stop)
        span = {"start": start / RATE, "end": stop / RATE}
        (stage / "ref_span.json").write_text(json.dumps(span), encoding="utf-8")
        for name in files:
            with (stage / name).open("rb") as inp, (folder / name).open("xb") as out:
                shutil.copyfileobj(inp, out)
    return folder / "ref.wav"


def _phrases(segments, holdout):
    """Use local word timestamps to avoid slicing through words or the holdout."""
    words = []
    for segment in segments:
        # Exclude entire segments containing the reference, not sentence fragments.
        if (segment.no_speech_prob > .55 or segment.avg_logprob < -.8
                or segment.compression_ratio > 2.4 or not segment.words
                or any(w.end >= holdout[0] and w.start <= holdout[1] for w in segment.words)):
            if words:
                yield words
                words = []
            continue
        for w in segment.words:
            if words and (w.start - words[-1].end > .85
                          or w.end - words[0].start > 14.7):
                yield words
                words = []
            # Whisper may give adjacent Vietnamese words the same timestamp.
            # These still carry spoken text; dropping them corrupts alignment.
            if w.end < w.start or w.start < 0:
                continue
            words.append(w)
            if w.end - words[0].start >= 3 and w.word.rstrip().endswith((".", "?", "!", "…", ";")):
                yield words
                words = []
    if words:
        yield words


@contextmanager
def _asr_dlls(device):
    """Keep Windows CUDA search-directory handles alive during lazy ASR decoding."""
    previous_path = os.environ.get("PATH", "")
    with ExitStack() as stack:
        try:
            if device == "cuda" and os.name == "nt":
                # Importing torch loads its CUDA dependencies, including cuDNN.
                # CTranslate2 also uses LoadLibrary by name, which needs this
                # directory in PATH as well as Python's DLL search directories.
                try:
                    import torch
                except ImportError as exc:
                    raise RuntimeError("ASR CUDA trên Windows cần bộ PyTorch CUDA.") from exc
                lib = Path(torch.__file__).resolve().parent / "lib"
                if not lib.is_dir():
                    raise RuntimeError(f"Không tìm thấy thư viện CUDA của PyTorch: {lib}")
                stack.enter_context(os.add_dll_directory(str(lib)))
                os.environ["PATH"] = str(lib) + os.pathsep + previous_path
            yield
        finally:
            os.environ["PATH"] = previous_path


def _word_record(word):
    return {"word": word.word, "start": float(word.start), "end": float(word.end),
            "probability": float(word.probability)}


def _audit_segments(segments, stream):
    for index, segment in enumerate(segments):
        words = [_word_record(w) for w in (segment.words or [])]
        record = {"segment_index": index, "id": getattr(segment, "id", index),
                  "start": getattr(segment, "start", words[0]["start"] if words else None),
                  "end": getattr(segment, "end", words[-1]["end"] if words else None),
                  "text": getattr(segment, "text", "".join(w["word"] for w in words)),
                  "no_speech_prob": float(segment.no_speech_prob),
                  "avg_logprob": float(segment.avg_logprob),
                  "compression_ratio": float(segment.compression_ratio), "words": words}
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        yield segment


def _padded_bounds(start, stop, frames, holdout):
    """Add context without crossing the held-out reference or the 15-s limit."""
    left, right = 0, frames
    if stop <= math.floor(holdout[0] * RATE):
        right = min(right, math.floor(holdout[0] * RATE))
    elif start >= math.ceil(holdout[1] * RATE):
        left = max(left, math.ceil(holdout[1] * RATE))
    else:
        raise ValueError("Đoạn huấn luyện chồng lên mẫu tham chiếu.")
    allowance = max(0, 15 * RATE - (stop - start))
    before = min(round(.08 * RATE), start - left, allowance)
    after = min(round(.12 * RATE), right - stop, allowance - before)
    return start - before, stop + after


def dataset(folder: Path, model: str = "small", device: str = "cpu") -> dict:
    """Build a training set via local ASR. Only initial model download uses the network."""
    folder = Path(folder)
    if device not in {"cpu", "cuda"}:
        raise ValueError("Thiết bị ASR phải là cpu hoặc cuda.")
    dest = folder / "dataset"
    if dest.exists():
        raise FileExistsError(f"Đã có tập dữ liệu tại {dest}.")
    source = folder / "source.wav"
    with wave.open(str(source), "rb") as reader:
        length = reader.getnframes() / reader.getframerate()
    if length < MIN_TRAIN_SEC:
        raise ValueError("Cần ít nhất 10 phút ghi âm để tự động tạo dữ liệu huấn luyện.")
    span = json.loads((folder / "ref_span.json").read_text(encoding="utf-8"))
    holdout = (span["start"] - .35, span["end"] + .35)
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("Cần cài faster-whisper để chép lời trên máy.") from exc

    rows, seen = [], set()
    seconds, dropped = 0., 0
    compute_type = "float16" if device == "cuda" else "int8"
    with _asr_dlls(device), tempfile.TemporaryDirectory(dir=folder) as tmp:
        asr = WhisperModel(model, device=device, compute_type=compute_type)
        segments, _ = asr.transcribe(
            str(source), language="vi", word_timestamps=True, vad_filter=True,
            condition_on_previous_text=False, beam_size=5,
        )
        stage = Path(tmp) / "dataset"
        raw = stage / "raw_audio"
        raw.mkdir(parents=True)
        with (wave.open(str(source), "rb") as reader,
              (stage / "asr_segments.jsonl").open("w", encoding="utf-8") as audit,
              (stage / "clips.jsonl").open("w", encoding="utf-8") as manifest):
            for words in _phrases(_audit_segments(segments, audit), holdout):
                text = " ".join("".join(w.word for w in words).replace("|", " ").split())
                key = text.casefold().rstrip(".?!…")
                start, stop = round(words[0].start * RATE), round(words[-1].end * RATE)
                duration = (stop - start) / RATE
                confidence = float(np.mean([w.probability for w in words]))
                if (not 3 <= duration <= 15 or stop > reader.getnframes()
                        or len(text.split()) < 3 or not any(c.isalpha() for c in text)
                        or key in seen or confidence < .75):
                    dropped += 1
                    continue
                name = f"voice_{len(rows)+1:05d}.wav"
                speech_start, speech_stop = start, stop
                start, stop = _padded_bounds(start, stop, reader.getnframes(), holdout)
                duration = (stop - start) / RATE
                _cut(reader, raw / name, start, stop)
                provenance = {"file_name": name, "source": "../source.wav", "text": text,
                              "start": start / RATE, "end": stop / RATE,
                              "speech_start": speech_start / RATE, "speech_end": speech_stop / RATE,
                              "seconds": duration, "confidence_mean": confidence,
                              "confidence_min": float(min(w.probability for w in words)),
                              "words": [_word_record(w) for w in words]}
                manifest.write(json.dumps(provenance, ensure_ascii=False) + "\n")
                rows.append(f"{name}|{text}\n")
                seen.add(key)
                seconds += duration
        if not rows:
            raise ValueError("Không đủ đoạn nói rõ để tạo tập dữ liệu. Hãy kiểm tra bản thu.")
        (stage / "metadata.csv").write_text("".join(rows), encoding="utf-8")
        (stage / "asr.json").write_text(json.dumps(
            {"model": model, "device": device, "compute_type": compute_type,
             "language": "vi", "beam_size": 5, "reference_holdout": holdout},
            ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(dest)
    return {"clips": len(rows), "seconds": round(seconds, 3), "dropped": dropped,
            "source_seconds": round(length, 3), "asr_model": model, "asr_device": device}

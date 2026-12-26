"""Worker started by longvoice.py inside the per-machine Python environment."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import wave

from .runtime import configure
from .transfer import write_json


def block_outgoing(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise OSError("LongVoice đang kiểm thử ngoại tuyến.")


def execute(job: dict):
    if job.get("offline"):
        configure(True)
        sys.addaudithook(block_outgoing)
    folder = Path(job["folder"])
    if job["task"] == "prepare":
        from .audio import prepare
        prepare(Path(job["source"]), folder)
        with wave.open(str(folder / "source.wav"), "rb") as r:
            return {"seconds": r.getnframes() / r.getframerate()}
    if job["task"] == "dataset":
        from .audio import dataset
        return dataset(folder, job["asr"], device=job.get("asr_device", "cpu"))
    if job["task"] == "speech":
        from .speech import synthesize
        return synthesize(
            job["text"], Path(job["out"]), reference=folder / "ref.wav",
            merged=folder / "merged" if job["tuned"] else None,
            device=job["device"], check_similarity=job["preview"],
            progress=lambda i, n: print(f"Đã tạo {i}/{n} đoạn.", flush=True))
    raise ValueError("Tác vụ không xác định.")


if __name__ == "__main__":
    params = json.load(sys.stdin)
    result = execute(params)
    write_json(Path(sys.argv[1]), result)

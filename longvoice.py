"""LongVoice. Run using Python 3.11+ from the source tree. Instructions in AGENTS.md."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile

from lv import runtime, training
from lv.transfer import digest, pack, unpack, write_json

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".longvoice"
OUTPUT = ROOT / "output"
AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".mp4", ".webm", ".wma"}
PREVIEW = "Sáng nay, tôi pha một ấm trà rồi ngồi ngoài hiên. Ở quê, tôi thích nhất những lúc thế này."
CHECK = "Sau cơn mưa, hàng cây trước nhà trông xanh hơn hẳn."


def stamp():
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def worker(task, folder, *, kind="onnx", offline=False, **kwargs):
    py = runtime.ensure(STATE, kind, task == "dataset", offline)
    info = dict(task=task, folder=str(folder), offline=offline, **kwargs)
    # Pipe UTF-8 input rather than putting any narration on the process command line.
    with tempfile.TemporaryDirectory(dir=STATE) as d:
        result = Path(d) / "result.json"
        cmd = [str(py), "-X", "utf8", "-m", "lv.worker", str(result)]
        env = os.environ.copy()
        for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        subprocess.run(cmd, input=json.dumps(info, ensure_ascii=False).encode("utf-8"),
                       check=True, cwd=ROOT, env=env)
        return load(result)


def render(folder, text, out, *, tuned, device, offline, preview=False):
    kind = "cuda" if device == "cuda" else ("pytorch" if tuned else "onnx")
    return worker("speech", folder, kind=kind, offline=offline, text=text, out=str(out),
                  device=device, tuned=tuned, preview=preview)


def enroll(folder, voice, args):
    print("Đang chọn mẫu nói rõ nhất từ bản thu.", flush=True)
    src = worker("prepare", folder, offline=args.offline, source=str(voice))
    info = {"duration": round(src["seconds"], 3), "training": "off"}
    want = args.train != "off" and src["seconds"] >= 600
    if want and args.device == "cuda" and not args.offline:
        try:
            print("Đang chép lời cục bộ và tách các câu huấn luyện.", flush=True)
            data = worker("dataset", folder, kind="cuda", asr=args.asr, asr_device="cuda")
            info["dataset"] = data
            if data["clips"] < 100 or data["seconds"] < 600:
                info["training"] = "not_enough_clean_data"
                print("Ít hơn 100 câu hoặc 600 giây dữ liệu đã lọc. Dùng mẫu tham chiếu.")
            else:
                model = training.train(folder / "dataset", folder / "ref.wav",
                                       STATE / "jobs", repo=args.repo)
                shutil.copytree(model, folder / "merged")
                info["training"] = "merged"
        except Exception as exc:
            info["training"] = "error"
            info["reason"] = str(exc)[-1000:]
            print(f"CHÚ Ý. Huấn luyện chưa hoàn tất. {exc}", file=sys.stderr)
            if (folder / "merged").exists():
                (folder / "merged").rename(folder / "incomplete")
    elif args.train != "off":
        info["training"] = "short_recording" if not want else "needs_cuda_online"
    if args.train == "required" and info["training"] != "merged":
        write_json(folder / "training.json", info)
        raise RuntimeError(f"Phiên này yêu cầu LoRA. Chưa tạo được mô hình. {info['training']}")
    print("Huấn luyện:", info["training"])
    return info


def audit(folder, args):
    """Choose between two versions of the SAME voice, never a preset or cloud API."""
    run = folder / ("test-" + stamp())
    run.mkdir()
    scores = {}
    for mode in ("reference", "merged"):
        tuned = mode == "merged"
        if tuned and not (folder / "merged").is_dir():
            continue
        try:
            out = run / (mode + ".wav")
            test = render(folder, PREVIEW, out, tuned=tuned, device=args.device,
                          offline=args.offline, preview=True)
            test["preview"] = str(out)
            # A new process must work after model caches have been populated.
            if not args.offline:
                offline = run / (mode + "-offline.wav")
                try:
                    render(folder, CHECK, offline, tuned=tuned, device=args.device, offline=True)
                    test["offline"] = True
                except Exception as exc:
                    test.update(offline=False, offline_error=str(exc))
                    print(f"CẢNH BÁO. Chưa xác nhận ngoại tuyến cho {mode}. {exc}", file=sys.stderr)
            else:
                test["offline"] = True
            scores[mode] = test
        except Exception as exc:
            print(f"Không tạo được mẫu thử {mode}. {exc}", file=sys.stderr)
            scores[mode] = {"error": str(exc)}
    write_json(run / "checks.json", scores)
    usable = [m for m in scores if "error" not in scores[m]]
    if not usable:
        raise RuntimeError(f"Không có giọng cá nhân hoạt động. Xem {run / 'checks.json'}.")
    ready = [m for m in usable if scores[m]["offline"]] or usable
    selected = ready[-1]
    if len(ready) == 2:
        ref = scores["reference"].get("similarity")
        trained = scores["merged"].get("similarity")
        if ref is not None and trained is not None and ref > trained:
            selected = "reference"
    if "merged" in scores and selected != "merged":
        print("CHÚ Ý. Đang dùng bản clone từ mẫu gốc. Xem kết quả so sánh tại", run)
    print(f"Đã chọn {selected}. Bản nghe thử nằm trong {run}")
    return {"mode": selected, "checks": scores, "device": args.device}


def read_script(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def unique_input(extensions):
    hits = sorted(p for p in (ROOT / "input").glob("*")
                  if p.is_file() and p.suffix.lower() in extensions and not p.name.startswith("."))
    if len(hits) > 1:
        raise ValueError("Có nhiều đầu vào. Codex hãy chỉ định tệp cần dùng với --voice hoặc --text.")
    return hits[0] if hits else None


def exchange_dir(args):
    if args.share:
        return args.share.resolve()
    cfg = ROOT / "local-share.txt"
    value = os.environ.get("LONGVOICE_SHARE") or (
        cfg.read_text(encoding="utf-8-sig").strip() if cfg.is_file() else "")
    if value:
        p = Path(value)
        if not p.is_absolute():
            raise ValueError("Thư mục trung chuyển cần đường dẫn tuyệt đối.")
        return p
    return ROOT / "exchange"


def resolve_inputs(args):
    if not (args.voice or args.bundle or args.stdin or args.text or args.check):
        args.voice = unique_input(AUDIO)
        args.text = unique_input({".txt"})
    if args.stdin:
        text = sys.stdin.buffer.read().decode("utf-8-sig")
    else:
        text = read_script(args.text) if args.text else None
    if text is not None and not any(c.isalnum() for c in text):
        raise ValueError("Cần văn bản có nội dung để đọc.")
    return text


def execute(args):
    runtime.configure(args.offline)
    if args.device == "auto":
        args.device = "cuda" if runtime.has_cuda() else "cpu"
    active = STATE / "active.json"
    if args.doctor:
        print(json.dumps({"device": args.device, "python": sys.version.split()[0],
                          "uv": shutil.which("uv"), "git": shutil.which("git"),
                          "profile": load(active)["folder"] if active.exists() else None,
                          "free_GiB": round(shutil.disk_usage(ROOT).free/2**30, 1)},
                         ensure_ascii=False, indent=2))
        return 0
    if args.train == "required" and not args.voice:
        raise ValueError("--train required cần bản thu qua --voice.")
    text = resolve_inputs(args)
    share = ROOT / 'exchange' if args.offline else exchange_dir(args)
    current = load(active) if active.is_file() else {}
    if not args.voice and not args.bundle and not current:
        incoming = list(share.glob("LongVoice-*.lv.zip"))
        if not incoming and share != ROOT / "exchange":
            incoming = list((ROOT / "exchange").glob("LongVoice-*.lv.zip"))
        if len(incoming) > 1:
            raise ValueError("Nhiều gói giọng. Codex hãy chọn đúng bản bàn giao bằng --bundle.")
        if incoming:
            args.bundle = incoming[0]
        elif text is not None:
            args.voice = unique_input(AUDIO)
    incoming = args.voice or args.bundle
    if args.kit and not args.voice:
        raise ValueError("--kit cần bản thu mới hoặc bản thu đã dùng trên PC qua --voice.")
    if not current and not incoming:
        raise ValueError("Cần một bản thu giọng của bạn hoặc gói giọng từ máy RTX 4060.")
    if args.offline and args.train == "required":
        raise ValueError("Cần chuẩn bị LoRA trên máy RTX khi có mạng.")
    identity = digest(incoming) if incoming else current["key"]
    fresh = identity != current.get("key") or bool(args.retry and incoming) or (
        args.train == "required" and current.get("training") != "merged")
    if fresh:
        name = stamp()
        folder = STATE / "profiles" / name
        folder.parent.mkdir(exist_ok=True, parents=True)
        info = {"key": identity, "folder": name}
        if args.bundle:
            unpack(args.bundle, folder)
            info["training"] = "imported_merged" if (folder / "merged").is_dir() else "imported_reference"
        else:
            info.update(enroll(folder, args.voice.resolve(), args))
        write_json(folder / "source-info.json", info)
    else:
        info = current.copy()
        name = info["folder"]
        folder = STATE / "profiles" / name
    if fresh or args.check or args.device != info.get("device"):
        info.update(audit(folder, args))
        if args.train == "required" and "error" in info.get("checks", {}).get("merged", {}):
            raise RuntimeError("Mô hình đã huấn luyện chưa chạy được. Giữ nguyên hồ sơ trước.")
        write_json(active, info)
    if args.voice and args.offline:
        print("Giọng đã đăng ký cục bộ, bỏ qua bàn giao khi chạy --offline.")
    if args.voice and not args.offline:
        dest = share / f"LongVoice-{name}.lv.zip"
        local = ROOT / "exchange" / dest.name
        if not local.is_file():
            model = folder / "merged"
            pack(folder / "ref.wav", model if model.is_dir() else None, local)
        print("Gói riêng tư:", local)
        if args.kit:
            from kit import build
            kit = local.parent / f"Zenbook-{name}.zip"
            if not kit.exists():
                build(kit, local)
            print("Gói mã nguồn kèm giọng cho Zenbook:", kit)
        if local.resolve() != dest.resolve():
            if not share.is_dir():
                print(f"Chưa kết nối thư mục đã chọn {share}. Gói còn lưu cục bộ.", file=sys.stderr)
            else:
                if not dest.exists():
                    part = share / ("." + uuid.uuid4().hex + ".part")
                    try:
                        shutil.copyfile(local, part)
                        if digest(local) != digest(part):
                            raise ValueError("Lỗi kiểm tra dữ liệu khi chuyển gói.")
                        part.rename(dest)
                    finally:
                        part.unlink(missing_ok=True)
                if digest(local) != digest(dest):
                    raise ValueError("Tệp đích khác bản cục bộ. Giữ nguyên cả hai.")
                print("Đã bàn giao:", dest)
    if args.train == "required" and info.get("training") != "merged":
        raise RuntimeError("Chưa có mô hình sau huấn luyện.")
    mode = info["mode"] if args.mode == "auto" else args.mode
    offline_ok = info["checks"].get(mode, {}).get("offline", False)
    if mode == "merged" and not (folder / "merged").is_dir():
        raise RuntimeError("Hồ sơ này chưa có mô hình đã huấn luyện.")
    print("Chế độ:", mode, "| Thiết bị:", args.device, "| Kiểm thử offline:", offline_ok)
    if text is not None:
        file = OUTPUT / ("speech-" + stamp() + ".wav")
        metrics = render(folder, text, file, tuned=mode == "merged",
                         device=args.device, offline=args.offline or offline_ok)
        metrics.update(profile=name, characters=len(text))
        write_json(file.with_suffix(".json"), metrics)
        print(f"WAV: {file}\n{metrics['seconds']} giây, {metrics['sample_rate']} Hz.")
    else:
        print("Hồ sơ sẵn sàng. Chờ kịch bản.")
    return 0


def parser():
    cli = argparse.ArgumentParser(description="Tạo lời kể bằng giọng cá nhân với VieNeu v3 Turbo.")
    p = cli.add_mutually_exclusive_group()
    p.add_argument("--voice", type=Path, help="Bản ghi một người nói.")
    p.add_argument("--bundle", type=Path, help="Gói *.lv.zip cá nhân nhận từ PC tin cậy.")
    p = cli.add_mutually_exclusive_group()
    p.add_argument("--text", type=Path, help="Kịch bản UTF-8 hoặc UTF-16.")
    p.add_argument("--stdin", action="store_true", help="Đọc UTF-8 từ đầu vào chuẩn.")
    cli.add_argument("--kit", action="store_true", help="Kèm thêm một ZIP mã nguồn và giọng cho Zenbook tại PC.")
    cli.add_argument("--share", type=Path, help="Thư mục chung được chủ máy chỉ định.")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument("--train", choices=["auto", "off", "required"], default="auto")
    cli.add_argument("--mode", choices=["auto", "reference", "merged"], default="auto")
    cli.add_argument("--asr", default="small", help="Mô hình nhận dạng giọng nói cục bộ.")
    cli.add_argument("--repo", type=Path, help="Bản sao mã nguồn VieNeu-TTS để huấn luyện.")
    cli.add_argument("--offline", action="store_true", help="Dùng bộ chạy và mô hình đã có trên máy.")
    cli.add_argument("--retry", action="store_true", help="Tạo lại với nguồn chỉ định dù đã đăng ký.")
    cli.add_argument("--check", action="store_true", help="Kiểm tra lại các bản của giọng đã lưu.")
    cli.add_argument("--doctor", action="store_true", help="Kiểm tra máy, không cài gì.")
    return cli


if __name__ == "__main__":
    try:
        raise SystemExit(execute(parser().parse_args()))
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f"LongVoice: {exc}", file=sys.stderr)
        raise SystemExit(1)

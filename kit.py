"""Build a private, single-file handoff containing source and one selected voice."""
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
import uuid

ROOT = Path(__file__).resolve().parent
CODE = ("AGENTS.md", "README.md", "ZENBOOK.md", ".gitignore", "kit.py", "longvoice.py",
        "requirements.txt", "requirements/base.txt", "requirements/asr.txt",
        "requirements/torch.txt", "requirements/pytorch.txt",
        "lv/__init__.py", "lv/audio.py", "lv/runtime.py", "lv/speech.py",
        "lv/training.py", "lv/transfer.py", "lv/worker.py", "tests/__init__.py",
        "tests/test_flow.py", "tests/test_training.py", "tests/test_speech.py",
        "tests/test_audio.py")


def build(dest, profile=None):
    if dest.exists():
        raise FileExistsError(dest)
    temp = dest.with_name("." + uuid.uuid4().hex + ".part")
    try:
        with ZipFile(temp, "x", ZIP_STORED) as z:
            for item in CODE:
                z.write(ROOT / item, "LongVoice/" + item)
            for folder in ("input", "output", "exchange"):
                z.writestr(f"LongVoice/{folder}/", b"")
            if profile:
                if not profile.name.startswith("LongVoice-") or not profile.name.endswith(".lv.zip"):
                    raise ValueError("Cần gói riêng *.lv.zip vừa tạo từ PC.")
                with ZipFile(profile) as data:
                    if data.testzip() is not None or "manifest.json" not in data.namelist():
                        raise ValueError("Gói giọng không toàn vẹn.")
                z.write(profile, "LongVoice/exchange/" + profile.name)
        temp.rename(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('python kit.py "exchange/LongVoice-....lv.zip"')
    voice = Path(sys.argv[1]).resolve(strict=True)
    dest = voice.parent / voice.name.replace("LongVoice-", "Zenbook-").replace(".lv.zip", ".zip")
    print(build(dest, voice))

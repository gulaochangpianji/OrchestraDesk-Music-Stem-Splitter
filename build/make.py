"""Use Python 3.11+ and Go 1.23+ from the project root to build a Windows executable."""

import hashlib
import os
import shutil
import subprocess as sp
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
os.chdir(root)
out = Path("deliver")
out.mkdir(exist_ok=True)
stage = Path("win-runtime")
for name in [
    "python.exe",
    "ffmpeg.exe",
    "PySide6/QtCore.pyd",
    "models/bs/woodwind.onnx",
    "models/strings.onnx",
]:
    if not (stage / name).is_file():
        raise SystemExit("Missing Windows runtime file: " + name)
for src in Path("runtime").glob("*.py"):
    shutil.copy2(src, stage / src.name)
    (stage / "source").mkdir(exist_ok=True)
    shutil.copy2(src, stage / "source" / src.name)
for src in Path("build").glob("*"):
    if src.is_file() and src.suffix in (
        ".py",
        ".go",
        ".mod",
        ".sha256",
        ".ico",
        ".manifest",
        ".syso",
    ):
        (stage / "source/build").mkdir(exist_ok=True)
        shutil.copy2(src, stage / "source/build" / src.name)
for src, name in [
    ("NOTICE.txt", "NOTICE.txt"),
    ("LICENSE", "AGPL-3.0.txt"),
    ("docs/guide.txt", "使用说明.txt"),
]:
    shutil.copy2(src, stage / name)
f = Path("payload.zip")
with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
    for p in sorted(stage.rglob("*")):
        if p.is_symlink():
            raise ValueError("No symlinks allowed in runtime")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".whl"):
            z.write(p, p.relative_to(stage))
with f.open("rb") as fd:
    checksum = hashlib.file_digest(fd, "sha256").hexdigest()
for platform, target in [
    ("windows", "deliver/OrchestraDesk_3.1.exe"),
    ("linux", "test-extract"),
]:
    if platform == "linux" and not sys.platform.startswith("linux"):
        continue
    flags = "-s -w -X main.payloadSize=%d -X main.checksum=%s" % (
        f.stat().st_size,
        checksum,
    )
    if platform == "windows":
        flags += " -H=windowsgui"
    sp.run(
        [
            "go",
            "build",
            "-trimpath",
            "-buildvcs=false",
            "-ldflags",
            flags,
            "-o",
            "launcher-" + platform,
            ".",
        ],
        cwd="build",
        env={**os.environ, "GOOS": platform, "GOARCH": "amd64", "CGO_ENABLED": "0"},
        check=True,
    )
    shutil.copy2("build/launcher-" + platform, target)
    with open(target, "ab") as o, f.open("rb") as i:
        shutil.copyfileobj(i, o)
    print(target, Path(target).stat().st_size, flush=True)

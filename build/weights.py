"""Download published checkpoints with pinned SHA-256; convert on the developer machine."""

import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
dest = here.parent / "runtime" / "models" / "bs"
base = "https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/main/v1/"
cache = here.parent / "weights"
cache.mkdir(exist_ok=True)
for line in (here / "checkpoints.sha256").read_text().splitlines():
    sha, name = line.split()
    f = cache / name
    stem = {"mega": "piano", "bows": "bowed_strings"}.get(f.stem, f.stem)
    if not f.exists():
        print("Downloading", stem, flush=True)
        urllib.request.urlretrieve(
            base + "bs_mega_53stem_" + stem + "_mvsep.ckpt", str(f) + ".part"
        )
        Path(str(f) + ".part").replace(f)
    with f.open("rb") as fd:
        if hashlib.file_digest(fd, "sha256").hexdigest() != sha:
            raise ValueError("Unexpected SHA256: " + name)
subprocess.run(
    [sys.executable, str(here / "convert.py"), str(cache), str(dest)], check=True
)

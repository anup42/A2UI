"""Rebuild the APK's embedded, pinned SM8850 llama.cpp native runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
TAG = "b12079"
DIGEST = "1873210bfd4b88034fbdb573ab777182c1770adebb0e8b64015d4c67de6d6bc6"
LIBRARIES = ("ggml-base", "ggml-cpu", "ggml-hexagon", "ggml-htp-v81", "ggml-opencl",
             "ggml-rpc", "ggml", "llama-common", "llama-server-impl", "llama", "mtmd")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="upstream Android arm64 Snapdragon .tar.gz")
    parser.add_argument("ndk", type=Path, help="Android NDK 28.2.13676358")
    args = parser.parse_args()
    with args.archive.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected upstream Snapdragon tarball SHA-256")
    host_tools, = (args.ndk / "toolchains/llvm/prebuilt").glob("*/bin")
    suffix = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        with tarfile.open(args.archive, "r:gz") as archive:
            for lib in LIBRARIES:
                filename = f"lib{lib}.so"
                with archive.extractfile(f"llama-{TAG}/lib/{filename}") as src, (stage / filename).open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                if lib != "ggml-htp-v81":
                    subprocess.run([host_tools / ("llvm-strip" + suffix), "--strip-all", stage / filename], check=True)
            (ROOT / "LICENSE.llama.cpp").write_bytes(archive.extractfile(f"llama-{TAG}/LICENSE").read())
        subprocess.run([host_tools / ("clang" + suffix), "--target=aarch64-linux-android26", "-Oz",
                        "-Wl,-z,max-page-size=16384", "-Wl,-s", "-Wl,--allow-shlib-undefined",
                        str(ROOT / "launcher.c"), "-L", stage, "-lllama-server-impl",
                        "-o", stage / "libgenuicraft-llama-worker.so"], check=True)
        with zipfile.ZipFile(ROOT / "runtime-b12079.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for file in sorted(stage.glob("*.so")):
                entry = zipfile.ZipInfo("arm64-v8a/" + file.name, (2026, 1, 1, 0, 0, 0))
                entry.create_system = 0
                entry.external_attr = 0o100755 << 16
                bundle.writestr(entry, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    main()

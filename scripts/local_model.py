"""Optional CPU demo setup on Linux x86-64. No files are installed system-wide."""

import hashlib
import platform
import tarfile
import urllib.request
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / ".local"
MODEL = (
    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
)
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13774/llama-b13774-bin-ubuntu-x64.tar.gz"


def download(url, target, expected):
    if target.exists() and digest(target) == expected:
        return
    temp = target.with_suffix(".part")
    print("Downloading", target.name)
    urllib.request.urlretrieve(url, temp)
    if digest(temp) != expected:
        raise ValueError(f"Unexpected checksum for {target.name}")
    temp.replace(target)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


if __name__ == "__main__":
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit(
            "This bundled CPU runtime requires Linux x86-64. Set VLLM_BASE_URL for an existing server."
        )
    LOCAL.mkdir(exist_ok=True)
    download(
        MODEL,
        LOCAL / "qwen.gguf",
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    )
    bundle = LOCAL / "llama.tar.gz"
    download(
        LLAMA,
        bundle,
        "3f7482989272498f94dd3759f2fd598a26a870082182c38808f1c4467baf80da",
    )
    if not (LOCAL / "llama/llama-server").is_file():
        with tarfile.open(bundle) as archive:
            folder = archive.getnames()[0].split("/")[0]
            archive.extractall(LOCAL, filter="data")
        (LOCAL / folder).rename(LOCAL / "llama")

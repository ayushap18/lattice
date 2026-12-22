"""Fetch the exact public BF16 release used by the local text decoder."""

from hashlib import file_digest
from pathlib import Path

REPO = "mlx-community/Qwen3.5-0.8B-bf16"
REVISION = "3067585164dbcc505eec73d554349de6a27571a4"
ROOT = Path(__file__).resolve().parent / "model"
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    "tokenizer_config.json": "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "model.safetensors.index.json": "6206ca8d8ed473d20606f71f171d65abb56e4c7826051c07a75af5bf050b2724",
    "model.safetensors": "46179bc9809bd667b67a0847af7a3d410fe163f1371eb8f4cc2dedc167072666",
}


def main():
    ROOT.mkdir(exist_ok=True)
    for filename, expected in FILES.items():
        path = ROOT / filename
        if not path.exists():
            from huggingface_hub import hf_hub_download

            print(f"Downloading {filename} from {REPO}", flush=True)
            hf_hub_download(
                REPO, filename, revision=REVISION, local_dir=ROOT, token=False
            )
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise SystemExit(
                f"{path} differs from the tested release. Move it aside and retry."
            )
        print(f"Verified {filename}")
    print("Ready. Run python server.py --open")


if __name__ == "__main__":
    main()

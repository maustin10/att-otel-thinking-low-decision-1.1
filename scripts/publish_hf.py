from __future__ import annotations

import argparse
import os
from pathlib import Path


def clear_proxy_env() -> None:
    for proxy_var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(proxy_var, None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish AT&T OTel thinking-low decision 1.1 weights bundle to Hugging Face"
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face repo id, e.g. <org>/att-otel-thinking-low-decision-1.1",
    )
    parser.add_argument(
        "--local-dir",
        default=str(Path(__file__).resolve().parents[2] / "hf-repo"),
    )
    parser.add_argument("--public", action="store_true")
    parser.add_argument(
        "--commit-message",
        default="Upload AT&T OTel thinking-low decision 1.1 PEFT adapters and frozen gate config",
    )
    args = parser.parse_args()

    clear_proxy_env()
    from huggingface_hub import HfApi

    local_dir = Path(args.local_dir).resolve()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Missing HF bundle directory: {local_dir}")

    api = HfApi()
    private = not args.public
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=args.commit_message,
    )
    visibility = "public" if args.public else "private"
    print(f"Uploaded {local_dir} to https://huggingface.co/{args.repo_id} ({visibility})")


if __name__ == "__main__":
    main()

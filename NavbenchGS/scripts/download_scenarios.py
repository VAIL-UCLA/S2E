"""Download NavBench-GS 3D-GS scenarios from HuggingFace."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "UCLA-VAIL/NavBenchGS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/NavBenchGS"),
        help="Destination directory (default: data/NavBenchGS)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Dataset revision or branch (default: main)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HuggingFace access token (falls back to cached login / HF_TOKEN env)",
    )
    args = parser.parse_args()

    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(args.output_dir),
        token=args.token,
    )
    print(f"Downloaded NavBench-GS to {path}")


if __name__ == "__main__":
    main()

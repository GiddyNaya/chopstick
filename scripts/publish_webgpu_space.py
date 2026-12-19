"""Create or update the static Hugging Face Space that hosts the in-browser demo.

    hf auth login                       # once
    python scripts/publish_webgpu_space.py [--repo OWNER/NAME]

Uploads webgpu/ as a static Space: the page, its script and styles, and
webgpu/SPACE_README.md as the Space's README (its settings, including the
headers that let the page use several processor threads). Nothing is built
and nothing runs on Hugging Face: visitors' browsers do all the work.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REPO = re.search(r'^HF_REPO = "(.+)"$', (ROOT / "chopstick" / "config.py").read_text(), re.M).group(1)
PAGE = ["index.html", "app.js", "style.css", "capture.js"]


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=HF_REPO, help="Space id; defaults to the model's id")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.repo, repo_type="space", space_sdk="static", exist_ok=True)
    for name in PAGE:
        api.upload_file(
            path_or_fileobj=ROOT / "webgpu" / name,
            path_in_repo=name,
            repo_id=args.repo,
            repo_type="space",
            commit_message="Update the in-browser Chopstick v1 demo",
        )
    api.upload_file(
        path_or_fileobj=ROOT / "webgpu" / "SPACE_README.md",
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="space",
        commit_message="Update the Space's card",
    )
    print(f"https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()

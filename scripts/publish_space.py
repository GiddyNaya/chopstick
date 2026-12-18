"""Create or update the Hugging Face Space that hosts the browser demo.

    hf auth login                       # once
    python scripts/publish_space.py [--repo OWNER/NAME]

Uploads the contents of space/ (a Dockerfile and the Space's README). The
Space then builds itself: the Dockerfile fetches the code from GitHub at the
commit it names and the weights from the model repository.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REPO = re.search(r'^HF_REPO = "(.+)"$', (ROOT / "chopstick" / "config.py").read_text(), re.M).group(1)


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=HF_REPO, help="Space id; defaults to the model's id")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="space",
        folder_path=ROOT / "space",
        commit_message="Update the Chopstick v1 demo",
    )
    print(f"https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()

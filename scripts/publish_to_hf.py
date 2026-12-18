"""Upload the model to its Hugging Face repository.

    hf auth login                         # once
    python scripts/publish_to_hf.py [--repo OWNER/NAME] [--private] [--card-only]

Uploads what a user of the model needs and nothing else:

    config.json, NOTICE
    asr/  llm/  tts/                      the three networks and the voices
    samples/                              the demo conversation and the voice clips
    huggingface/README.md  ->  README.md  the model card

The code stays on GitHub. `--card-only` skips the weights and samples (it is
what the GitHub Action runs).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Read rather than imported, so this runs with only huggingface_hub installed.
HF_REPO = re.search(r'^HF_REPO = "(.+)"$', (ROOT / "chopstick" / "config.py").read_text(), re.M).group(1)

WEIGHTS = ["asr/**", "llm/**", "tts/**", "samples/**"]
SMALL = ["config.json", "NOTICE"]


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=HF_REPO)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--card-only", action="store_true")
    args = parser.parse_args()
    if "YOUR_HF_NAME" in args.repo:
        sys.exit("Set the repository first: python scripts/set_repo_names.py --hf NAME --github NAME")

    if not args.card_only:
        missing = [
            name
            for name in ("asr/encoder.ort", "llm", "tts/model.q8.gguf", "tts/voices", "samples/voices")
            if not (ROOT / name).exists()
        ]
        if missing:
            sys.exit(f"missing {missing}: run scripts/build_model.py and scripts/make_voice_samples.py")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        folder_path=ROOT,
        allow_patterns=SMALL if args.card_only else SMALL + WEIGHTS,
        ignore_patterns=["**/.cache/**", "**/.DS_Store", "samples/**/index.html"],
        commit_message="Update model card files" if args.card_only else "Upload Chopstick v1",
    )
    api.upload_file(
        repo_id=args.repo,
        path_or_fileobj=ROOT / "huggingface" / "README.md",
        path_in_repo="README.md",
        commit_message="Update model card",
    )
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()

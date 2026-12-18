"""Fill in where the project lives, everywhere it is mentioned.

    python scripts/set_repo_names.py --hf HF_USER --github GITHUB_USER

Replaces the placeholders YOUR_HF_NAME and YOUR_GITHUB_NAME in the docs, the
package metadata and the code, then regenerates the model card's audio players
so they point at the Hugging Face repository. Run it once, before the first
commit. To rename later, pass --from-hf / --from-github with the old names.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "README.md",
    "huggingface/README.md",
    "pyproject.toml",
    "chopstick/config.py",
    "ios/README.md",
    "android/README.md",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hf", required=True, help="Hugging Face user or organisation")
    parser.add_argument("--github", required=True, help="GitHub user or organisation")
    parser.add_argument("--from-hf", default="YOUR_HF_NAME")
    parser.add_argument("--from-github", default="YOUR_GITHUB_NAME")
    args = parser.parse_args()

    for name in FILES:
        path = ROOT / name
        if not path.exists():
            continue
        text = path.read_text()
        changed = text.replace(args.from_hf, args.hf).replace(args.from_github, args.github)
        if changed != text:
            path.write_text(changed)
            print("updated", name)

    if (ROOT / "tts" / "voices.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_voice_samples.py")], check=True)
    else:
        print("voices not present; run scripts/make_voice_samples.py after scripts/build_model.py")


if __name__ == "__main__":
    main()

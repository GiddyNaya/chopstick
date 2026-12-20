"""Fetch the three quantized checkpoints into this repository.

    python scripts/build_model.py [--out DIR]

    config.json                              pipeline + turn-detection settings
    asr/   Moonshine Tiny streaming, 8-bit .ort           45 MB
    llm/   LFM2.5-1.2B-Instruct-Q4_K_M.gguf              731 MB
    tts/   Phonon 31m, model.q8.gguf                      65 MB
    tts/voices/   all 42 English Phonon voices             11 MB

Only needed when the weights are not in the checkout (for example after cloning
from GitHub rather than from the Hugging Face Hub).

Files that are already there are kept, so it is safe to re-run. After this the
model loads with no network access.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chopstick.config import CONFIG_NAME, Config  # noqa: E402

LLM_REPO = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF"
PHONON_REPO = "gradium/phonon-31m-en"
PHONON_FILES = ("config.json", "tokenizer.json", "model.q8.gguf", "default-voice.safetensors")
# Gradium's voice catalog, pinned. Each voice is a 256 KB speaker embedding.
VOICES_REPO = "gradium/phonon-voices"
VOICES_REVISION = "48cc4f312168a83651a71485b58640f09ad4bc36"


def fetch_voices(tts: Path) -> None:
    """Copy every English catalog voice to tts/voices/<Name>.safetensors and
    write tts/voices.json, which describes them."""
    from huggingface_hub import hf_hub_download

    index = hf_hub_download(VOICES_REPO, "voices.jsonl", revision=VOICES_REVISION)
    rows = [json.loads(line) for line in Path(index).read_text().splitlines() if line.strip()]
    english = [row for row in rows if row["language"] == "en"]
    folder = tts / "voices"
    folder.mkdir(exist_ok=True)
    for row in english:
        target = folder / f"{row['name']}.safetensors"
        if not target.exists():
            source = hf_hub_download(VOICES_REPO, row["filename"], revision=VOICES_REVISION)
            shutil.copyfile(source, target)
    listing = [
        {key: row.get(key, "") for key in ("name", "locale", "gender", "age", "description")}
        for row in english
    ]
    (tts / "voices.json").write_text(json.dumps(listing, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(ROOT))
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    config = Config()

    asr = out / config.asr.path
    if not (asr / "encoder.ort").exists():
        from moonshine_voice import ModelArch, get_model_for_language

        print("Moonshine Tiny (streaming, quantized)…")
        with tempfile.TemporaryDirectory() as cache:
            path, _ = get_model_for_language("en", ModelArch.TINY_STREAMING, cache_root=Path(cache))
            shutil.copytree(path, asr, dirs_exist_ok=True)

    llm = out / config.llm.path
    if not llm.exists():
        from huggingface_hub import hf_hub_download

        print("LFM2.5 1.2B Instruct Q4_K_M…")
        hf_hub_download(LLM_REPO, llm.name, local_dir=llm.parent)
        hf_hub_download(LLM_REPO, "LICENSE", local_dir=llm.parent)  # it travels with the weights

    tts = out / config.tts.path
    missing = [name for name in PHONON_FILES if not (tts / name).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        print("Phonon 31m q8…")
        for name in missing:
            hf_hub_download(PHONON_REPO, name, local_dir=tts)

    if not (tts / "voices.json").exists():
        print("Phonon English voices…")
        fetch_voices(tts)

    for folder in (asr, llm.parent, tts):
        shutil.rmtree(folder / ".cache", ignore_errors=True)
    if not (out / CONFIG_NAME).exists():
        config.save(out)

    size = sum(f.stat().st_size for d in (asr, llm.parent, tts) for f in d.rglob("*") if f.is_file())
    print(f"{out}  ({size / 1e6:.0f} MB of weights)")


if __name__ == "__main__":
    main()

"""Speak one sample line in every bundled voice and write a listening page.

    python scripts/make_voice_samples.py [--repo OWNER/NAME]

  samples/voices/<voice>.wav     one clip per voice
  samples/voices/index.html      all voices with audio players (served by the web demo at /voices/)
  huggingface/README.md          the model card's "Voice samples" section and demo conversation
                                 player, between their start/end marker comments

The model card's audio players use full Hugging Face addresses
(https://huggingface.co/OWNER/NAME/resolve/main/samples/...), so they play
wherever the card is shown. The repository comes from chopstick/config.py
unless --repo is given.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chopstick.config import GITHUB_REPO, HF_REPO, Config  # noqa: E402
from chopstick.tts import Speaker  # noqa: E402
from chopstick.wav import write_wav  # noqa: E402

OUT = ROOT / "samples" / "voices"
GROUPS = {"en-us": "American", "en-gb": "British", "characters": "Characters"}
LINE = "Hi, I'm {name}. Ask me anything, and I'll answer out loud."


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


START, END = "<!-- voices:start -->", "<!-- voices:end -->"
DEMO_START, DEMO_END = "<!-- demo:start -->", "<!-- demo:end -->"


def fill(readme: str, start: str, end: str, lines: list[str]) -> str:
    """Replace everything between two marker comments (markers included)."""
    if start not in readme or end not in readme:
        raise SystemExit(f"huggingface/README.md has no {start} ... {end} markers to fill")
    head, rest = readme.split(start, 1)
    return head + "\n".join([start, *lines, end]) + rest.split(end, 1)[1]


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=HF_REPO, help="Hugging Face repo id of the model")
    args = parser.parse_args()
    base = f"https://huggingface.co/{args.repo}/resolve/main/samples/voices/"
    card = ROOT / "huggingface" / "README.md"

    config = Config.load(ROOT)
    speaker = Speaker(config.tts, ROOT)
    voices = json.loads((ROOT / config.tts.path / "voices.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)

    for voice in voices:
        pcm = np.concatenate(list(speaker.stream(LINE.format(name=voice["name"]), voice=voice["name"])))
        voice["file"] = f"{slug(voice['name'])}.wav"
        voice["seconds"] = len(pcm) / speaker.sample_rate
        write_wav(OUT / voice["file"], pcm, speaker.sample_rate)

    groups = {label: [v for v in voices if v["locale"] == key] for key, label in GROUPS.items()}

    # ---- README section
    md = [
        START,
        f"{len(voices)} voices available. See "
        "[Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) for more details.",
        "",
    ]
    for label, members in groups.items():
        md += [f"**{label} ({len(members)})**", "", "| Voice | Gender | Description | Sample |", "|---|---|---|---|"]
        for v in members:
            md.append(
                f"| {v['name']} | {v['gender'] or '—'} | {v['description']} "
                # Some Markdown viewers strip <audio>; the link still plays the clip there.
                f"| <audio controls preload=\"none\" src=\"{base}{v['file']}\"></audio> "
                f"[▶ Play]({base}{v['file']}) |"
            )
        md.append("")
    readme = fill(card.read_text(), START, END, md[1:])

    # ---- model card demo players (same address style as the voice clips)
    samples = base.removesuffix("voices/")
    video, audio = samples + "demo_conversation.mp4", samples + "demo_conversation.wav"
    # The title card, shown before the video loads. It lives in the code repository.
    poster = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/assets/demo-video-cover.png"
    readme = fill(
        readme,
        DEMO_START,
        DEMO_END,
        [
            f'<video controls preload="metadata" width="100%" poster="{poster}" src="{video}"></video>',
            "",
            "The same recording as audio only, in stereo with the user on the left channel and the",
            "model on the right:",
            "",
            f'<audio controls preload="none" src="{audio}"></audio> [▶ Play]({audio})',
        ],
    )
    card.write_text(readme)

    # ---- Listening page
    rows = []
    for label, members in groups.items():
        rows.append(f'<h2>{label} <span>{len(members)}</span></h2>\n<ul>')
        for v in members:
            gender = f'<span class="tag">{html.escape(v["gender"])}</span>' if v["gender"] else ""
            rows.append(
                f'<li><div><strong>{html.escape(v["name"])}</strong>{gender}'
                f'<p>{html.escape(v["description"])}</p></div>'
                f'<audio controls preload="none" src="{v["file"]}"></audio></li>'
            )
        rows.append("</ul>")
    page = PAGE.replace("{{count}}", str(len(voices))).replace("{{rows}}", "\n".join(rows))
    (OUT / "index.html").write_text(page)

    total = sum(v["seconds"] for v in voices)
    print(f"{len(voices)} clips, {total:.0f} s of audio, in {OUT}")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chopstick v1 voices</title>
<style>
  :root { --bg:#f6f5f1; --panel:#fff; --ink:#1c1b19; --muted:#6d6a63; --line:#e3e0d8; --accent:#1f6f5c; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#151514; --panel:#1e1e1c; --ink:#eeece6; --muted:#9a968d; --line:#2e2d2a; --accent:#4fb89d; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:820px; margin:0 auto; padding:28px 16px 48px; }
  h1 { margin:0 0 4px; font-size:22px; letter-spacing:-0.01em; }
  .lede { margin:0 0 8px; color:var(--muted); }
  h2 { margin:32px 0 10px; font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }
  h2 span { font-weight:400; }
  ul { list-style:none; margin:0; padding:0; display:grid; gap:8px; }
  li { display:flex; gap:16px; align-items:center; justify-content:space-between; flex-wrap:wrap;
       padding:12px 14px; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
  li > div { flex:1 1 300px; min-width:0; }
  strong { font-weight:650; }
  .tag { margin-left:8px; font-size:12px; color:var(--accent); border:1px solid var(--line); border-radius:999px; padding:1px 8px; }
  p { margin:2px 0 0; font-size:14px; color:var(--muted); }
  audio { flex:0 0 280px; max-width:100%; height:36px; }
  code { font-size:14px; }
</style>
</head>
<body>
<main>
  <h1>Chopstick v1 voices</h1>
  <p class="lede">{{count}} English voices are included with the model. Each clip is the voice saying its own name.
  Use one with <code>voice="Name"</code>. With no voice given, the model uses the same voice as Reuben.</p>
  {{rows}}
</main>
</body>
</html>
"""


if __name__ == "__main__":
    main()

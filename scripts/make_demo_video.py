"""Render the demo conversation as a captioned video.

    pip install pillow            (and ffmpeg on PATH)
    python scripts/make_demo_video.py

  samples/demo_conversation.wav  +  assets/demo_captions.json  ->  samples/demo_conversation.mp4

It opens on assets/demo-video-cover.png as a title card.

The audio is the recording, untouched apart from mixing its two channels (user
left, model right) to the centre. The captions appear word by word as each
side speaks, over a scrolling waveform coloured by who is talking.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "samples" / "demo_conversation.wav"
CAPTIONS = ROOT / "assets" / "demo_captions.json"
OUT = ROOT / "samples" / "demo_conversation.mp4"
# The video opens on this image, so players that show the first frame as a
# thumbnail (GitHub does) show a title card rather than an empty screen. It is
# held until just before the first words, then fades into the conversation.
COVER = ROOT / "assets" / "demo-video-cover.png"
COVER_HOLD, COVER_FADE = 0.45, 0.25

W, H, FPS = 1280, 720, 30
BG = (19, 19, 18)
PANEL = (30, 30, 28)
LINE = (47, 46, 42)
INK = (241, 239, 232)
MUTED = (160, 156, 146)
ACCENT = (79, 184, 157)
USER_BUBBLE = (44, 43, 40)

FONTS = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size: int, face: int = 0) -> ImageFont.FreeTypeFont:
    # 0 regular, 1 bold, 10 medium
    return ImageFont.truetype(FONTS, size, index=face)


TEXT = font(31)
LABEL = font(19, 10)
TITLE = font(30, 1)
SUB = font(22)
TAG = font(20, 2)
CHAPTER = font(22, 10)

PAD_X, PAD_Y, GAP = 26, 18, 16
MAX_TEXT = 700
LINE_H = 42
CHAT_TOP, CHAT_BOTTOM = 106, 548
SIDE = 70


def mix(a: tuple, b: tuple, t: float) -> tuple:
    t = max(0.0, min(1.0, t))
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


class Bubble:
    """One caption: its words, when each is spoken, and how it is laid out."""

    def __init__(self, line: dict, measure: ImageDraw.ImageDraw) -> None:
        self.who = line["who"]
        self.cut = line.get("cut")
        self.start = line["phrases"][0][0]
        self.end = line["phrases"][-1][1]

        # Each word appears part-way through its phrase, in proportion to its length.
        self.words: list[tuple[str, float]] = []
        for start, end, text in line["phrases"]:
            words = text.split()
            total = sum(len(w) for w in words)
            done = 0
            for word in words:
                self.words.append((word, start + (end - start) * done / total))
                done += len(word)

        # Wrap the full text once, so the bubble does not change size as words appear.
        self.rows: list[list[int]] = [[]]
        width = 0.0
        space = measure.textlength(" ", font=TEXT)
        for i, (word, _) in enumerate(self.words):
            w = measure.textlength(word, font=TEXT)
            if self.rows[-1] and width + space + w > MAX_TEXT:
                self.rows.append([])
                width = 0.0
            width += (space if self.rows[-1] else 0) + w
            self.rows[-1].append(i)
        self.text_w = max(
            measure.textlength(" ".join(self.words[i][0] for i in row), font=TEXT) for row in self.rows
        )
        self.tag_w = measure.textlength(self.cut, font=TAG) if self.cut else 0
        self.w = int(max(self.text_w, self.tag_w, 60) + 2 * PAD_X)
        self.h = int(len(self.rows) * LINE_H + 2 * PAD_Y + 24 + (30 if self.cut else 0))

    def draw(self, d: ImageDraw.ImageDraw, top: float, t: float) -> None:
        shown = ease((t - self.start) / 0.25)
        if shown <= 0:
            return
        faded = self.cut is not None and t > self.end + 0.2
        x = W - SIDE - self.w if self.who == "user" else SIDE
        y = top
        fill = USER_BUBBLE if self.who == "user" else PANEL
        d.rounded_rectangle(
            [x, y, x + self.w, y + self.h], radius=20, fill=mix(BG, fill, shown),
            outline=mix(BG, LINE, shown) if self.who == "model" else None, width=2,
        )
        speaking = self.start <= t <= self.end + 0.15
        name = "You" if self.who == "user" else "Chopstick"
        colour = ACCENT if (self.who == "model" and speaking) else MUTED
        d.text((x + PAD_X, y + PAD_Y - 4), name, font=LABEL, fill=mix(BG, colour, shown))

        ink = MUTED if faded else INK
        ty = y + PAD_Y + 24
        space = d.textlength(" ", font=TEXT)
        for row in self.rows:
            tx = x + PAD_X
            for i in row:
                word, at = self.words[i]
                reveal = ease((t - at) / 0.12)
                if reveal > 0:
                    d.text((tx, ty), word, font=TEXT, fill=mix(fill, ink, reveal))
                tx += d.textlength(word, font=TEXT) + space
            ty += LINE_H
        if self.cut:
            reveal = ease((t - self.end) / 0.2)
            if reveal > 0:
                d.text((x + PAD_X, ty + 2), self.cut, font=TAG, fill=mix(fill, MUTED, reveal))


def envelopes() -> tuple[np.ndarray, int, float]:
    """Loudness of each channel per video frame, scaled 0..1."""
    with wave.open(str(AUDIO), "rb") as f:
        rate, count = f.getframerate(), f.getnframes()
        pcm = np.frombuffer(f.readframes(count), dtype=np.int16).astype(np.float32) / 32768
    pcm = pcm.reshape(-1, 2)
    step = rate // FPS
    frames = len(pcm) // step
    rms = np.sqrt((pcm[: frames * step].reshape(frames, step, 2) ** 2).mean(axis=1))
    level = np.clip(rms / max(float(np.percentile(rms, 99)), 1e-4), 0, 1) ** 0.6
    return level, frames, count / rate


def main() -> None:
    data = json.loads(CAPTIONS.read_text())
    level, frames, duration = envelopes()
    measure = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    bubbles = [Bubble(line, measure) for line in data["lines"]]
    chapters = data["chapters"]
    cover = Image.open(COVER).convert("RGB").resize((W, H)) if COVER.exists() else None

    encoder = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-i", str(AUDIO),
            "-filter:a", "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1",
            "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(OUT),
        ],
        stdin=subprocess.PIPE,
    )

    bars, bar_w, bar_gap = 142, 5, 3
    wave_left = SIDE + 2
    wave_mid = 634

    for frame in range(frames):
        t = frame / FPS
        image = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(image)

        # ---- conversation, newest at the bottom, older lines pushed up
        heights = [(b.h + GAP) * ease((t - b.start) / 0.3) for b in bubbles]
        y = CHAT_BOTTOM
        for bubble, height in reversed(list(zip(bubbles, heights))):
            if height <= 0:
                continue
            y -= height
            if y + bubble.h > CHAT_TOP - 80:
                bubble.draw(d, y, t)
        # Fade the top edge so lines leave softly rather than being cut.
        d.rectangle([0, 0, W, CHAT_TOP - 26], fill=BG)
        for i in range(40):
            row = Image.new("RGB", (W, 1), BG)
            image.paste(Image.blend(image.crop((0, CHAT_TOP - 26 + i, W, CHAT_TOP - 25 + i)), row, 1 - i / 40),
                        (0, CHAT_TOP - 26 + i))

        # ---- header
        d.text((SIDE, 30), "Chopstick v1", font=TITLE, fill=INK)
        title_w = d.textlength("Chopstick v1", font=TITLE)
        d.text((SIDE + title_w + 16, 37), "speech-to-speech, on-device", font=SUB, fill=MUTED)
        current = [c for c in chapters if c[0] <= t]
        if current:
            start, label = current[-1]
            shown = ease((t - start) / 0.4)
            label_w = d.textlength(label, font=CHAPTER)
            d.rounded_rectangle(
                [W - SIDE - label_w - 36, 26, W - SIDE, 70], radius=22,
                outline=mix(BG, LINE, shown), width=2,
            )
            d.text((W - SIDE - label_w - 18, 35), label, font=CHAPTER, fill=mix(BG, ACCENT, shown))

        # ---- waveform of the last five seconds, coloured by who is speaking
        d.line([(SIDE, 574), (W - SIDE, 574)], fill=LINE, width=1)
        for i in range(bars):
            at = frame - (bars - 1 - i)
            if at < 0:
                continue
            user, model = level[at]
            loud, colour = (model, ACCENT) if model > user else (user, INK)
            half = 2 + loud * 46
            x = wave_left + i * (bar_w + bar_gap)
            fade = 0.25 + 0.75 * (i / bars)
            d.rounded_rectangle(
                [x, wave_mid - half, x + bar_w, wave_mid + half], radius=2,
                fill=mix(BG, colour if loud > 0.04 else LINE, fade),
            )

        if cover is not None and t < COVER_HOLD + COVER_FADE:
            image = Image.blend(cover, image, ease((t - COVER_HOLD) / COVER_FADE))

        encoder.stdin.write(image.tobytes())
        if frame % 300 == 0:
            print(f"  {t:5.1f} / {duration:.1f} s", file=sys.stderr)

    encoder.stdin.close()
    if encoder.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {duration:.0f} s)")


if __name__ == "__main__":
    main()

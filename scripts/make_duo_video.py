"""Compose the two-device demo: a call between the web demo and the Android app.

    python scripts/make_duo_video.py TAKE_FOLDER [OUT.mp4] [--realtime] [--captions]

Silences longer than a natural pause (mostly the phone thinking) are cut down to one, so the
conversation flows; `--realtime` keeps the recording's own timing. `--captions` adds a title and
subtitles; without it the video is the scene and the two screens only.

TAKE_FOLDER is what a recording run leaves behind (see the debug recording options of
`chopstick-web` (CHOPSTICK_RECORD) and of the Android demo app (the "record" launch extra)):

    meta.json     times of the run, the phone's clock offset, the browser frames' times
    web/          the browser's screen, one JPEG per frame
    web.jsonl     what the server sent and when; web.f32 holds the audio it sent
    frames/       the phone app's screen, <phone time in ms>.jpg
    speaker.rec   what the phone's speaker played: (time ms, count, floats), big-endian
    phone.log     the app's log (for the words the phone said)

The screens are placed on assets/duo-scene.png, an image of a laptop and a phone whose screens
are flat green. The audio is each device's own voice, placed at the time it was played.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
REALTIME = "--realtime" in sys.argv
CAPTIONS = "--captions" in sys.argv  # a title, and who is speaking with their words
TAKE = Path(ARGS[0])
OUT = Path(ARGS[1]) if len(ARGS) > 1 else ROOT / "samples" / "demo_duo.mp4"
PAUSE = 0.9  # seconds of silence kept where a longer one was cut
W, H, FPS, RATE = 1920, 1080, 30, 24000
LEAD, TAIL = 2.0, 2.5  # seconds shown before the call starts and after it ends
SPEAKER_DELAY = 0.12  # the phone's audio buffer: samples are heard this long after they are queued
FONTS = "/System/Library/Fonts/HelveticaNeue.ttc"
INK, MUTED, ACCENT = (241, 239, 232), (190, 186, 176), (79, 184, 157)
ACCENT_DARK = (31, 111, 92)

meta = json.loads((TAKE / "meta.json").read_text())
offset = meta["phone_offset"]  # phone clock minus this computer's clock
T0 = min(meta["web_call"], meta.get("phone_call", meta["web_call"])) - LEAD
T1 = meta["end"] + TAIL


def font(size: int, face: int = 0) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTS, size, index=face)


# ------------------------------------------------------------------- audio

def web_track() -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """What the browser played, scheduled as the page schedules it, and when each reply ran."""
    pcm = np.fromfile(TAKE / "web.f32", dtype="<f4")
    out = np.zeros(int((T1 - T0) * RATE) + RATE, dtype=np.float32)
    lines, at, playhead, first, last = [], 0, 0.0, None, 0.0
    for raw in (TAKE / "web.jsonl").read_text().splitlines():
        e = json.loads(raw)
        if e["kind"] == "audio":
            start = max(e["t"] + 0.03, playhead)
            playhead = start + e["samples"] / RATE
            i = int((start - T0) * RATE)
            chunk = pcm[at : at + e["samples"]]
            at += e["samples"]
            if 0 <= i < len(out) - len(chunk):
                out[i : i + len(chunk)] += chunk
            first = start if first is None else first
            last = playhead
        elif e["kind"] == "interrupted":
            i = int((e["t"] - T0) * RATE)
            i = max(i, 0)
            fade = min(480, i)  # 20 ms, so the cut does not click
            out[i - fade : i] *= np.linspace(1, 0, fade, dtype=np.float32)
            out[i:] = 0  # the page drops what it had queued
            playhead, last = 0.0, min(last, e["t"])
        elif e["kind"] == "done":
            if first is not None and last > first:  # also a reply that was cut off
                lines.append((first - T0, last - T0, e.get("text") or "…"))
            first = None
    return out, lines


def phone_track() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """What the phone's speaker played, and the stretches of it (one per reply)."""
    data = (TAKE / "speaker.rec").read_bytes()
    out = np.zeros(int((T1 - T0) * RATE) + RATE, dtype=np.float32)
    spans: list[list[float]] = []
    i, end = 0, 0.0
    while i + 12 <= len(data):
        ms, n = struct.unpack(">qi", data[i : i + 12])
        i += 12
        if i + 4 * n > len(data):
            break
        chunk = np.frombuffer(data, dtype=">f4", count=n, offset=i).astype(np.float32)
        i += 4 * n
        start = max(ms / 1000 - offset + SPEAKER_DELAY, end)
        end = start + n / RATE
        j = int((start - T0) * RATE)
        if 0 <= j < len(out) - n:
            out[j : j + n] += chunk
        if spans and start - spans[-1][1] < 1.2:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return out, [(a - T0, b - T0) for a, b in spans]


def phone_words() -> list[tuple[float, str]]:
    """(end time, text) of each reply the phone's log still holds."""
    said = []
    for line in (TAKE / "phone.log").read_text().splitlines():
        m = re.match(r'\s*(\d+\.\d+).*?chopstick-demo: done: "(.*)" interrupted=', line)
        if m and m.group(2):
            said.append((float(m.group(1)) - offset - T0, m.group(2)))
    return said


brooklyn, brooklyn_lines = web_track()
easton, easton_spans = phone_track()

# Words for the phone's replies: its own log where it still has them, otherwise what the
# browser heard (the log of a long run loses its beginning).
heard = [
    (json.loads(l)["t"] - T0, json.loads(l)["text"])
    for l in (TAKE / "web.jsonl").read_text().splitlines()
    if json.loads(l)["kind"] == "user"
]
logged = phone_words()
opener = (TAKE / "opener.txt").read_text().strip() if (TAKE / "opener.txt").exists() else ""
easton_lines = []
for n, (a, b) in enumerate(easton_spans):
    text = next((t for end, t in logged if a < end < b + 6), "")
    if not text and n == 0:
        text = opener
    if not text:
        text = next((t for at, t in reversed(heard) if a < at < b + 6), "")
    easton_lines.append((a, b, text or "…"))

stereo = np.stack([0.68 * brooklyn + 0.36 * easton, 0.36 * brooklyn + 0.68 * easton], axis=1)
stereo = np.clip(stereo * (0.9 / max(float(np.abs(stereo).max()), 1e-6)), -1, 1)  # peak at 0.9

# ------------------------------------------------------------------ cutting
#
# `keep` is the list of (start, end) stretches of the recording that the video shows. Any
# silence longer than PAUSE loses its middle; the lead-in and the tail are left alone.

step = RATE // 50
level = np.abs(stereo[: len(stereo) // step * step]).max(axis=1).reshape(-1, step).max(axis=1)
loud = np.nonzero(level > 0.01)[0]
keep: list[tuple[float, float]] = []
if REALTIME or len(loud) == 0:
    keep = [(0.0, T1 - T0)]
else:
    start = 0.0
    for a, b in zip(loud[:-1], loud[1:]):
        quiet_from, quiet_to = (a + 1) * step / RATE, b * step / RATE
        if quiet_to - quiet_from > PAUSE:
            keep.append((start, quiet_from + PAUSE / 2))
            start = quiet_to - PAUSE / 2
    keep.append((start, min(T1 - T0, (loud[-1] + 1) * step / RATE + TAIL)))
    keep[0] = (max(0.0, loud[0] * step / RATE - LEAD), keep[0][1])
starts = np.cumsum([0.0] + [b - a for a, b in keep])  # where each kept stretch begins in the video
LENGTH = float(starts[-1])


def source(t: float) -> float:
    """The moment of the recording shown at video time t."""
    i = min(int(np.searchsorted(starts, t, side="right")) - 1, len(keep) - 1)
    return keep[i][0] + (t - starts[i])


def placed(t: float) -> float | None:
    """Video time of recording moment t; a moment that was cut maps to the cut."""
    for (a, b), at in zip(keep, starts):
        if t < a:
            return float(at)
        if t <= b:
            return float(at + t - a)
    return None


pieces = []
for a, b in keep:
    piece = stereo[int(a * RATE) : int(b * RATE)].copy()
    ramp = min(240, len(piece) // 2)  # 10 ms in and out, so a cut never clicks
    piece[:ramp] *= np.linspace(0, 1, ramp)[:, None]
    piece[-ramp:] *= np.linspace(1, 0, ramp)[:, None]
    pieces.append(piece)
audio_path = TAKE / "mix.f32"
np.concatenate(pieces).astype("<f4").tofile(audio_path)


def retime(lines: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    return [(placed(a) or 0.0, placed(b) or LENGTH, x) for a, b, x in lines]


brooklyn_lines, easton_lines = retime(brooklyn_lines), retime(easton_lines)

# ------------------------------------------------------------------- video

scene = Image.open(ROOT / "assets" / "duo-scene.png").convert("RGB").resize((W, H), Image.LANCZOS)
pixels = np.asarray(scene).astype(int)
green = (pixels[:, :, 1] > 140) & (pixels[:, :, 0] < 140) & (pixels[:, :, 2] < 140) & (
    pixels[:, :, 1] - np.maximum(pixels[:, :, 0], pixels[:, :, 2]) > 60
)
mask = Image.fromarray((green * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(0.8))
columns = np.nonzero(green.sum(0) > 20)[0]
split = columns[np.argmax(np.diff(columns))]  # the gap between the laptop's screen and the phone's


def box(lo: int, hi: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(green[:, lo:hi])
    return lo + xs.min() - 2, ys.min() - 2, lo + xs.max() + 3, ys.max() + 3


LAPTOP, PHONE = box(0, split + 1), box(split + 1, W)
web_times = np.array(meta["frames"])
web_files = sorted((TAKE / "web").glob("*.jpg"))
phone_files = sorted((TAKE / "frames").glob("*.jpg"), key=lambda p: int(p.stem))
phone_times = np.array([int(p.stem) / 1000 - offset for p in phone_files])


def fit(image: Image.Image, area: tuple[int, int, int, int]) -> Image.Image:
    """Scale to cover the area, cropping the overflow evenly."""
    w, h = area[2] - area[0], area[3] - area[1]
    scale = max(w / image.width, h / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    left, top = (image.width - w) // 2, (image.height - h) // 2
    return image.crop((left, top, left + w, top + h))


def wrap(draw: ImageDraw.ImageDraw, text: str, face: ImageFont.FreeTypeFont, width: int) -> list[str]:
    rows, row = [], ""
    for word in text.split():
        trial = f"{row} {word}".strip()
        if row and draw.textlength(trial, font=face) > width:
            rows.append(row)
            row = word
        else:
            row = trial
    return rows + [row]


TITLE, SUB, NAME, WORDS = font(34, 1), font(24), font(26, 10), font(36)
BUBBLE_NAME = font(30, 10)


def presence(lines: list[tuple[float, float, str]], t: float) -> float:
    """0..1: how far the bubble has faded in for a device that is speaking at t."""
    best = 0.0
    for a, b, _ in lines:
        if a - 0.15 <= t <= b + 0.35:
            best = max(best, min(1.0, (t - (a - 0.15)) / 0.15, ((b + 0.35) - t) / 0.3))
    return best


def loudness(track: np.ndarray, moment: float) -> float:
    """0..1: how loud the device's voice is around a moment of the recording."""
    i = int(moment * RATE)
    piece = track[max(i - RATE // 20, 0) : i + RATE // 20]
    return float(min(1.0, np.sqrt((piece**2).mean()) * 9)) if len(piece) else 0.0


def bubble(d: ImageDraw.ImageDraw, device: tuple[int, int, int, int], name: str, shown: float, loud: float, t: float) -> None:
    """A speech bubble above a device: a word and bars that move with its voice."""
    if shown <= 0:
        return
    alpha = int(255 * shown)
    text_w = d.textlength(name, font=BUBBLE_NAME)
    w, h = int(text_w) + 150, 76
    cx = (device[0] + device[2]) // 2
    bottom = device[1] - 44 + int((1 - shown) * 10)  # rises a little as it appears
    left, top = cx - w // 2, bottom - h
    fill, edge = (250, 249, 245, int(alpha * 0.97)), (0, 0, 0, int(alpha * 0.10))
    d.rounded_rectangle([left + 2, top + 5, left + w + 2, bottom + 5], radius=38, fill=(0, 0, 0, int(alpha * 0.16)))
    d.polygon([(cx - 16, bottom - 2), (cx + 16, bottom - 2), (cx, bottom + 20)], fill=fill)
    d.rounded_rectangle([left, top, left + w, bottom], radius=38, fill=fill, outline=edge, width=2)
    # five bars, each following the voice with its own small wobble
    x = left + 34
    for k in range(5):
        wobble = 0.55 + 0.45 * np.sin(t * 11 + k * 1.7)
        half = 5 + 19 * loud * wobble * (0.65 + 0.35 * np.cos(k * 0.9))
        mid = top + h / 2
        d.rounded_rectangle([x, mid - half, x + 7, mid + half], radius=3, fill=(*ACCENT_DARK, alpha))
        x += 13
    d.text((left + 34 + 5 * 13 + 14, top + h / 2 - 20), name, font=BUBBLE_NAME, fill=(34, 33, 30, alpha))

encoder = subprocess.Popen(
    [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(OUT),
    ],
    stdin=subprocess.PIPE,
)

cache: dict[str, tuple[int, Image.Image]] = {}
for n in range(int(LENGTH * FPS)):
    t = n / FPS
    now = T0 + source(t)
    screens = scene.copy()
    for key, times, files, area in (("web", web_times, web_files, LAPTOP), ("phone", phone_times, phone_files, PHONE)):
        i = int(np.searchsorted(times, now, side="right")) - 1
        i = max(i, 0)
        if key not in cache or cache[key][0] != i:
            cache[key] = (i, fit(Image.open(files[i]).convert("RGB"), area))
        screens.paste(cache[key][1], area[:2])
    frame = Image.composite(screens, scene, mask)
    d = ImageDraw.Draw(frame, "RGBA")
    # a speech bubble over whichever device is talking
    moment = source(t)
    bubble(d, LAPTOP, "Speaking", presence(brooklyn_lines, t), loudness(brooklyn, moment), t)
    bubble(d, PHONE, "Speaking", presence(easton_lines, t), loudness(easton, moment), t)
    if not CAPTIONS:
        encoder.stdin.write(frame.tobytes())
        continue

    # title, top left
    d.text((64, 44), "Chopstick v1", font=TITLE, fill=(40, 38, 34))
    d.text((64, 88), "Two devices on a call. Both run fully offline.", font=SUB, fill=(84, 80, 72))

    # who is speaking, and what they are saying
    line = next(((a, b, x, "Brooklyn, in the browser") for a, b, x in brooklyn_lines if a - 0.1 <= t <= b + 0.6), None)
    line = line or next(((a, b, x, "Easton, on the phone") for a, b, x in easton_lines if a - 0.1 <= t <= b + 0.6), None)
    if line:
        rows = wrap(d, line[2], WORDS, 1500)[-3:]
        height = 44 + len(rows) * 48 + 26
        top = H - height - 34
        d.rounded_rectangle([150, top, W - 150, top + height], radius=26, fill=(18, 18, 17, 214))
        d.text((184, top + 16), line[3], font=NAME, fill=ACCENT)
        for k, row in enumerate(rows):
            d.text((184, top + 54 + k * 48), row, font=WORDS, fill=INK)

    encoder.stdin.write(frame.tobytes())
    if n % 300 == 0:
        print(f"  {t:5.1f} / {LENGTH:.1f} s", file=sys.stderr)

encoder.stdin.close()
if encoder.wait() != 0:
    sys.exit("ffmpeg failed")
cut = (T1 - T0) - LENGTH
print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {LENGTH:.0f} s; {cut:.0f} s of silence cut in {len(keep) - 1} places)")
print("Brooklyn:", *[f"\n  {a:5.1f}-{b:5.1f} {x}" for a, b, x in brooklyn_lines])
print("Easton:", *[f"\n  {a:5.1f}-{b:5.1f} {x}" for a, b, x in easton_lines])
